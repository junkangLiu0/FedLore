"""Exercise the training/aggregation code without starting the CLI or Ray."""
import ast
from pathlib import Path
from types import SimpleNamespace
import unittest

import torch


class SmallVisionModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.attn = torch.nn.Module()
        # Cover both orientations, including ViT's tall fused QKV matrix.
        self.attn.qkv = torch.nn.Linear(8, 24)
        self.attn.proj = torch.nn.Linear(24, 8)
        self.norm = torch.nn.LayerNorm(8)
        self.head = torch.nn.Linear(8, 2)

    def forward(self, x):
        return self.head(self.norm(self.attn.proj(self.attn.qkv(x))))


class CountingLoader:
    def __init__(self):
        self.opens = 0
        self.reads = 0

    def __iter__(self):
        self.opens += 1
        for _ in range(4):
            self.reads += 1
            yield torch.randn(2, 8), torch.tensor([0, 1])


class FedGaloreTest(unittest.TestCase):
    def setUp(self):
        self.args = SimpleNamespace(
            lora=0, r=2, K=3, optimizer='AdamW', galore_svd_method='lowrank',
            galore_svd_oversampling=2, galore_svd_niter=2,
            galore_compress=True,
        )
        source = Path(__file__).resolve().parents[1] / 'main_FedLora.py'
        tree = ast.parse(source.read_text())
        worker = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'DataWorker')
        update = next(n for n in worker.body if isinstance(n, ast.FunctionDef) and n.name == 'update_Fedgalore')
        aggregate = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'apply_weights_FedGalore')
        self.ns = {'torch': torch, 'args': self.args, 'device': 'cpu'}
        exec(compile(ast.Module(body=[update, aggregate], type_ignores=[]), str(source), 'exec'), self.ns)

    def test_local_steps_freezing_and_compressed_update(self):
        model = SmallVisionModel()
        original = {k: v.clone() for k, v in model.state_dict().items()}
        loader = CountingLoader()
        worker = SimpleNamespace(model=model, data_iterator=loader,
                                 criterion=torch.nn.CrossEntropyLoss(),
                                 data_id_loader=lambda index: None)
        payload = self.ns['update_Fedgalore'](worker, original, 100, 0, 0.001)
        self.assertEqual((loader.opens, loader.reads), (1, 3))
        for name, parameter in model.named_parameters():
            if name.startswith('head.'):
                self.assertTrue(parameter.requires_grad)
                self.assertIn(name, payload)
            elif name in ('attn.qkv.weight', 'attn.proj.weight'):
                self.assertTrue(parameter.requires_grad)
                p, z = payload[f'__fedgalore__{name}::P'], payload[f'__fedgalore__{name}::Z']
                projector = worker.optimizer.state[parameter]['projector']
                self.assertEqual(projector.proj_type, 'std')
                basis = projector.ortho_matrix
                if parameter.shape[0] >= parameter.shape[1]:
                    self.assertEqual(tuple(basis.shape), (2, parameter.shape[1]))
                    torch.testing.assert_close(z, basis)
                else:
                    self.assertEqual(tuple(basis.shape), (parameter.shape[0], 2))
                    torch.testing.assert_close(p, basis)
                torch.testing.assert_close(p @ z, parameter.detach() - original[name], atol=2e-7, rtol=2e-4)
            else:
                self.assertFalse(parameter.requires_grad)
                self.assertNotIn(name, payload)
                torch.testing.assert_close(parameter, original[name])
        # The reconstructed server model must match the actual local model.
        server = SmallVisionModel()
        server.load_state_dict(original)
        updated, _ = self.ns['apply_weights_FedGalore'](20, [payload], server, counts=[5])
        for name, parameter in model.state_dict().items():
            torch.testing.assert_close(updated[name], parameter, atol=2e-7, rtol=2e-4)

    def test_sample_weighted_dense_and_factor_uploads_agree(self):
        model = torch.nn.Linear(2, 1, bias=False)
        model.weight.data.zero_()
        payloads = [
            {'__fedgalore__weight::P': torch.ones(1, 1), '__fedgalore__weight::Z': torch.ones(1, 2)},
            {'weight': torch.full((1, 2), 3.)},
        ]
        state, _ = self.ns['apply_weights_FedGalore'](20, payloads, model, counts=[1, 3])
        torch.testing.assert_close(state['weight'], torch.full((1, 2), 2.5))

    def test_k_limit_across_data_epochs(self):
        self.args.K = 6
        model = SmallVisionModel()
        loader = CountingLoader()
        worker = SimpleNamespace(model=model, data_iterator=loader,
                                 criterion=torch.nn.CrossEntropyLoss(),
                                 data_id_loader=lambda index: None)
        self.ns['update_Fedgalore'](worker, {k: v.clone() for k, v in model.state_dict().items()}, 100, 0, 0.001)
        self.assertEqual((loader.opens, loader.reads), (2, 6))
        self.assertTrue(all(state['step'] == 6 for state in worker.optimizer.state.values()))

    def test_sgd_local_update_and_upload(self):
        self.args.optimizer = 'SGD'
        self.test_local_steps_freezing_and_compressed_update()

    def test_incomplete_factors_rejected(self):
        model = torch.nn.Linear(2, 1, bias=False)
        with self.assertRaisesRegex(ValueError, 'Missing'):
            self.ns['apply_weights_FedGalore'](20, [{'__fedgalore__weight::P': torch.ones(1, 1)}], model)
