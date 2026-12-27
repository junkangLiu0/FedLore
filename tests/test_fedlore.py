"""Paper-level numerical invariants and actual legacy worker integration."""
import ast
import argparse
import contextlib
import io
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import unittest
from itertools import product
from functools import wraps
import torch

from lora.fedlore import (FedLoreCache, FedLoreOptimizer, aggregate_clients,
                          compute_projection, configure_trainable,
                          initialize_bases, train_client)
from lora.lora_protocol import IMPLEMENTED, UNAVAILABLE, require_implemented, set_trainable


class SmallModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.attn = torch.nn.Module()
        self.attn.qkv = torch.nn.Linear(4, 8)
        self.attn.proj = torch.nn.Linear(8, 4)
        self.norm = torch.nn.LayerNorm(4)
        self.head = torch.nn.Linear(4, 2)

    def forward(self, x):
        return self.head(self.norm(self.attn.proj(self.attn.qkv(x))))


class Batches:
    def __init__(self):
        self.data = [(torch.randn(3, 4), torch.tensor([0, 1, 0])) for _ in range(4)]
        self.reads = 0
        self.opens = 0

    def __iter__(self):
        self.opens += 1
        for batch in self.data:
            self.reads += 1
            yield batch


def cases(*values):
    def decorate(method):
        @wraps(method)
        def run(self):
            for arguments in values:
                with self.subTest(arguments=arguments):
                    method(self, *arguments)
        return run
    return decorate


class FedLoreTests(unittest.TestCase):
    def setUp(self):
        self.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        torch.manual_seed(19)

    def tearDown(self):
        torch.set_num_threads(self.previous_threads)

    @cases(('SGD',), ('AdamW',))
    def test_optimizer_matches_explicit_coordinate_reference(self, algorithm):
        parameter = torch.nn.Parameter(torch.randn(7, 5))
        initial = parameter.detach().clone()
        basis = torch.linalg.qr(torch.randn(7, 2))[0]
        optimizer = FedLoreOptimizer([('weight', parameter)], {'weight': basis},
                                     lr=.03, algorithm=algorithm, scale=1.7)
        coordinate = torch.nn.Parameter(torch.zeros(2, 5))
        factory = torch.optim.SGD if algorithm == 'SGD' else torch.optim.AdamW
        reference = factory([coordinate], lr=.03 * 1.7, weight_decay=0)
        for _ in range(4):
            gradient = torch.randn_like(parameter)
            parameter.grad = gradient
            coordinate.grad = basis.T @ gradient
            optimizer.step()
            reference.step()
            torch.testing.assert_close(parameter, initial + basis @ coordinate, atol=3e-7, rtol=2e-5)
        state = optimizer.state[parameter]
        torch.testing.assert_close(state['coordinates'], coordinate)
        if algorithm == 'AdamW':
            assert state['exp_avg'].shape == state['exp_avg_sq'].shape == (2, 5)


    @cases(*[(a, *b) for a, b in product(['SGD', 'AdamW'], [(3, 20, 3), (6, 20, 6), (20, 2, 8)])])
    def test_actual_endpoints_freezing_and_step_limits(self, algorithm, steps, epochs, expected):
        model = SmallModel()
        original = {n: p.detach().clone() for n, p in model.state_dict().items()}
        bases = initialize_bases(model, 2)
        batches = Batches()
        payload, loss, completed = train_client(model, original, batches, torch.nn.CrossEntropyLoss(),
            bases, device='cpu', epochs=epochs, steps=steps, lr=.01, optimizer=algorithm)
        assert completed == batches.reads == expected
        assert batches.opens == (expected + 3) // 4
        assert loss > 0
        for name, parameter in model.named_parameters():
            if name in bases:
                # Left projection for BOTH tall and wide matrices, no right shortcut.
                torch.testing.assert_close(parameter - original[name], bases[name] @ payload['coordinates'][name],
                                           atol=3e-7, rtol=2e-4)
                q = payload['candidates'][name]
                last = compute_projection(parameter.grad, 2)
                torch.testing.assert_close(q @ q.T, last @ last.T)
            elif name.startswith('head.'):
                assert name in payload['dense']
            else:
                assert not parameter.requires_grad
                torch.testing.assert_close(parameter, original[name], rtol=0, atol=0)
        server = SmallModel()
        server.load_state_dict(original)
        state, _, _ = aggregate_clients(server, [payload], bases)
        for name, value in model.state_dict().items():
            torch.testing.assert_close(state[name], value, atol=3e-7, rtol=2e-5)


    def test_refresh_averages_projectors_not_signed_bases(self):
        model = torch.nn.Linear(3, 4, bias=False)
        q = torch.eye(4)[:, :2]
        rotation = torch.tensor([[0., -1.], [1., 0.]])
        payloads = []
        for candidate in (q, -q @ rotation):
            payloads.append(dict(coordinates={'weight': torch.zeros(2, 3)},
                                 candidates={'weight': candidate}, dense={}, buffers={}))
        _, bases, _ = aggregate_clients(model, payloads, {'weight': q})
        torch.testing.assert_close(bases['weight'] @ bases['weight'].T, q @ q.T)


    def test_two_round_weighted_endpoint_mean_and_actor_cache(self):
        model = SmallModel()
        bases = initialize_bases(model, 2)
        initial = {n: p.clone() for n, p in model.state_dict().items()}
        caches = [FedLoreCache(), FedLoreCache()]
        for cache in caches:
            cache.synchronize(initial, bases, None, 0)
        for round_idx in range(2):
            endpoints, payloads = [], []
            for _ in range(2):
                local = SmallModel()
                payload, _, _ = train_client(local, caches[0].state, Batches(), torch.nn.CrossEntropyLoss(),
                    bases, device='cpu', epochs=1, steps=2, lr=.01)
                endpoints.append({n: p.clone() for n, p in local.state_dict().items()})
                payloads.append(payload)
            state, next_bases, increment = aggregate_clients(model, payloads, bases, counts=[1, 3])
            for name in state:
                torch.testing.assert_close(state[name], .25 * endpoints[0][name] + .75 * endpoints[1][name],
                                           atol=3e-7, rtol=2e-5)
            for cache in caches:
                cache.synchronize(None, next_bases, increment, round_idx + 1)
                for name in state:
                    torch.testing.assert_close(cache.state[name], state[name], rtol=0, atol=0)
            bases = next_bases
        with self.assertRaisesRegex(ValueError, 'missed or repeated'):
            caches[0].synchronize(None, bases, increment, 2)


    def test_basis_refresh_can_accumulate_rank_beyond_per_round_rank(self):
        model = torch.nn.Linear(2, 2, bias=False)
        model.weight.data.zero_()
        q0, q1 = torch.eye(2)[:, :1], torch.eye(2)[:, 1:]
        p0 = dict(coordinates={'weight': torch.tensor([[1., 0.]])},
                  candidates={'weight': q1}, dense={}, buffers={})
        _, bases, _ = aggregate_clients(model, [p0], {'weight': q0})
        p1 = dict(coordinates={'weight': torch.tensor([[0., 1.]])},
                  candidates={'weight': q0}, dense={}, buffers={})
        state, _, _ = aggregate_clients(model, [p1], bases)
        assert torch.linalg.matrix_rank(state['weight']) == 2


    def test_all_scope_buffers(self):
        model = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.BatchNorm1d(4), torch.nn.Linear(4, 2))
        bases = initialize_bases(model, 2, scope='all')
        initial = {n: p.clone() for n, p in model.state_dict().items()}
        payload, _, _ = train_client(model, initial, Batches(), torch.nn.CrossEntropyLoss(), bases,
            device='cpu', epochs=1, steps=2, lr=.01, scope='all')
        endpoint = {n: p.clone() for n, p in model.state_dict().items()}
        model.load_state_dict(initial)
        state, _, _ = aggregate_clients(model, [payload], bases)
        for name in endpoint:
            torch.testing.assert_close(endpoint[name], state[name], atol=3e-7, rtol=2e-5)


    def test_round_local_moments_restart_and_input_cache_unchanged(self):
        model = SmallModel()
        bases = initialize_bases(model, 2)
        initial = {n: p.clone() for n, p in model.state_dict().items()}
        untouched = {n: p.clone() for n, p in initial.items()}
        batches = Batches()
        first, _, _ = train_client(model, initial, batches, torch.nn.CrossEntropyLoss(), bases,
            device='cpu', epochs=1, steps=3, lr=.01)
        second, _, _ = train_client(model, initial, batches, torch.nn.CrossEntropyLoss(), bases,
            device='cpu', epochs=1, steps=3, lr=.01)
        for name in bases:
            torch.testing.assert_close(first['coordinates'][name], second['coordinates'][name], atol=0, rtol=0)
        for name in initial:
            torch.testing.assert_close(initial[name], untouched[name], atol=0, rtol=0)


    def test_legacy_worker_dispatch_uses_shared_cache(self):
        source = Path(__file__).resolve().parents[1] / 'main_FedLora.py'
        tree = ast.parse(source.read_text())
        worker = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'DataWorker')
        methods = [n for n in worker.body if isinstance(n, ast.FunctionDef)
                   and n.name in {'sync_FedLore', 'update_FedLore', 'update_func'}]
        args = SimpleNamespace(lora=0, K=2, optimizer='AdamW', fedlore_scale=1., fedlore_head_lr_mult=1.,
            fedlore_grad_clip=0., fedlore_scope='targets', fedlore_svd_method='full',
            galore_svd_oversampling=2, galore_svd_niter=2)
        ns = dict(args=args, torch=torch, device='cpu', require_implemented=require_implemented,
                  set_trainable=set_trainable)
        exec(compile(ast.Module(body=methods, type_ignores=[]), str(source), 'exec'), ns)
        model = SmallModel()
        bases = initialize_bases(model, 2)
        state = {n: p.clone() for n, p in model.state_dict().items()}
        actor = SimpleNamespace(model=model, data_iterator=Batches(), criterion=torch.nn.CrossEntropyLoss(),
                                data_id_loader=lambda _: None, R=1)
        actor.load_dict = lambda: None
        actor.func_dict = {'FedLore': lambda *a: ns['update_FedLore'](actor, *a)}
        ns['sync_FedLore'](actor, state, bases, None, 0)
        first = ns['update_func'](actor, 'FedLore', None, 1, 0, .01, round_idx=0)
        second = ns['update_func'](actor, 'FedLore', None, 1, 1, .01, round_idx=0)
        for name in bases:
            torch.testing.assert_close(first['coordinates'][name], second['coordinates'][name], rtol=0, atol=0)
        require_implemented('FedLore')

    def test_real_cli_defaults_alias_and_rejected_modes(self):
        source = Path(__file__).resolve().parents[1] / 'main_FedLora.py'
        nodes = []
        for node in ast.parse(source.read_text()).body:
            if (isinstance(node, ast.Assign) and
                    any(isinstance(t, ast.Name) and t.id == 'parser' for t in node.targets)):
                nodes.append(node)
            elif nodes:
                nodes.append(node)
                if isinstance(node, ast.If) and ast.unparse(node.test) == "args.alg == 'FedLore'":
                    break
        code = compile(ast.Module(body=nodes, type_ignores=[]), str(source), 'exec')
        cases = [(['--alg', 'FedLore'], False),
                 (['--alg', 'fed_lore', '--lora', '0', '--optimizer', 'AdamW'], False),
                 (['--alg', 'FedLore', '--lora', '1'], True),
                 (['--alg', 'FedLore', '--weight_decay', '0.1'], True),
                 (['--alg', 'FedLore', '--fedlore_scale', 'nan'], True)]
        for argv, rejects in cases:
            with self.subTest(argv=argv), patch.object(sys, 'argv', ['main_FedLora.py'] + argv):
                ns = dict(argparse=argparse, IMPLEMENTED=IMPLEMENTED, UNAVAILABLE=UNAVAILABLE)
                if rejects:
                    with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
                        exec(code, ns)
                    self.assertEqual(error.exception.code, 2)
                else:
                    exec(code, ns)
                    self.assertEqual(ns['args'].alg, 'FedLore')
                    self.assertEqual(ns['args'].lora, 0)


    @cases(*[(value,) for value in ['counts', 'coordinate', 'candidate', 'missing', 'nan']])
    def test_rejects_invalid_uploads(self, malformed):
        model = torch.nn.Linear(3, 4, bias=False)
        q = torch.eye(4)[:, :2]
        payload = dict(coordinates={'weight': torch.zeros(2, 3)}, candidates={'weight': q.clone()},
                       dense={}, buffers={})
        counts = [0] if malformed == 'counts' else None
        if malformed == 'coordinate':
            payload['coordinates']['weight'] = torch.zeros(3, 3)
        if malformed == 'candidate':
            payload['candidates']['weight'].zero_()
        if malformed == 'missing':
            payload['coordinates'] = {}
        if malformed == 'nan':
            payload['coordinates']['weight'][0, 0] = float('nan')
        with self.assertRaises(ValueError):
            aggregate_clients(model, [payload], {'weight': q}, counts=counts)


    def test_lowrank_svd_and_no_adapter_models(self):
        matrix = torch.randn(8, 5)
        approximate = compute_projection(matrix, 2, 'lowrank', oversampling=3)
        exact = compute_projection(matrix, 2)
        torch.testing.assert_close(approximate @ approximate.T, exact @ exact.T, atol=2e-5, rtol=2e-4)
        model = SmallModel()
        model.lora_A = torch.nn.Parameter(torch.zeros(2, 4))
        with self.assertRaisesRegex(ValueError, 'without LoRA'):
            configure_trainable(model)
