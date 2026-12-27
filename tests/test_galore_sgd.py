import unittest

import torch

from galore_torch import GaLoreSGD
from galore_torch.galore_projector import GaLoreProjector


class GaLoreSGDTest(unittest.TestCase):
    def test_dense_groups_match_torch_sgd(self):
        for momentum, nesterov in [(0., False), (0.9, False), (0.9, True)]:
            with self.subTest(momentum=momentum, nesterov=nesterov):
                actual = torch.nn.Parameter(torch.randn(3, 4))
                expected = torch.nn.Parameter(actual.detach().clone())
                options = dict(lr=0.03, momentum=momentum, nesterov=nesterov, weight_decay=0.01)
                optimizer = GaLoreSGD([actual], **options)
                reference = torch.optim.SGD([expected], **options)
                for _ in range(3):
                    gradient = torch.randn_like(actual)
                    actual.grad, expected.grad = gradient.clone(), gradient.clone()
                    optimizer.step()
                    reference.step()
                    torch.testing.assert_close(actual, expected)

    def test_projected_steps_match_coordinate_sgd(self):
        for shape in [(7, 4), (4, 7), (4, 4)]:
            for momentum in (0., 0.5):
                with self.subTest(shape=shape, momentum=momentum):
                    weight = torch.nn.Parameter(torch.randn(shape))
                    initial = weight.detach().clone()
                    projector = GaLoreProjector(2, proj_type='std', update_proj_gap=100)
                    if shape[0] >= shape[1]:
                        basis = torch.eye(shape[1])[:2]
                        coordinate_shape = (shape[0], 2)
                    else:
                        basis = torch.eye(shape[0])[:, :2]
                        coordinate_shape = (2, shape[1])
                    projector.ortho_matrix = basis
                    coordinate = torch.nn.Parameter(torch.zeros(coordinate_shape))
                    reference = torch.optim.SGD([coordinate], lr=0.03, momentum=momentum)
                    optimizer = GaLoreSGD([{'params': [weight], 'rank': 2}], lr=0.03, momentum=momentum)
                    optimizer.state[weight].update(projector=projector, step=1)
                    for step in range(3):
                        grad = torch.randn_like(weight)
                        weight.grad = grad.clone()
                        coordinate.grad = grad @ basis.T if shape[0] >= shape[1] else basis.T @ grad
                        reference.step()
                        optimizer.step()
                        delta = coordinate @ basis if shape[0] >= shape[1] else basis @ coordinate
                        torch.testing.assert_close(weight, initial + delta)
                        torch.testing.assert_close(weight.grad, grad)
                    self.assertIs(projector.ortho_matrix, basis)

    def test_closure_enables_autograd(self):
        weight = torch.nn.Parameter(torch.tensor(2.))
        optimizer = GaLoreSGD([weight], lr=0.1)
        def closure():
            optimizer.zero_grad()
            loss = weight.square()
            loss.backward()
            return loss
        self.assertEqual(optimizer.step(closure).item(), 4.)
        torch.testing.assert_close(weight, torch.tensor(1.6))
