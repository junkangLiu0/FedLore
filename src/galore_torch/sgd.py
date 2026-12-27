"""SGD in GaLore coordinates, with ordinary SGD for unprojected groups."""
import torch

from .galore_projector import GaLoreProjector


class SGD(torch.optim.SGD):
    """Use standard SGD options; momentum buffers use projected coordinates.

    Momentum is reset when a projection basis changes, because the old
    buffer belongs to a different coordinate system. FedGalore fixes its
    basis within each local call and defaults to momentum=0.
    """

    def __init__(self, params, lr=1e-3, momentum=0, dampening=0,
                 weight_decay=0, nesterov=False, *, maximize=False):
        super().__init__(params, lr=lr, momentum=momentum, dampening=dampening,
                         weight_decay=weight_decay, nesterov=nesterov,
                         maximize=maximize)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            for parameter in group['params']:
                if parameter.grad is None:
                    continue
                grad = parameter.grad
                if grad.is_sparse:
                    raise RuntimeError('GaLoreSGD requires dense gradients')
                if group['maximize']:
                    grad = -grad
                if group['weight_decay']:
                    grad = grad.add(parameter, alpha=group['weight_decay'])
                state = self.state[parameter]
                step = state.get('step', 0)
                projector = None
                if 'rank' in group:
                    if grad.ndim != 2:
                        raise ValueError('GaLoreSGD projected parameters must be matrices')
                    if 'projector' not in state:
                        state['projector'] = GaLoreProjector(
                            group['rank'], update_proj_gap=group.get('update_proj_gap', 200),
                            scale=group.get('scale', 1.), proj_type=group.get('proj_type', 'std'),
                            svd_method=group.get('svd_method', 'full'),
                            svd_oversampling=group.get('svd_oversampling', 2),
                            svd_niter=group.get('svd_niter', 2))
                    projector = state['projector']
                    previous_basis = projector.ortho_matrix
                    grad = projector.project(grad, step)
                    if projector.ortho_matrix is not previous_basis:
                        state.pop('momentum_buffer', None)
                if group['momentum']:
                    buffer = state.get('momentum_buffer')
                    if buffer is None:
                        buffer = state['momentum_buffer'] = grad.detach().clone()
                    else:
                        buffer.mul_(group['momentum']).add_(grad, alpha=1 - group['dampening'])
                    grad = grad.add(buffer, alpha=group['momentum']) if group['nesterov'] else buffer
                if projector is not None:
                    grad = projector.project_back(grad)
                parameter.add_(grad, alpha=-group['lr'])
                state['step'] = step + 1
        return loss
