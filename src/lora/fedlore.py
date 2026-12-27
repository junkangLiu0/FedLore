"""FedLore, Algorithm 1: round-shared left projections and projector refresh.

Wire coordinates include the negative learning rate and update scale, i.e.
``coordinates = -eta * alpha * Z`` in the paper. No dense projector is formed.
"""
from itertools import islice
import math

import torch

from .lora_protocol import is_head


LOCAL_GALORE_PREFIX = '__local_galore__'


@torch.no_grad()
def aggregate_local_galore(model, payloads, counts=None,
                           prefix=LOCAL_GALORE_PREFIX):
    """Aggregate Local-GaLore wire updates ``(P_i, Delta Z_i)``.

    Each client keeps one fixed projector for the whole local round and sends
    the projector together with its accumulated low-rank coordinate update.
    The server never averages projectors directly (their signs are arbitrary);
    it reconstructs ``P_i @ Delta Z_i`` first and averages those ambient-space
    updates.  Non-projected trainable parameters are sent as dense deltas.
    """
    if not payloads:
        raise ValueError('No Local GaLore client updates')
    counts = [1.0] * len(payloads) if counts is None else list(counts)
    if len(counts) != len(payloads) or any(not math.isfinite(v) or v <= 0 for v in counts):
        raise ValueError('Invalid Local GaLore client weights')
    weights = [v / sum(counts) for v in counts]
    reference = model.state_dict()
    compressed = {}
    dense_keys = set()
    for payload in payloads:
        for key, value in payload.items():
            if not torch.is_tensor(value) or not torch.isfinite(value).all():
                raise ValueError('Invalid Local GaLore update tensor')
            if key.startswith(prefix) and key.endswith('::P'):
                name = key[len(prefix):-3]
                compressed.setdefault(name, []).append(value)
            elif key.startswith(prefix) and key.endswith('::Z'):
                name = key[len(prefix):-3]
                compressed.setdefault(name, []).append(value)
            else:
                dense_keys.add(key)
    if not compressed:
        raise ValueError('Local GaLore payload has no compressed parameters')
    state = {name: value.detach().cpu().clone() for name, value in reference.items()}
    for name in compressed:
        if name not in reference:
            raise ValueError(f'Unknown Local GaLore parameter: {name}')
        updates = []
        for payload in payloads:
            pk, zk = f'{prefix}{name}::P', f'{prefix}{name}::Z'
            if pk not in payload or zk not in payload:
                raise ValueError(f'Missing Local GaLore projector/update for {name}')
            parameter_shape = reference[name].flatten(1).shape
            P, Z = payload[pk].float(), payload[zk].float()
            if P.shape[0] != parameter_shape[0] or Z.shape[1] != parameter_shape[1]:
                raise ValueError(f'Invalid Local GaLore shape for {name}')
            if P.shape[1] != Z.shape[0] or P.shape[1] < 1:
                raise ValueError(f'Invalid Local GaLore rank for {name}')
            updates.append((P @ Z).reshape(parameter_shape).reshape(reference[name].shape))
        state[name].add_(sum(w * update for w, update in zip(weights, updates)).to(state[name].dtype))
    for name in dense_keys:
        if name not in reference or name.startswith(prefix):
            continue
        values = [payload[name].detach().cpu().float() for payload in payloads]
        if any(value.shape != reference[name].shape for value in values):
            raise ValueError(f'Invalid dense Local GaLore shape for {name}')
        state[name].add_(sum(w * value for w, value in zip(weights, values)).to(state[name].dtype))
    model.load_state_dict(state, strict=False)
    return state


def aggregate_fedlore2(model, payloads, counts=None):
    """Aggregate FedLore2's per-client low-rank wire updates.

    FedLore2 deliberately uses the same wire format as Local GaLore's
    low-rank mode: each projected parameter contributes ``(P_i, Delta Z_i)``
    and the server reconstructs ``P_i @ Delta Z_i`` before averaging.  Keeping
    this as a separate entry point makes the algorithm distinction explicit
    while sharing the shape and finite-value validation.
    """
    return aggregate_local_galore(model, payloads, counts=counts)


def configure_trainable(model, scope='targets', *, project_convs=False):
    """Optimize full matrices, never LoRA factors; heads remain unprojected."""
    if scope not in {'targets', 'all'}:
        raise ValueError('FedLore scope must be targets or all')
    if any('lora_' in name for name, _ in model.named_parameters()):
        raise ValueError('FedLore requires a model without LoRA adapters')
    projected = {}
    for name, parameter in model.named_parameters():
        target = (parameter.ndim == 2 and name.endswith('.weight') and
                  name.rsplit('.', 1)[0].endswith(('attn.qkv', 'attn.proj')))
        # FedLore projects matrix weights, while biases and LayerNorm
        # parameters are updated as dense auxiliaries by default.
        parameter.requires_grad_(scope == 'all' or target or is_head(name) or
                                 parameter.ndim == 1)
        # CNN kernels use (output channels, flattened input channels and spatial axes).
        matrix_like = parameter.ndim == 2 or (project_convs and parameter.ndim == 4)
        classifier = is_head(name) or (project_convs and name.startswith('linear.'))
        if parameter.requires_grad and matrix_like and not classifier:
            projected[name] = parameter
    if not projected:
        raise ValueError('FedLore found no projected matrices; check model/scope')
    return projected


@torch.no_grad()
def compute_projection(matrix, rank, method='full', oversampling=2, niter=2):
    """Leading left singular vectors, including for tall matrices (paper Eq. 4)."""
    if matrix.ndim != 2 or not 1 <= rank <= min(matrix.shape):
        raise ValueError('Invalid FedLore projection shape/rank')
    if not torch.isfinite(matrix).all():
        raise ValueError('Nonfinite FedLore projection input')
    matrix = matrix.float()
    if method == 'full':
        basis = torch.linalg.svd(matrix, full_matrices=False)[0][:, :rank]
    else:
        if method != 'lowrank' or oversampling < 0 or niter < 0:
            raise ValueError('Invalid FedLore SVD settings')
        width = min(rank + oversampling, min(matrix.shape))
        basis = torch.svd_lowrank(matrix, q=width, niter=niter)[0][:, :rank]
    # Re-orthogonalize explicitly.  On some CUDA/CPU SVD paths, especially for
    # ill-conditioned or nearly rank-deficient gradients, the returned singular
    # vectors can miss the strict validation tolerance by a few ulps.
    basis, _ = torch.linalg.qr(basis, mode='reduced')
    return basis.contiguous()


def _validate_basis(basis, shape):
    if (basis.ndim != 2 or basis.shape[0] != shape[0] or
            not 1 <= basis.shape[1] <= min(shape) or not torch.isfinite(basis).all()):
        raise ValueError('Invalid FedLore basis shape/value')
    gram = basis.float().T @ basis.float()
    if not torch.allclose(gram, torch.eye(len(gram), device=gram.device), atol=2e-4, rtol=2e-4):
        raise ValueError('FedLore basis must have orthonormal columns')


@torch.no_grad()
def initialize_bases(model, rank, seed=42, scope='targets', *, project_convs=False):
    if rank < 1:
        raise ValueError('FedLore rank must be positive')
    generator = torch.Generator(device='cpu').manual_seed(seed)
    bases = {}
    for name, parameter in configure_trainable(model, scope, project_convs=project_convs).items():
        # A shared random orthonormal initial basis is allowed by Algorithm 1.
        width = min(rank, *parameter.flatten(1).shape)
        basis, _ = torch.linalg.qr(torch.randn(parameter.shape[0], width, generator=generator))
        bases[name] = basis.contiguous()
    return bases


class FedLoreOptimizer(torch.optim.Optimizer):
    """Fresh round-local SGD or bias-corrected Adam in fixed shared coordinates."""

    def __init__(self, named_parameters, bases, lr, algorithm='AdamW', scale=1.,
                 betas=(0.9, 0.999), eps=1e-8, head_lr_mult=1.):
        named_parameters = dict(named_parameters)
        # Callers historically passed both ``AdamW`` and the argparse-normalized
        # spelling ``ADAMW``.  Normalize once at the optimizer boundary so a
        # valid configuration is not rejected merely because of capitalization.
        algorithm_name = str(algorithm).strip().lower()
        algorithm = {'sgd': 'SGD', 'adamw': 'AdamW'}.get(algorithm_name)
        if (algorithm is None or not math.isfinite(lr) or lr <= 0 or
                not math.isfinite(scale) or scale <= 0 or eps <= 0 or
                not math.isfinite(head_lr_mult) or head_lr_mult <= 0 or
                any(not 0 <= beta < 1 for beta in betas)):
            raise ValueError('Invalid FedLore optimizer settings')
        if not bases or set(bases) - named_parameters.keys():
            raise ValueError('Missing FedLore projected parameters')
        self.names = {id(p): name for name, p in named_parameters.items()}
        self.bases = {}
        for name, basis in bases.items():
            parameter = named_parameters[name]
            _validate_basis(basis, parameter.flatten(1).shape)
            if not parameter.requires_grad:
                raise ValueError('FedLore projected parameters must be trainable')
            self.bases[name] = basis.to(device=parameter.device, dtype=torch.float32)
        parameters = [p for p in named_parameters.values() if p.requires_grad]
        super().__init__(parameters, dict(lr=lr, algorithm=algorithm, scale=scale,
                                         betas=betas, eps=eps, head_lr_mult=head_lr_mult))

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
                if grad.is_sparse or not torch.isfinite(grad).all():
                    raise ValueError('FedLore requires finite dense gradients')
                name = self.names[id(parameter)]
                basis = self.bases.get(name)
                grad = grad.float() if basis is None else basis.T @ grad.flatten(1).float()
                state = self.state[parameter]
                state['step'] = state.get('step', 0) + 1
                direction = grad
                if group['algorithm'] == 'AdamW':
                    if 'exp_avg' not in state:
                        state['exp_avg'] = torch.zeros_like(grad)
                        state['exp_avg_sq'] = torch.zeros_like(grad)
                    beta1, beta2 = group['betas']
                    state['exp_avg'].lerp_(grad, 1 - beta1)
                    state['exp_avg_sq'].mul_(beta2).addcmul_(grad, grad, value=1 - beta2)
                    first = state['exp_avg'] / (1 - beta1 ** state['step'])
                    second = state['exp_avg_sq'] / (1 - beta2 ** state['step'])
                    direction = first / (second.sqrt() + group['eps'])
                multiplier = group['scale'] if basis is not None else group['head_lr_mult']
                increment = direction.mul(-group['lr'] * multiplier)
                if basis is not None:
                    if 'coordinates' not in state:
                        state['coordinates'] = torch.zeros_like(increment)
                    state['coordinates'].add_(increment)
                    increment = (basis @ increment).reshape_as(parameter)
                parameter.add_(increment.to(parameter.dtype))
        return loss


def train_client(model, state, loader, criterion, bases, *, device, epochs, steps, lr,
                 optimizer='AdamW', scale=1., head_lr_mult=1., grad_clip=0., scope='targets',
                 svd_method='full', svd_oversampling=2, svd_niter=2, project_convs=False, amp=False):
    """Return low-rank endpoint coordinates and gradient-subspace candidates."""
    if min(epochs, steps) < 1 or grad_clip < 0:
        raise ValueError('Invalid FedLore local iteration settings')
    model.load_state_dict(state, strict=True)
    projected = configure_trainable(model, scope, project_convs=project_convs)
    if projected.keys() != bases.keys():
        raise ValueError('FedLore shared basis keys do not match projected matrices')
    model.to(device).train()
    local_optimizer = FedLoreOptimizer(model.named_parameters(), bases, lr, optimizer,
                                       scale=scale, head_lr_mult=head_lr_mult)
    total_loss, seen, completed = 0., 0, 0
    for _ in range(epochs):
        if completed >= steps:
            break
        for data, targets in islice(iter(loader), steps - completed):
            data, targets = data.to(device), targets.to(device)
            local_optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=data.device.type, dtype=torch.bfloat16, enabled=amp):
                loss = criterion(model(data), targets.long())
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite FedLore local loss')
            loss.backward()
            # Scalar norm clipping does not change a gradient's left subspace.
            if grad_clip:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip, error_if_nonfinite=True)
            local_optimizer.step()
            total_loss += loss.item() * len(targets)
            seen += len(targets)
            completed += 1
    if not completed:
        raise ValueError('FedLore client has no training batches')
    coordinates, candidates, dense = {}, {}, {}
    for name, parameter in model.named_parameters():
        if name in bases:
            if parameter.grad is None or 'coordinates' not in local_optimizer.state[parameter]:
                raise ValueError(f'FedLore projected parameter has no final gradient: {name}')
            coordinates[name] = local_optimizer.state[parameter]['coordinates'].detach().cpu().clone()
            candidates[name] = compute_projection(parameter.grad.flatten(1), bases[name].shape[1],
                svd_method, svd_oversampling, svd_niter).cpu()
        elif parameter.requires_grad:
            dense[name] = (parameter.detach().cpu() - state[name].cpu()).clone()
    # Non-parameter buffers (e.g. BatchNorm) use endpoint averaging as auxiliaries.
    parameter_names = set(dict(model.named_parameters()))
    buffers = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()
               if name not in parameter_names}
    return dict(coordinates=coordinates, candidates=candidates, dense=dense, buffers=buffers), total_loss / seen, completed


@torch.no_grad()
def apply_increment(state, bases, increment):
    """Update a synchronized CPU model cache using the OLD basis, then refresh it."""
    if increment['coordinates'].keys() != bases.keys():
        raise ValueError('FedLore increment/basis keys differ')
    for name, coordinates in increment['coordinates'].items():
        if coordinates.shape != (bases[name].shape[1], state[name].flatten(1).shape[1]):
            raise ValueError('Invalid FedLore coordinate shape')
        state[name].add_((bases[name].float() @ coordinates.float()).reshape_as(state[name]).to(state[name].dtype))
    for name, delta in increment['dense'].items():
        if name not in state or delta.shape != state[name].shape or name in bases:
            raise ValueError('Invalid FedLore auxiliary delta')
        state[name].add_(delta.to(state[name].dtype))
    for name, value in increment['buffers'].items():
        if name not in state or value.shape != state[name].shape:
            raise ValueError('Invalid FedLore buffer')
        state[name].copy_(value)


@torch.no_grad()
def aggregate_clients(model, payloads, bases, counts=None, *, svd_method='full',
                      svd_oversampling=2, svd_niter=2):
    """Average coordinates, then refresh via SVD of concatenated candidate bases."""
    if not payloads:
        raise ValueError('No FedLore client updates')
    counts = [1.] * len(payloads) if counts is None else list(counts)
    if len(counts) != len(payloads) or any(not math.isfinite(n) or n <= 0 for n in counts):
        raise ValueError('Invalid FedLore client weights')
    weights = [n / sum(counts) for n in counts]
    reference = model.state_dict()
    keys = {section: set(payloads[0][section]) for section in ('coordinates', 'candidates', 'dense', 'buffers')}
    if keys['coordinates'] != set(bases) or keys['candidates'] != set(bases):
        raise ValueError('Missing FedLore coordinate/candidate keys')
    for payload in payloads:
        for section, names in keys.items():
            if set(payload[section]) != names:
                raise ValueError(f'Inconsistent FedLore {section} keys')
            for name, tensor in payload[section].items():
                if name not in reference or not torch.isfinite(tensor).all():
                    raise ValueError('Invalid FedLore update tensor')
    increment = dict(coordinates={}, dense={}, buffers={})
    next_bases = {}
    for name, basis in bases.items():
        _validate_basis(basis, reference[name].flatten(1).shape)
        expected = (basis.shape[1], reference[name].flatten(1).shape[1])
        if any(p['coordinates'][name].shape != expected for p in payloads):
            raise ValueError('Invalid FedLore coordinate shape')
        increment['coordinates'][name] = sum(w * p['coordinates'][name].cpu().float()
                                             for w, p in zip(weights, payloads))
        for p in payloads:
            _validate_basis(p['candidates'][name], reference[name].flatten(1).shape)
            if p['candidates'][name].shape != basis.shape:
                raise ValueError('Inconsistent FedLore candidate rank')
        # B B^T = sum_m w_m Qhat_m Qhat_m^T. Never average signed bases.
        concatenated = torch.cat([math.sqrt(w) * p['candidates'][name].cpu().float()
                                  for w, p in zip(weights, payloads)], dim=1)
        next_bases[name] = compute_projection(concatenated, basis.shape[1], svd_method,
                                             svd_oversampling, svd_niter)
    for section in ('dense', 'buffers'):
        for name in keys[section]:
            if name in bases or any(p[section][name].shape != reference[name].shape for p in payloads):
                raise ValueError('Invalid FedLore auxiliary shape')
            if reference[name].is_floating_point():
                value = sum(w * p[section][name].cpu().float() for w, p in zip(weights, payloads))
            else:
                # Counters are not optimized: retain the furthest endpoint count.
                value = torch.stack([p[section][name].cpu() for p in payloads]).amax(dim=0)
            increment[section][name] = value.to(reference[name].dtype)
    state = {name: value.detach().cpu().clone() for name, value in reference.items()}
    apply_increment(state, bases, increment)
    model.load_state_dict(state, strict=True)
    return state, next_bases, increment


class FedLoreCache:
    """One synchronized global cache per pooled actor, separate from local endpoints.

    All actors synchronize every round, including idle actors; a reused actor can
    serve several logical clients without retaining any previous client's endpoint.
    The entry point normally supplies the complete server state each round.
    """

    def __init__(self):
        self.state = None
        self.bases = None
        self.round_idx = -1

    def synchronize(self, state, bases, increment, round_idx):
        if round_idx != self.round_idx + 1:
            raise ValueError('FedLore cache missed or repeated a round; reinitialize it')
        # The server sends the complete aggregated model every round.  This
        # deliberately avoids relying on a low-rank downlink increment: each
        # actor starts local training from exactly the same global state,
        # including buffers and any dense (non-projected) parameters.
        if state is not None:
            self.state = {name: value.detach().cpu().clone() for name, value in state.items()}
        else:
            if self.state is None or increment is None:
                raise ValueError('FedLore cache needs a complete state or an increment')
            apply_increment(self.state, self.bases, increment)
        self.bases = {name: basis.detach().cpu().clone() for name, basis in bases.items()}
        self.round_idx = round_idx
