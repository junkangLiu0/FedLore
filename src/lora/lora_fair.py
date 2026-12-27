"""LoRA-FAIR refinement adapted from jmbian/LoRA-FAIR server.py.
Reference commit: 6afb36c4d8ff9f7b5dce5fd4be7728d4f9467d5a.
Equal client weighting, column cosine and squared residual norm.
Zero residual initialization is the local default; Xavier preserves the
reference initialization for comparison.
"""
import math
import torch
import torch.nn.functional as F


def apply_weights_lora_fair_CV(num_workers, weights, model, selection=1.0,
                               iters=30, lr=0.01, lambda_reg=0.01,
                               residual_init='zero'):
    if not weights:
        raise ValueError('LoRA-FAIR requires client updates')
    if iters < 0 or not math.isfinite(lr) or lr <= 0 or not math.isfinite(lambda_reg) or lambda_reg < 0:
        raise ValueError('Invalid LoRA-FAIR refinement settings')
    if residual_init not in ('zero', 'xavier'):
        raise ValueError('LoRA-FAIR residual_init must be zero or xavier')
    state = model.state_dict()
    keys = set(weights[0])
    if any(set(w) != keys for w in weights):
        raise ValueError('Client parameter keys differ')
    device = torch.device('cuda:0') if torch.cuda.is_available() else next(model.parameters()).device
    means = {}
    for key in weights[0]:
        if key not in state or any(w[key].shape != state[key].shape for w in weights):
            raise ValueError(f'Incompatible client parameter: {key}')
        if torch.is_floating_point(state[key]):
            means[key] = sum(w[key].detach().to(device=device, dtype=torch.float32)
                             for w in weights) / len(weights)
            if not torch.isfinite(means[key]).all():
                raise ValueError(f'Nonfinite client parameter: {key}')
    a_keys = [k for k in means if '.lora_A.' in k]
    if not a_keys:
        raise ValueError('No PEFT LoRA A/B parameters supplied')
    # Layers are independent: sequential optimization has the same SGD updates
    # as the reference summed objective, with less peak matrix memory.
    with torch.enable_grad():
        for layer_idx, ak in enumerate(a_keys, 1):
            bk = ak.replace('.lora_A.', '.lora_B.')
            if bk not in means:
                raise ValueError(f'Missing B partner for {ak}')
            a = means[ak].reshape(means[ak].shape[0], -1)
            b = means[bk]
            bf = b.reshape(b.shape[0], -1)
            if bf.shape[1] != a.shape[0]:
                raise ValueError(f'Unsupported LoRA matrix dimensions: {ak}')
            target = torch.zeros((bf.shape[0], a.shape[1]), device=device)
            for w in weights:
                ai = w[ak].detach().to(device=device, dtype=torch.float32).reshape_as(a)
                bi = w[bk].detach().to(device=device, dtype=torch.float32).reshape_as(bf)
                target.addmm_(bi, ai, alpha=1.0 / len(weights))
            residual = torch.zeros_like(b)
            if residual_init == 'xavier' and iters:
                torch.nn.init.xavier_uniform_(residual)
            residual.requires_grad_(True)
            optimizer = torch.optim.SGD([residual], lr=lr)
            for _ in range(iters):
                optimizer.zero_grad(set_to_none=True)
                product = (b + residual).reshape_as(bf) @ a
                loss = 1 - F.cosine_similarity(target, product, dim=0).mean()
                loss = loss + lambda_reg * residual.square().sum()
                if not torch.isfinite(loss):
                    raise FloatingPointError(f'Nonfinite refinement loss: {bk}')
                loss.backward()
                optimizer.step()
            # Zero iterations means ordinary averaging, not a random correction.
            means[bk] = (b + residual.detach()) if iters else b
            if not torch.isfinite(means[bk]).all():
                raise FloatingPointError(f'Nonfinite refined parameter: {bk}')
    with torch.no_grad():
        for key,value in means.items():
            state[key] = value.to(dtype=state[key].dtype, device=state[key].device)
        model.load_state_dict(state)
    return {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
