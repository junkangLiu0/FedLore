"""FedEx-LoRA exact aggregation (ACL 2025, 2025.acl-long.67).
Residual is added to frozen base weights; averaged adapters remain trainable.
Supports homogeneous-rank PEFT Linear adapters, including fan_in_fan_out.
"""
import torch

@torch.no_grad()
def aggregate_fedex_lora(updates, model, counts):
    if not updates or len(updates) != len(counts) or min(counts) <= 0:
        raise ValueError('Expected nonempty updates and positive client sample counts')
    keys = set(updates[0])
    if any(set(w) != keys for w in updates):
        raise ValueError('Client update keys differ')
    state = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    means = {}
    for k in keys:
        if k not in state or any(w[k].shape != state[k].shape for w in updates):
            raise ValueError(f'Incompatible parameter: {k}')
        means[k] = sum(w[k].detach().cpu().float()*(n/sum(counts)) for w,n in zip(updates,counts))
        if not torch.isfinite(means[k]).all():
            raise FloatingPointError(f'Nonfinite client parameter: {k}')
    modules = dict(model.named_modules())
    akeys = sorted(k for k in keys if '.lora_A.' in k)
    if not akeys:
        raise ValueError('No linear LoRA adapters supplied')
    for ak in akeys:
        prefix, tail = ak.split('.lora_A.',1)
        adapter = tail[:-len('.weight')]
        bk = prefix+'.lora_B.'+tail
        base_key = prefix+'.base_layer.weight'
        layer = modules[prefix]
        if getattr(layer,'use_dora',{}).get(adapter,False) or getattr(layer,'merged',False):
            raise ValueError('FedEx-LoRA requires unmerged, non-DoRA adapters')
        if means[ak].ndim != 2 or means[bk].ndim != 2:
            raise ValueError('Only linear LoRA adapters are supported')
        product = sum((w[bk].detach().cpu().float() @ w[ak].detach().cpu().float())*(n/sum(counts))
                      for w,n in zip(updates,counts))
        residual = (product - means[bk] @ means[ak]) * float(layer.scaling[adapter])
        if layer.fan_in_fan_out:
            residual = residual.T
        state[base_key] = (state[base_key].float()+residual).to(state[base_key].dtype)
    for k,v in means.items():
        state[k] = v.to(state[k].dtype)
    model.load_state_dict(state)
    return state
