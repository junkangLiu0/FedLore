"""FLoRA aggregation of client updates into the plain global backbone."""
import torch

@torch.no_grad()
def aggregate_flora(updates, model, counts, config):
    if not updates or len(updates) != len(counts) or min(counts) <= 0:
        raise ValueError('FLoRA needs clients with positive sample counts')
    keys = set(updates[0])
    if any(set(w) != keys for w in updates):
        raise ValueError('FLoRA client keys differ')
    akeys = sorted(k for k in keys if '.lora_A.' in k)
    if not akeys:
        raise ValueError('No FLoRA adapters found')
    base_model = model.get_base_model() if hasattr(model, 'get_base_model') else model
    state = {k: v.detach().cpu().clone() for k, v in base_model.state_dict().items()}
    total = sum(counts)
    for ak in akeys:
        bk = ak.replace('.lora_A.', '.lora_B.')
        name = ak.removeprefix('base_model.model.').split('.lora_A.', 1)[0] + '.weight'
        if bk not in keys or name not in state:
            raise ValueError(f'Invalid FLoRA adapter pair: {ak}')
        merged = torch.zeros_like(state[name], dtype=torch.float32)
        for w, n in zip(updates, counts):
            a, b = w[ak], w[bk]
            if a.ndim != 2 or b.ndim != 2 or a.shape[0] != b.shape[1]:
                raise ValueError(f'FLoRA requires paired linear adapters: {ak}')
            scale = config.lora_alpha / config.r
            merged.addmm_(b.float(), a.float(), beta=1, alpha=scale * n / total)
        if merged.shape != state[name].shape or not torch.isfinite(merged).all():
            raise ValueError(f'Invalid FLoRA update: {ak}')
        state[name].add_(merged.to(state[name].dtype))
    for key in keys:
        if '.lora_A.' in key or '.lora_B.' in key:
            continue
        name = key.removeprefix('base_model.model.')
        if name not in state:
            raise ValueError(f'Invalid FLoRA parameter: {key}')
        value = sum(w[key].float() * (n / total) for w, n in zip(updates, counts))
        if value.shape != state[name].shape or not torch.isfinite(value).all():
            raise ValueError(f'Invalid FLoRA parameter: {key}')
        state[name] = value.to(state[name].dtype)
    return state
