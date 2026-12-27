"""FlexLoRA: sample-weighted effective-weight aggregation and rank redistribution.
Reference: LucianSong/federatedscope-flexlora, fed_utils/model_aggregation.py.
This integration uses alpha_i=2*r_i (constant scaling 2), explicitly accounted for.
"""
import math

import torch

@torch.no_grad()
def aggregate_flex_lora(weights, model, counts, scale=2.0):
    if not weights or len(weights) != len(counts) or min(counts) <= 0:
        raise ValueError('FlexLoRA requires nonempty clients and positive sample counts')
    if not scale > 0:
        raise ValueError('FlexLoRA requires positive scaling')
    state = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    total = sum(counts)
    keys = set(weights[0])
    if any(set(w) != keys for w in weights):
        raise ValueError('Client adapter keys differ')
    for ak in sorted(k for k in keys if '.lora_A.' in k):
        bk = ak.replace('.lora_A.', '.lora_B.')
        if any(w[ak].ndim != 2 or w[bk].ndim != 2 for w in weights):
            raise ValueError('FlexLoRA currently supports linear adapters only')
        b_cat = torch.cat([w[bk].float() * math.sqrt(scale*n/total)
                           for w,n in zip(weights, counts)], dim=1)
        a_cat_t = torch.cat([w[ak].float().T * math.sqrt(scale*n/total)
                             for w,n in zip(weights, counts)], dim=1)
        if not torch.isfinite(b_cat).all() or not torch.isfinite(a_cat_t).all():
            raise FloatingPointError(f'Nonfinite FlexLoRA product: {ak}')
        q_b, r_b = torch.linalg.qr(b_cat, mode='reduced')
        q_a, r_a = torch.linalg.qr(a_cat_t, mode='reduced')
        core = r_b @ r_a.T
        if not torch.isfinite(core).all():
            raise FloatingPointError(f'Nonfinite FlexLoRA product: {ak}')
        u,s,vh = torch.linalg.svd(core, full_matrices=False)
        rank = state[ak].shape[0]
        used_rank = min(rank, len(s))
        a_new = torch.zeros_like(state[ak])
        b_new = torch.zeros_like(state[bk])
        a_new[:used_rank] = (vh[:used_rank] @ q_a.T).to(a_new.dtype)
        b_new[:, :used_rank] = ((q_b @ u[:, :used_rank]) *
                                (s[:used_rank] / scale)).to(b_new.dtype)
        state[ak], state[bk] = a_new, b_new
    for key in keys:
        if '.lora_A.' not in key and '.lora_B.' not in key:
            state[key] = sum(w[key].float()*(n/total) for w,n in zip(weights,counts)).to(state[key].dtype)
    model.load_state_dict(state)
    return state


def client_rank_state(state, rank):
    if rank < 1 or any(rank > v.shape[0] for k, v in state.items() if '.lora_A.' in k):
        raise ValueError('Client rank must be between 1 and the global rank')
    result = {}
    for key,value in state.items():
        if '.lora_A.' in key:
            value = value[:rank, :]
        elif '.lora_B.' in key:
            value = value[:, :rank]
        result[key] = value.detach().cpu().clone()
    return result
