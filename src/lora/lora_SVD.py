"""Fixed-rank LoRA aggregation with periodic SVD of averaged client products."""
import torch

@torch.no_grad()
def aggregate_AB_then_SVD(weights, r, num_workers=None, selection=1.0,
                          round_idx=0, period=1, warmup=0, counts=None,
                          balanced=False):
    if not weights or period < 0 or warmup < 0:
        raise ValueError('FedSVD needs updates and nonnegative period/warmup')
    keys = set(weights[0])
    if any(set(w) != keys for w in weights):
        raise ValueError('FedSVD client keys differ')
    counts = [1] * len(weights) if counts is None else counts
    if len(counts) != len(weights) or min(counts) <= 0:
        raise ValueError('FedSVD requires positive client counts')
    total = sum(counts)
    out = {k: sum(w[k].float() * (n / total) for w, n in zip(weights, counts)).to(weights[0][k].dtype)
           for k in weights[0] if torch.is_floating_point(weights[0][k])}
    pairs = [k for k in weights[0] if '.lora_A.' in k]
    if not pairs:
        raise ValueError('No FedSVD LoRA factors supplied')
    for a in pairs:
        b = a.replace('.lora_A.', '.lora_B.')
        if b not in out or out[a].ndim != 2 or out[b].ndim != 2:
            raise ValueError(f'FedSVD requires paired linear factors: {a}')
        if int(r) != out[a].shape[0] or r > min(out[b].shape[0], out[a].shape[1]):
            raise ValueError('Invalid FedSVD rank')
        if period and (round_idx + 1) % period == 0 and round_idx + 1 > warmup:
            # The weighted product has rank at most len(weights) * r.
            b_cat = torch.cat([w[b].float() * (n / total) ** 0.5
                               for w, n in zip(weights, counts)], dim=1)
            a_cat_t = torch.cat([w[a].float().T * (n / total) ** 0.5
                                 for w, n in zip(weights, counts)], dim=1)
            q_b, r_b = torch.linalg.qr(b_cat, mode='reduced')
            q_a, r_a = torch.linalg.qr(a_cat_t, mode='reduced')
            u, s, vh = torch.linalg.svd(r_b @ r_a.T, full_matrices=False)
            a_new = vh[:r] @ q_a.T
            b_new = q_b @ u[:, :r]
            if balanced:
                sqrt_s = s[:r].sqrt()
                a_new = sqrt_s[:, None] * a_new
                b_new = b_new * sqrt_s
            else:
                b_new = b_new * s[:r]
            out[a] = a_new.to(weights[0][a].dtype)
            out[b] = b_new.to(weights[0][b].dtype)
    return out

def aggregate_FRLORA(*args, **kwargs):
    raise NotImplementedError('FRLoRA needs the model, initial factors and scaled residual merge; use fr_lora.aggregate_fr_lora')
