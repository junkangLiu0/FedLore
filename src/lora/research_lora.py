"""FedRot-LoRA hard/soft Procrustes alignment; unsupported methods fail explicitly.
Reference: haoran-zh/FedRot-LoRA rotation_alignment_tools.py and client.py.
With initialshare=A: skip round zero; align A on odd rounds, B on even rounds.
"""
import math
import torch
from .lora_protocol import require_implemented, is_head


@torch.no_grad()
def fedrot_align(A, B, reference, align_matrix, rotation_lambda=1.5):
    """Match the author's hard (>1) and soft ([0,1]) rotation branches.

    Soft alignment corrects reflections before interpolating toward identity
    and projecting with U @ Vh, as in the GitHub implementation. The hard
    branch deliberately retains reflections for backwards compatibility.
    """
    if not math.isfinite(rotation_lambda) or rotation_lambda < 0:
        raise ValueError('FedRotLoRA rotation_lambda must be finite and nonnegative')
    if align_matrix not in {'A', 'B'}:
        raise ValueError('align_matrix must be A or B')
    if rotation_lambda == 0:
        return A, B
    a, b, ref = A.float(), B.float(), reference.float()
    correlation = a @ ref.T if align_matrix == 'A' else b.T @ ref
    try:
        u, _, vh = torch.linalg.svd(correlation, full_matrices=False)
    except torch.linalg.LinAlgError:
        # Identity fallback also avoids the upstream soft branch referencing
        # undefined SVD factors when the first decomposition fails.
        return A, B
    rotation = u @ vh
    if rotation_lambda <= 1:
        if torch.linalg.det(rotation) < 0:
            vh = vh.clone()
            vh[-1, :] *= -1
            rotation = u @ vh
        if rotation_lambda != 1:
            identity = torch.eye(rotation.shape[0], device=rotation.device,
                                 dtype=rotation.dtype)
            interpolated = (1 - rotation_lambda) * identity + rotation_lambda * rotation
            try:
                u_soft, _, vh_soft = torch.linalg.svd(interpolated, full_matrices=False)
                rotation = u_soft @ vh_soft
            except torch.linalg.LinAlgError:
                pass  # Author-code fallback: retain the hard proper rotation.
    return rotation.T.to(A.dtype) @ A, B @ rotation.to(B.dtype)


@torch.no_grad()
def fedrot_aggregate(weights, model, reference=None, round_idx=0, counts=None,
                     rotation_lambda=1.5):
    if not math.isfinite(rotation_lambda) or rotation_lambda < 0:
        raise ValueError('FedRotLoRA rotation_lambda must be finite and nonnegative')
    if not weights:
        raise ValueError('FedRotLoRA requires client updates')
    if reference is None:
        reference = model.state_dict()
    counts = [1] * len(weights) if counts is None else counts
    if len(counts) != len(weights) or min(counts) <= 0:
        raise ValueError('FedRotLoRA requires positive client counts')
    if any(set(w) != set(weights[0]) for w in weights):
        raise ValueError('FedRotLoRA client keys differ')
    ratios = [n / sum(counts) for n in counts]
    out = {}
    pairs = [k for k in weights[0] if '.lora_A.' in k]
    if not pairs:
        raise ValueError('No FedRotLoRA factors supplied')
    for a in pairs:
        b = a.replace('.lora_A.', '.lora_B.')
        aa, bb = [], []
        for w in weights:
            A, B = w[a].float(), w[b].float()
            if A.shape != reference[a].shape or B.shape != reference[b].shape:
                raise ValueError('FedRotLoRA requires homogeneous linear factors')
            if round_idx > 0:
                align_matrix = 'A' if round_idx % 2 else 'B'
                ref = reference[a if align_matrix == 'A' else b]
                A, B = fedrot_align(A, B, ref, align_matrix, rotation_lambda)
            aa.append(A)
            bb.append(B)
        out[a] = sum(A * ratio for A, ratio in zip(aa, ratios)).to(weights[0][a].dtype)
        out[b] = sum(B * ratio for B, ratio in zip(bb, ratios)).to(weights[0][b].dtype)
    for k in weights[0]:
        if is_head(k):
            out[k] = sum(w[k].float() * ratio for w, ratio in zip(weights, ratios)).to(weights[0][k].dtype)
    return out


def fedpissa_aggregate(*args, **kwargs):
    require_implemented('FedPissa')

def florg_aggregate(*args, **kwargs):
    require_implemented('FLoRG')

def fedtree_aggregate(*args, **kwargs):
    require_implemented('FedTreeLoRA')

def ubsmoe_aggregate(*args, **kwargs):
    require_implemented('UB-SMoE')
