"""Shared LoRA algorithm capability and trainable-parameter protocol.

This module is intentionally small so the legacy FedLora entry point and the
newer IGFL entry point use the same parameter-freezing convention.
"""

from __future__ import annotations

from collections.abc import Iterable


# Algorithms implemented by the legacy LoRA entry point.  Keeping the set
# explicit makes unsupported research aliases fail with a useful message.
IMPLEMENTED = {
    'FedIT', 'FedSCA', 'FLORA', 'FFA_LoRA', 'FedSVD', 'FRLoRA',
    'RoLoRA', 'FlexLoRA', 'LORA_FAIR', 'FedRotLoRA', 'FedTreeLoRA',
    'FedPissa', 'FLoRG', 'FedExLoRA', 'MoELoRA', 'FedLore', 'FedGalore', 'Local_GaLore',
    'FedACG', 'SCAFFOLD', 'FedCM',
}

# Algorithms referenced by the original command surface but unavailable in
# this entry point.  Values explain the failure without affecting imports.
UNAVAILABLE = {
    'FedGarare': 'Garare support is optional and requires its local module.',
}


def require_implemented(algorithm: str) -> None:
    """Raise a clear error when an algorithm is not supported here."""
    if algorithm in IMPLEMENTED:
        return
    if algorithm in UNAVAILABLE:
        raise NotImplementedError(f"{algorithm} is unavailable: {UNAVAILABLE[algorithm]}")
    raise NotImplementedError(
        f"Unsupported LoRA algorithm '{algorithm}'. "
        f"Implemented algorithms: {', '.join(sorted(IMPLEMENTED))}"
    )


def is_head(name: str) -> bool:
    """Return whether a parameter belongs to a classifier/head layer."""
    lower = name.lower()
    return any(token in lower for token in ('classifier', 'head', 'fc.'))


def trainable_state(model) -> dict:
    """Snapshot every locally optimized tensor, including ViT pre_logits.fc.

    Use the same requires_grad flags as the optimizer, so a trainable
    representation layer cannot silently disappear during communication.
    """
    names = {name for name, parameter in model.named_parameters()
             if parameter.requires_grad}
    return {key: value.detach().cpu().clone()
            for key, value in model.state_dict().items() if key in names}


def set_trainable(model, lora: bool = True, freeze_a: bool = False) -> list:
    """Set trainable parameters and return them for optimizer construction.

    In LoRA mode, adapter matrices and the classification head are trainable;
    the pretrained backbone remains frozen. ``freeze_a`` makes FFA-LoRA
    optimize only the B factors locally.
    """
    trainable = []
    for name, parameter in model.named_parameters():
        lower = name.lower()
        if not lora:
            enabled = True
        else:
            enabled = ('lora_' in lower) or is_head(name)
            if freeze_a and 'lora_a' in lower:
                enabled = False
        parameter.requires_grad_(enabled)
        if enabled:
            trainable.append(parameter)
    return trainable



# These algorithms retain a fixed backbone between rounds.
PARTIAL_DOWNLINK_ALGORITHMS = frozenset({
    'FedIT', 'FedSCA', 'FedSVD', 'FlexLoRA',
    'LORA_FAIR', 'RoLoRA', 'FFA_LoRA', 'FedRotLoRA',
})


def load_round_state(model, state, initialized=False):
    """Require full initialization, then accept only missing frozen backbone keys."""
    if not initialized:
        model.load_state_dict(state, strict=True)
        return
    expected = {k for k in model.state_dict() if 'lora_' in k or is_head(k)}
    missing = expected - set(state)
    if missing:
        raise ValueError(f'Missing round parameters: {sorted(missing)}')
    unexpected = set(state) - set(model.state_dict())
    if unexpected:
        raise ValueError(f'Unexpected round parameters: {sorted(unexpected)}')
    model.load_state_dict(state, strict=False)
