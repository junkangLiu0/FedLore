"""Classifier alignment utilities for federated training.

_compute_class_mean and _stage2_compact_classifier. All classes here form
one task; statistics are refreshed under the same global model each time.
"""
import torch
from copy import copy
from torch import nn
from torch.nn import functional as F


def evaluation_view(dataset, transform):
    """Use training images with deterministic evaluation transforms."""
    from torch.utils.data import Subset
    view = copy(dataset)
    if isinstance(view, Subset):
        view.dataset = evaluation_view(view.dataset, transform)
    elif hasattr(view, 'transform'):
        view.transform = transform
    else:
        raise ValueError('CA cannot set evaluation transform for this dataset')
    return view


def classifier(model):
    base = model.get_base_model() if hasattr(model, 'get_base_model') else model
    for name in ('head', 'fc', 'classifier'):
        layer = getattr(base, name, None)
        if isinstance(layer, nn.Linear):
            return layer
    raise ValueError('CA requires a single linear head/fc/classifier')


@torch.no_grad()
def collect_statistics(model, loader, device):
    """Return count, mean and centered sum of squares per local class."""
    head = classifier(model)
    was_training = model.training
    original_device = next(model.parameters()).device
    captured = []
    features = {}
    handle = head.register_forward_pre_hook(lambda module, inputs: captured.append(inputs[0].detach()))
    try:
        model.to(device).eval()
        for images, labels in loader:
            captured.clear()
            model(images.to(device))
            if len(captured) != 1:
                raise ValueError('CA expects exactly one classifier invocation per forward')
            values = captured[0].cpu().float()
            for label in labels.unique().tolist():
                features.setdefault(int(label), []).append(values[labels == label])
        result = {}
        for label, chunks in features.items():
            values = torch.cat(chunks).double()
            mean = values.mean(0)
            centered = values - mean
            result[label] = (len(values), mean.float(), (centered.T @ centered).float())
        return result
    finally:
        handle.remove()
        model.to(original_device).train(was_training)


def merge_statistics(payloads, num_classes, jitter=1e-3, *, class_ids=None):
    """Pool covariance including between-client mean differences."""
    merged = {}
    for payload in payloads:
        for label, (count, mean, scatter) in payload.items():
            mean, scatter = mean.double(), scatter.double()
            if label not in merged:
                merged[label] = (count, mean, scatter)
            else:
                n, old_mean, old_scatter = merged[label]
                delta = mean - old_mean
                total = n + count
                merged[label] = (total, old_mean + delta * (count / total),
                                 old_scatter + scatter + torch.outer(delta, delta) * (n * count / total))
    class_ids = list(range(num_classes)) if class_ids is None else list(class_ids)
    if not class_ids or any(label < 0 or label >= num_classes for label in class_ids):
        raise ValueError('CA requires nonempty class IDs in the classifier output range')
    missing = set(class_ids) - set(merged)
    if missing:
        raise ValueError(f'CA has no training statistics for classes {sorted(missing)}')
    means, covariances = [], []
    for label in class_ids:
        count, mean, scatter = merged[label]
        means.append(mean.float())
        cov = scatter / max(1, count - 1)
        cov = (cov + cov.T) * 0.5 + torch.eye(len(mean), dtype=cov.dtype) * jitter
        covariances.append(cov.float())
    return torch.stack(means), torch.stack(covariances)


def align_classifier(model, payloads, device, *, epochs=5, lr=0.01,
                     samples_per_class=256, batch_size=256, seed=42,
                     allow_missing_classes=False):
    """Fit only the final linear head; preserve backbone, flags and RNG state."""
    head = classifier(model)
    payloads = list(payloads)
    class_ids = (sorted({label for payload in payloads for label in payload})
                 if allow_missing_classes else list(range(head.out_features)))
    means, covariances = merge_statistics(payloads, head.out_features, class_ids=class_ids)
    old_device = head.weight.device
    flags = [p.requires_grad for p in head.parameters()]
    device = torch.device(device)
    cuda_devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == 'cuda' else []
    try:
        head.to(device)
        for p in head.parameters():
            p.requires_grad_(True)
        means, covariances = means.to(device), covariances.to(device)
        chol = torch.linalg.cholesky(covariances)
        optimizer = torch.optim.SGD(head.parameters(), lr=lr, momentum=0.9, weight_decay=0.0005)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
        with torch.random.fork_rng(devices=cuda_devices):
            torch.manual_seed(seed)
            labels = torch.tensor(class_ids, device=device).repeat_interleave(samples_per_class)
            for _ in range(epochs):
                noise = torch.randn(len(class_ids), samples_per_class, head.in_features, device=device)
                samples = (means[:, None, :] + noise @ chol.transpose(-1, -2)).flatten(0, 1)
                order = torch.randperm(len(labels), device=device)
                total_loss = 0.0
                for indices in order.split(batch_size):
                    logits = head(samples[indices])
                    logits = logits / (logits.norm(dim=-1, keepdim=True) + 1e-7) / 0.1
                    loss = F.cross_entropy(logits, labels[indices])
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    optimizer.step()
                    total_loss += loss.detach().item() * len(indices)
                scheduler.step()
        return {'classes': len(class_ids), 'class_ids': class_ids,
                'missing_classes': sorted(set(range(head.out_features)) - set(class_ids)),
                'loss': total_loss / len(labels),
                'epochs': epochs, 'samples_per_class': samples_per_class}
    finally:
        head.to(old_device)
        for p, flag in zip(head.parameters(), flags):
            p.requires_grad_(flag)
