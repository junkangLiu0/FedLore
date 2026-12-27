"""Resource sizing and transport helpers for Ray 2.x federated training."""
import math


def actor_pool_size(selected, resources, cpus_per_actor, gpus_per_actor, requested=0):
    """Avoid infeasible lifetime actor reservations and always schedule every client."""
    capacity = int(resources.get("CPU", 0) // cpus_per_actor)
    if gpus_per_actor > 0:
        capacity = min(capacity, math.floor((resources.get("GPU", 0) + 1e-9) / gpus_per_actor))
    if capacity < 1:
        raise ValueError("Insufficient Ray resources for one actor; use --num_gpus_per 0 for CPU training")
    return min(selected, capacity, requested or selected)


def cpu_snapshot(value):
    """Detach tensor state from mutable model storage before ray.put."""
    if isinstance(value, dict):
        return {key: cpu_snapshot(item) for key, item in value.items()}
    if hasattr(value, "detach"):
        return value.detach().cpu().clone()
    return value


def build_client_loader(dataset, indices, batch_size, loader_workers, use_cuda, seed, prefetch_factor=2):
    """Build from explicit actor inputs without capturing a driver dataset."""
    import torch
    from torch.utils.data import DataLoader, Subset, SubsetRandomSampler

    # Partition indices are defined against the original training dataset.
    # Flatten nested Subset wrappers before constructing the sampler; otherwise
    # a valid global index can be applied to the smaller outer subset and
    # produce ``IndexError`` during batched fetching.
    while isinstance(dataset, Subset):
        outer_indices = dataset.indices
        indices = [outer_indices[int(index)] for index in indices]
        dataset = dataset.dataset
    return DataLoader(
        dataset, batch_size=batch_size,
        sampler=SubsetRandomSampler(indices, generator=torch.Generator().manual_seed(seed)),
        num_workers=loader_workers, pin_memory=use_cuda,
        persistent_workers=loader_workers > 0,
        **({"prefetch_factor": prefetch_factor} if loader_workers else {}),
        generator=torch.Generator().manual_seed(seed), worker_init_fn=seed_loader_worker)


def seed_loader_worker(worker_id):
    import random
    import numpy as np
    import torch
    worker_seed = torch.initial_seed() % (2**32)
    random.seed(worker_seed)
    np.random.seed(worker_seed)


def seed_everything(seed, deterministic=False, disable_cudnn=False):
    import os
    if deterministic:
        os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    import random
    import numpy as np
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.enabled = not disable_cudnn
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = not deterministic and not disable_cudnn
    torch.use_deterministic_algorithms(deterministic)


def dataset_labels(dataset):
    import numpy as np
    if hasattr(dataset, "targets"):
        return np.asarray(dataset.targets, dtype=np.int64)
    if hasattr(dataset, "samples"):
        return np.asarray([item[1] for item in dataset.samples], dtype=np.int64)
    return np.asarray([dataset[i][1] for i in range(len(dataset))], dtype=np.int64)


def save_client_distribution(path, labels, data_idx, num_classes, seed,
                             alpha, dataset_name, split_cache):
    from pathlib import Path
    import numpy as np
    labels = np.asarray(labels, dtype=np.int64)
    if np.any(labels < 0) or np.any(labels >= num_classes):
        raise ValueError("Dataset labels outside configured class range")
    counts = np.zeros((len(data_idx), num_classes), dtype=np.int64)
    flattened = []
    offsets = [0]
    for client, indices in enumerate(data_idx):
        indices = np.asarray(indices, dtype=np.int64)
        if indices.ndim != 1 or np.any(indices < 0) or np.any(indices >= len(labels)):
            raise ValueError("Invalid client indices in split cache")
        counts[client] = np.bincount(labels[indices], minlength=num_classes)
        flattened.extend(indices.tolist())
        offsets.append(len(flattened))
    totals = counts.sum(axis=1)
    proportions = np.divide(counts, totals[:, None],
                            out=np.zeros_like(counts, dtype=float), where=totals[:, None] != 0)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, counts=counts, proportions=proportions,
                        sample_counts=totals, indices=np.asarray(flattened, dtype=np.int64),
                        offsets=np.asarray(offsets, dtype=np.int64),
                        seed=seed, alpha=alpha, dataset_name=dataset_name,
                        split_cache=str(split_cache), client_ids=np.arange(len(data_idx)),
                        class_ids=np.arange(num_classes))


def affine_gradients(named_parameters, correction, scale):
    """Group gradient affine updates by device/dtype for foreach kernels."""
    import torch
    groups = {}
    for name, param in named_parameters.items():
        if param.grad is None or name not in correction:
            continue
        grad = param.grad
        if grad.is_sparse:
            raise ValueError("Sparse gradients are unsupported for IGFL")
        groups.setdefault((grad.device, grad.dtype), ([], []))[0].append(grad)
        groups[(grad.device, grad.dtype)][1].append(correction[name])
    with torch.no_grad():
        for gradients, controls in groups.values():
            torch._foreach_mul_(gradients, scale)
            torch._foreach_add_(gradients, controls)


def dispatch_clients(workers, indices, method, make_arguments, timings=None, affinity=False):
    """At most one outstanding update per actor; retain input result order."""
    import ray
    results = [None] * len(indices)
    pending = {}
    def submit(actor_index, position):
        positional, keywords = make_arguments(indices[position])
        if timings is None:
            ref = getattr(workers[actor_index], method).remote(*positional, **keywords)
        else:
            ref = workers[actor_index].run_timed_update.remote(method, *positional, **keywords)
        pending[ref] = (actor_index, position)
    if affinity:
        # Keep a client on the same actor across rounds so its optimizer state
        # cache remains attached to that client. Collisions are queued per actor.
        queues = {actor_index: [] for actor_index in range(len(workers))}
        for position, client_id in enumerate(indices):
            queues[int(client_id) % len(workers)].append(position)
        for actor_index, queue in queues.items():
            if queue:
                submit(actor_index, queue.pop(0))
    else:
        queues = None
        for actor_index in range(min(len(workers), len(indices))):
            submit(actor_index, actor_index)
    while pending:
        ready, _ = ray.wait(list(pending), num_returns=1)
        for ref in ready:
            actor_index, position = pending.pop(ref)
            payload = ray.get(ref)
            if timings is not None:
                payload, training_seconds = payload
                timings.append(dict(client_id=int(indices[position]), training_s=float(training_seconds)))
            results[position] = payload
            if affinity:
                if queues[actor_index]:
                    submit(actor_index, queues[actor_index].pop(0))
            else:
                next_position = position + len(workers)
                if next_position < len(indices):
                    submit(actor_index, next_position)
    return results


def append_profile(path, row):
    import json
    from pathlib import Path
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as stream:
        stream.write(json.dumps(row) + "\n")


def reconstruct_igfl_state(delta_w, parameter_keys, local_steps, learning_rate):
    """Recover client control from the uploaded local-minus-global delta.

    Preserve IGFL's existing K normalization even when E epochs are used.
    Buffers are excluded by the explicit named-parameter key list. Returned
    tensors own storage, so aggregation inputs remain unchanged.
    """
    if local_steps <= 0 or learning_rate <= 0:
        raise ValueError("IGFL requires positive K and learning rate")
    scale = -1.0 / (local_steps * learning_rate)
    return {name: delta_w[name] * scale for name in parameter_keys}


def summarize_client_timings(timings):
    if not timings:
        raise ValueError("No completed client timings")
    ordered = sorted(timings, key=lambda item: (item["training_s"], item["client_id"]))
    return {"fastest": dict(ordered[0]), "slowest": dict(ordered[-1]),
            "mean_training_s": sum(item["training_s"] for item in ordered) / len(ordered)}
    """Seed Python, NumPy, and PyTorch RNGs for reproducible runs."""
    import os
    import random

    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass
    return seed
