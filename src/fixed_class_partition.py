"""Reproducible, disjoint class partitions for federated clients.

Each class and every training sample belong to exactly one client.  Setting
``classes_per_client=0`` distributes classes as evenly as possible.
"""

import numpy as np


def fixed_class_partition(labels, num_clients, classes_per_client, num_classes=None, seed=42):
    """Return ``(indices, class_assignment)`` for a fixed-class partition.

    A positive ``classes_per_client`` requires an exact class count match.
    Zero distributes the observed classes among clients, including datasets
    whose official training split omits some labels in the model's class range.
    Original label IDs are preserved.
    """
    labels = np.asarray(labels, dtype=np.int64)
    if labels.ndim != 1 or labels.size == 0:
        raise ValueError("labels must be a non-empty one-dimensional array")
    if num_clients < 1 or classes_per_client < 0:
        raise ValueError("num_clients must be positive and classes_per_client nonnegative")
    if num_classes is None:
        num_classes = int(labels.max()) + 1
    if num_classes < 1 or np.any(labels < 0) or np.any(labels >= num_classes):
        raise ValueError("labels must be in [0, num_classes)")
    if num_clients > num_classes:
        raise ValueError("num_clients cannot exceed num_classes with disjoint classes")

    present = sorted(np.unique(labels).tolist())
    missing = sorted(set(range(num_classes)) - set(present))
    if missing and classes_per_client:
        raise ValueError(f"dataset has no samples for classes {missing[:10]}")
    if num_clients > len(present):
        raise ValueError("num_clients cannot exceed the number of observed classes")
    slots = num_clients * classes_per_client
    if classes_per_client and slots != num_classes:
        raise ValueError(
            f"disjoint class partition needs exactly {num_classes} slots, "
            f"but num_clients*classes_per_client={slots}; "
            f"use --classes_per_client 0 for automatic even allocation"
        )

    rng = np.random.default_rng(seed)
    classes = np.asarray(present, dtype=np.int64)
    rng.shuffle(classes)
    assignment = ([part.tolist() for part in np.array_split(classes, num_clients)]
                  if classes_per_client == 0 else
                  [part.tolist() for part in classes.reshape(num_clients, classes_per_client)])
    data_idx = []
    for client_classes in assignment:
        indices = np.flatnonzero(np.isin(labels, client_classes))
        rng.shuffle(indices)
        data_idx.append(indices.tolist())
    return data_idx, assignment
