"""Office-Home folder loader with deterministic per-domain splits."""

from pathlib import Path

import numpy as np
from PIL import Image
from torch.utils.data import Dataset


DOMAINS = ("Art", "Clipart", "Product", "Real World")


class OfficeHomeDataset(Dataset):
    """Load one or more Office-Home domains with shared class indices.

    Office-Home has no official train/test split.  This loader creates a
    deterministic 80/20 split independently inside each selected domain.
    """

    def __init__(self, root, split="train", domains=DOMAINS, transform=None, seed=42):
        if split not in {"train", "test"}:
            raise ValueError("split must be 'train' or 'test'")
        self.root = Path(root).expanduser().resolve()
        self.transform = transform
        self.domains = tuple(domains)
        unknown = set(self.domains) - set(DOMAINS)
        if unknown:
            raise ValueError(f"unknown Office-Home domains: {sorted(unknown)}")

        class_names = set()
        for domain in self.domains:
            domain_root = self.root / domain
            if not domain_root.is_dir():
                raise FileNotFoundError(f"missing Office-Home domain directory: {domain_root}")
            class_names.update(path.name for path in domain_root.iterdir() if path.is_dir())
        self.classes = sorted(class_names)
        self.class_to_idx = {name: index for index, name in enumerate(self.classes)}
        self.samples = []
        rng = np.random.default_rng(seed)
        for domain in self.domains:
            domain_root = self.root / domain
            for class_name in self.classes:
                class_root = domain_root / class_name
                if not class_root.is_dir():
                    continue
                files = sorted(path for path in class_root.rglob("*")
                               if path.is_file() and path.suffix.lower() in
                               {".jpg", ".jpeg", ".png", ".bmp", ".webp"})
                order = rng.permutation(len(files))
                cut = max(1, int(len(files) * 0.8)) if files else 0
                selected = order[:cut] if split == "train" else order[cut:]
                self.samples.extend((str(files[int(index)]), self.class_to_idx[class_name])
                                    for index in selected)
        self.targets = [label for _, label in self.samples]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label = self.samples[index]
        with Image.open(path) as image:
            image = image.convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, label
