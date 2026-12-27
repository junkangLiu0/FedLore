"""Dataset construction shared by the legacy FedLora entry point."""

from pathlib import Path
import os
import tarfile
import urllib.request

import numpy as np
from PIL import Image
from torch.utils.data import Dataset, Subset
from torchvision import datasets

from domainnet_dataset import DOMAINS as DOMAINNET_DOMAINS, DomainNetDataset
from officehome_dataset import DOMAINS as OFFICEHOME_DOMAINS, OfficeHomeDataset
import dataset as local_datasets


def _ensure_tiny_imagenet(root: Path) -> None:
    """Download and extract Tiny-ImageNet when it is not present."""
    target = root / 'tiny-imagenet-200'
    if (target / 'wnids.txt').is_file() and (target / 'words.txt').is_file():
        return
    root.mkdir(parents=True, exist_ok=True)
    archive = root / 'tiny-imagenet-200.zip'
    url = 'http://cs231n.stanford.edu/tiny-imagenet-200.zip'
    urllib.request.urlretrieve(url, archive)
    import zipfile
    with zipfile.ZipFile(archive) as stream:
        stream.extractall(root)
    archive.unlink(missing_ok=True)


class CUB200Dataset(Dataset):
    def __init__(self, root, train, transform=None):
        base = (os.path.join(root, 'CUB_200_2011')
                if os.path.isdir(os.path.join(root, 'CUB_200_2011')) else root)

        def read(name):
            with open(os.path.join(base, name), encoding='utf-8') as stream:
                return [line.strip().split() for line in stream if line.strip()]

        images = {int(i): path for i, path in read('images.txt')}
        labels = {int(i): int(label) - 1 for i, label in read('image_class_labels.txt')}
        split = {int(i): int(value) for i, value in read('train_test_split.txt')}
        ids = [i for i in sorted(images) if bool(split[i]) == bool(train)]
        self.samples = [(os.path.join(base, 'images', images[i]), labels[i]) for i in ids]
        self.targets = [label for _, label in self.samples]
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, target = self.samples[index]
        with Image.open(path) as image:
            image = image.convert('RGB')
        return (self.transform(image) if self.transform else image), target


def _folder_split(root, train_transform, test_transform, seed=42):
    full = datasets.ImageFolder(root=root)
    order = np.random.default_rng(seed).permutation(len(full))
    cut = max(1, int(len(order) * 0.8))
    train = datasets.ImageFolder(root=root, transform=train_transform)
    test = datasets.ImageFolder(root=root, transform=test_transform)
    return (Subset(train, order[:cut].tolist()),
            Subset(test, order[cut:].tolist()),
            [full.targets[i] for i in order[:cut]])


def build_datasets(data_name, datapath, train_transform, test_transform,
                   domainnet_domain='all', officehome_domain='all', seed=42):
    root = Path(datapath)
    aliases = {'Food': 'Food101', 'food': 'Food101',
               'Tiny-ImageNet': 'imagenet', 'tiny-imagenet': 'imagenet',
               'CUB-200-2011': 'CUB_200_2011'}
    data_name = aliases.get(data_name, data_name)
    if data_name == 'CIFAR10':
        return (datasets.CIFAR10(root, train=True, download=True, transform=train_transform),
                datasets.CIFAR10(root, train=False, download=True, transform=test_transform), 10)
    if data_name == 'CIFAR100':
        return (datasets.CIFAR100(root, train=True, download=True, transform=train_transform),
                datasets.CIFAR100(root, train=False, download=True, transform=test_transform), 100)
    if data_name == 'Food101':
        # Keep only the first 50 alphabetically ordered Food101 classes.  The
        # torchvision labels are already 0-based and contiguous, so no label
        # remapping is needed after filtering.
        train_full = datasets.Food101(root, split='train', download=True,
                                      transform=train_transform)
        test_full = datasets.Food101(root, split='test', download=True,
                                     transform=test_transform)
        train_indices = [i for i, label in enumerate(train_full._labels)
                         if label < 50]
        test_indices = [i for i, label in enumerate(test_full._labels)
                        if label < 50]
        return (Subset(train_full, train_indices),
                Subset(test_full, test_indices), 50)
    if data_name == 'imagenet':
        _ensure_tiny_imagenet(root)
        train = local_datasets.TinyImageNetDataset(
            str(root / 'tiny-imagenet-200'), split='train', transform=train_transform)
        test = local_datasets.TinyImageNetDataset(
            str(root / 'tiny-imagenet-200'), split='test', transform=test_transform)
        return train, test, 200
    if data_name in {'imagenet-a', 'imagenet-r'}:
        train, test, labels = _folder_split(
            str(root / data_name), train_transform, test_transform, seed)
        return train, test, len(set(labels))
    if data_name in {'CUB200', 'CUB_200_2011', 'cub', 'CUB'}:
        train = CUB200Dataset(str(root / 'CUB_200_2011'), True, train_transform)
        test = CUB200Dataset(str(root / 'CUB_200_2011'), False, test_transform)
        return train, test, 200
    if data_name == 'DomainNet':
        domains = DOMAINNET_DOMAINS if domainnet_domain == 'all' else (domainnet_domain,)
        train = DomainNetDataset(str(root / 'DomainNet'), 'train', domains, train_transform)
        test = DomainNetDataset(str(root / 'DomainNet'), 'test', domains, test_transform)
        return train, test, 345
    if data_name == 'OfficeHome':
        domains = OFFICEHOME_DOMAINS if officehome_domain == 'all' else (officehome_domain,)
        train = OfficeHomeDataset(str(root / 'OfficeHome'), 'train', domains, train_transform, seed)
        test = OfficeHomeDataset(str(root / 'OfficeHome'), 'test', domains, test_transform, seed)
        return train, test, 65
    raise ValueError(f'Unsupported dataset: {data_name}')


def labels_of(dataset):
    if hasattr(dataset, 'targets'):
        return np.asarray(dataset.targets, dtype=np.int64)
    if isinstance(dataset, Subset):
        base = labels_of(dataset.dataset)
        return base[np.asarray(dataset.indices, dtype=np.int64)]
    if hasattr(dataset, 'labels'):
        return np.asarray(dataset.labels, dtype=np.int64)
    # torchvision.datasets.Food101 stores targets in the private ``_labels``
    # list rather than exposing the ``targets``/``labels`` attribute used by
    # CIFAR and ImageFolder.
    if hasattr(dataset, '_labels'):
        return np.asarray(dataset._labels, dtype=np.int64)
    if hasattr(dataset, 'samples'):
        return np.asarray([sample[getattr(dataset, 'label_idx', 1)]
                           for sample in dataset.samples], dtype=np.int64)
    raise ValueError(f'Cannot extract labels from {type(dataset).__name__}')
