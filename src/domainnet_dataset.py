"""DomainNet official train/test splits, backed by folders or ZIP archives."""

from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

from PIL import Image
from torch.utils.data import Dataset


DOMAINS = ('clipart', 'infograph', 'painting', 'quickdraw', 'real', 'sketch')
NUM_CLASSES = 345


class DomainNetDataset(Dataset):
    def __init__(self, root, split, domains=DOMAINS, transform=None):
        if split not in {'train', 'test'}:
            raise ValueError("DomainNet split must be 'train' or 'test'")
        self.root = Path(root).expanduser().resolve()
        self.transform = transform
        self.domains = tuple(domains)
        self._archives = {}
        self._folders = set()
        self.samples = []
        for domain in self.domains:
            if domain not in DOMAINS:
                raise ValueError(f'Unknown DomainNet domain: {domain}')
            archive = self.root / 'archives' / f'{domain}.zip'
            folder = self.root / domain
            if not archive.is_file() and not folder.is_dir():
                raise FileNotFoundError(f'Missing DomainNet images: {archive} or {folder}')
            if folder.is_dir():
                self._folders.add(domain)
            split_file = self.root / 'splits' / f'{domain}_{split}.txt'
            with split_file.open(encoding='utf-8') as stream:
                for line in stream:
                    path, label = line.split()
                    path_parts = Path(path).parts
                    if len(path_parts) != 3 or path_parts[0] != domain:
                        raise ValueError(f'Invalid DomainNet path in {split_file}: {path}')
                    label = int(label)
                    if not 0 <= label < NUM_CLASSES:
                        raise ValueError(f'Invalid DomainNet label in {split_file}: {label}')
                    self.samples.append((domain, path, label))
        self.targets = [label for _, _, label in self.samples]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        domain, relative_path, label = self.samples[index]
        path = self.root / relative_path
        if domain in self._folders and path.is_file():
            with Image.open(path) as image:
                image = image.convert('RGB')
        else:
            archive = self._archives.get(domain)
            if archive is None:
                archive_path = self.root / 'archives' / f'{domain}.zip'
                if not archive_path.is_file():
                    raise FileNotFoundError(path)
                archive = ZipFile(archive_path)
                self._archives[domain] = archive
            with Image.open(BytesIO(archive.read(relative_path))) as source:
                image = source.convert('RGB')
        if self.transform is not None:
            image = self.transform(image)
        return image, label

    def __getstate__(self):
        state = self.__dict__.copy()
        state['_archives'] = {}
        return state

    def __del__(self):
        for archive in getattr(self, '_archives', {}).values():
            archive.close()
