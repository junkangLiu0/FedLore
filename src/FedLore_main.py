"""Federated vision entrypoint derived from main_IGFL.py.

Algorithm selection is validated before training dependencies are imported.
See FEDAVG.md for supported methods and usage.
"""

# 算法索引（--alg）：在训练主循环中搜索引号内的名称可定位对应分支。
SUPPORTED_ALGORITHMS = (
    # 保留的联邦训练方法
    "FedAvg",
    "FedLore",
    "FedIT",
    "Local_GaLore",
)

# Restart once on Linux before importing torch/Ray so loader path changes
# apply to this process and subsequently spawned local Ray workers.
import os
import sys

if __name__ == '__main__' and sys.platform.startswith('linux') and os.environ.get('LD_LIBRARY_PATH'):
    from pathlib import Path as _LibraryPath

    _library_entries = os.environ['LD_LIBRARY_PATH'].split(os.pathsep)
    _clean_entries = []
    for _entry in _library_entries:
        # Remove only the conflicting system CUDA library overrides reported
        # in the logs; retain other environment-specific library directories.
        _resolved = str(_LibraryPath(_entry).resolve()) if _entry else ''
        if _entry and (_entry.startswith('/usr/local/cuda') or _resolved.startswith('/usr/local/cuda')):
            continue
        _clean_entries.append(_entry)
    if _clean_entries != _library_entries:
        _training_env = dict(os.environ)
        _training_env['PYTHONUNBUFFERED'] = '1'
        if _clean_entries:
            _training_env['LD_LIBRARY_PATH'] = os.pathsep.join(_clean_entries)
        else:
            _training_env.pop('LD_LIBRARY_PATH', None)
        print('Restarting with system CUDA overrides removed from LD_LIBRARY_PATH', flush=True)
        os.execve(sys.executable, [sys.executable, os.path.abspath(__file__), *sys.argv[1:]], _training_env)

import argparse
from datetime import datetime

parser = argparse.ArgumentParser()
# FedPM: official deep-model RegMean/FOOF configuration (README CIFAR example).
# Local Sophia-G: official optimizer defaults, federated parameter averaging.
parser.add_argument('--sophia_beta1', type=float, default=0.965)
parser.add_argument('--sophia_beta2', type=float, default=0.99)
parser.add_argument('--sophia_rho', type=float, default=0.04)
parser.add_argument('--sophia_weight_decay', type=float, default=0.1)
parser.add_argument('--sophia_hessian_interval', type=int, default=10)
parser.add_argument('--acg_log_update_norms', action='store_true',
                    help='log FedACG update norms when that optional algorithm is used')
parser.add_argument('--sophia_clip_norm', type=float, default=0.0,
                    help='optional true-gradient global clipping; 0 disables; separate from Sophia coordinate clipping')
parser.add_argument('--lr', default=0.1, type=float, help='learning rate')
parser.add_argument('--lg', default=1.0, type=float, help='learning rate')
parser.add_argument('--epoch', default=1001, type=int, help='number of epochs to train')
parser.add_argument('--num_workers', default=100, type=int, help='#workers')
parser.add_argument('--batch_size', default=50, type=int, help='# batch_size')
parser.add_argument('--E', default=30, type=int, help='# local epochs')
parser.add_argument('--alg', default='FedAvg', type=str)
parser.add_argument('--extname', default='EM', type=str, help='extra_name')
parser.add_argument('--gpu', default='0', type=str, help='use which gpus')
parser.add_argument('--lr_decay', default=2, type=float, help='default: 2 (cosine learning-rate schedule)')
parser.add_argument('--data_name', default='CIFAR100', type=str,
                    help='CIFAR10,CIFAR100,imagenet,imagenet-a,imagenet-r,cub,DomainNet,OfficeHome')
parser.add_argument('--domainnet_domain', choices=('all', 'clipart', 'infograph', 'painting',
                                                    'quickdraw', 'real', 'sketch'), default='all',
                    help='DomainNet domain to train/test; all combines the six official splits')
parser.add_argument('--officehome_domain', choices=('all', 'Art', 'Clipart', 'Product', 'Real World'),
                    default='all', help='Office-Home domain; all combines the four domains')
parser.add_argument('--partition_mode', choices=('dirichlet', 'fixed_classes'), default='dirichlet',
                    help='client partition strategy')
parser.add_argument('--classes_per_client', type=int, default=0,
                    help='disjoint classes per client; 0 distributes classes evenly')
parser.add_argument('--tau', default='0.01', type=float, help='FedAdam Keras Adam epsilon, added to sqrt(uncorrected v)')
parser.add_argument('--lr_ps', default='1', type=float, help='server / outer learning rate')
parser.add_argument('--alpha_value', default='0.1', type=float, help='for dirichlet')
parser.add_argument('--selection', default='0.1', type=float, help=' C')
parser.add_argument('--check', default=0, type=int, help=' if check')
parser.add_argument('--T_part', default=10, type=int, help=' for mom_step')
parser.add_argument('--alpha', default=0.01, type=float, help=' for mom_step')
parser.add_argument('--CNN', default='resnet18', type=str,
                    help='MobileNetV2,resnet10,resnet18,resnet34,VIT-B,swin_base,ViT_tiny')
parser.add_argument('--gamma', default=0.85, type=float, help=' for mom_step')
parser.add_argument('--p', default=10, type=float, help=' for mom_step')
parser.add_argument('--datapath', type=str, default='./data')
parser.add_argument('--num_gpus_per', default=1, type=float, help=' for mom_step')
parser.add_argument('--normalization', default='BN', choices=('BN', 'GN'),
                    help='normalization for MobileNetV2/resnet10/resnet18; resnet34 uses BN')
parser.add_argument('--pre', default=1, type=int, help=' for mom_step')
parser.add_argument('--print', default=0, type=int, help=' for mom_step')
parser.add_argument('--rho', type=float, default=0.1, help='the perturbation radio for the SAM optimizer.')
parser.add_argument('--R', type=int, default=1, help='the perturbation radio for the SAM optimizer.')
parser.add_argument('--optimizer', default='SGD', type=str, help='SGD / AdamW / SOAP / Muon')
parser.add_argument('--preprint', type=int, default=10, help='')
parser.add_argument('--lora', type=int, default=0, help='whether to use LoRA')
parser.add_argument('--fedit_weight_decay', type=float, default=0.0,
                    help='FedIT client AdamW decoupled weight decay')
parser.add_argument('--fedlore_scope', choices=('targets', 'all', 'full'), default=None,
                    help='Default: attention qkv/proj plus head on transformers; all layers on CNNs')
parser.add_argument('--fedlore_scale', type=float, default=1.0,
                    help='Multiplier for the projected update (Algorithm 1 alpha)')
parser.add_argument('--galore_svd_method', choices=('lowrank', 'full'), default='lowrank')
parser.add_argument('--galore_svd_oversampling', type=int, default=2)
parser.add_argument('--galore_svd_niter', type=int, default=2)
parser.add_argument('--effective_rank_csv', default=None,
                    help='Write measured effective-rank curve for FedLore/FedIT')
parser.add_argument('--galore_cd_csv', help='Record actual block-0 attention output subspaces and test accuracy (Local_GaLore ViT_tiny)')
parser.add_argument('--r', type=int, default=8, help='LoRA or FedLore projection rank')
parser.add_argument('--weights', type=str, default='',
                    help='local pretrained checkpoint; empty: automatically select checkpoint for backbone')
parser.add_argument('--pix', type=float, default=224, help='input image resolution')
parser.add_argument('--K', default=50, type=int, help='local update steps')
parser.add_argument('--persistent_optimizer_state', type=int, choices=(0, 1), default=0,
                    help='keep each client Local_Muon/Local_AdamW optimizer state across rounds (default: 0)')

# =========================
# DiLoCo 新增参数
# =========================
parser.add_argument(
    '--diloco_outer_lr',
    type=float,
    default=0.7,
    help='DiLoCo outer learning rate (default: 0.7).'
)
parser.add_argument(
    '--diloco_momentum',
    type=float,
    default=0.9,
    help='DiLoCo Nesterov momentum (default: 0.9).'
)

parser.add_argument('--diloco_optimizer', type=str.lower, choices=['adamw', 'muon', 'sgd'], default=None,
                    help='DiLoCo inner optimizer; otherwise use --optimizer')
parser.add_argument('--diloco_sgd_momentum', type=float, default=0.0)
parser.add_argument('--diloco_sgd_weight_decay', type=float, default=0.001)

parser.add_argument('--ray_address', default=None, help='Ray cluster address, e.g. auto')
parser.add_argument('--actor_pool_size', type=int, default=10, help='maximum concurrent training actors (default: 10)')
parser.add_argument('--fednsam_rho', type=float, default=0.05,
                    help='FedNSAM SAM radius; reference default: 0.05 (momentum fixed at 0.85)')
parser.add_argument('--scafplus_rate', type=float, default=0.2,
                    help='MoFedSWA server control rate after the first round; reference default: 0.4')
parser.add_argument('--server_threads', type=int, default=1,
                    help='PyTorch CPU threads for server aggregation; try 1/2/4')
parser.add_argument('--cpus_per_actor', type=int, default=1)
parser.add_argument('--loader_workers', type=int, default=1, help='DataLoader subprocesses per actor (default: 1)')
parser.add_argument('--keep_model_on_device', action='store_true',
                    help='Keep local model on GPU between client updates (uses more VRAM)')
parser.add_argument('--track_local_loss', action='store_true',
                    help='Accumulate per-batch client loss; disabled for speed')
parser.add_argument('--amp', action='store_true', help='Optional CUDA bfloat16 autocast; may change training numerics')
parser.add_argument('--profile', action='store_true', default=True,
                    help='Record per-round transport/wait/aggregation/evaluation times in the performance log (default: enabled)')
parser.add_argument('--eval_batch_size', type=int, default=200)
parser.add_argument('--train_eval_samples', type=int, default=10000)
parser.add_argument('--test_eval_samples', type=int, default=0,
                    help='number of test samples per evaluation; 0 uses the full test set')
parser.add_argument('--prefetch_factor', type=int, default=2)
parser.add_argument('--seed', type=int, default=42)
parser.add_argument('--deterministic', action='store_true',
                    help='Require deterministic PyTorch operations (may be slower)')
parser.add_argument('--disable_cudnn', action='store_true', help='Bypass cuDNN when CUDA library versions conflict')
parser.add_argument('--distribution_dir', default='./data/client_distributions')
parser.add_argument('--split_cache', default=None,
                    help='Explicit split cache path; otherwise use a seed-specific cache')
# Paper/reference implementations; these options do not alter other algorithms.

args = parser.parse_args()
if args.fedlore_scope == 'full':
    args.fedlore_scope = 'all'
_dataset_aliases = {
    'tiny-imagenet': 'imagenet', 'tinyimagenet': 'imagenet',
    'imagenet-a': 'imagenet-a', 'imagenet-r': 'imagenet-r',
    'cub-200-2011': 'CUB_200_2011', 'office-home': 'OfficeHome',
    'domainnet': 'DomainNet',
}
args.data_name = _dataset_aliases.get(args.data_name.lower().replace('_', '-'), args.data_name)


# Accept common spelling variants used in launch scripts.
args.CNN = {
    'mobilenetv2': 'MobileNetV2', 'mobilenet_v2': 'MobileNetV2', 'mobilenet-v2': 'MobileNetV2',
    'vit-b': 'VIT-B', 'vitb': 'VIT-B',
    'vit_tiny': 'ViT_tiny',
    'swinbase': 'swin_base', 'swin_base': 'swin_base',
}.get(str(args.CNN).lower(), args.CNN)
SUPPORTED_MODELS = (
    'MobileNetV2',
    'resnet10',
    'resnet18',
    'resnet34',
    'VIT-B',
    'swin_base',
    'ViT_tiny',
)
if args.CNN not in SUPPORTED_MODELS:
    parser.error('Unsupported model: ' + args.CNN + '. Supported: ' + ', '.join(SUPPORTED_MODELS))

DATASET_NUM_CLASSES = {
    'CIFAR10': 10, 'CIFAR100': 100,
    'imagenet': 200, 'imagenet-a': 200, 'imagenet-r': 200,
    'cub': 200, 'CUB': 200, 'CUB200': 200, 'CUB_200_2011': 200,
    'DomainNet': 345, 'OfficeHome': 65,
}
if args.data_name not in DATASET_NUM_CLASSES:
    parser.error('Unsupported dataset: ' + args.data_name)
IMAGE_DATASETS = frozenset(DATASET_NUM_CLASSES) - {'CIFAR10', 'CIFAR100'}
MODEL_NUM_CLASSES = DATASET_NUM_CLASSES[args.data_name]

args.alg = {'local_sophia': 'Local_Sophia', 'local-sophia': 'Local_Sophia', 'lcoal_sophia': 'Local_Sophia', 'sophia': 'Local_Sophia', 'fedpm': 'FedPM', 'mime': 'Mime', 'fednsam': 'FedNSAM', 'mofedswa': 'MoFedSWA', 'scafplus': 'MoFedSWA', 'update_scafplus': 'MoFedSWA', 'local_soap': 'Local_Soap', 'soap_agg': 'SOAP_Agg', 'soap_mix': 'SOAP_Mix', 'igfl_acg': 'IGFL_ACG', 'igfl_nag': 'IGFL_NAG', 'fedanag': 'FedANAG', 'feddc': 'FedDC', 'moon': 'MOON', 'feddyn': 'FedDyn', 'fedadam': 'FedAdam', 'fedadamw': 'FedAdamW', 'local_muon': 'Local_Muon', 'local_muon_pytorch': 'Local_Muon_Pytorch', 'local_muon_agg': 'Local_Muon_Agg', 'local_muon_agg_svd': 'Local_Muon_Agg_SVD', 'local_muon_mix': 'Local_Muon_Mix', 'fedavgm': 'FedAvgM', 'fednag': 'FedNAG', 'fedmuon': 'FedMuon', 'fedit': 'FedIT', 'local_galore': 'Local_GaLore', 'localgalore': 'Local_GaLore', 'fedgalore': 'Local_GaLore', 'fedgkd': 'FedGKD', 'fedmuon-s': 'FedMuon-S', 'fedmuon_s': 'FedMuon-S'}.get(args.alg.lower(), args.alg)

if args.alg not in SUPPORTED_ALGORITHMS:
    parser.error('Unsupported algorithm: ' + args.alg + '. Supported: ' + ', '.join(SUPPORTED_ALGORITHMS))
if args.galore_cd_csv and (args.alg != 'Local_GaLore' or args.CNN != 'ViT_tiny'):
    parser.error('--galore_cd_csv requires Local_GaLore with ViT_tiny')
if args.alg == 'FedIT':
    if args.lora != 1:
        parser.error('FedIT requires --lora 1')
    if args.optimizer != 'AdamW':
        parser.error('FedIT requires --optimizer AdamW')
    if args.fedit_weight_decay < 0:
        parser.error('--fedit_weight_decay must be nonnegative')
if args.alg == 'Local_GaLore':
    import math
    transformer = args.CNN in {'VIT-B', 'ViT_tiny', 'swin_base'}
    if args.fedlore_scope is None:
        args.fedlore_scope = 'targets' if transformer else 'all'
    if args.fedlore_scope == 'targets' and not transformer:
        parser.error('Local_GaLore target scope requires a transformer; use --fedlore_scope all')
    if args.lora or args.persistent_optimizer_state:
        parser.error(f'{args.alg} needs full weights and fresh round-local optimizer state')
    if min(args.r, args.K, args.E) < 1 or not all(
            math.isfinite(x) and x > 0 for x in (args.lr, args.fedlore_scale)):
        parser.error('Local_GaLore requires positive rank, K, E and learning rate')
    if not any(arg.split('=')[0] == '--optimizer' for arg in sys.argv[1:]):
        args.optimizer = 'AdamW'
    if args.optimizer not in {'SGD', 'AdamW'}:
        parser.error(f'{args.alg} supports projected AdamW or SGD')
if args.galore_svd_oversampling < 0 or args.galore_svd_niter < 0:
    parser.error('GaLore SVD oversampling and niter must be nonnegative')
if (args.server_threads < 1 or args.eval_batch_size < 1 or args.train_eval_samples < 1
        or args.test_eval_samples < 0 or args.prefetch_factor < 1 or args.preprint < 1):
    parser.error('evaluation and prefetch settings must be positive')
if not 0 <= args.seed < 2 ** 32:
    parser.error('seed must be in [0, 2**32)')
if args.num_workers < 1 or not 0 < args.selection <= 1:
    parser.error('num_workers must be positive and selection must be in (0, 1]')
if args.num_gpus_per < 0 or args.cpus_per_actor < 1 or args.actor_pool_size < 0 or args.loader_workers < 0:
    parser.error('invalid Ray resource or DataLoader configuration')
if args.p <= 0:
    parser.error('p must be positive')
seed = args.seed
print(args.lora)

import os

gpu_idx = args.gpu
print('gpu_idx', gpu_idx)
os.environ['CUDA_VISIBLE_DEVICES'] = gpu_idx

from models.ViTForCIFAR import ViTForCIFAR
from torch.utils.data import Subset, DataLoader
import math
import torch

torch.set_num_threads(args.server_threads)

print(torch.cuda.is_available())
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets, transforms
import numpy as np
import time
from ray_runtime import seed_everything, dataset_labels, save_client_distribution

seed_everything(seed, args.deterministic, args.disable_cudnn)
from copy import deepcopy
import ray
from sam import SAM
from dirichlet_data import data_from_dirichlet
from fixed_class_partition import fixed_class_partition
from models.resnet import ResNet18, ResNet10
from models.resnet_bn import ResNet18BN, ResNet10BN, ResNet34BN
from model import swin_base_patch4_window7_224_in22k as swin_base
from vit_model import vit_base_patch16_224_in21k as vit_B
from peft import LoraConfig, get_peft_model

print(device)
num_gpus_per = args.num_gpus_per
num_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
data_name = args.data_name
dataset_tag = f'DomainNet-{args.domainnet_domain}' if data_name == 'DomainNet' else data_name
if data_name == 'OfficeHome':
    dataset_tag = f'OfficeHome-{args.officehome_domain}'
if args.partition_mode == 'fixed_classes':
    dataset_tag = f'{dataset_tag}-disjoint{args.classes_per_client}'
CNN = args.CNN

# LoRA is supported only by transformer backbones.  CNN/ResNet models are
# intentionally kept as full-model training because their convolutional
# adaptation is not part of this project.
_lora_backbones = {'VIT-B', 'ViT_tiny', 'swin_base'}
lora_config = None
if CNN in _lora_backbones:
    lora_config = LoraConfig(
        r=args.r,
        lora_alpha=args.r * 2,
        lora_dropout=0.05,
        bias='none',
        # Keep the generic PEFT wrapper for vision models.  NLP task types
        # (including FEATURE_EXTRACTION) rewrite positional image inputs as
        # ``input_ids``, which VisionTransformer.forward does not accept.
        task_type=None,
        target_modules=['attn.qkv', 'attn.proj']
    )
if args.lora == 1 and CNN not in _lora_backbones:
    parser.error('--lora 1 is supported only for ViT/Swin backbones; use --lora 0 for ResNet/CNN')

if CNN in _lora_backbones and args.pix == 224:
    if data_name in IMAGE_DATASETS:
        transform_train = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        transform_test = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

    if data_name == 'CIFAR100' or data_name == 'CIFAR10':
        transform_train = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        transform_test = transforms.Compose([
            transforms.Resize(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
else:
    if data_name == 'CIFAR10' or data_name == 'CIFAR100':
        transform_train = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))]
        )
        transform_test = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
        ])

    if data_name in IMAGE_DATASETS:
        transform_train = transforms.Compose([
            transforms.RandomCrop(64, padding=4),
            # transforms.RandomCrop(32),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize((0.4802, 0.4481, 0.3975), (0.2302, 0.2265, 0.2262)),
        ])
        transform_test = transforms.Compose([
            transforms.Resize((64, 64)),
            # transforms.Resize((32, 32)),
            transforms.ToTensor(),
            transforms.Normalize((0.4802, 0.4481, 0.3975), (0.2302, 0.2265, 0.2262))
        ])

if CNN == 'ViT_tiny' and data_name in {'CIFAR10', 'CIFAR100'}:
    # ViT_tiny is built for native CIFAR resolution (32x32), including FedIT.
    transform_train = transforms.Compose([
        transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.2010, 0.1970))])
    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.2010, 0.1970))])

if data_name in {'DomainNet', 'OfficeHome'}:
    domainnet_size = 224 if CNN in _lora_backbones and args.pix == 224 else 64
    domainnet_normalize = transforms.Normalize(
        mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))
    transform_train = transforms.Compose([
        transforms.RandomResizedCrop(domainnet_size, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(), transforms.ToTensor(), domainnet_normalize])
    transform_test = transforms.Compose([
        transforms.Resize((domainnet_size, domainnet_size)),
        transforms.ToTensor(), domainnet_normalize])

import dataset as local_datasets
from domainnet_dataset import DOMAINS as DOMAINNET_DOMAINS, DomainNetDataset
from officehome_dataset import DOMAINS as OFFICEHOME_DOMAINS, OfficeHomeDataset

class _CUB200Dataset(torch.utils.data.Dataset):
    """CUB-200-2011 loader using the official images.txt and split files."""
    def __init__(self, root, train, transform=None):
        from PIL import Image
        self.root, self.transform, self._Image = root, transform, Image
        base = root
        if os.path.isdir(os.path.join(root, 'CUB_200_2011')):
            base = os.path.join(root, 'CUB_200_2011')
        def read(name):
            with open(os.path.join(base, name), encoding='utf-8') as f:
                return [line.strip().split() for line in f if line.strip()]
        images = {int(i): p for i, p in read('images.txt')}
        labels = {int(i): int(y) - 1 for i, y in read('image_class_labels.txt')}
        split = {int(i): int(v) for i, v in read('train_test_split.txt')}
        ids = [i for i in sorted(images) if bool(split[i]) == bool(train)]
        self.samples = [(os.path.join(base, 'images', images[i]), labels[i]) for i in ids]
        self.targets = [y for _, y in self.samples]
    def __len__(self): return len(self.samples)
    def __getitem__(self, index):
        path, target = self.samples[index]
        image = self._Image.open(path).convert('RGB')
        return (self.transform(image) if self.transform else image), target

def _folder_split(root, transform_train, transform_test, seed=42):
    """Deterministic 80/20 split for ImageNet-A/R folder datasets."""
    full = datasets.ImageFolder(root=root)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(full)); cut = max(1, int(len(order) * 0.8))
    train_idx, test_idx = order[:cut].tolist(), order[cut:].tolist()
    train_base = datasets.ImageFolder(root=root, transform=transform_train)
    test_base = datasets.ImageFolder(root=root, transform=transform_test)
    return Subset(train_base, train_idx), Subset(test_base, test_idx), [full.targets[i] for i in train_idx]

_partition_labels = None

if data_name == 'imagenet':
    train_dataset = local_datasets.TinyImageNetDataset(
        root=os.path.join(args.datapath, 'tiny-imagenet-200'),
        split='train',
        transform=transform_train
    )

elif data_name in {'imagenet-a', 'imagenet-r'}:
    train_dataset, test_dataset, _partition_labels = _folder_split(
        os.path.join(args.datapath, data_name), transform_train, transform_test, args.seed)
elif data_name in {'cub', 'CUB', 'CUB200', 'CUB_200_2011'}:
    train_dataset = _CUB200Dataset(os.path.join(args.datapath, 'CUB_200_2011'), True, transform_train)
    test_dataset = _CUB200Dataset(os.path.join(args.datapath, 'CUB_200_2011'), False, transform_test)
    _partition_labels = train_dataset.targets
elif data_name == 'DomainNet':
    domains = DOMAINNET_DOMAINS if args.domainnet_domain == 'all' else (args.domainnet_domain,)
    domainnet_root = os.path.join(args.datapath, 'DomainNet')
    train_dataset = DomainNetDataset(domainnet_root, 'train', domains, transform_train)
    test_dataset = DomainNetDataset(domainnet_root, 'test', domains, transform_test)
    _partition_labels = train_dataset.targets
elif data_name == 'OfficeHome':
    domains = OFFICEHOME_DOMAINS if args.officehome_domain == 'all' else (args.officehome_domain,)
    officehome_root = os.path.join(args.datapath, 'OfficeHome')
    train_dataset = OfficeHomeDataset(officehome_root, 'train', domains, transform_train, args.seed)
    test_dataset = OfficeHomeDataset(officehome_root, 'test', domains, transform_test, args.seed)
    _partition_labels = train_dataset.targets

if data_name == 'CIFAR10':
    train_dataset = datasets.CIFAR10(
        './data',
        train=True,
        download=True,
        transform=transform_train
    )
elif data_name == 'CIFAR100':
    train_dataset = datasets.cifar.CIFAR100(
        './data',
        train=True,
        download=True,
        transform=transform_train
    )


def get_data_loader_test(data_name):
    global test_dataset
    if data_name == 'imagenet':
        test_dataset = local_datasets.TinyImageNetDataset(
            root=os.path.join(args.datapath, 'tiny-imagenet-200'),
            split='test',
            transform=transform_test
        )
    if data_name in {'imagenet-a', 'imagenet-r', 'cub', 'CUB', 'CUB200', 'CUB_200_2011', 'DomainNet', 'OfficeHome'}:
        test_dataset_local = test_dataset
    elif data_name == 'CIFAR10':
        test_dataset = datasets.CIFAR10('./data', train=False, transform=transform_test)
    elif data_name == 'CIFAR100':
        test_dataset = datasets.cifar.CIFAR100('./data', train=False, transform=transform_test)

    evaluation_test_dataset = (test_dataset_local
                               if data_name in {'imagenet-a', 'imagenet-r', 'cub', 'CUB', 'CUB200', 'CUB_200_2011', 'DomainNet', 'OfficeHome'}
                               else test_dataset)
    if args.test_eval_samples > 0:
        evaluation_test_dataset = Subset(
            evaluation_test_dataset,
            range(min(args.test_eval_samples, len(evaluation_test_dataset)))
        )

    test_loader = torch.utils.data.DataLoader(
        evaluation_test_dataset,
        batch_size=args.eval_batch_size,
        shuffle=False,
        num_workers=args.loader_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=args.loader_workers > 0
    )
    return test_loader


def get_data_loader_train(data_name):
    # Evaluation must not replace the full dataset used for client indexing.
    evaluation_dataset = train_dataset
    if data_name == 'imagenet':
        evaluation_dataset = local_datasets.TinyImageNetDataset(
            root=os.path.join(args.datapath, 'tiny-imagenet-200'),
            split='train',
            transform=transform_train
        )
    elif data_name == 'CIFAR10':
        evaluation_dataset = datasets.CIFAR10(args.datapath, train=True, transform=transform_train)
    elif data_name == 'CIFAR100':
        evaluation_dataset = datasets.cifar.CIFAR100(args.datapath, train=True, transform=transform_train)

    evaluation_subset = Subset(evaluation_dataset,
                               range(min(args.train_eval_samples, len(evaluation_dataset))))
    train_loader = torch.utils.data.DataLoader(
        evaluation_subset,
        batch_size=args.eval_batch_size,
        shuffle=False,
        num_workers=args.loader_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=args.loader_workers > 0
    )
    return train_loader


def evaluate(model, test_loader, train_loader):
    model.to(device)
    criterion = nn.CrossEntropyLoss()
    model.eval()
    correct = torch.zeros((), dtype=torch.int64, device=device)
    total = 0
    test_loss = 0
    train_loss = 0
    with torch.inference_mode():
        for batch_idx, (data, target) in enumerate(test_loader):
            data = data.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)
            outputs = model(data)
            _, predicted = torch.max(outputs.data, 1)
            total += target.size(0)
            correct += (predicted == target).sum()
            test_loss += criterion(outputs, target)

        for batch_idx, (data, target) in enumerate(train_loader):
            data_train = data.to(device, non_blocking=True)
            target_train = target.to(device, non_blocking=True)
            outputs_train = model(data_train)
            train_loss += criterion(outputs_train, target_train)
    return 100. * correct.item() / total, test_loss / len(test_loader), train_loss / len(train_loader)


from torch import nn
from torchvision import models
from urllib.request import urlretrieve

_PRETRAINED_URLS = {
    "vit_base_patch16_224_in21k.pth": "https://hf-mirror.com/timm/vit_base_patch16_224.augreg_in21k/resolve/main/pytorch_model.bin",
    "swin_base_patch4_window7_224_22k.pth": "https://github.com/SwinTransformer/storage/releases/download/v1.0.0/swin_base_patch4_window7_224_22k.pth",
}


def ensure_pretrained_weights(path):
    """Return a local checkpoint path, downloading known checkpoints once."""
    if not path:
        return path
    path = os.path.expanduser(path)
    if os.path.isfile(path):
        return path
    filename = os.path.basename(path)
    url = _PRETRAINED_URLS.get(filename)
    if url is None:
        raise FileNotFoundError(
            f"Pretrained checkpoint '{path}' was not found and has no configured download URL."
        )
    os.makedirs(os.path.dirname(os.path.abspath(path)) or '.', exist_ok=True)
    print(f"Downloading pretrained weights to {path} ...", flush=True)
    try:
        urlretrieve(url, path)
    except Exception as exc:
        try:
            if os.path.exists(path): os.remove(path)
        except OSError:
            pass
        raise RuntimeError(f"Failed to download pretrained weights from {url}: {exc}") from exc
    return path


def load_pretrained_checkpoint(model, path):
    checkpoint = torch.load(path, map_location='cpu')
    if not isinstance(checkpoint, dict):
        raise ValueError(f'Checkpoint {path} must contain a PyTorch state dictionary')
    for key in ('model', 'state_dict'):
        if key in checkpoint and isinstance(checkpoint[key], dict):
            checkpoint = checkpoint[key]
    reference = model.state_dict()
    compatible = {}
    skipped = []
    for name, value in checkpoint.items():
        name = name.removeprefix('module.')
        # Keep the task-specific classifier randomly initialized.
        if name.startswith(('head.', 'head_dist.')):
            continue
        if name in reference and hasattr(value, 'shape') and value.shape == reference[name].shape:
            compatible[name] = value
        else:
            skipped.append(name)
    required = [name for name in reference if name.startswith(('blocks.', 'layers.', 'patch_embed.'))]
    missing_backbone = [name for name in required if name not in compatible]
    if not required or missing_backbone:
        raise ValueError(f'Checkpoint {path} does not match {args.CNN}; '
                         f'missing backbone keys: {missing_backbone[:8]}. '
                         'Use the correct checkpoint or --pre 0.')
    result = model.load_state_dict(compatible, strict=False)
    print(f'Loaded pretrained weights: {path}; {len(compatible)} tensors; '
          f'skipped {len(skipped)} incompatible keys; {result}')


def build_mobilenet_v2(num_classes):
    if args.normalization == 'GN':
        from math import gcd

        def norm_layer(channels):
            return nn.GroupNorm(gcd(32, channels), channels)

    elif args.normalization == 'BN':
        norm_layer = nn.BatchNorm2d
    else:
        raise ValueError('MobileNetV2 normalization must be BN or GN')

    network = models.mobilenet_v2(
        weights=None,
        num_classes=num_classes,
        norm_layer=norm_layer,
    )

    if args.data_name in {'CIFAR10', 'CIFAR100'}:
        # 首层：32×32 → 32×32
        network.features[0][0].stride = (1, 1)

        # 24 通道阶段的第一个倒残差块：取消下采样
        block = network.features[2]
        block.conv[1][0].stride = (1, 1)
        block.stride = 1

    return network


def build_model(num_classes):
    """Build the same backbone for the server and every client."""
    factories = {
        'MobileNetV2': build_mobilenet_v2,
        'swin_base': swin_base,
        'VIT-B': vit_B,
        'resnet34': ResNet34BN,
        'resnet10': ResNet10BN if args.normalization == 'BN' else ResNet10,
        'resnet18': ResNet18BN if args.normalization == 'BN' else ResNet18,
    }
    if CNN == 'ViT_tiny':
        image_size = 32 if args.data_name in {'CIFAR10', 'CIFAR100'} else 64
        return ViTForCIFAR(num_classes=num_classes, img_size=image_size, depth=6)
    if CNN not in factories:
        raise ValueError(f'Unsupported model: {CNN}')
    return factories[CNN](num_classes=num_classes)


def set_trainable_params(model, lora=False, train_head=True):
    for name, param in model.named_parameters():
        lname = name.lower()
        if lora:
            param.requires_grad = (
                    ('lora' in lname)
                    or ('projector' in lname)
                    or (train_head and ('classifier' in lname or 'head' in lname))
            )
        else:
            param.requires_grad = True


def get_trainable_parameters(model):
    return [p for p in model.parameters() if p.requires_grad]














class MoonModel(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone
        classifier = getattr(backbone, 'linear', None)
        if classifier is None:
            classifier = getattr(backbone, 'head', None)
        if classifier is None:
            classifier = getattr(backbone, 'classifier', None)
        if classifier is None or not hasattr(classifier, 'in_features'):
            raise ValueError('MOON backbone must expose linear/head/classifier.in_features')
        width = classifier.in_features
        self.projector = nn.Sequential(nn.Linear(width, width), nn.ReLU(),
                                       nn.Linear(width, args.moon_projection_dim))

    def forward(self, data, return_feature=False):
        try:
            feature, logits = self.backbone(data, return_feature=True)
        except TypeError:
            # The local ViT implementation exposes ``forward_features``
            # instead of a return_feature keyword.  Calling it on the PEFT
            # base model still uses the injected LoRA modules.
            base = self.backbone.get_base_model() if hasattr(self.backbone, 'get_base_model') else self.backbone
            feature = base.forward_features(data)
            if isinstance(feature, tuple):
                feature = feature[0]
            logits = self.backbone(data)
        if return_feature:
            return self.projector(feature), logits
        return logits






@ray.remote(num_cpus=args.cpus_per_actor + args.loader_workers, num_gpus=num_gpus_per)
class DataWorker(object):
    def __init__(self, pid, data_idx, num_workers, lr, batch_size, alg, data_name, selection, T_part, training_dataset):
        self.device = torch.device('cuda:0' if ray.get_gpu_ids() and torch.cuda.is_available() else 'cpu')
        if args.amp and (self.device.type != 'cuda' or not torch.cuda.is_bf16_supported()):
            raise ValueError('--amp requires a CUDA GPU with bfloat16 support')
        torch.set_num_threads(args.cpus_per_actor)
        seed_everything(args.seed, args.deterministic, args.disable_cudnn)
        self.round_index = 0
        self._loader_index = None
        self.alg = alg
        self.pid = pid
        self.model = build_model(MODEL_NUM_CLASSES).to(self.device)
        if args.lora == 1:
            self.model = get_peft_model(self.model, lora_config)
        self.named_parameters = dict(self.model.named_parameters())
        self.param_names = {id(param): name for name, param in self.named_parameters.items()}
        self.num_workers = num_workers
        self.data_iterator = None
        self.batch_size = batch_size
        self.criterion = nn.CrossEntropyLoss()
        self.loss = 0
        self.lr_decay = lr_decay
        self.alg = alg
        self.data_idx = data_idx
        self.training_dataset = training_dataset
        self.ci = {}
        self.selection = selection
        self.Li = None
        self.hi = None
        self.momen_v = {}
        self.momen_m = {}
        self.alpha = args.alpha
        self.gamma = args.gamma
        self.old = {}
        self.index = 0
        self.R = 0
        self.loss = 0
        self.t = torch.tensor([0], dtype=torch.float32, device='cpu')
        self._persistent_optimizer_states = {}
        self.load_dict()

    def sync_fedlore(self, initial_weights, bases, increment, round_index):
        from lora.fedlore import FedLoreCache
        if not hasattr(self, 'fedlore_cache'):
            self.fedlore_cache = FedLoreCache()
        self.fedlore_cache.synchronize(initial_weights, bases, increment, round_index)

    def update_fedlore(self, E, index, lr):
        from lora.fedlore import train_client
        cache = self.fedlore_cache
        if cache.round_idx != self.round_index:
            raise RuntimeError('FedLore actor has not synchronized this round')
        self.data_id_loader(index)
        self.start_training_timer()
        packet, self.loss, _ = train_client(
            self.model, cache.state, self.data_iterator, self.criterion, cache.bases,
            device=self.device, epochs=E, steps=args.K, lr=lr, optimizer=args.optimizer,
            scale=args.fedlore_scale, scope=args.fedlore_scope, project_convs=True, amp=args.amp)
        self.finish_training_timer()
        if not args.keep_model_on_device:
            self.model.to('cpu')
        return packet

    def update_fedit(self, weights, E, index, lr):
        """FedIT: local LoRA AdamW training and trainable-state delta upload."""
        self.model.load_state_dict(weights, strict=True)
        self.model.to(self.device).train()
        self.data_id_loader(index)
        set_trainable_params(self.model, lora=True, train_head=True)
        trainable = [p for p in self.model.parameters() if p.requires_grad]
        if not trainable:
            raise RuntimeError('FedIT found no trainable LoRA/head parameters')
        optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=args.fedit_weight_decay)
        self.start_training_timer()
        self.loss = 0.0
        steps = 0
        for _ in range(E):
            for data, target in self.data_iterator:
                if steps >= args.K:
                    break
                data, target = data.to(self.device), target.to(self.device)
                optimizer.zero_grad(set_to_none=True)
                loss = self.forward_loss(data, target.long())
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable, max_norm=10.0)
                optimizer.step()
                self.loss += float(loss.detach()) / max(1, args.K)
                steps += 1
            if steps >= args.K:
                break
        if steps == 0:
            raise RuntimeError('FedIT client performed no local steps')
        self.finish_training_timer()
        delta = self.get_delta_w(weights, lora=1)
        if not args.keep_model_on_device:
            self.model.to('cpu')
        return delta

    def update_local_galore(self, weights, E, index, lr):
        """Train target matrices with client-local GaLore, then return deltas."""
        self.model.load_state_dict(weights, strict=True)
        self.model.to(self.device)
        self.data_id_loader(index)
        # Match FedLore's full-matrix target scope and classifier head.
        for name, parameter in self.model.named_parameters():
            lower = name.lower()
            target_matrix = (parameter.ndim == 2 and lower.endswith('.weight') and
                             lower.rsplit('.', 1)[0].endswith(('attn.qkv', 'attn.proj')))
            parameter.requires_grad_(args.fedlore_scope == 'all' or target_matrix or
                                    any(token in lower for token in ('classifier', 'head', 'fc.')))
        from galore_torch import GaLoreAdamW, GaLoreSGD
        head, projected, other = [], [], []
        for name, parameter in self.model.named_parameters():
            if not parameter.requires_grad:
                continue
            if any(token in name.lower() for token in ('classifier', 'head', 'fc.')):
                head.append(parameter)
            elif parameter.ndim == 2:
                projected.append(parameter)
            else:
                other.append(parameter)
        groups = []
        if head:
            groups.append({'params': head, 'lr': lr * 0.5})
        if projected:
            groups.append({'params': projected, 'rank': args.r, 'update_proj_gap': args.K + 10,
                           'scale': 1.0, 'proj_type': 'std', 'lr': lr,
                           'svd_method': args.galore_svd_method,
                           'svd_oversampling': args.galore_svd_oversampling,
                           'svd_niter': args.galore_svd_niter})
        if other:
            groups.append({'params': other, 'lr': lr / 10.0})
        optimizer_cls = GaLoreSGD if args.optimizer == 'SGD' else GaLoreAdamW
        optimizer = optimizer_cls(groups, weight_decay=0.0)
        self.start_training_timer()
        self.loss = 0.0
        steps = 0
        for _ in range(E):
            for data, target in self.data_iterator:
                if steps >= args.K:
                    break
                data, target = data.to(self.device), target.to(self.device)
                optimizer.zero_grad(set_to_none=True)
                loss = self.forward_loss(data, target.long())
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=10.0)
                optimizer.step()
                self.loss += float(loss.detach()) / max(1, args.K)
                steps += 1
            if steps >= args.K:
                break
        if steps == 0:
            raise RuntimeError('Local_GaLore client performed no local steps')
        self.finish_training_timer()
        delta = self.get_delta_w(weights, lora=0)
        if args.galore_cd_csv:
            # The square output projection uses GaLore's right basis (r x d).
            probe = self.model.blocks[0].attn.proj.weight
            basis = optimizer.state[probe]['projector'].ortho_matrix
            delta = (delta, basis.detach().cpu().contiguous())
        if not args.keep_model_on_device:
            self.model.to('cpu')
        return delta

    def prepare_round(self, round_index):
        self.round_index = round_index

    def data_id_loader(self, index):
        client_seed = (args.seed + self.round_index * self.num_workers + int(index)) % (2 ** 32)
        seed_everything(client_seed, args.deterministic, args.disable_cudnn)
        if self.data_iterator is None:
            from ray_runtime import build_client_loader
            self.data_iterator = build_client_loader(
                self.training_dataset, self.data_idx[index], self.batch_size,
                args.loader_workers, self.device.type == 'cuda', client_seed, args.prefetch_factor)
        self.data_iterator.sampler.indices = self.data_idx[index]
        self._loader_index = index
        self.data_iterator.generator.manual_seed(client_seed)
        self.data_iterator.sampler.generator.manual_seed(client_seed)
        self.model.train()




    def start_training_timer(self):
        if self.device.type == 'cuda':
            torch.cuda.synchronize(self.device)
        self._training_started = time.perf_counter()

    def finish_training_timer(self):
        if self.device.type == 'cuda':
            torch.cuda.synchronize(self.device)
        self._training_seconds = time.perf_counter() - self._training_started

    def run_timed_update(self, method, *positional, **keywords):
        result = getattr(self, method)(*positional, **keywords)
        return result, self._training_seconds

    def forward_loss(self, data, target):
        if not args.amp:
            return self.criterion(self.model(data), target)
        with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16,
                            enabled=args.amp):
            return self.criterion(self.model(data), target)

    def get_train_loss(self):
        return float(self.loss)

    def _restore_persistent_optimizers(self, index, optimizers):
        if not args.persistent_optimizer_state:
            return
        cached = self._persistent_optimizer_states.get((self.alg, int(index)))
        if cached is None or len(cached) != len(optimizers):
            return
        for optimizer, state in zip(optimizers, cached):
            optimizer.load_state_dict(state)

    def _save_persistent_optimizers(self, index, optimizers):
        if not args.persistent_optimizer_state:
            return
        self._persistent_optimizer_states[(self.alg, int(index))] = [
            _optimizer_state_to_cpu(optimizer.state_dict()) for optimizer in optimizers
        ]

    def get_param_name(self, param):
        return self.param_names.get(id(param))

    @torch.no_grad()
    def get_delta_w(self, weights, lora=0):
        state = self.model.state_dict()
        if lora == 1:
            keys = [k for k in state.keys() if ('lora' in k) or ('projector' in k)
                    or ('classifier' in k) or ('head' in k)]
        else:
            keys = list(state.keys())

        delta_w = {k: state[k].detach().cpu() - weights[k].detach().cpu() for k in keys}

        return delta_w

















    def update_fedavg(self, weights, E, index, lr):
        self.model.to(self.device)
        self.model.load_state_dict(weights)
        self.data_id_loader(index)
        set_trainable_params(self.model, lora=(args.lora == 1), train_head=True)
        self.optimizer = torch.optim.SGD(filter(lambda p: p.requires_grad, self.model.parameters()), lr=lr,
                                         weight_decay=args.fedadam_weight_decay if self.alg == 'FedAdam' else 1e-3)
        self.loss = 0
        step = 0
        self.start_training_timer()
        for e in range(E):
            for batch_idx, (data, target) in enumerate(self.data_iterator):
                if step >= args.K:
                    break
                step += 1
                data = data.to(self.device, non_blocking=True)
                target = target.to(self.device, non_blocking=True)
                self.model.zero_grad(set_to_none=True)
                loss = self.forward_loss(data, target)
                if args.track_local_loss:
                    self.loss += loss.detach() / args.K
                loss.backward()
                clip = args.fedadam_clip_norm if self.alg == 'FedAdam' else 10
                if clip:
                    torch.nn.utils.clip_grad_norm_(parameters=self.model.parameters(), max_norm=clip)
                self.optimizer.step()
            if step >= args.K:
                break
        self.finish_training_timer()
        delta_w = self.get_delta_w(weights=weights, lora=args.lora)
        if not args.keep_model_on_device:
            self.model.to('cpu')
        return delta_w



    def load_dict(self):
        self.func_dict = {
            'FedAvg': self.update_fedavg,
            'FedIT': self.update_fedit,
            'Local_GaLore': self.update_local_galore,
        }

    def update_func(self, alg, weights, E, index, lr, ps_c=None, v=None, step=None, ci=None):
        if alg not in self.func_dict:
            raise ValueError(f'No client implementation for algorithm: {alg}')
        return self.func_dict[alg](weights, E, index, lr)


def tensor_groups(names, *states):
    groups = {}
    for name in names:
        values = [state[name] for state in states]
        signature = tuple((value.device, value.dtype) for value in values)
        lists = groups.setdefault(signature, [[] for _ in states])
        for tensors, value in zip(lists, values):
            tensors.append(value)
    return groups.values()




def _names_by_signature(names, state):
    groups = {}
    for name in names:
        value = state[name]
        signature = (value.device, value.dtype, tuple(value.shape))
        groups.setdefault(signature, []).append(name)
    return groups.values()


@torch.no_grad()
def foreach_mean_client_deltas(updates, reference):
    mean = {}
    if not updates:
        return mean
    scale = 1.0 / len(updates)
    for update in updates:
        source = {name: value.detach().cpu() for name, value in update.items()
                  if name in reference and torch.is_floating_point(reference[name])}
        existing = [name for name in source if name in mean]
        fresh = [name for name in source if name not in mean]
        for destinations, values in tensor_groups(existing, mean, source):
            torch._foreach_add_(destinations, values, alpha=scale)
        for names in _names_by_signature(fresh, source):
            values = torch._foreach_mul([source[name] for name in names], scale)
            mean.update(zip(names, values))
    return mean


@torch.no_grad()
def foreach_add_state(target, source, alpha=1.0):
    names = [name for name in source if name in target and torch.is_floating_point(target[name])]
    for destinations, values in tensor_groups(names, target, source):
        torch._foreach_add_(destinations, values, alpha=alpha)



def set_random_seed(seed=42):
    seed_everything(seed, args.deterministic, args.disable_cudnn)


@torch.no_grad()
def apply_weights_avg(num_workers, weights, model):
    model.to('cpu')
    ps_w = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    m = len(weights)
    if m == 0:
        return ps_w
    sum_weights = foreach_mean_client_deltas(weights, ps_w)
    for k, v in sum_weights.items():
        ps_w[k] = ps_w[k] + v
    model.load_state_dict(ps_w)
    return ps_w


if __name__ == '__main__':
    if args.server_threads > 0:
        torch.set_num_threads(args.server_threads)
    step = torch.tensor([0], dtype=torch.float32, device='cpu')
    seed = args.seed
    set_random_seed(seed=seed)
    epoch = args.epoch
    num_workers = args.num_workers
    batch_size = args.batch_size
    lr = args.lr
    E = args.E
    lr_decay = args.lr_decay
    alg = args.alg
    data_name = args.data_name
    selection = args.selection
    tau = args.tau
    lr_ps = args.lr_ps
    alpha_value = args.alpha_value
    alpha = args.alpha
    extra_name = args.extname
    check = args.check
    T_part = args.T_part
    c_dict = {}
    lr_decay = args.lr_decay
    hi_dict = {}
    diloco_inner_states = {}
    Li_dict = {}
    mi_dict = {}
    vi_dict = {}
    ti_dict = {}
    import time
    localtime = time.asctime(time.localtime(time.time()))
    checkpoint_path = './checkpoint/ckpt-{}-{}-{}-{}-{}-{}'.format(alg, lr, extra_name, alpha_value, extra_name, localtime)
    c_dict = {}
    assert alg in SUPPORTED_ALGORITHMS
    import logging
    logger = logging.getLogger(__name__)
    logger.setLevel(level=logging.INFO)
    os.makedirs('./log', exist_ok=True)
    handler = logging.FileHandler('./log/{}-{}-{}-{}-{}-{}-{}.txt'.format(alg, dataset_tag, lr, num_workers, batch_size, E, lr_decay))
    handler.setLevel(logging.INFO)
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    if alg == 'Local_Sophia':
        sophia_config = {k: v for k, v in vars(args).items() if k.startswith('sophia_')}
        logger.info('Local_Sophia / Sophia-G: %s; persistent_state=%s', sophia_config, args.persistent_optimizer_state)
        extra_name += f'-sg-b{args.sophia_beta1:g}_{args.sophia_beta2:g}-r{args.sophia_rho:g}-h{args.sophia_hessian_interval}-wd{args.sophia_weight_decay:g}-c{args.sophia_clip_norm:g}-ps{args.persistent_optimizer_state}'
    if alg == 'FedPM':
        fedpm_config = {k: v for k, v in vars(args).items() if k.startswith('fedpm_')}
        logger.info('FedPM official regmean/FOOF variant; configuration: %s', fedpm_config)
        extra_name += f'-pm-pd{args.fedpm_precondition_damping:g}-md{args.fedpm_mixing_damping:g}-cov{args.fedpm_cov_samples}-wd{args.fedpm_weight_decay:g}-clip{args.fedpm_clip_norm:g}-w{int(args.fedpm_weighted)}'
    from tensorboard_logging import create_summary_writer
    writer = create_summary_writer(alg)
    print('cuDNN enabled:', torch.backends.cudnn.enabled, 'AMP:', args.amp, 'server_threads:', torch.get_num_threads())
    nums_cls = MODEL_NUM_CLASSES
    nums_sample = 500
    if data_name in {'CIFAR10', 'CIFAR100'}:
        nums_sample = int(50000 / args.num_workers)
    if data_name in {'imagenet', 'imagenet-a', 'imagenet-r', 'cub', 'CUB', 'CUB200', 'CUB_200_2011'}:
        nums_sample = int(100000 / args.num_workers)
    import pickle
    labels = np.asarray(_partition_labels, dtype=np.int64) if _partition_labels is not None else dataset_labels(train_dataset)
    partition_tag = f'disjoint_classes_{args.classes_per_client}' if args.partition_mode == 'fixed_classes' else f'alpha_value_{alpha_value}'
    cache_dataset_tag = dataset_tag.removesuffix(f'-disjoint{args.classes_per_client}')
    filename = args.split_cache or f'num_workers_{num_workers}-{partition_tag}-data_{cache_dataset_tag}-seed_{seed}.pkl'
    if os.path.exists(filename):
        with open(filename, 'rb') as f:
            data_idx = pickle.load(f)
        print(f'Loaded client partition: {filename}')
    else:
        if args.split_cache:
            raise FileNotFoundError(f'Explicit client partition not found: {filename}; no new split will be generated')
        if args.partition_mode == 'fixed_classes':
            data_idx, class_assignment = fixed_class_partition(labels, num_workers, args.classes_per_client, num_classes=nums_cls, seed=seed)
            std = []
            print('Fixed client classes:', class_assignment[:min(5, len(class_assignment))])
        else:
            data_idx, std = data_from_dirichlet(data_name, alpha_value, nums_cls, num_workers, nums_sample, seed=seed, labels=labels)
        os.makedirs(os.path.dirname(os.path.abspath(filename)), exist_ok=True)
        with open(filename, 'wb') as f:
            pickle.dump(data_idx, f)
    if len(data_idx) != num_workers:
        raise ValueError(f'Split cache has {len(data_idx)} clients, but --num_workers is {num_workers}')
    validated_idx = []
    for client, indices in enumerate(data_idx):
        indices = np.asarray(indices)
        if indices.ndim != 1 or indices.size == 0 or (not np.issubdtype(indices.dtype, np.integer)):
            raise ValueError(f'Client {client}: indices must be a nonempty integer vector')
        if np.any(indices < 0) or np.any(indices >= len(labels)):
            raise ValueError(f'Client {client}: index outside training dataset range [0, {len(labels)})')
        validated_idx.append(indices.tolist())
    data_idx = validated_idx
    if args.partition_mode == 'fixed_classes':
        flat_indices = np.concatenate([np.asarray(indices, dtype=np.int64) for indices in data_idx])
        if len(flat_indices) != len(labels) or len(np.unique(flat_indices)) != len(labels):
            raise ValueError('fixed_classes partition must assign each training sample exactly once')
        client_classes = [set(np.unique(labels[indices]).tolist()) for indices in data_idx]
        if args.classes_per_client:
            if any((len(classes) != args.classes_per_client for classes in client_classes)):
                raise ValueError('fixed_classes cache has the wrong number of classes per client')
        elif max(map(len, client_classes)) - min(map(len, client_classes)) > 1:
            raise ValueError('fixed_classes cache does not distribute classes evenly')
        if sum(map(len, client_classes)) != nums_cls:
            raise ValueError('fixed_classes cache assigns a class to multiple clients')
    distribution_tag = f'disjoint_classes_{args.classes_per_client}' if args.partition_mode == 'fixed_classes' else f'alpha_{alpha_value}'
    distribution_path = os.path.join(args.distribution_dir, f'{dataset_tag}-clients_{num_workers}-{distribution_tag}-seed_{seed}.npz')
    save_client_distribution(distribution_path, labels, data_idx, nums_cls, seed, alpha_value, dataset_tag, filename)
    print('Client distribution:', distribution_path)
    if int(ray.__version__.split('.')[0]) != 2:
        raise RuntimeError('This implementation requires ray>=2.0,<3.0')
    if args.ray_address:
        ray.init(address=args.ray_address)
    else:
        ray.init(num_gpus=num_gpus, include_dashboard=False)
    from ray_runtime import actor_pool_size, cpu_snapshot, dispatch_clients, append_profile, reconstruct_igfl_state, summarize_client_timings
    pool_size = actor_pool_size(max(1, int(num_workers * selection)), ray.cluster_resources(), args.cpus_per_actor + args.loader_workers, num_gpus_per, args.actor_pool_size)
    print('Ray actor pool size:', pool_size)
    training_dataset_ref = ray.put(train_dataset)
    data_idx_ref = ray.put(data_idx)
    hi_dict = {}
    Li_dict = {}
    mi_dict = {}
    vi_dict = {}
    ti_dict = {}
    ci_dict = {}
    model = build_model(MODEL_NUM_CLASSES).to('cpu')
    epoch_s = 0
    workers = [DataWorker.remote(i, data_idx_ref, num_workers, lr, batch_size=batch_size, alg=alg, data_name=data_name, selection=selection, T_part=T_part, training_dataset=training_dataset_ref) for i in range(pool_size)]
    logger.info('extra_name:{},alg:{},E:{},data_name:{}, epoch:{}, lr:{},alpha_value:{},alpha:{},CNN:{},rho:{},optimizer:{},diloco_outer_lr:{},diloco_momentum:{}'.format(extra_name, alg, E, data_name, epoch, lr, alpha_value, alpha, args.CNN, args.rho, args.optimizer, args.diloco_outer_lr, args.diloco_momentum))
    test_loader = get_data_loader_test(data_name)
    train_loader = get_data_loader_train(data_name)
    print('@@@@@ Running synchronous parameter server training @@@@@@')
    if args.pre == 1 and args.CNN in {'VIT-B', 'swin_base'}:
        default_checkpoint = 'vit_base_patch16_224_in21k.pth' if args.CNN == 'VIT-B' else 'swin_base_patch4_window7_224_22k.pth'
        checkpoint_path = args.weights or os.path.join(torch.hub.get_dir(), 'checkpoints', default_checkpoint)
        checkpoint_path = ensure_pretrained_weights(checkpoint_path)
        load_pretrained_checkpoint(model, checkpoint_path)
    if args.lora == 1:
        model = get_peft_model(model, lora_config)
    current_weights = model.state_dict()
    ps_c = None
    result_list, X_list = ([], [])
    result_list_loss = []
    test_list_loss = []
    start = time.time()
    best_acc = 0
    no_improve = 0
    ps_c = {}
    model = model.to('cpu')
    momen_m = {}
    momen_v = {}
    fedadam_steps = 0
    local_muon_server = {}
    fedlore_basis_history = []
    fedlore_bases = {}
    fedlore_increment = None
    if alg == 'FedLore':
        from lora.fedlore import initialize_bases, aggregate_clients as aggregate_fedlore
        fedlore_bases = initialize_bases(model, args.r, seed, args.fedlore_scope, project_convs=True)
    profile_path = os.path.join('log', f'performance-{alg}-{dataset_tag}-seed{seed}-{datetime.now():%Y%m%d-%H%M%S}.jsonl')
    norm_path = os.path.join('log', f'update-norms-{alg}-{args.extname}-gamma{args.gamma}-{datetime.now():%Y%m%d-%H%M%S}.jsonl')
    if args.acg_log_update_norms:
        print(f'Update norm log: {norm_path}', flush=True)

    accuracy = 0.0
    for epochidx in range(epoch_s, epoch):
        current_weights = model.state_dict()
        index = np.arange(num_workers)
        np.random.shuffle(index)
        index = index[:max(1, int(num_workers * selection))]
        start_time1 = time.time()
        eta_max = args.lr
        eta_min = args.lr * 0.1
        t = epochidx
        T = args.epoch
        lr = eta_min + 0.5 * (eta_max - eta_min) * (1 + math.cos(math.pi * t / T))
        for worker in workers:
            worker.prepare_round.remote(epochidx)
        client_timings = []
        publish_started = time.perf_counter()
        weights_ref = None
        if alg != 'FedLore' or epochidx == epoch_s:
            weights_ref = ray.put(cpu_snapshot(current_weights))
        if alg == 'FedLore':
            bases_ref = ray.put(fedlore_bases)
            increment_ref = ray.put(fedlore_increment) if fedlore_increment is not None else None
            ray.get([worker.sync_fedlore.remote(weights_ref, bases_ref, increment_ref, epochidx)
                     for worker in workers])
        publish_finished = time.perf_counter()
        if alg == 'FedLore':
            dispatch_started = time.perf_counter()
            packets = dispatch_clients(workers, index, 'update_fedlore',
                                       lambda idx: ((E, idx, lr), {}), timings=client_timings)
            dispatch_finished = time.perf_counter()
            current_weights, fedlore_bases, fedlore_increment = aggregate_fedlore(
                model, packets, fedlore_bases)
            del packets
            if args.effective_rank_csv:
                # Measure the span accumulated by the actual server bases for
                # one representative attention projection layer.
                probe_name = ('blocks.0.attn.proj.weight' if 'blocks.0.attn.proj.weight' in fedlore_bases
                              else sorted(fedlore_bases)[0])
                fedlore_basis_history.append(fedlore_bases[probe_name].detach().cpu().float())
                history_matrix = torch.cat(fedlore_basis_history, dim=1)
                measured_rank = int(torch.linalg.matrix_rank(history_matrix).item())
                with open(args.effective_rank_csv, 'a', encoding='utf-8') as stream:
                    if epochidx == epoch_s:
                        stream.write('round,algorithm,layer,effective_rank\n')
                    stream.write(f'{epochidx + 1},FedLore,{probe_name},{measured_rank}\n')
        if alg in {'FedAvg', 'FedIT', 'Local_GaLore'}:
            dispatch_started = time.perf_counter()
            weights = dispatch_clients(
                workers, index, 'update_func',
                lambda idx: ((alg, weights_ref, E, idx, lr), {}),
                timings=client_timings)
            dispatch_finished = time.perf_counter()
            current_weights = apply_weights_avg(num_workers, weights, model)
            del weights
        end_time1 = time.time()
        print(epochidx, '    ', end_time1 - start_time1)
        client_summary = summarize_client_timings(client_timings)
        (fastest, slowest) = (client_summary['fastest'], client_summary['slowest'])
        timing_message = f"Round {epochidx}: fastest client {fastest['client_id']} {fastest['training_s']:.3f}s; slowest client {slowest['client_id']} {slowest['training_s']:.3f}s"
        logger.info(timing_message)
        append_profile(profile_path, dict(round=epochidx, client_training=client_timings, **client_summary))
        if args.profile:
            profile_row = dict(round=epochidx, publish_s=publish_finished - publish_started, clients_s=dispatch_finished - dispatch_started, aggregate_s=time.perf_counter() - dispatch_finished, train_round_s=end_time1 - start_time1)
            append_profile(profile_path, profile_row)
        args.i = 1
        args.R = args.R + 1
        if epochidx % args.preprint == 0:
            start_time1 = time.time()
            print('测试')
            test_loss = 0
            train_loss = 0
            (accuracy, test_loss, train_loss) = evaluate(model, test_loader, train_loader)
            model.to('cpu')
            current_weights = model.state_dict()
            end_time1 = time.time()
            print('测试完毕', '    ', end_time1 - start_time1)
            if args.profile:
                append_profile(profile_path, dict(round=epochidx, evaluation_s=end_time1 - start_time1))
            test_loss = test_loss.to('cpu')
            loss_train_median = train_loss.to('cpu')
            if accuracy > best_acc:
                best_acc = accuracy
                no_improve = 0
            else:
                no_improve += 1
                if no_improve == 1000:
                    break
            writer.add_scalar('accuracy', accuracy, epochidx * E)
            writer.add_scalar('loss median', loss_train_median, epochidx * E)
            logger.info('Iter {}: \t accuracy is {:.2f}, train loss is {:.5f}, test loss is {:.5f}, no improve:{}, name:{},lr:{:.7f},CNN:{},GPU:{},gamma:{},alpha:{},alpha_value:{},data:{}'.format(epochidx, accuracy, loss_train_median, test_loss, no_improve, args.alg, lr, args.CNN, args.gpu, args.gamma, args.alpha, args.alpha_value, dataset_tag))
            print('Iter {}: \t accuracy is {:.2f}, train loss is {:.5f}, test loss is {:.5f}, no improve:{}, name:{},lr:{:.7f},CNN:{},GPU:{},data:{},gamma:{},alpha:{},alpha_value:{}'.format(epochidx, accuracy, loss_train_median, test_loss, no_improve, args.alg, lr, args.CNN, args.gpu, dataset_tag, args.gamma, args.alpha, args.alpha_value))
            if np.isnan(loss_train_median):
                logger.info('nan~~')
                break
            X_list.append(epochidx)
            result_list.append(accuracy)
            result_list_loss.append(loss_train_median)
            test_list_loss.append(test_loss)
        if args.galore_cd_csv:
            import csv
            with open(args.galore_cd_csv, 'x' if epochidx == 0 else 'a', newline='') as stream:
                metrics = csv.writer(stream)
                if epochidx == 0:
                    metrics.writerow(('round', 'fragmentation', 'accuracy'))
                metrics.writerow((epochidx + 1, fragmentation, accuracy if epochidx % args.preprint == 0 else ''))
    logger.info('Final accuracy is {:.2f}.'.format(accuracy))
    endtime = time.time()
    logger.info('time is pass:{}'.format(endtime - start))
    x = np.array(X_list)
    result = np.array(result_list)
    result_loss = np.array(result_list_loss)
    test_list_loss = np.array(test_list_loss)
    now = datetime.now().strftime('%Y%m%d-%H%M')
    save_name = './plot/alg_{}-data_{}-E_{}-K_{}-{}-#wk_{}-ep_{}-lr_{}-alpha_value_{}-selec_{}-alpha{}-{}-gamma{}-CNN{}-time{}'.format(alg, dataset_tag, E, args.K, args.normalization, num_workers, epoch, args.lr, alpha_value, selection, alpha, extra_name, args.gamma, args.CNN, now)
    save_name2 = './model/model_{}-E_{}-#wk_{}-ep_{}-lr_{}-alpha_value_{}-selec_{}-alpha{}-{}-gamma{}-rho{}-CNN{}-time{}'.format(alg, E, num_workers, epoch, args.lr, alpha_value, selection, alpha, extra_name, args.gamma, args.rho, args.CNN, endtime)
    save_name = save_name + '.npy'
    save_name2 = save_name2 + '.pth'
    np.save(save_name, (x, result, result_loss, test_list_loss))
    writer.close()
    for worker in workers:
        ray.kill(worker)
    ray.shutdown()
