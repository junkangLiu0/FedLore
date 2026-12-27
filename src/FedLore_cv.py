import os
import sys

# Restrict CUDA before importing Ray/torchvision.  Ray discovers the GPU
# inventory during import/initialization; setting this only after those
# imports can leave actors scheduled on a previously exported GPU (for
# example GPU 2) even when ``--gpu 0`` was requested.
# Use PCI bus order so the value passed to ``--gpu`` matches the index shown
# by ``nvidia-smi`` rather than PyTorch's default CUDA enumeration order.
os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
_requested_gpu = None
for _arg_index, _arg in enumerate(sys.argv[1:]):
    if _arg == '--gpu' and _arg_index + 1 < len(sys.argv[1:]):
        _requested_gpu = sys.argv[1:][_arg_index + 1]
        break
    if _arg.startswith('--gpu='):
        _requested_gpu = _arg.split('=', 1)[1]
        break
if _requested_gpu:
    os.environ['CUDA_VISIBLE_DEVICES'] = _requested_gpu
from datetime import datetime
from urllib.request import urlretrieve
from torchvision import datasets, transforms
import numpy as np
from torch.utils.data import SubsetRandomSampler, Subset, random_split, DataLoader
import random
from copy import deepcopy
import ray
import argparse
from tensorboardX import SummaryWriter
from lora.lora_protocol import require_implemented, set_trainable, trainable_state, is_head, PARTIAL_DOWNLINK_ALGORITHMS, load_round_state
# Optional research aggregators are imported only when selected.
def aggregate_AB_then_SVD(**kwargs):
    from lora.lora_SVD import aggregate_AB_then_SVD as implementation
    return implementation(**kwargs)

def apply_weights_lora_fair_CV(**kwargs):
    from lora.lora_fair import apply_weights_lora_fair_CV as implementation
    return implementation(**kwargs)

from ray_runtime import actor_pool_size, dispatch_clients, cpu_snapshot
from models import ResNet18, ResNet18BN, ResNet10, ResNet10BN

from sam import SAM
os.environ["RAY_DISABLE_MEMORY_MONITOR"] = "1"
from model import swin_tiny_patch4_window7_224 as swin_tiny
from model import swin_small_patch4_window7_224 as swin_small
from model import swin_large_patch4_window7_224_in22k as swin_large
from model import swin_base_patch4_window7_224_in22k as swin_base
from vit_model import vit_base_patch16_224_in21k as vit_B
from vit_model import vit_large_patch16_224_in21k as vit_L
from sam import SAM
import torch, gc
from peft import LoraConfig, get_peft_model, TaskType
gc.collect()
#python  new_lora.py --alg FLORA --lr 0.001 --data_name CIFAR100 --alpha_value 0.1 --alpha  0.9  --epoch 101  --extname CIFAR100 --lr_decay 0.98 --gamma 0.3 --CNN swin_tiny --E 1 --batch_size 16  --gpu 0 --p 2 --num_gpus_per 0.25 --selection 0.04 --print 0 --rho 0.1 --num_workers 100 --preprint 5 --lora 1 --r 16 --optimizer SGD
parser = argparse.ArgumentParser()
parser.add_argument('--lr', default=0.01, type=float, help='learning rate')
parser.add_argument('--lg', default=1.0, type=float, help='learning rate')
parser.add_argument('--epoch', default=100, type=int, help='number of epochs to train')
parser.add_argument('--num_workers', default=100, type=int, help='#workers')
parser.add_argument('--batch_size', default=16, type=int, help='# batch_size')
parser.add_argument('--E', default=100, type=int, help='# batch_size')
parser.add_argument('--alg', default='FedIT', type=str, help='alg')  # FedMoment cddplus cdd SCAF atte
parser.add_argument('--extname', default='EM', type=str, help='extra_name')
parser.add_argument('--gpu', default='0,1', type=str, help='use which gpus')
parser.add_argument('--lr_decay', default=2.0, type=float, help='legacy compatibility option; cosine decay to 0.1 * lr is always used')
parser.add_argument('--data_name', default='CIFAR100', type=str,
                    help='CIFAR10,CIFAR100,Food/Food101,imagenet/Tiny-ImageNet,imagenet-a,imagenet-r,CUB_200_2011,OfficeHome,DomainNet')
parser.add_argument('--domainnet_domain', choices=('all', 'clipart', 'infograph', 'painting', 'quickdraw', 'real', 'sketch'), default='all')
parser.add_argument('--officehome_domain', choices=('all', 'Art', 'Clipart', 'Product', 'Real World'), default='all')
parser.add_argument('--partition_mode', choices=('dirichlet', 'fixed_classes'), default='dirichlet')
parser.add_argument('--classes_per_client', type=int, default=0,
                    help='fixed_classes: classes per client; 0 distributes classes evenly')
parser.add_argument('--seed', type=int, default=42)
parser.add_argument('--eval_batch_size', type=int, default=200)
parser.add_argument('--loader_workers', type=int, default=4)
parser.add_argument('--test_eval_samples', type=int, default=None,
                    help='Periodic test sample limit; default: 10000 for DomainNet, all for others; 0: all. DomainNet always ends with a full test.')
parser.add_argument('--tau', default='0.01', type=float, help='only for FedAdam ')
parser.add_argument('--lr_ps', default='0.15', type=float, help='only for FedAdam ')
parser.add_argument('--alpha_value', default='0.6', type=float, help='for dirichlet')
parser.add_argument('--selection', default='0.06', type=float, help=' C')
parser.add_argument('--check', default=0, type=int, help=' if check')
parser.add_argument('--T_part', default=10, type=int, help=' for mom_step')
parser.add_argument('--alpha', default=1, type=float, help=' for mom_step')
parser.add_argument('--CNN', default='VIT-L', type=str, help=' for mom_step')
parser.add_argument('--gamma', default=0.9, type=float, help=' for mom_step')
parser.add_argument('--weights', type=str, default='./swin_tiny_patch4_window7_224.pth',
                    help='initial weights path')
# 是否冻结权重
parser.add_argument('--p', default=3, type=int, help=' for mom_step')
parser.add_argument('--datapath', type=str,
                    default="./data")
parser.add_argument('--num_gpus_per', default=0.5, type=float, help=' for mom_step')
parser.add_argument('--rho', default=0.1, type=float, help='rho')
parser.add_argument('--optimizer', default='SGD', choices=['SGD', 'AdamW'],
                    help='local optimizer for the supported algorithms')
parser.add_argument('--weight_decay', default=0.0, type=float,
                    help='local optimizer weight decay (default: 0)')
parser.add_argument('--keep_client_cuda_memory', type=int, choices=(0, 1), default=1,
                    help='keep FedIT client models on GPU between rounds; set 0 if GPU memory is limited')
parser.add_argument("--preprint", type=int, default=5, help="")
parser.add_argument("--R", type=int, default=1, help="the perturbation radio for the SAM optimizer.")
parser.add_argument("--lora", type=int, default=1, help="the perturbation radio for the SAM optimizer.")
parser.add_argument("--r", type=int, default=8, help="the perturbation radio for the SAM optimizer.")
parser.add_argument('--K', default=20, type=int, help='#workers')
parser.add_argument("--eps", type=float, default=1e-8, help="the perturbation radio for the SAM optimizer.")
parser.add_argument('--normalization', default='BN', type=str, help=' for mom_step')
parser.add_argument('--fair_iters', type=int, default=30)
parser.add_argument('--fair_lr', type=float, default=0.01)
parser.add_argument('--fair_lambda', type=float, default=1.0, help='Author-code default; paper setting: 0.01')
parser.add_argument('--fair_residual_init', choices=('zero', 'xavier'), default='zero',
                    help='LoRA-FAIR correction initialization; xavier matches the reference')
parser.add_argument('--svd_period', type=int, default=1)
parser.add_argument('--svd_warmup', type=int, default=0)
parser.add_argument('--CA', action='store_true',
                    help='FedIT classifier alignment at rounds 10,20,...')
parser.add_argument('--CC', action='store_true', help='FedIT within-class Mahalanobis calibration')
parser.add_argument('--PD', action='store_true', help='FedIT: protect global ViT patch representations')
parser.add_argument('--cc_weight', type=float, default=1.0)
parser.add_argument('--pd_weight', type=float, default=0.4, help='MACIL lamb_p default')
parser.add_argument('--ca_epochs', type=int, default=5)
parser.add_argument('--ca_lr', type=float, default=0.01)
parser.add_argument('--ca_samples_per_class', type=int, default=256)
parser.add_argument('--aggregation_weighting', choices=['paper', 'sample', 'uniform'], default='paper',
                    help='client update weighting policy')
parser.add_argument('--cpus_per_actor', type=int, default=1)
parser.add_argument('--actor_pool_size', type=int, default=0)
parser.add_argument('--galore_compress', action='store_true',
                    help='Experimental lossy P/Z upload; not part of upstream GaLore')
parser.add_argument('--galore_trainable_only', action='store_true',
                    help='Upload only parameters updated by the local GaLore optimizer')
parser.add_argument('--galore_svd_method', choices=('lowrank', 'full'), default='lowrank',
                    help='FedGalore local basis: randomized truncated SVD or exact SVD')
parser.add_argument('--galore_svd_oversampling', type=int, default=2,
                    help='Extra randomized SVD directions beyond --r')
parser.add_argument('--galore_svd_niter', type=int, default=2,
                    help='Power iterations for local randomized SVD')
parser.add_argument('--galore_basis_dir', type=str, default='',
                    help='Optional directory for per-round FedGalore basis snapshots (Figure 1c)')
parser.add_argument('--fedlore_scope', choices=('targets', 'all', 'full'), default='targets',
                    help='FedLore: full attention target matrices plus head, or all parameters')
parser.add_argument('--fedlore_scale', type=float, default=1.0,
                    help='FedLore projected update multiplier (paper alpha)')
parser.add_argument('--fedlore_head_lr_mult', type=float, default=1.0)
parser.add_argument('--fedlore_grad_clip', type=float, default=0.0,
                    help='FedLore gradient clipping; 0 follows Algorithm 1 without clipping')
parser.add_argument('--fedlore_svd_method', choices=('full', 'lowrank'), default='full',
                    help='FedLore candidate and server SVD; full is exact')
parser.add_argument('--flora_ranks', type=str, default='',
                    help='Optional heterogeneous ranks, e.g. 4,8,16; defaults to fixed --r')
args = parser.parse_args()
# Accept the short name used by existing commands and normalize it to the
# torchvision dataset name used throughout the training pipeline.
if args.data_name.lower() == 'food':
    args.data_name = 'Food101'
if args.fedlore_scope == 'full':
    args.fedlore_scope = 'all'
if args.galore_svd_oversampling < 0 or args.galore_svd_niter < 0:
    parser.error('GaLore SVD oversampling and niter must be nonnegative')


def make_local_optimizer(parameters, lr, weight_decay=0.0, momentum=0.0):
    """Build the selected SGD or AdamW optimizer for LoRA clients."""
    parameters = list(parameters)
    if not parameters:
        raise ValueError('no trainable parameters available for local optimizer')
    if args.optimizer == 'SGD':
        return torch.optim.SGD(parameters, lr=lr, momentum=momentum,
                               weight_decay=weight_decay)
    return torch.optim.AdamW(parameters, lr=lr, weight_decay=weight_decay)

ALLOWED_ALGORITHMS = {
    'FedIT', 'FFA_LoRA', 'FLORA', 'FlexLoRA', 'LORA_FAIR', 'RoLoRA',
    'FRLoRA', 'Fedfull', 'FedLore', 'FedGalore', 'Local_GaLore',
}
_canonical = {name.lower().replace('-', '').replace('_', ''): name
              for name in ALLOWED_ALGORITHMS}
args.alg = _canonical.get(args.alg.lower().replace('-', '').replace('_', ''), args.alg)
if args.alg not in ALLOWED_ALGORITHMS:
    parser.error('Unsupported algorithm: ' + args.alg + '. Supported: ' + ', '.join(sorted(ALLOWED_ALGORITHMS)))
if args.alg == 'FedLore':
    import sys
    import math
    if args.lora and any(arg == '--lora' or arg.startswith('--lora=') for arg in sys.argv[1:]):
        parser.error('FedLore optimizes full matrices; use --lora 0')
    args.lora = 0
    if args.weight_decay != 0:
        parser.error('FedLore Algorithm 1 requires --weight_decay 0')
    if (not math.isfinite(args.fedlore_scale) or args.fedlore_scale <= 0 or
            not math.isfinite(args.fedlore_head_lr_mult) or args.fedlore_head_lr_mult <= 0 or
            not math.isfinite(args.fedlore_grad_clip) or args.fedlore_grad_clip < 0):
        parser.error('Invalid FedLore scale, head learning rate multiplier or gradient clipping')
    if args.fedlore_scope == 'targets' and args.CNN in {'resnet10', 'resnet18'}:
        parser.error('FedLore attention targets are absent in ResNet; use --fedlore_scope all')
try:
    args.flora_ranks = [int(x) for x in args.flora_ranks.split(',')] if args.flora_ranks else [args.r]
    if min(args.flora_ranks) < 1:
        raise ValueError()
except ValueError:
    parser.error('--flora_ranks requires positive comma-separated ranks')
# Select an architecture-compatible default checkpoint when --weights was omitted
# or still has the historical Swin-Tiny default.
if args.weights == './swin_tiny_patch4_window7_224.pth':
    default_weights = {
        'VIT-B': './weights/vit_base_patch16_224_in21k.pth',
        'VIT-L': './jx_vit_large_patch16_224_in21k-606da67d.pth',
        'swin_tiny': './swin_tiny_patch4_window7_224.pth',
        'swin_small': './swin_small_patch4_window7_224.pth',
        'swin_base': './swin_base_patch4_window7_224_22k.pth',
        'swin_large': './swin_large_patch4_window7_224_22k.pth',
    }
    args.weights = default_weights.get(args.CNN, '')

_PRETRAINED_URLS = {
    'vit_base_patch16_224_in21k.pth':
        'https://hf-mirror.com/timm/vit_base_patch16_224.augreg_in21k/resolve/main/pytorch_model.bin',
    'vit_large_patch16_224_in21k.pth':
        'https://huggingface.co/timm/vit_large_patch16_224.augreg_in21k/resolve/main/pytorch_model.bin',
    'jx_vit_large_patch16_224_in21k-606da67d.pth':
        'https://storage.googleapis.com/deepmind-research/vision_transformer/converted-jax/ViT-L_16.npz',
    'swin_tiny_patch4_window7_224.pth':
        'https://github.com/SwinTransformer/storage/releases/download/v1.0.0/swin_tiny_patch4_window7_224.pth',
    'swin_small_patch4_window7_224.pth':
        'https://github.com/SwinTransformer/storage/releases/download/v1.0.0/swin_small_patch4_window7_224.pth',
    'swin_base_patch4_window7_224_22k.pth':
        'https://github.com/SwinTransformer/storage/releases/download/v1.0.0/swin_base_patch4_window7_224_22k.pth',
    'swin_large_patch4_window7_224_22k.pth':
        'https://github.com/SwinTransformer/storage/releases/download/v1.0.0/swin_large_patch4_window7_224_22k.pth',
}


def ensure_pretrained_weights(path):
    """Return a local checkpoint, downloading known backbones on demand."""
    if not path:
        return path
    path = os.path.expanduser(path)
    if os.path.isfile(path):
        return path
    filename = os.path.basename(path)
    # Only ViT-B is enabled for automatic download at present.  Other
    # backbones remain opt-in through an explicitly supplied local checkpoint.
    url = _PRETRAINED_URLS.get(filename) if filename == 'vit_base_patch16_224_in21k.pth' else None
    if url is None:
        raise FileNotFoundError(
            f"Pretrained checkpoint '{path}' is missing and has no configured URL. "
            "Pass --weights with a local checkpoint."
        )
    os.makedirs(os.path.dirname(os.path.abspath(path)) or '.', exist_ok=True)
    print(f'Downloading pretrained weights to {path} ...', flush=True)
    try:
        # HuggingFace mirrors commonly answer with HTTP 308 before the final
        # object URL; requests follows that redirect reliably.
        import requests
        response = requests.get(url, stream=True, allow_redirects=True, timeout=60,
                                headers={'User-Agent': 'FedLore/1.0'})
        response.raise_for_status()
        with open(path, 'wb') as stream:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    stream.write(chunk)
    except Exception as exc:
        try:
            if os.path.exists(path):
                os.remove(path)
        except OSError:
            pass
        raise RuntimeError(f'Failed to download pretrained weights from {url}: {exc}') from exc
    return path
try:
    require_implemented(args.alg)
except NotImplementedError as exc:
    parser.error(str(exc))
if not np.isfinite(args.weight_decay) or args.weight_decay < 0:
    parser.error('--weight_decay must be finite and nonnegative')
if args.lora not in (0, 1):
    parser.error('--lora must be 0 or 1')
if min(args.num_workers, args.K, args.E, args.batch_size, args.p, args.cpus_per_actor, args.epoch, args.preprint, args.r) < 1 or not 0 < args.selection <= 1 or args.lr <= 0:
    parser.error('invalid client count, steps, resources, selection or learning rate')
if args.num_gpus_per < 0 or args.actor_pool_size < 0:
    parser.error('resource counts must be nonnegative')
if args.alg in {'Fedfull', 'FedLore', 'Local_GaLore'} and args.lora:
    parser.error('full-model/projected optimizers require --lora 0')
if args.alg in {'FLORA', 'FedIT', 'FFA_LoRA', 'RoLoRA', 'FRLoRA', 'FlexLoRA', 'LORA_FAIR'} and not args.lora:
    parser.error('selected adapter algorithm requires --lora 1')
import importlib.util
optional_modules = {'FRLoRA': 'lora.fr_lora', 'LORA_FAIR': 'lora.lora_fair', 'FedGalore': 'galore_torch',
                    'Local_GaLore': 'galore_torch'}
if args.alg in optional_modules and importlib.util.find_spec(optional_modules[args.alg]) is None:
    parser.error(f'{args.alg} requires missing module {optional_modules[args.alg]}')
if args.alg in {'FedGalore', 'Local_GaLore'}:
    try:
        import galore_torch  # noqa: F401
    except ModuleNotFoundError as exc:
        if exc.name == 'bitsandbytes':
            parser.error('FedGalore local package imports optional bitsandbytes. Sync the updated galore_torch/__init__.py; regular GaLoreAdamW does not require bitsandbytes.')
        parser.error(f'FedGalore dependency is missing: {exc.name}; install the missing package before running.')
for folder in ('log', 'plot', 'checkpoint'):
    os.makedirs(folder, exist_ok=True)
gpu_idx = args.gpu
print('gpu_idx', gpu_idx)
os.environ["CUDA_VISIBLE_DEVICES"] = gpu_idx
print(torch.cuda.is_available())
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(device)
num_gpus_per = args.num_gpus_per if torch.cuda.is_available() else 0  # num_gpus_per = 0.16
num_gpus = len(gpu_idx.split(','))
data_name = args.data_name
CNN = args.CNN
if CNN not in {'VIT-B', 'VIT-L', 'swin_tiny', 'swin_small', 'swin_base', 'swin_large', 'resnet10', 'resnet18'}:
    parser.error('Unsupported CNN in this entry point (DeiTTiny dependency/factories are absent)')
if args.lora and CNN not in {'VIT-B', 'VIT-L', 'swin_tiny', 'swin_small', 'swin_base', 'swin_large'}:
    parser.error('This script has no matching LoRA target_modules for the selected CNN; use --lora 0')

lora_config = LoraConfig(
    r=max(args.flora_ranks) if args.alg == 'FlexLoRA' else args.r,  # 低秩矩阵的秩，通常在 4 到 64 之间[^18^]
    lora_alpha=2 * (max(args.flora_ranks) if args.alg == 'FlexLoRA' else args.r),  # 缩放参数，通常为 r 的 2 到 32 倍[^18^]
    lora_dropout=0.05,  # Dropout 比率，防止过拟合[^18^]
    bias="none",  # 不训练偏置项[^18^]
    task_type=None,  # 任务类型，根据具体任务选择[^18^]
    target_modules=['attn.qkv', 'attn.proj']  # 目标模块，根据模型结构指定[^18^]
)


if CNN in ['VIT-B', 'swin_tiny', 'swin_large', 'VIT-L', 'swin_small', 'swin_base', 'resnet18pre', 'resnet50pre',
           'resnet101pre'] :
    transform_train = transforms.Compose([
        transforms.Resize((224, 224)),  # 将图像大小调整为 ResNet-18 输入的大小
        transforms.ToTensor(),  # 转换为 Tensor
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])  # 标准化
    ])
    if data_name == 'imagenet':
        transform_train = transforms.Compose([
            transforms.Resize((224, 224)),  # 将图像大小调整为 ResNet-18 输入的大小
            transforms.ToTensor(),  # 转换为 Tensor
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])  # 标准化
        ])
    if data_name == 'CIFAR100' or data_name == 'CIFAR10':
        transform_train = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
else:
    transform_train = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))]
    )
    transform_test = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
    ])
    if data_name == 'CIFAR10' or data_name == 'CIFAR100':
        transform_train = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))]
        )
        transform_test = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
        ])
    if data_name == 'imagenet':
        transform_train = transforms.Compose([
            transforms.RandomCrop(64, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize((0.4802, 0.4481, 0.3975), (0.2302, 0.2265, 0.2262)),
        ])
        transform_test = transforms.Compose([
            transforms.RandomCrop(64, padding=4),
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
        ])

import dataset as local_datasets

if data_name == 'CIFAR10':
    train_dataset = datasets.CIFAR10(
        "./data",
        train=True,
        download=False,
        transform=transform_train)

elif data_name == 'CIFAR100':
    train_dataset = datasets.cifar.CIFAR100(
        "./data",
        train=True,
        download=True,
        transform=transform_train
    )

elif data_name == 'Caltech256':
    from torchvision.datasets import Caltech256
    full_dataset = Caltech256(
        root="./data",
        #download=True,
        transform=transform_train
    )

    n = len(full_dataset)
    print(n)
    train_size = int(0.8 * n)
    val_size = int(0.1 * n)
    test_size = n - train_size - val_size

    generator = torch.Generator().manual_seed(42)
    train_dataset, val_dataset, test_dataset = random_split(
        full_dataset,
        [train_size, val_size, test_size],
        generator=generator
    )

# Unified dataset factory.  It supersedes the legacy three-dataset branches
# above while preserving their command-line behavior.
from lora.fedlora_data import build_datasets, labels_of
from fixed_class_partition import fixed_class_partition
from lora.partition_cache import load_partition_cache, save_partition_cache
if CNN in {'VIT-B', 'VIT-L', 'swin_tiny', 'swin_small', 'swin_base', 'swin_large'}:
    transform_train = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])
    transform_test = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])
else:
    transform_test = transforms.Compose([transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))])
train_dataset, test_dataset, MODEL_NUM_CLASSES = build_datasets(
    data_name, args.datapath, transform_train, transform_test,
    args.domainnet_domain, args.officehome_domain, args.seed)
_partition_labels = labels_of(train_dataset)




if args.partition_mode != 'fixed_classes' and args.alpha_value == 1:
    generator = torch.Generator().manual_seed(42)
    total_size = len(train_dataset)
    print(total_size)
    subset_size = total_size // args.num_workers
    remainder = total_size % args.num_workers  # 计算剩余的样本数
    # 创建分割大小列表
    split_sizes = [subset_size] * (args.num_workers-1)+ [subset_size + remainder]
    subsets = random_split(train_dataset, split_sizes, generator=generator)

    def get_data_loader(pid, data_idx, batch_size, data_name):
        """Safely downloads data. Returns training/validation set dataloader. 使用到了外部的数据"""
        sample_chosed = data_idx[pid]
        train_sampler = SubsetRandomSampler(sample_chosed)
        train_loader = DataLoader(subsets[pid], batch_size=args.batch_size, shuffle=True)
        return train_loader

if args.partition_mode == 'fixed_classes' or args.alpha_value != 1:
    seed=42
    def get_data_loader(pid, data_idx, batch_size, data_name):
        """Safely downloads data. Returns training/validation set dataloader. 使用到了外部的数据"""
        sample_chosed = data_idx[pid]
        train_sampler = SubsetRandomSampler(sample_chosed)
        train_loader = torch.utils.data.DataLoader(
            train_dataset,
            batch_size=batch_size,
            sampler=train_sampler, num_workers=0, generator=torch.Generator().manual_seed(seed))
        return train_loader




def get_data_loader_test(data_name, *, full_test=False):
    """Safely downloads data. Returns training/validation set dataloader."""
    dataset = test_dataset
    sample_limit = args.test_eval_samples
    if sample_limit is None:
        sample_limit = 10000 if data_name == 'DomainNet' else 0
    if not full_test and 0 < sample_limit < len(dataset):
        if data_name == 'DomainNet':
            # Split files are ordered by class; a prefix would bias evaluation.
            indices = np.random.default_rng(args.seed).choice(
                len(dataset), size=sample_limit, replace=False)
            dataset = Subset(dataset, np.sort(indices).tolist())
        else:
            dataset = Subset(dataset, range(sample_limit))
    test_loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=args.eval_batch_size,
        shuffle=False,
        num_workers=args.loader_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=args.loader_workers > 0)
    return test_loader



def get_data_loader_train(data_name):
    """Safely downloads data. Returns training/validation set dataloader."""
    # Do not take a prefix: Food101 stores samples grouped by class, so the
    # first 1000 examples would contain only a few classes and give a
    # misleading training-accuracy curve.  Use a fixed, representative
    # subset instead.
    sample_count = min(1000, len(train_dataset))
    sample_indices = np.random.default_rng(args.seed).choice(
        len(train_dataset), size=sample_count, replace=False)
    dataset = Subset(train_dataset, np.sort(sample_indices).tolist())
    train_loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=args.eval_batch_size,
        shuffle=False,
        num_workers=args.loader_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=args.loader_workers > 0)
    return train_loader



def evaluate(model, test_loader, train_loader):
    """Return test accuracy plus train/test losses and train accuracy."""
    model.to(device)
    criterion = nn.CrossEntropyLoss()
    model.eval()
    correct = 0
    total = 0
    test_loss = 0
    train_loss = 0
    train_correct = 0
    train_total = 0
    with torch.no_grad():
        for batch_idx, (data, target) in enumerate(test_loader):
            data = data.to(device)
            target = target.to(device)
            outputs = model(data)
            _, predicted = torch.max(outputs.data, 1)
            total += target.size(0)
            correct += (predicted == target).sum().item()
            test_loss += criterion(outputs, target)

        for batch_idx, (data, target) in enumerate(train_loader):
            data_train = data.to(device)
            target_train = target.to(device)
            outputs_train = model(data_train)
            _, predicted_train = torch.max(outputs_train.data, 1)
            train_total += target_train.size(0)
            train_correct += (predicted_train == target_train).sum().item()
            train_loss += criterion(outputs_train, target_train)
    model.to('cpu')
    torch.cuda.empty_cache()
    return (100. * correct / total, test_loss / len(test_loader),
            train_loss / len(train_loader), 100. * train_correct / train_total)

if CNN in {'swin_tiny', 'swin_small', 'swin_large'}:
    _swin_factory = {'swin_tiny': swin_tiny, 'swin_small': swin_small, 'swin_large': swin_large}[CNN]
    def ConvNet():
        return _swin_factory(num_classes=10)
    def ConvNet100():
        return _swin_factory(num_classes=100)
    def ConvNet200(num_classes=200):
        return _swin_factory(num_classes=num_classes)

if CNN == 'swin_base':
    def ConvNet():
        return swin_base(num_classes=10)
    def ConvNet100():
        return swin_base(num_classes=100)
    def ConvNet200(num_classes=200):
        return swin_base(num_classes=num_classes)

if CNN == 'VIT-B':
    def ConvNet():
        return vit_B(num_classes=10)
    def ConvNet100():
        return vit_B(num_classes=100)
    def ConvNet200(num_classes=200):
        return vit_B(num_classes=num_classes)

if CNN == 'VIT-L':
    def ConvNet():
        return vit_L(num_classes=10)
    def ConvNet100():
        return vit_L(num_classes=100)
    def ConvNet200(num_classes=200):
        return vit_L(num_classes=num_classes)

if CNN == 'resnet10':
    if args.normalization == 'BN':
        def ConvNet(num_classes=10):
            return ResNet10BN(num_classes=10)
        def ConvNet100(num_classes=100):
            return ResNet10BN(num_classes=100)
        def ConvNet200(num_classes=200):
            return ResNet10BN(num_classes=200)
    if args.normalization == 'GN':
        def ConvNet(num_classes=10):
            return ResNet10(num_classes=10)
        def ConvNet100(num_classes=100):
            return ResNet10(num_classes=100)
        def ConvNet200(num_classes=200):
            return ResNet10(num_classes=200)


if CNN == 'resnet18':
    if args.normalization == 'BN':
        def ConvNet(num_classes=10, l2_norm=False):
            return ResNet18BN(num_classes=10)
        def ConvNet100(num_classes=100, l2_norm=False):
            return ResNet18BN(num_classes=100)
        def ConvNet200(num_classes=200, l2_norm=False):
            return ResNet18BN(num_classes=200)
    if args.normalization == 'GN':
        def ConvNet(num_classes=10):
            return ResNet18(num_classes=10)
        def ConvNet100(num_classes=100):
            return ResNet18(num_classes=100)
        def ConvNet200(num_classes=200):
            return ResNet18(num_classes=200)


import torch

import math
import torch
from torch import nn


@ray.remote(num_cpus=args.cpus_per_actor, num_gpus=num_gpus_per)
class DataWorker(object):
    def __init__(self, pid, data_idx, num_workers, lr, batch_size, alg, data_name, selection, T_part, training_dataset):
        global device
        device = torch.device('cuda:0' if ray.get_gpu_ids() and torch.cuda.is_available() else 'cpu')
        torch.set_num_threads(args.cpus_per_actor)
        self.alg = alg
        if data_name in {'Food101', 'imagenet', 'Tiny-ImageNet', 'tiny-imagenet', 'imagenet-a', 'imagenet-r',
                         'cub', 'CUB', 'CUB200', 'CUB_200_2011', 'CUB-200-2011', 'DomainNet', 'OfficeHome'}:
            self.model = ConvNet200(num_classes=MODEL_NUM_CLASSES).to(device)
        if data_name == 'CIFAR10':
            self.model = ConvNet().to(device)
        elif data_name == 'CIFAR100':
            self.model = ConvNet100().to(device)
        if args.lora == 1 and args.alg!="FLORA":
            self.model = get_peft_model(self.model, lora_config)
        self.pid = pid
        self.num_workers = num_workers
        self.data_iterator = None
        self.batch_size = batch_size
        self.criterion = nn.CrossEntropyLoss()
        self.loss = 0
        self.lr_decay = args.lr_decay
        self.alg = alg
        self.data_idx = data_idx
        self.training_dataset = training_dataset
        self.pre_ps_weight = None
        self.pre_loc_weight = None
        self.flag = False
        self.ci = None
        self.selection = selection
        self.T_part = T_part
        self.Li = None
        self.hi = None
        self.R=1
        self.alpha = args.alpha
        self.gamma = args.gamma
        self.shared_projector_bank = None
        # Fixed per-client upload projections.  These are initialized once per
        # parameter and reused across all rounds; they are never SVD-derived.
        self.fedgalore_fixed_bases = {}
        self.fedit_base_initialized = False
        self.flex_rank = lora_config.r if args.alg == 'FlexLoRA' else None

    def data_id_loader(self, index):
        '''
        在每轮的开始，该工人装载数据集，以充当被激活的第index个客户端
        '''
        dataset = self.training_dataset
        if args.partition_mode != 'fixed_classes' and args.alpha_value == 1:
            dataset = dataset[index]
            self.data_iterator = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)
        else:
            self.data_iterator = DataLoader(dataset, batch_size=self.batch_size,
                sampler=SubsetRandomSampler(self.data_idx[index]), num_workers=0)
        if len(self.data_iterator) == 0:
            raise ValueError(f'Client {index} has no batches')

    def get_train_loss(self):
        return self.loss

    def _set_lora_trainable(self):
        return set_trainable(self.model, lora=bool(args.lora),
                             freeze_a=self.alg == 'FFA_LoRA')

    def ca_statistics(self, weights, dataset, indices):
        from lora.classifier_alignment import collect_statistics
        self.model.load_state_dict(weights, strict=True)
        loader = DataLoader(Subset(dataset, indices), batch_size=args.eval_batch_size,
                            shuffle=False, num_workers=0)
        return collect_statistics(self.model, loader, device)

    def _load_round_weights(self, weights):
        if self.alg in PARTIAL_DOWNLINK_ALGORITHMS:
            load_round_state(self.model, weights, self.fedit_base_initialized)
            self.fedit_base_initialized = True
        else:
            self.model.load_state_dict(weights, strict=True)

    def update_FedIT(self, weights, E, index, lr, freeze_a=False):
        self.model.train()
        self._load_round_weights(weights)
        self.data_id_loader(index)
        self.model.to(device)
        # FRLoRA reinitializes both SVD-derived factors at the start of each
        # local round and optimizes both A and B, as in Algorithm 1.
        trainable = set_trainable(self.model, lora=bool(args.lora), freeze_a=freeze_a)
        if self.alg in {'FRLoRA', 'FedIT'}:
            decay = args.weight_decay
        elif self.alg == 'FlexLoRA':
            decay = 0.0
        else:
            decay = 0.0
        self.optimizer = make_local_optimizer(trainable, lr, weight_decay=decay)
        protection = None
        step = 0
        loss_total = torch.zeros((), device=device)
        regularization_total = torch.zeros(2, device=device)
        try:
            for e in range(E):
                if step >= args.K:
                    break
                for batch_idx, (data, target) in enumerate(self.data_iterator):
                    if step >= args.K:
                        break
                    step += 1
                    data = data.to(device)
                    target = target.to(device)
                    self.optimizer.zero_grad(set_to_none=True)
                    output = self.model(data)
                    loss = self.criterion(output, target.long())
                    if protection is not None:
                        cc_loss, pd_loss = protection.losses(data, target)
                        loss = loss + args.cc_weight * cc_loss + args.pd_weight * pd_loss
                        regularization_total += torch.stack((cc_loss.detach(), pd_loss.detach()))
                    loss_total += loss.detach()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(trainable, max_norm=10)
                    self.optimizer.step()
                    if step >= args.K:
                        break
        finally:
            if protection is not None:
                protection.close()
        self.loss = (loss_total / args.K).item()
        if self.alg == 'FedIT' and (args.CC or args.PD):
            cc_mean, pd_mean = (regularization_total / max(step, 1)).tolist()
            print(f'[{self.alg} CC/PD] client={index} steps={step} CC={cc_mean:.5f} PD={pd_mean:.5f}', flush=True)
        delta_w = trainable_state(self.model)
        if index % 10 == 0:
            print('loss:', self.loss)
        # FRLoRA also uses the persistent FedIT-style client model.  Moving a
        # ViT-B to CPU after every round causes a full-model PCIe transfer and
        # makes the next round reload it; keep it resident when requested.
        if self.alg not in {'FedIT', 'FRLoRA'} or not args.keep_client_cuda_memory:
            self.model.to('cpu')
            torch.cuda.empty_cache()
        return delta_w

    def update_FedLORA(self, weights, E, index, lr):
        self.model.train()
        self.model.load_state_dict(weights)
        self.data_id_loader(index)
        self.model.to(device)
        for name, param in self.model.named_parameters():
            if is_head(name):
                param.requires_grad = True
        params = [p for p in self.model.parameters() if p.requires_grad]
        self.optimizer = make_local_optimizer(params, lr, weight_decay=0.0)
        step = 0  # 新增步数计数
        self.loss =0
        for e in range(E):
            if step >= args.K:
                break
            for batch_idx, (data, target) in enumerate(self.data_iterator):
                if step >= args.K:
                    break
                step += 1  # 步数+1
                data = data.to(device)
                target = target.to(device)
                self.model.zero_grad()
                output = self.model(data)
                loss = self.criterion(output, target.long())
                self.loss += loss.item() / args.K
                loss.backward()
                torch.nn.utils.clip_grad_norm_(parameters=self.model.parameters(), max_norm=10)
                self.optimizer.step()
                self.optimizer.zero_grad()
                if step >= args.K:
                    break
        if args.lora == 1:
            delta_w = {k: v.cpu() for k, v in self.model.state_dict().items() if 'lora' in k or is_head(k)}
            for k, v in self.model.state_dict().items():
                if 'lora' in k or is_head(k):
                    delta_w[k] = v.cpu() - weights[k].cpu()
        else:
            delta_w = {k: v.cpu() for k, v in self.model.state_dict().items()}
            for k, v in self.model.state_dict().items():
                delta_w[k] = v.cpu() - weights[k].cpu()
        if index % 10 == 0:
            print('loss:', self.loss)
        # 6. 模型迁回 CPU，清显存（如果后面这一段时间不用它算梯度的话）
        self.model.to("cpu")
        torch.cuda.empty_cache()
        return delta_w

    def sync_FedLore(self, state, bases, increment, round_idx):
        from lora.fedlore import FedLoreCache
        if not hasattr(self, 'fedlore_cache'):
            self.fedlore_cache = FedLoreCache()
        self.fedlore_cache.synchronize(state, bases, increment, round_idx)
        return self.fedlore_cache.round_idx

    def update_FedLore(self, weights, E, index, lr):
        from lora.fedlore import train_client
        if not hasattr(self, 'fedlore_cache') or self.fedlore_cache.round_idx != self.R - 1:
            raise RuntimeError('FedLore actor cache is not synchronized for this round')
        self.data_id_loader(index)
        payload, self.loss, _ = train_client(
            self.model, self.fedlore_cache.state, self.data_iterator, self.criterion,
            self.fedlore_cache.bases, device=device, epochs=E, steps=args.K, lr=lr,
            optimizer=args.optimizer, scale=args.fedlore_scale,
            head_lr_mult=args.fedlore_head_lr_mult, grad_clip=args.fedlore_grad_clip,
            scope=args.fedlore_scope, svd_method=args.fedlore_svd_method,
            svd_oversampling=args.galore_svd_oversampling, svd_niter=args.galore_svd_niter)
        self.model.to('cpu')
        torch.cuda.empty_cache()
        return payload

    def update_Fedgalore(self, weights, E, index, lr, shared_basis=None):
        self.model.train()
        self.model.load_state_dict(weights)
        self.data_id_loader(index)
        self.model.to(device)
        # Deliberately disable cross-client shared upload bases.  The actor
        # computes a fresh local gradient-derived projection each call.
        shared_basis = None
        if args.lora:
            set_trainable(self.model, lora=True)
        if not args.lora:
            # Fair full-matrix counterpart of LoRA: train the same target
            # layer locations as the adapter configuration, plus the head.
            # The matrices remain full rank; all other backbone parameters
            # (LayerNorm, bias, embeddings, and untargeted MLP layers) stay
            # frozen.
            for name, parameter in self.model.named_parameters():
                lower = name.lower()
                enabled = (
                    (parameter.ndim == 2 and lower.endswith('.weight') and
                     lower.rsplit('.', 1)[0].endswith(('attn.qkv', 'attn.proj'))) or
                    is_head(name)
                )
                parameter.requires_grad_(enabled)
        from galore_torch import GaLoreAdamW, GaLoreSGD
        head_params = []
        galore_params = []
        other_params = []
        for name, p in self.model.named_parameters():
            if not p.requires_grad:
                continue
            name_lower = name.lower()
            # 1) 分类头参数
            if is_head(name):
                head_params.append(p)
            # 2) 其余二维参数 -> GaLore
            elif p.ndim == 2:
                galore_params.append(p)
            # 3) 其他参数
            else:
                other_params.append(p)
        param_groups = []
        if len(head_params) > 0:
            param_groups.append({'params': head_params,'lr': lr * 0.5})
        if len(galore_params) > 0:
            # Upstream std: right projection for m >= n, left otherwise.
            # Keep the basis fixed for this client's K local steps so the
            # complete update remains representable by two upload factors.
            param_groups.append({'params': galore_params,'rank': args.r,'update_proj_gap': args.K+10, 'scale': 1,
                'proj_type': 'std', 'lr': lr,
                'svd_method': args.galore_svd_method,
                'svd_oversampling': args.galore_svd_oversampling,
                'svd_niter': args.galore_svd_niter})
        if len(other_params) > 0:
            param_groups.append({'params': other_params,'lr': lr / 10 })
        optimizer_class = GaLoreSGD if args.optimizer == 'SGD' else GaLoreAdamW
        self.optimizer = optimizer_class(param_groups, weight_decay=0)
        parameter_names = {id(p): name for name, p in self.model.named_parameters()}
        step = 0  # 新增步数计数
        self.loss =0
        for e in range(E):
            if step >= args.K:
                break
            for batch_idx, (data, target) in enumerate(self.data_iterator):
                if step >= args.K:
                    break
                step += 1  # 步数+1
                data = data.to(device)
                target = target.to(device)
                self.optimizer.zero_grad()
                output = self.model(data)
                loss = self.criterion(output, target.long())
                self.loss += loss.item() / args.K
                loss.backward()
                torch.nn.utils.clip_grad_norm_(parameters=self.model.parameters(), max_norm=10)
                self.optimizer.step()
                if step >= args.K:
                    break
        # Reuse the optimizer's fixed basis for communication, respecting
        # the left/right orientation chosen by std.
        local_bases = {}
        for parameter in galore_params:
            parameter_name = parameter_names.get(id(parameter)) if 'parameter_names' in locals() else None
            projector = self.optimizer.state.get(parameter, {}).get('projector')
            basis = getattr(projector, 'ortho_matrix', None)
            if parameter_name is not None and basis is not None:
                local_bases[parameter_name] = basis.detach()
        # Upload updates using the local GaLore projector as one factor and a
        # projected coordinate/update factor as the other.  No extra SVD is
        # performed for communication; non-matrix tensors stay dense.
        delta_w = {}
        galore_names = {parameter_names[id(p)] for p in galore_params}
        # Match FedIT's LoRA communication scope exactly: adapters and the
        # classifier/head are the only state entries sent to the server.
        fedit_names = {
            name for name in self.model.state_dict()
            if 'lora_' in name or is_head(name)
        }
        trainable_names = {name for name, p in self.model.named_parameters() if p.requires_grad}
        upload_names = fedit_names if args.lora else trainable_names
        for k, value in self.model.state_dict().items():
            if k not in upload_names:
                continue
            delta_device = value.detach() - weights[k].detach().to(device=value.device)
            if args.galore_compress and k in galore_names and delta_device.ndim == 2:
                rank = min(int(args.r), delta_device.shape[0], delta_device.shape[1])
                if rank > 0:
                    # Wire keys P/Z denote the ordered reconstruction
                    # factors P @ Z.  For right projection the basis is Z;
                    # for left projection it is P.  No upload SVD is needed.
                    basis = local_bases.get(k)
                    if basis is None:
                        raise RuntimeError(f'GaLore projector basis missing for {k}')
                    basis = basis.to(device=value.device, dtype=torch.float32)
                    delta_float = delta_device.float()
                    if delta_float.shape[0] >= delta_float.shape[1]:
                        # Basis B: (r, n); delta W = (delta W B^T) B.
                        left_factor = delta_float @ basis.T
                        right_factor = basis
                    else:
                        # Basis A: (m, r); delta W = A (A^T delta W).
                        left_factor = basis
                        right_factor = basis.T @ delta_float
                    delta_w[f'__fedgalore__{k}::P'] = left_factor.cpu()
                    delta_w[f'__fedgalore__{k}::Z'] = right_factor.cpu()
                    continue
            delta_w[k] = delta_device.cpu()
        # 6. 模型迁回 CPU，清显存（如果后面这一段时间不用它算梯度的话）
        self.model.to("cpu")
        torch.cuda.empty_cache()
        return delta_w


    def update_FLORA(self, weights, E, index, lr):
        if data_name == 'CIFAR10':
            backbone = ConvNet()
        elif data_name == 'CIFAR100':
            backbone = ConvNet100()
        else:
            backbone = ConvNet200(num_classes=MODEL_NUM_CLASSES)
        backbone.load_state_dict(weights)
        config = deepcopy(lora_config)
        config.r = args.flora_ranks[index % len(args.flora_ranks)]
        config.lora_alpha = 2 * config.r
        self.model = get_peft_model(backbone, config).to(device)
        self.model.train()
        self.data_id_loader(index)
        trainable = self._set_lora_trainable()
        self.optimizer = make_local_optimizer(trainable, lr, weight_decay=0.0)
        step = 0  # 新增步数计数
        self.loss =0
        for e in range(E):
            if step >= args.K:
                break
            for batch_idx, (data, target) in enumerate(self.data_iterator):
                if step >= args.K:
                    break
                step += 1  # 步数+1
                data = data.to(device)
                target = target.to(device)
                self.model.zero_grad()
                output = self.model(data)
                loss = self.criterion(output, target.long())
                self.loss += loss.item()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(parameters=self.model.parameters(), max_norm=10)
                self.optimizer.step()
                if step >= args.K:
                    break
        self.loss /= max(step, 1)
        delta_w = trainable_state(self.model)
        self.model.to("cpu")
        torch.cuda.empty_cache()
        return delta_w

    def update_FlexLoRA(self, weights, E, index, lr):
        from lora.flex_lora import client_rank_state
        rank = args.flora_ranks[index % len(args.flora_ranks)]
        if not hasattr(self, 'flex_frozen_state'):
            self.flex_frozen_state = cpu_snapshot({k: v for k, v in weights.items()
                if 'lora_' not in k and not is_head(k)})
        if rank != self.flex_rank:
            weights = {**self.flex_frozen_state, **weights}
            self.fedit_base_initialized = False
            if data_name == 'CIFAR10':
                backbone = ConvNet()
            elif data_name == 'CIFAR100':
                backbone = ConvNet100()
            else:
                backbone = ConvNet200(num_classes=MODEL_NUM_CLASSES)
            config = deepcopy(lora_config)
            config.r = rank
            config.lora_alpha = 2 * rank
            self.model = get_peft_model(backbone, config)
            self.flex_rank = rank
        return self.update_FedIT(client_rank_state(weights, rank), E, index, lr)

    def update_FFA_LoRA(self, weights, E, index, lr):
        self.model.train()
        self._load_round_weights(weights)
        self.model.to(device)
        self._set_lora_trainable()
        for name, param in self.model.named_parameters():
            if is_head(name):
                param.requires_grad = True
        self.optimizer = make_local_optimizer(
            filter(lambda p: p.requires_grad, self.model.parameters()), lr, weight_decay=0.0)
        self.data_id_loader(index)
        step = 0  # 新增步数计数
        self.loss =0
        for e in range(E):
            if step >= args.K:
                break
            for batch_idx, (data, target) in enumerate(self.data_iterator):
                if step >= args.K:
                    break
                step += 1  # 步数+1
                data = data.to(device)
                target = target.to(device)
                self.model.zero_grad()
                output = self.model(data)
                loss = self.criterion(output, target.long())
                loss.backward()
                torch.nn.utils.clip_grad_norm_(parameters=self.model.parameters(), max_norm=10)
                self.optimizer.step()
                if step >= args.K:
                    break
        delta_w = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()
                   if 'lora_B' in k or is_head(k)}
        # 6. 模型迁回 CPU，清显存（如果后面这一段时间不用它算梯度的话）
        self.model.to("cpu")
        torch.cuda.empty_cache()
        return delta_w
    def update_RoLoRA(self, weights, E, index, lr):
        self.model.train()
        self._load_round_weights(weights)
        self.model.to(device)
        for name, param in self.model.named_parameters():
            if self.R%2==1:
                if 'lora_A' in name:
                    param.requires_grad = False
                if 'lora_B' in name:
                    param.requires_grad = True
            if self.R%2==0:
                if 'lora_B' in name:
                    param.requires_grad = False
                if 'lora_A' in name:
                    param.requires_grad = True

        for name, param in self.model.named_parameters():
            if is_head(name):
                param.requires_grad = True

        self.optimizer = make_local_optimizer(
            filter(lambda p: p.requires_grad, self.model.parameters()), lr, weight_decay=0.0)
        self.data_id_loader(index)
        step = 0  # 新增步数计数
        self.loss =0
        for e in range(E):
            if step >= args.K:
                break
            for batch_idx, (data, target) in enumerate(self.data_iterator):
                if step >= args.K:
                    break
                step += 1  # 步数+1
                data = data.to(device)
                target = target.to(device)
                self.model.zero_grad()
                output = self.model(data)
                loss = self.criterion(output, target.long())
                loss.backward()
                torch.nn.utils.clip_grad_norm_(parameters=self.model.parameters(), max_norm=10)
                self.optimizer.step()
                if step >= args.K:
                    break
        active = {n for n, p in self.model.named_parameters() if p.requires_grad}
        delta_w = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items() if k in active}
        # 6. 模型迁回 CPU，清显存（如果后面这一段时间不用它算梯度的话）
        self.model.to("cpu")
        torch.cuda.empty_cache()
        return delta_w

    def update_LoRA_FAIR(self, weights, E, index, lr):
        self._load_round_weights(weights)
        self.model.to(device).train()
        self.data_id_loader(index)
        for name, param in self.model.named_parameters():
            param.requires_grad_('lora_' in name or is_head(name))
        optimizer = make_local_optimizer(
            (p for p in self.model.parameters() if p.requires_grad),
            lr, momentum=0.0, weight_decay=0.0)
        steps = 0
        self.loss = 0.0
        for _ in range(E):
            if steps >= args.K:
                break
            for data, target in self.data_iterator:
                if steps >= args.K:
                    break
                optimizer.zero_grad(set_to_none=True)
                loss = self.criterion(self.model(data.to(device)), target.to(device).long())
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 10)
                optimizer.step()
                steps += 1
                self.loss += loss.item()
                if steps >= args.K:
                    break
        if not steps:
            raise ValueError(f'Client {index} has no training batches')
        self.loss /= steps
        result = {k:v.detach().cpu().clone() for k,v in self.model.state_dict().items()
                  if 'lora_' in k or is_head(k)}
        self.model.cpu()
        return result





    def load_dict(self):
        self.func_dict = {
            'FedIT': self.update_FedIT,
            'FFA_LoRA': self.update_FFA_LoRA,
            'FLORA': self.update_FLORA,
            'FlexLoRA': self.update_FlexLoRA,
            'LORA_FAIR': self.update_LoRA_FAIR,
            'RoLoRA': self.update_RoLoRA,
            'FRLoRA': self.update_FRLoRA,
            'Fedfull': self.update_FedLORA,
            'FedLore': self.update_FedLore,
            'FedGalore': self.update_Fedgalore,
            'Local_GaLore': self.update_Fedgalore,
        }

    def update_FRLoRA(self, weights, E, index, lr, fr_init):
        # FRLoRA reinitializes both local factors to the fixed principal-space
        # factors; both A and B are trainable during the local round.
        local_weights = {k: v.detach().cpu().clone() for k, v in weights.items()}
        for k, v in fr_init.items():
            if k in local_weights:
                local_weights[k] = v.detach().cpu().clone()
        return self.update_FedIT(local_weights, E, index, lr, freeze_a=False)


    def update_func(self, alg, weights, E, index, lr, ps_c=None, ci=None, round_idx=0, basis=None):
        self.load_dict()
        self.ci = ci
        self.R = round_idx + 1
        if alg != 'FLORA':
            self.model.to(device).train()
        require_implemented(alg)
        set_trainable(self.model, lora=bool(args.lora))
        if alg not in self.func_dict:
            raise ValueError(f'Unsupported algorithm: {alg}')
        if alg == 'FRLoRA':
            return self.func_dict[alg](weights, E, index, lr, ps_c)
        if alg in {'FedGalore', 'Local_GaLore'}:
            return self.func_dict[alg](weights, E, index, lr, basis)
        return self.func_dict[alg](weights, E, index, lr)

def apply_weights_FLORA(num_workers, weights, model, counts):
    from lora.flora import aggregate_flora
    return aggregate_flora(weights, model, counts, lora_config)




@torch.no_grad()
def apply_weights_avg(num_workers, weights, model, counts=None):
    if not weights:
        raise ValueError('No client parameters')
    counts = [1] * len(weights) if counts is None else counts
    if len(counts) != len(weights) or min(counts) <= 0:
        raise ValueError('Invalid client counts')
    state = cpu_snapshot(model.cpu().state_dict())
    for k in weights[0]:
        if k in state and torch.is_floating_point(state[k]):
            state[k] = sum(w[k].float() * (n / sum(counts)) for w, n in zip(weights, counts)).to(state[k].dtype)
    model.load_state_dict(state)
    return cpu_snapshot(model.state_dict())


@torch.no_grad()
def apply_weights_FedLORA(num_workers, weights, model, counts=None):
    if not weights:
        raise ValueError('No client deltas')
    counts = [1] * len(weights) if counts is None else counts
    if len(counts) != len(weights) or min(counts) <= 0:
        raise ValueError('Invalid client counts')
    state = cpu_snapshot(model.cpu().state_dict())
    for k in weights[0]:
        if k in state and torch.is_floating_point(state[k]):
            delta = sum(w[k].float() * (n / sum(counts)) for w, n in zip(weights, counts))
            state[k] = (state[k].float() + delta).to(state[k].dtype)
    model.load_state_dict(state)
    return cpu_snapshot(model.state_dict())


@torch.no_grad()
def apply_weights_FedGalore(num_workers, weights, model, counts=None):
    """Aggregate dense auxiliary deltas and reconstruct compressed GaLore
    matrix deltas uploaded as ``L @ R`` factors by each client."""
    if not weights:
        raise ValueError('No client deltas')
    counts = [1] * len(weights) if counts is None else counts
    if len(counts) != len(weights) or min(counts) <= 0:
        raise ValueError('Invalid client counts')
    total = sum(counts)
    state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    # Allocate accumulators only for uploaded parameters, rather than the
    # whole frozen ViT backbone.  Decode each P/Z pair directly into its sum.
    keys = set()
    for payload in weights:
        for key in payload:
            if key.startswith('__fedgalore__'):
                keys.add(key[len('__fedgalore__'):].rsplit('::', 1)[0])
            else:
                keys.add(key)
    for k in keys:
        if k not in state or not torch.is_floating_point(state[k]):
            raise ValueError(f'Invalid FedGalore update key: {k}')
        delta = torch.zeros_like(state[k], dtype=torch.float32)
        for payload, count in zip(weights, counts):
            scale = count / total
            if k in payload:
                delta.add_(payload[k].detach().cpu().float(), alpha=scale)
            else:
                pk, zk = f'__fedgalore__{k}::P', f'__fedgalore__{k}::Z'
                if pk not in payload or zk not in payload:
                    raise ValueError(f'Missing FedGalore update factors for {k}')
                p, z = payload[pk].detach().cpu().float(), payload[zk].detach().cpu().float()
                delta.addmm_(p, z, alpha=scale)
        state[k].add_(delta.to(state[k].dtype))
    model.load_state_dict(state, strict=False)
    # Fixed client-local bases are intentionally not returned to other clients.
    return {k: v.cpu() for k, v in model.state_dict().items()}, {}




def set_random_seed(seed=42):
    """
    设置随机种子以确保实验的可重复性。
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
if __name__ == "__main__":
    # 获取args
    #ray.init(ignore_reinit_error=True)
    set_random_seed(seed=42)
    epoch = args.epoch
    num_workers = args.num_workers
    batch_size = args.batch_size
    lr = args.lr
    E = args.E
    lr_decay = args.lr_decay  # for CIFAR10
    alg = args.alg
    data_name = args.data_name
    dataset_run_name = data_name
    if data_name == 'DomainNet':
        dataset_run_name += '-' + args.domainnet_domain
    elif data_name == 'OfficeHome':
        dataset_run_name += '-' + args.officehome_domain
    selection = args.selection
    tau = args.tau
    lr_ps = args.lr_ps
    alpha_value = args.alpha_value
    alpha = args.alpha
    variant_suffix = ''.join('-' + name for name in ('CC', 'PD', 'CA') if getattr(args, name))
    if alg == 'FedIT' and args.weight_decay:
        variant_suffix += f'-wd{args.weight_decay:g}'
    extra_name = args.extname + variant_suffix
    check = args.check
    T_part = args.T_part
    c_dict = {}
    lr_decay = args.lr_decay
    hi_dict = {}
    Li_dict = {}
    import time
    localtime = time.asctime(time.localtime(time.time()))
    checkpoint_path = './checkpoint/ckpt-{}-{}-{}-{}-{}-{}'.format(alg, lr, extra_name, alpha_value, extra_name,
                                                                   localtime)
    c_dict = {}  # state dict
    require_implemented(alg)
    #  配置logger
    import logging
    logger = logging.getLogger(__name__)
    logger.setLevel(level=logging.INFO)
    os.makedirs('./log', exist_ok=True)
    handler = logging.FileHandler("./log/{}-{}-{}-{}-{}-{}-{}.txt"
                                  .format(alg + variant_suffix, dataset_run_name, lr, num_workers, batch_size, E, lr_decay))
    handler.setLevel(logging.INFO)
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    from tensorboard_logging import create_summary_writer
    writer = create_summary_writer(alg)
    if args.CC or args.PD:
        logger.info('MACIL %s CC=%s weight=%s PD=%s weight=%s; frozen global teacher per local update',
                    alg, args.CC, args.cc_weight, args.PD, args.pd_weight)

    nums_cls = 100
    if data_name == 'CIFAR10':
        nums_cls = 10
    if data_name == 'CIFAR100':
        nums_cls = 100
    if data_name == 'Food101':
        nums_cls = 50
    if data_name in {'imagenet', 'Tiny-ImageNet', 'tiny-imagenet'}:
        nums_cls = 200
    if data_name in {'imagenet-a', 'imagenet-r', 'cub', 'CUB', 'CUB200', 'CUB_200_2011'}:
        nums_cls = 200
    if data_name == 'DomainNet':
        nums_cls = 345
    if data_name == 'OfficeHome':
        nums_cls = 65

    nums_sample = 500
    if data_name == 'CIFAR10':
        nums_sample = int(50000 / (args.num_workers))
    if data_name == 'CIFAR100':
        nums_sample = int(50000 / (args.num_workers))
    if data_name == 'imagenet':
        nums_sample = int(100000 / (args.num_workers))


    import pickle
    def _valid_partition_cache(candidate):
        """Reject partitions created for an older dataset/class subset."""
        if candidate is None or len(candidate) != num_workers:
            return False
        dataset_size = len(_partition_labels)
        for client_indices in candidate:
            values = np.asarray(client_indices)
            if (values.ndim != 1 or values.size == 0 or
                    not np.issubdtype(values.dtype, np.integer) or
                    np.any(values < 0) or np.any(values >= dataset_size)):
                return False
        return True

    filename = 'num_workers_{}-alpha_value_{}-data_{}'.format(num_workers, args.alpha_value, dataset_run_name)
    if args.partition_mode == 'fixed_classes':
        if args.classes_per_client and num_workers * args.classes_per_client != nums_cls:
            raise ValueError(f'fixed_classes requires num_workers*classes_per_client == {nums_cls}; '
                             f'got {num_workers}*{args.classes_per_client}')
        filename = os.path.join(args.datapath, 'client_distributions',
                                f'num_workers_{num_workers}-disjoint_classes_{args.classes_per_client}-data_{dataset_run_name}-seed_{args.seed}.pkl')
        data_idx = load_partition_cache(filename, num_workers)
        if not _valid_partition_cache(data_idx):
            if data_idx is not None:
                print(f'Ignoring stale or invalid partition cache: {filename}')
            data_idx = None
        if data_idx is not None:
            print(f'Loaded fixed-class partition: {filename}')
        else:
            data_idx, class_assignment = fixed_class_partition(
                _partition_labels, num_workers, args.classes_per_client,
                num_classes=nums_cls, seed=args.seed)
            save_partition_cache(filename, data_idx)
            print('Fixed client classes:', class_assignment[:min(5, len(class_assignment))])
    elif args.alpha_value == 1:
        data_idx = [list(subset.indices) for subset in subsets]
    else:
        import os
        import pickle
        filename = f'num_workers_{num_workers}-alpha_value_{alpha_value}-data_{dataset_run_name}'
        data_idx = load_partition_cache(filename, num_workers)
        if not _valid_partition_cache(data_idx):
            if data_idx is not None:
                print(f'Ignoring stale or invalid partition cache: {filename}')
            data_idx = None
        if data_idx is not None:
            print(f"加载已有数据索引文件: {filename}")
            std = None  # 若你需要 std，则存成 tuple 后一起加载
        else:
            # 文件不存在，生成并保存
            # 默认使用极速版本（推荐）
            # Optional acceleration/cache flags differ between partitioner versions.
            from dirichlet_data import data_from_dirichlet
            import inspect
            partition_parameters = inspect.signature(data_from_dirichlet).parameters
            partition_kwargs = dict(nums_wk=num_workers, nums_sample=nums_sample)
            for key, value in (('use_cache', False), ('fast_mode', True)):
                parameter = partition_parameters.get(key)
                if parameter is not None and parameter.kind in (
                        inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY):
                    partition_kwargs[key] = value
            data_idx, std = data_from_dirichlet(
                data_name, alpha_value, nums_cls, labels=_partition_labels, seed=args.seed, **partition_kwargs)
            if save_partition_cache(filename, data_idx):
                print(f"生成并保存新数据索引文件: {filename}")
    # logger.info('std:{}'.format(std))
    #ray.init(ignore_reinit_error=True, num_gpus=num_gpus)
    import os
    import ray

    # Keep Ray's UNIX socket path below the 107-byte Linux limit on CPFS.
    base_tmp = os.environ.get('FEDLORA_TMPDIR', '/tmp/fedlora')
    ray_tmp = os.path.join(base_tmp, "ray")
    os.makedirs(ray_tmp, exist_ok=True)
    os.environ["TMPDIR"] = base_tmp

    # Ray agents start with a fresh interpreter and must find this Ray install.
    ray_site_packages = os.path.dirname(os.path.dirname(ray.__file__))
    python_path = os.environ.get("PYTHONPATH", "")
    if ray_site_packages not in python_path.split(os.pathsep):
        os.environ["PYTHONPATH"] = os.pathsep.join(
            part for part in (ray_site_packages, python_path) if part
        )

    ray.init(
        ignore_reinit_error=True,
        num_gpus=num_gpus if torch.cuda.is_available() else 0,
        _temp_dir=ray_tmp,
        include_dashboard=False,
    )
    if data_name in {'Food101', 'imagenet', 'Tiny-ImageNet', 'tiny-imagenet', 'imagenet-a', 'imagenet-r',
                     'cub', 'CUB', 'CUB200', 'CUB_200_2011', 'CUB-200-2011', 'DomainNet', 'OfficeHome'}:
        model = ConvNet200(num_classes=MODEL_NUM_CLASSES).to(device)
    if data_name == 'CIFAR10':
        model = ConvNet().to(device)
    elif data_name == 'CIFAR100':
        model = ConvNet100().to(device)

    epoch_s = 0
    selected_count = max(1, int(num_workers * selection))
    pool_size = actor_pool_size(selected_count, ray.cluster_resources(), args.cpus_per_actor,
                               num_gpus_per, args.actor_pool_size or max(1, math.ceil(selected_count / args.p)))
    dataset_ref = ray.put(subsets if args.partition_mode != 'fixed_classes' and args.alpha_value == 1 else train_dataset)
    indices_ref = ray.put(data_idx)
    workers = [DataWorker.remote(i, indices_ref, num_workers, lr, batch_size, alg,
                                data_name, selection, T_part, dataset_ref) for i in range(pool_size)]
    print(f'Ray actor pool size: {pool_size}')
    logger.info('extra_name:{},alg:{},E:{},data_name:{}, epoch:{}, lr:{},alpha_value:{},alpha:{},CNN:{},gamma:{}'
                .format(extra_name, alg, E, data_name, epoch, lr, alpha_value, alpha, args.CNN, args.gamma))

    test_loader = get_data_loader_test(data_name)
    train_loader = get_data_loader_train(data_name)
    print("@@@@@ Running synchronous parameter server training @@@@@@")

    def _load_vit_checkpoint(target, path):
        checkpoint = torch.load(path, map_location='cpu')
        if not isinstance(checkpoint, dict):
            raise ValueError(f'Checkpoint {path} is not a state dictionary')
        for key in ('model', 'state_dict'):
            if isinstance(checkpoint.get(key), dict):
                checkpoint = checkpoint[key]
        reference = target.state_dict()
        compatible = {}
        skipped = []
        for key, value in checkpoint.items():
            key = key[len('module.'):] if key.startswith('module.') else key
            # Keep task-specific classifier randomly initialized and train it locally.
            if key.startswith(('head.', 'head_dist.', 'classifier.')):
                continue
            if key in reference and hasattr(value, 'shape') and value.shape == reference[key].shape:
                compatible[key] = value
            else:
                skipped.append(key)
        required = [k for k in reference if k.startswith(('blocks.', 'patch_embed.', 'pos_embed', 'cls_token'))]
        missing = [k for k in required if k not in compatible]
        if missing:
            raise ValueError(f'Checkpoint {path} does not match {args.CNN}; missing backbone keys: {missing[:8]}')
        result = target.load_state_dict(compatible, strict=False)
        print(f'Loaded ViT checkpoint {path}: {len(compatible)} tensors; skipped {len(skipped)}; {result}')

    if args.CNN in {'VIT-B', 'VIT-L'} and args.weights:
        args.weights = ensure_pretrained_weights(args.weights)
        _load_vit_checkpoint(model, args.weights)

    if args.CNN == 'swin_tiny':
        if args.weights != "":
            args.weights = ensure_pretrained_weights(args.weights)
            weights_dict = torch.load(args.weights, map_location=device)["model"]
            # 删除有关分类类别的权重
            for k in list(weights_dict.keys()):
                if "head" in k:
                    weights_dict.pop(k, None)
            print(model.load_state_dict(weights_dict, strict=False))

    if args.CNN == 'swin_small':
        if args.weights != "":
            args.weights = ensure_pretrained_weights(args.weights)
            weights_dict = torch.load(args.weights, map_location=device)["model"]
            # 删除有关分类类别的权重
            for k in list(weights_dict.keys()):
                if "head" in k:
                    weights_dict.pop(k, None)
            print(model.load_state_dict(weights_dict, strict=False))

    if args.CNN == 'swin_base':

        if args.weights != "":
            args.weights = ensure_pretrained_weights(args.weights)
            weights_dict = torch.load(args.weights, map_location=device)["model"]
            # 删除有关分类类别的权重
            for k in list(weights_dict.keys()):
                if "head" in k:
                    weights_dict.pop(k, None)
            print(model.load_state_dict(weights_dict, strict=False))

    if args.CNN == 'swin_large':
        if args.weights != "":
            args.weights = ensure_pretrained_weights(args.weights)
            weights_dict = torch.load(args.weights, map_location=device)["model"]
            # 删除有关分类类别的权重
            for k in list(weights_dict.keys()):
                if "head" in k:
                    weights_dict.pop(k, None)
            print(model.load_state_dict(weights_dict, strict=False))

    if args.lora == 1 and args.alg!='FLORA':
        model = get_peft_model(model, lora_config)

    fr_init = None
    if alg == 'FRLoRA':
        from lora.fr_lora import initialize_fr_lora
        fr_init = initialize_fr_lora(model)
        current_weights = cpu_snapshot(model.state_dict())

    result_list, X_list = [], []
    train_accuracy_list = []
    result_list_loss = []
    test_list_loss = []
    start = time.time()
    best_acc = 0
    no_improve = 0
    ps_c = {}
    div = []
    sim = []
    momen_m = {}
    fedgalore_basis = {}
    fedlore_bases, fedlore_increment = {}, None
    if alg == 'FedLore':
        from lora.fedlore import initialize_bases, aggregate_clients as aggregate_fedlore
        fedlore_bases = initialize_bases(model, args.r, args.seed, args.fedlore_scope)
        logger.info('FedLore: shared left projections, round-local optimizer=%s, scope=%s, '
                    'SVD=%s, scale=%s, zero decay; paper weighting is uniform',
                    args.optimizer, args.fedlore_scope, args.fedlore_svd_method, args.fedlore_scale)
    model.cpu()
    current_weights=cpu_snapshot(model.state_dict())
    if args.CA:
        from lora.classifier_alignment import evaluation_view, align_classifier
        ca_dataset_ref = ray.put(evaluation_view(train_dataset, transform_test))
        ca_indices = ([list(s.indices) for s in subsets]
                      if args.partition_mode != 'fixed_classes' and args.alpha_value == 1 else data_idx)
        if args.CA:
            logger.info('CA enabled: every 10 rounds, all-client training statistics, '
                        'epochs=%s, lr=%s, Gaussian samples/class=%s',
                        args.ca_epochs, args.ca_lr, args.ca_samples_per_class)
    for epochidx in range(epoch_s, epoch):
        start_time1 = time.time()
        # Round 0 uses the initial LR; the final round reaches 10%.
        progress = epochidx / max(1, args.epoch - 1)
        lr = args.lr * (0.1 + 0.45 * (1 + math.cos(math.pi * progress)))

        index = np.arange(num_workers)  # 100
        np.random.shuffle(index)
        index = index[:max(1, int(num_workers * selection))]  # 10id
        #index = np.sort(index)

        model.cpu()
        if alg in PARTIAL_DOWNLINK_ALGORITHMS and epochidx > epoch_s:
            current_weights = cpu_snapshot({k: v for k, v in model.state_dict().items()
                if 'lora_' in k or is_head(k)})
        else:
            current_weights = cpu_snapshot(model.state_dict())
        if alg == 'FedLore':
            # Send the complete aggregated model on every round.  This keeps
            # all pooled actors synchronized, including buffers and dense
            # parameters, instead of relying on a low-rank downlink increment.
            initial_ref = ray.put(current_weights)
            bases_ref = ray.put(cpu_snapshot(fedlore_bases))
            ray.get([worker.sync_FedLore.remote(initial_ref, bases_ref, None, epochidx)
                     for worker in workers])
            weights_ref = None
        else:
            weights_ref = ray.put(current_weights)
        control_ref = None
        fedgalore_basis_ref = ray.put(cpu_snapshot(fedgalore_basis)) if alg in {'FedGalore', 'Local_GaLore'} else None
        weights = dispatch_clients(workers, index, 'update_func',
            lambda idx: ((alg, weights_ref, E, int(idx), lr),
                         dict(ps_c=(fr_init if alg == 'FRLoRA' else control_ref), ci=c_dict.get(int(idx)), round_idx=epochidx,
                              basis=fedgalore_basis_ref)))
        sample_counts = [len(subsets[int(i)]) if args.partition_mode != 'fixed_classes' and args.alpha_value == 1 else len(data_idx[int(i)]) for i in index]
        use_samples = args.aggregation_weighting in {'sample', 'paper'} and alg != 'FedLore'
        counts = sample_counts if use_samples else [1] * len(weights)
        if alg in {'FedIT', 'RoLoRA', 'FFA_LoRA'}:
            current_weights = apply_weights_avg(num_workers, weights, model, counts=counts)
        elif alg == 'FedLore':
            current_weights, fedlore_bases, fedlore_increment = aggregate_fedlore(
                model, weights, fedlore_bases, counts=counts,
                svd_method=args.fedlore_svd_method,
                svd_oversampling=args.galore_svd_oversampling, svd_niter=args.galore_svd_niter)
        elif alg in {'FedGalore', 'Local_GaLore'}:
            current_weights = (apply_weights_FedGalore(num_workers, weights, model, counts=counts)
                               if args.galore_compress else
                               apply_weights_FedLORA(num_workers, weights, model, counts=counts))
        elif alg == 'Fedfull':
            current_weights = apply_weights_FedLORA(num_workers, weights, model, counts=counts)
        elif alg == 'FlexLoRA':
            from lora.flex_lora import aggregate_flex_lora
            current_weights = aggregate_flex_lora(weights, model, counts, scale=2.0)
        elif alg == 'FRLoRA':
            from lora.fr_lora import aggregate_fr_lora
            current_weights = aggregate_fr_lora(weights, model, fr_init, [1] * len(weights))
        elif alg == 'LORA_FAIR':
            current_weights = apply_weights_lora_fair_CV(num_workers=num_workers, weights=weights,
                model=model, selection=len(weights)/num_workers, iters=args.fair_iters, lr=args.fair_lr,
                lambda_reg=args.fair_lambda, residual_init=args.fair_residual_init)
        elif alg == 'FLORA':
            current_weights = apply_weights_FLORA(num_workers, weights, model, counts)
        else:
            raise ValueError(f'No server implementation for {alg}')
        if alg == 'FLORA' and hasattr(model, 'get_base_model'):
            # FLoRA returns a merged plain backbone (its global rank is the
            # sum of heterogeneous client ranks). Keep the server in that
            # representation; clients re-wrap it with their local rank next
            # round.
            model = model.get_base_model()
        model.load_state_dict(current_weights, strict=False)
        del weights

        if args.CA and epochidx > 0 and epochidx % 10 == 0:
            ca_started = time.time()
            ca_weights_ref = ray.put(cpu_snapshot(model.state_dict()))
            statistics = dispatch_clients(
                workers, list(range(num_workers)), 'ca_statistics',
                lambda client: ((ca_weights_ref, ca_dataset_ref, ca_indices[int(client)]), {}))
            ca_result = align_classifier(
                model, statistics, device, epochs=args.ca_epochs, lr=args.ca_lr,
                samples_per_class=args.ca_samples_per_class, seed=args.seed + epochidx,
                allow_missing_classes=data_name == 'DomainNet')
            current_weights = cpu_snapshot(model.state_dict())
            del statistics, ca_weights_ref
            logger.info('CA round=%s classes=%s loss=%.5f seconds=%.2f',
                        epochidx, ca_result['classes'], ca_result['loss'], time.time() - ca_started)
            print(f"[CA] round={epochidx} classes={ca_result['classes']} "
                  f"loss={ca_result['loss']:.5f} seconds={time.time() - ca_started:.2f}", flush=True)

        end_time1 = time.time()
        #print(epochidx, '    ', end_time1 - time3)
        print(epochidx, '    ', end_time1 - start_time1)
        args.i = 1
        if epochidx % args.preprint == 0:
            start_time1 = time.time()
            print('测试')
            test_loss = 0
            train_loss = 0
            accuracy, test_loss, train_loss, train_accuracy = evaluate(model, test_loader, train_loader)
            end_time1 = time.time()
            print('测试完毕', '    ', end_time1 - start_time1)
            test_loss = test_loss.to('cpu')
            loss_train_median = train_loss.to('cpu')
            # early stop
            if accuracy > best_acc:
                best_acc = accuracy
                no_improve = 0
            else:
                no_improve += 1
                if no_improve == 1000:
                    break
            writer.add_scalar('accuracy', accuracy, epochidx * E)
            writer.add_scalar('train_accuracy', train_accuracy, epochidx * E)
            writer.add_scalar('loss median', loss_train_median, epochidx * E)
            logger.info(
                "Iter {}: \t accuracy is {:.2f}, train accuracy is {:.2f}, train loss is {:.5f}, test loss is {:.5f}, data:{}, name:{},lr:{:.7f},CNN:{},GPU:{},gamma:{},r:{},alpha_value:{},data:{}".format(
                    epochidx, accuracy,
                    train_accuracy,
                    loss_train_median, test_loss,
                    args.data_name, args.alg, lr, args.CNN, args.gpu, args.gamma, args.r, args.alpha_value,
                    args.data_name))

            print(
                "Iter {}: \t accuracy is {:.2f}, train accuracy is {:.2f}, train loss is {:.5f}, test loss is {:.5f}, data:{}, name:{},lr:{:.7f},CNN:{},GPU:{},data:{},gamma:{},r:{},alpha_value:{}".format(
                    epochidx, accuracy,
                    train_accuracy,
                    loss_train_median, test_loss,
                    args.data_name, args.alg, lr, args.CNN, args.gpu, args.data_name, args.gamma,
                    args.r, args.alpha_value))

            if np.isnan(loss_train_median):
                logger.info('nan~~')
                break
            X_list.append(epochidx)
            result_list.append(accuracy)
            train_accuracy_list.append(train_accuracy)
            result_list_loss.append(loss_train_median)
            test_list_loss.append(test_loss)
    if data_name == 'DomainNet':
        full_test_loader = get_data_loader_test(data_name, full_test=True)
        full_test_started = time.time()
        accuracy, full_test_loss, final_train_loss, final_train_accuracy = evaluate(
            model, full_test_loader, train_loader)
        full_test_loss = full_test_loss.item()
        full_test_seconds = time.time() - full_test_started
        logger.info('FinalFullTest: round=%s samples=%s accuracy=%.6f test_loss=%.6f seconds=%.2f domain=%s',
                    epochidx, len(full_test_loader.dataset), accuracy, full_test_loss,
                    full_test_seconds, args.domainnet_domain)
        print(f'FinalFullTest: round={epochidx} samples={len(full_test_loader.dataset)} '
              f'accuracy={accuracy:.6f} test_loss={full_test_loss:.6f} '
              f'seconds={full_test_seconds:.2f} domain={args.domainnet_domain}', flush=True)
        writer.add_scalar('final_full_test/accuracy', accuracy, epochidx * E)
        writer.add_scalar('final_full_test/loss', full_test_loss, epochidx * E)
    logger.info("Final accuracy is {:.2f}.".format(accuracy))
    endtime = time.time()
    logger.info('time is pass:{}'.format(endtime - start))
    x = np.array(X_list)
    result = np.array(result_list)
    result_loss = np.array(result_list_loss)
    test_list_loss = np.array(test_list_loss)
    save_time = datetime.fromtimestamp(endtime).strftime('%Y%m%d-%H%M')
    save_name = './plot/alg_{}-data_{}-#wk_{}-K_{}-lr_{}-alpha_value_{}-selec_{}-alpha{}-{}-gamma{}-r{}-CNN{}-time{}'.format(
        alg, dataset_run_name, num_workers, args.K,
        args.lr, args.alpha_value, args.selection, args.alpha,
        extra_name, args.gamma, args.r, args.CNN, save_time)
    save_optimizer = args.optimizer
    save_name = save_name + f'-optim{save_optimizer}.npy'
    np.save(save_name, (x, result, result_loss, test_list_loss))
    np.save(save_name[:-4] + '-train_accuracy.npy',
            (x[:len(train_accuracy_list)], np.asarray(train_accuracy_list)))
    ray.shutdown()
