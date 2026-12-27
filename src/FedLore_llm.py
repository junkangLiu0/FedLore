import math
import os
import logging

import argparse

parser = argparse.ArgumentParser()
parser.add_argument('--lr', default=0.01, type=float, help='learning rate')
parser.add_argument('--epoch', default=100, type=int, help='number of federated rounds')
parser.add_argument('--num_workers', default=100, type=int, help='#workers')
parser.add_argument('--batch_size', default=16, type=int, help='# batch_size')
parser.add_argument('--E', default=1, type=int, help='# number of local epoch to train')
parser.add_argument(
    '--alg', default='FedAvg', type=str,
    help=('FedAvg, FedIT, Local_Galore, FFA_LoRA, FlexLoRA, LORA_FAIR, '
          'RoLoRA, FLORA, FRLoRA, Fedfull, or FedLore'))
parser.add_argument('--extname', default='EM', type=str, help='extra_name')
parser.add_argument('--gpu', default='0,1', type=str, help='use which gpus')
parser.add_argument('--seed', default=42, type=int, help='random seed')
parser.add_argument(
    '--lr_decay',
    default=2.0,
    type=float,
    help='learning-rate schedule: 2=cosine decay, otherwise multiply by this factor each round',
)
parser.add_argument('--data_name', default='imagenet', type=str, help='lr_decay')
parser.add_argument('--alpha_value', default='0.6', type=float, help='for dirichlet')
parser.add_argument('--selection', default='0.06', type=float, help=' C')
parser.add_argument('--CNN', default='VIT-L', type=str, help=' for model')
parser.add_argument('--weights', type=str, default='./swin_tiny_patch4_window7_224.pth',
                    help='initial weights path')
parser.add_argument('--p', default=1, type=int, help=' for mom_step')
parser.add_argument('--datapath', type=str, default="./data")
parser.add_argument('--model_path', type=str, default='./roberta_base',
                    help='local RoBERTa checkpoint directory or HuggingFace model id')
parser.add_argument('--num_gpus_per', default=0.5, type=float, help=' for mom_step')
parser.add_argument('--optimizer', default='SGD', type=str, help='SGD,AdamW')
parser.add_argument("--preprint", type=int, default=5, help="")
parser.add_argument("--lora", type=int, default=0, help="")
parser.add_argument("--r", type=int, default=16, help="LoRA rank.")
parser.add_argument('--K', default=20, type=int, help='#workers')
parser.add_argument('--freeze', default=1, type=int, help='# batch_size')
parser.add_argument('--fedlore_scope', choices=('targets', 'all', 'full'), default='targets')
parser.add_argument('--fedlore_scale', type=float, default=1.0)
parser.add_argument('--fedlore_grad_clip', type=float, default=10.0,
                    help='FedLore local gradient global-norm clip; default: 10')
parser.add_argument('--fedlore_svd_method', choices=('full', 'lowrank'), default='full')
parser.add_argument('--consis', type=int, choices=(0, 1), default=0,
                    help='inherit each client FedLore optimizer state across rounds')

args = parser.parse_args()
# Keep the LLaMA/vision algorithm names consistent with main_FedLora.py.
_algorithm_aliases = {
    # Local_Galore is the canonical name.  Keep the historical
    # FedAvg_Galore/FedGaLore spellings as backwards-compatible aliases.
    'local_galore': 'Local_Galore', 'fedgalore': 'Local_Galore',
    'fedavg_galore': 'Local_Galore',
    'fedit': 'FedIT', 'ffa_lora': 'FFA_LoRA', 'ffalora': 'FFA_LoRA',
    'flexlora': 'FlexLoRA', 'lora_fair': 'LORA_FAIR', 'lorafair': 'LORA_FAIR',
    'rolora': 'RoLoRA', 'flora': 'FLORA',
    'frlora': 'FRLoRA', 'fedfull': 'Fedfull', 'fedlore': 'FedLore',
}
_algorithm_key = str(args.alg).strip().lower().replace('-', '_').replace(' ', '_')
args.alg = _algorithm_aliases.get(
    _algorithm_key, _algorithm_aliases.get(_algorithm_key.replace('_', ''), args.alg))
_lora_only_algorithms = {
    'FFA_LoRA', 'FlexLoRA', 'LORA_FAIR', 'RoLoRA', 'FLORA', 'FRLoRA', 'FedIT'
}
if args.alg in _lora_only_algorithms and args.lora != 1:
    parser.error(f'--alg {args.alg} requires --lora 1')
if args.alg in {'FedLore', 'Fedfull'}:
    args.lora = 0
# Accept the conventional uppercase spelling used in experiment tables while
# keeping the existing lowercase branch name for QNLI.
if args.data_name.upper() == 'QNLI':
    args.data_name = 'qnli'
# ``full`` is retained as a user-facing alias used by the vision entry point.
if args.fedlore_scope == 'full':
    args.fedlore_scope = 'all'
if args.model_path == './roberta_base' and not os.path.isdir(args.model_path):
    # Fall back to the public checkpoint when no local copy was prepared.
    args.model_path = 'roberta-base'
print(args.lora)
# Treat --gpu as a physical-GPU allow-list.  Ray and CUDA renumber this list
# inside the process (the first visible device is always logical cuda:0).
gpu_ids = [item.strip() for item in str(args.gpu).split(',') if item.strip()]
if not gpu_ids or any(not item.isdigit() for item in gpu_ids):
    parser.error('--gpu must be a comma-separated list of GPU indices, e.g. 0 or 0,1')
gpu_idx = ','.join(gpu_ids)
print('gpu_idx', gpu_idx)
# Match CUDA ordinal numbering to the indices shown by nvidia-smi.  Without
# this, CUDA may enumerate GPUs by a different PCI order (e.g. --gpu 0 can
# resolve to nvidia-smi GPU 2).
# Always match the ordinal order shown by nvidia-smi, even if the shell
# already exported a different CUDA_DEVICE_ORDER.
os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
os.environ["CUDA_VISIBLE_DEVICES"] = gpu_idx
from torch.utils.data import DataLoader, random_split
import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import SubsetRandomSampler, random_split
import random
import ray
from tensorboardX import SummaryWriter
from transformers import BertTokenizer, BertForSequenceClassification, Trainer, TrainingArguments, \
    RobertaForSequenceClassification, RobertaTokenizer, RobertaConfig, RobertaModel
from dirichlet_data import data_from_dirichlet
from transformers import RobertaTokenizer, RobertaForSequenceClassification, Adafactor, Trainer, TrainingArguments
from datasets import load_dataset, load_from_disk, tqdm
from peft import LoraConfig, get_peft_model, TaskType
from lora.fedlore import (FedLoreCache, FedLoreOptimizer, compute_projection,
                          aggregate_clients, aggregate_local_galore,
                          LOCAL_GALORE_PREFIX)
print(torch.cuda.is_available())
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(device)
if torch.cuda.is_available():
    print(
        f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')}, "
        f"logical_cuda_count={torch.cuda.device_count()}, "
        f"logical_device= cuda:0 -> {torch.cuda.get_device_name(0)}"
    )
num_gpus_per = args.num_gpus_per  # num_gpus_per = 0.16
num_gpus = len(gpu_ids)
data_name = args.data_name
CNN = args.CNN

if args.CNN=='roberta_base':
    model_path=args.model_path
    tokenizer = RobertaTokenizer.from_pretrained(model_path)
    #model = RobertaForSequenceClassification.from_pretrained(model_path)
    lora_config = LoraConfig(
        r=args.r,  # LoRA attention dimension
        lora_alpha=args.r,  # Alpha scaling
        lora_dropout=0.05,
        bias="none",
        task_type=TaskType.SEQ_CLS,  # Sequence classification
        #target_modules=['query', 'value', 'key','intermediate.dense','output.dense'] , # Target modules to apply LoRA
        #target_modules=['query', 'value', 'key'],
        target_modules=['query', 'value', 'key'],
        modules_to_save=None
        #modules_to_save = ["classifier"],
    )

if data_name in ['MNLI', 'SNLI','ANLI']:
    num_labels=3
elif data_name == 'STS-B':
    num_labels= 1
elif data_name == 'AG_News':
    num_labels = 4
elif data_name == 'DBPedia_14':
    num_labels = 14
else:
    num_labels= 2


def build_roberta_classifier(model_path, labels):
    """Build the classifier from the RoBERTa encoder structure explicitly.

    Loading ``roberta-base`` directly as a sequence classifier emits missing
    classifier and unexpected MLM-head warnings.  The encoder is the exact
    ``roberta-base`` architecture; only the task head is intentionally new.
    """
    config = RobertaConfig.from_pretrained(model_path)
    config.num_labels = int(labels)
    encoder = RobertaModel.from_pretrained(model_path, config=config,
                                           add_pooling_layer=False)
    classifier = RobertaForSequenceClassification(config)
    classifier.roberta.load_state_dict(encoder.state_dict(), strict=True)
    return classifier


def load_glue_compat(local_path, subset):
    """Load local GLUE data, with a compatible mirror fallback."""
    if os.path.isdir(local_path):
        try:
            return load_dataset(local_path)
        except Exception as exc:
            print(f'Local dataset {local_path} is unavailable: {exc}')
    try:
        return load_dataset('glue', subset)
    except Exception as exc:
        # Older datasets versions cannot parse the current glue YAML URI.
        print(f'Falling back to SetFit/{subset}: {exc}')
        return load_dataset(f'SetFit/{subset}')


def load_local_or_hub(local_path, hub_name):
    """Load a prepared save_to_disk dataset, falling back to the Hub."""
    if os.path.isdir(local_path):
        try:
            if os.path.isfile(os.path.join(local_path, 'dataset_info.json')):
                return load_from_disk(local_path)
            return load_dataset(local_path)
        except Exception as exc:
            print(f'Local dataset {local_path} is unavailable: {exc}')
    return load_dataset(hub_name)

if args.data_name=='QQP':
    dataset_path = './data/QQP'
    dataset = load_local_or_hub(dataset_path, 'SetFit/qqp')
    if 'validation' not in dataset:
        if 'validation_matched' in dataset:
            dataset['validation'] = dataset['validation_matched']
        elif 'test' in dataset:
            dataset['validation'] = dataset['test']
    # 数据预处理
    def preprocess_function(example):
        first = example.get('text1', example.get('question1'))
        second = example.get('text2', example.get('question2'))
        return tokenizer(first, second, truncation=True, padding="max_length",
                         max_length=128)
    # 应用预处理
    tokenized_dataset = dataset.map(preprocess_function, batched=True)
    tokenized_dataset.set_format(type="torch", columns=["input_ids", "attention_mask", "label"])

    train_dataset = tokenized_dataset["train"]
    test_dataset = tokenized_dataset["validation"]

if args.data_name=='MNLI':
    dataset_path = './data/MNLI'
    dataset = load_local_or_hub(dataset_path, 'SetFit/mnli')
    if 'validation' not in dataset:
        if 'validation_matched' in dataset:
            dataset['validation'] = dataset['validation_matched']
        elif 'test' in dataset:
            dataset['validation'] = dataset['test']
    # 数据预处理
    def preprocess_function(example):
        first = example.get('text1', example.get('premise'))
        second = example.get('text2', example.get('hypothesis'))
        return tokenizer(first, second, truncation=True, padding="max_length",
                         max_length=128)
    # 应用预处理
    tokenized_dataset = dataset.map(preprocess_function, batched=True)
    tokenized_dataset.set_format(type="torch", columns=["input_ids", "attention_mask", "label"])
    train_dataset = tokenized_dataset["train"]
    test_dataset = tokenized_dataset["validation"]

if args.data_name=='STS-B':
    dataset_path = './data/sts-b'
    # 加载数据集
    dataset = load_dataset(dataset_path)
    dataset = dataset.rename_column("score", "label")
    # 数据预处理
    def preprocess_function(example):
        return tokenizer(example["sentence1"], example["sentence2"], truncation=True, padding="max_length",
                         max_length=128)
    # 应用预处理
    tokenized_dataset = dataset.map(preprocess_function, batched=True)
    #tokenized_dataset.set_format(type="torch", columns=["input_ids", "attention_mask", "label"])
    train_dataset = tokenized_dataset["train"]
    test_dataset = tokenized_dataset["validation"]

if args.data_name=='WNLI':
    dataset_path = './data/WNLI'
    # 加载数据集
    dataset = load_dataset(dataset_path)
    # 数据预处理
    def preprocess_function(example):
        return tokenizer(example["text1"], example["text2"], truncation=True, padding="max_length",
                         max_length=128)
    # 应用预处理
    tokenized_dataset = dataset.map(preprocess_function, batched=True)
    tokenized_dataset.set_format(type="torch", columns=["input_ids", "attention_mask", "label"])

    train_dataset = tokenized_dataset["train"]
    test_dataset = tokenized_dataset["validation"]


if args.data_name=='RTE':
    dataset_path = './data/RTE'
    dataset = load_dataset(dataset_path)
    def preprocess_function(example):
        return tokenizer(example["text1"], example["text2"], truncation=True, padding="max_length",
                         max_length=128)
    # 应用预处理
    tokenized_dataset = dataset.map(preprocess_function, batched=True)
    tokenized_dataset.set_format(type="torch", columns=["input_ids", "attention_mask", "label"])
    train_dataset = tokenized_dataset["train"]
    test_dataset = tokenized_dataset["validation"]
    from transformers import DataCollatorWithPadding
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer, padding="longest")

if args.data_name=='MRPC':
    def preprocess_function(example):
        return tokenizer(example["text1"], example["text2"], truncation=True, padding="max_length",max_length=128)
    dataset_path = './data/MRPC'
    dataset = load_dataset(dataset_path)
    # 应用预处理
    tokenized_dataset = dataset.map(preprocess_function, batched=True)
    tokenized_dataset.set_format(type="torch", columns=["input_ids", "attention_mask", "label"])

    train_dataset = tokenized_dataset["train"]
    test_dataset = tokenized_dataset["validation"]
    from transformers import DataCollatorWithPadding
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer, padding="longest")

if args.data_name=='qnli':
    def preprocess_function(examples):
        # 拼接问题和句子
        inputs = tokenizer(
            examples.get("text1", examples.get("question")),
            examples.get("text2", examples.get("sentence")),
            truncation=True,
            max_length=128,
            padding="max_length",
        )
        labels = [int(label) if isinstance(label, (int, np.integer))
                  else (1 if label == "entailment" else 0)
                  for label in examples["label"]]
        inputs["labels"] = labels
        return inputs
    dataset_path = './data/qnli'
    dataset = load_local_or_hub(dataset_path, 'SetFit/qnli')
    # 应用预处理
    tokenized_dataset = dataset.map(preprocess_function, batched=True)
    tokenized_dataset.set_format(type="torch", columns=["input_ids", "attention_mask", "label"])

    train_dataset = tokenized_dataset["train"]
    test_dataset = tokenized_dataset["validation"]


if args.data_name=='sst2':
    def preprocess_function(examples):
        return tokenizer(examples["sentence"], truncation=True, padding="max_length", return_tensors="pt",max_length=128)
    dataset_path = './data/sst2'
    dataset = load_dataset(dataset_path)
    # 应用预处理
    tokenized_dataset = dataset.map(preprocess_function, batched=True)
    tokenized_dataset.set_format(type="torch", columns=["input_ids", "attention_mask", "label"])

    train_dataset = tokenized_dataset["train"]
    test_dataset = tokenized_dataset["validation"]

if args.data_name=='cola':
    dataset_path = './data/cola'
    def preprocess_function(examples):
        return tokenizer(examples["Sentence"], padding="max_length", truncation=True,max_length=128)

    dataset = load_dataset(dataset_path)
    dataset = dataset.rename_column("Acceptability", "label")
    # 应用预处理
    tokenized_dataset = dataset.map(preprocess_function, batched=True)
    #tokenized_dataset = tokenized_dataset.rename_column("Acceptability", "label")
    tokenized_dataset.set_format(type="torch", columns=["input_ids", "attention_mask", "label"])
    train_dataset = tokenized_dataset["train"]
    test_dataset = tokenized_dataset["validation"]

if args.data_name == 'SNLI':
    dataset_path = './data/SNLI'
    # 加载数据集
    dataset = load_local_or_hub(dataset_path, 'stanfordnlp/snli')
    # 过滤掉无效标签，SNLI 中有些样本 label = -1
    dataset = dataset.filter(lambda example: example["label"] != -1)
    # 数据预处理
    def preprocess_function(example):
        return tokenizer(
            example["premise"],
            example["hypothesis"],
            truncation=True,
            padding="max_length",
            max_length=128
        )
    # 应用预处理
    tokenized_dataset = dataset.map(preprocess_function, batched=True)
    tokenized_dataset.set_format(
        type="torch",
        columns=["input_ids", "attention_mask", "label"]
    )
    train_dataset = tokenized_dataset["train"]
    test_dataset = tokenized_dataset["validation"]


if args.data_name == 'AG_News':
    model = build_roberta_classifier(model_path, 4)
    dataset_path = './data/AG_News'
    # Prefer a prepared local copy; otherwise download the canonical
    # HuggingFace AG News dataset automatically.
    dataset = load_local_or_hub(dataset_path, 'SetFit/ag_news')
    # 数据预处理
    def preprocess_function(example):
        return tokenizer(
            example["text"],
            truncation=True,
            padding="max_length",
            max_length=128
        )
    # 应用预处理
    tokenized_dataset = dataset.map(preprocess_function, batched=True)
    tokenized_dataset.set_format(
        type="torch",
        columns=["input_ids", "attention_mask", "label"])
    train_dataset = tokenized_dataset["train"]
    test_dataset = tokenized_dataset["test"]

if args.data_name == 'DBPedia_14':
    model = build_roberta_classifier(model_path, 14)
    dataset_path = './data/DBPedia_14'
    # 加载数据集
    dataset = load_local_or_hub(dataset_path, 'fancyzhx/dbpedia_14')
    # 数据预处理
    def preprocess_function(example):
        return tokenizer(
            example["title"],
            example["content"],
            truncation=True,
            padding="max_length",
            max_length=128
        )
    # 应用预处理
    tokenized_dataset = dataset.map(preprocess_function, batched=True)
    tokenized_dataset.set_format(
        type="torch",
        columns=["input_ids", "attention_mask", "label"]
    )
    train_dataset = tokenized_dataset["train"]
    test_dataset = tokenized_dataset["test"]

if args.data_name == 'IMDB':
    model = build_roberta_classifier(model_path, 2)
    dataset_path = './data/IMDB'
    # 加载数据集
    dataset = load_dataset(dataset_path)

    # 数据预处理
    def preprocess_function(example):
        return tokenizer(
            example["text"],
            truncation=True,
            padding="max_length",
            max_length=128
        )

    # 应用预处理
    tokenized_dataset = dataset.map(preprocess_function, batched=True)
    tokenized_dataset.set_format(
        type="torch",
        columns=["input_ids", "attention_mask", "label"]
    )

    train_dataset = tokenized_dataset["train"]
    test_dataset = tokenized_dataset["test"]

if args.data_name == 'ANLI':
    dataset_path = './data/ANLI'
    dataset = load_dataset(dataset_path)

    def preprocess_function(example):
        return tokenizer(
            example["premise"],
            example["hypothesis"],
            truncation=True,
            padding="max_length",
            max_length=128
        )

    train_dataset = dataset["train"]
    test_dataset = dataset["test"]

    # 过滤无效标签（如果有）
    if "label" in train_dataset.column_names:
        train_dataset = train_dataset.filter(lambda example: example["label"] != -1)
        test_dataset = test_dataset.filter(lambda example: example["label"] != -1)

    train_dataset = train_dataset.map(preprocess_function, batched=True)
    test_dataset = test_dataset.map(preprocess_function, batched=True)

    train_dataset.set_format(
        type="torch",
        columns=["input_ids", "attention_mask", "label"]
    )
    test_dataset.set_format(
        type="torch",
        columns=["input_ids", "attention_mask", "label"]
    )

    tokenized_dataset = {
        "train": train_dataset,
        "test": test_dataset
    }
seed = args.seed


def set_random_seed(seed=42):
    """Set Python, NumPy, and PyTorch seeds for reproducible experiments."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


if args.alpha_value==1:
    def get_data_loader(pid, data_idx, batch_size, data_name):
        """Safely downloads data. Returns training/validation set dataloader. 使用到了外部的数据"""
        generator = torch.Generator().manual_seed(42)
        train_dataset = tokenized_dataset["train"]
        total_size = len(train_dataset)
        #print(total_size)
        subset_size = total_size // args.num_workers
        remainder = total_size % args.num_workers  # 计算剩余的样本数

        # 创建分割大小列表
        split_sizes = [subset_size] * (args.num_workers - 1) + [subset_size + remainder]
        subsets = random_split(train_dataset, split_sizes, generator=generator)
        sample_chosed = data_idx[pid]
        #train_sampler = SubsetRandomSampler(sample_chosed)
        #train_dataset = tokenized_dataset["train"]
        train_loader = DataLoader(subsets[pid], batch_size=args.batch_size, shuffle=True)
        return train_loader

if args.alpha_value!=1:
    def get_data_loader(pid, data_idx, batch_size, data_name):
        """Safely downloads data. Returns training/validation set dataloader. 使用到了外部的数据"""
        sample_chosed = data_idx[pid]
        train_sampler = SubsetRandomSampler(sample_chosed)
        train_loader = torch.utils.data.DataLoader(
            train_dataset,
            batch_size=batch_size,
            sampler=train_sampler, num_workers=0, generator=torch.Generator().manual_seed(seed))
        return train_loader

def get_data_loader_test(data_name):
    """Safely downloads data. Returns training/validation set dataloader."""
    #train_dataset = tokenized_dataset["train"]
    #test_dataset = tokenized_dataset["validation"]
    if "validation" in tokenized_dataset:
        test_dataset = tokenized_dataset["validation"]
    elif "test" in tokenized_dataset:
        test_dataset = tokenized_dataset["test"]
    else:
        raise ValueError(f"No validation/test split found for dataset: {data_name}")
    test_loader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=128,
        shuffle=False,
        num_workers=4)
    return test_loader

def get_data_loader_train(data_name):
    #train_dataset = tokenized_dataset["train"].shuffle(seed=42).select(range(1000))
    train_dataset = tokenized_dataset["train"].select(range(1000))
    #test_dataset = tokenized_dataset["validation"]
    test_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=128,
        shuffle=False,
        num_workers=4)
    return test_loader


def evaluate(model, test_loader, train_loader):
    """Evaluates the accuracy of the model on a validation dataset."""
    model.to(device)
    model.eval()
    criterion = nn.CrossEntropyLoss()
    correct = 0
    total = 0
    test_loss = 0
    train_loss = 0
    start_time1 = time.time()
    print('evaluate')
    with torch.no_grad():
        for batch in tqdm(test_loader,disable=True):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            target = batch["label"].to(device)
            model.zero_grad()
            output = model(input_ids, attention_mask=attention_mask)
            logits = output.logits
            _, predicted = torch.max(logits.data, 1)
            total += target.size(0)
            correct += (predicted == target).sum().item()
            test_loss+= criterion(logits, target)
        for batch in tqdm(train_loader, disable=True):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            target = batch["label"].to(device)
            model.zero_grad()
            output = model(input_ids, attention_mask=attention_mask)
            logits = output.logits
            _, predicted = torch.max(logits.data, 1)
            train_loss += criterion(logits, target)
    accuracy = 100. * correct / total
    end_time1 = time.time()
    print('evaluate完毕', '    ', end_time1 - start_time1)
    model.to('cpu')
    torch.cuda.empty_cache()
    return  accuracy , test_loss / len(test_loader), train_loss / len(train_loader)


def _llm_projected_name(name):
    """RoBERTa attention matrices used by the FedLore target scope."""
    return (name.endswith(('attention.self.query.weight',
                           'attention.self.key.weight',
                           'attention.self.value.weight',
                           'attention.output.dense.weight')))


def initialize_llm_bases(model, rank, seed=42, scope='targets'):
    """Create one shared left basis for each projected RoBERTa matrix.

    ``main_FedLora.py`` discovers ViT ``attn.qkv``/``attn.proj`` names.  The
    language model has different names, so using that generic initializer
    would silently produce no bases (or train dense parameters instead).
    """
    if scope == 'full':
        scope = 'all'
    if scope not in {'targets', 'all'}:
        raise ValueError('FedLore scope must be targets or all')
    generator = torch.Generator(device='cpu').manual_seed(seed)
    bases = {}
    for name, parameter in model.named_parameters():
        is_head = name.startswith(('classifier.', 'score.'))
        projected = parameter.ndim == 2 and name.endswith('.weight') and (
            scope == 'all' or _llm_projected_name(name)) and not is_head
        # One-dimensional parameters (biases and LayerNorm scale/shift) are
        # updated as dense auxiliaries; only two-dimensional weights use the
        # FedLore low-rank coordinates.  The task head remains dense as well.
        parameter.requires_grad_(projected or is_head or parameter.ndim == 1)
        if projected:
            width = min(rank, parameter.shape[0], parameter.flatten(1).shape[1])
            basis, _ = torch.linalg.qr(torch.randn(parameter.shape[0], width,
                                                    generator=generator))
            bases[name] = basis.contiguous()
    if not bases:
        raise ValueError('FedLore found no RoBERTa projected matrices')
    return bases


def train_llm_fedlore(model, state, loader, bases, *, device, epochs, steps, lr,
                      optimizer_state=None, return_optimizer_state=False):
    """Train a client and return FedLore coordinates plus accumulated basis stats.

    Candidate bases are estimated from the covariance of all local gradients,
    rather than from only the final minibatch.  This makes the refreshed
    server subspace representative of the complete local update trajectory.
    """
    model.load_state_dict(state, strict=True)
    model.to(device).train()
    projected = set(bases)
    # Actors construct a fresh model, so explicitly reproduce the server's
    # trainable mask instead of inheriting dense ``requires_grad=True``.
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(name in projected or
                                name.startswith(('classifier.', 'score.')) or
                                parameter.ndim == 1)
    parameters_by_name = dict(model.named_parameters())
    # C[name] accumulates sum_k G_k G_k^T for the corresponding matrix.  Only
    # the left covariance is needed to recover the candidate left basis.
    gradient_covariances = {}
    for name in projected:
        parameter = parameters_by_name[name]
        rows = parameter.shape[0]
        gradient_covariances[name] = torch.zeros(
            (rows, rows), device=device, dtype=torch.float32)
    optimizer = FedLoreOptimizer(model.named_parameters(), bases, lr,
                                 algorithm=args.optimizer,
                                 scale=getattr(args, 'fedlore_scale', 1.0),
                                 head_lr_mult=1.0)
    if optimizer_state is not None:
        optimizer.load_state_dict(optimizer_state)
    total_loss, seen, completed = 0.0, 0, 0
    for _ in range(epochs):
        if completed >= steps:
            break
        for batch in loader:
            if completed >= steps:
                break
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch.get('label', batch.get('labels')).to(device).long()
            optimizer.zero_grad(set_to_none=True)
            output = model(input_ids=input_ids, attention_mask=attention_mask,
                           labels=labels)
            loss = output.loss
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite FedLore local loss')
            loss.backward()
            if getattr(args, 'fedlore_grad_clip', 0):
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.fedlore_grad_clip,
                                               error_if_nonfinite=True)
            for name in projected:
                parameter = parameters_by_name[name]
                gradient = parameter.grad
                if gradient is None:
                    raise ValueError(f'FedLore projected parameter has no gradient: {name}')
                gradient = gradient.detach().float().flatten(1)
                gradient_covariances[name].add_(gradient @ gradient.T)
            optimizer.step()
            total_loss += loss.item() * labels.numel()
            seen += labels.numel()
            completed += 1
    if not completed:
        raise ValueError('FedLore client has no training batches')
    coordinates, candidates, dense = {}, {}, {}
    for name, parameter in model.named_parameters():
        if name in projected:
            local_state = optimizer.state[parameter]
            if 'coordinates' not in local_state:
                raise ValueError(f'FedLore projected parameter has no update: {name}')
            coordinates[name] = local_state['coordinates'].detach().cpu().clone()
            candidates[name] = compute_projection(
                gradient_covariances[name], bases[name].shape[1],
                getattr(args, 'fedlore_svd_method', 'full')).cpu()
        elif parameter.requires_grad:
            dense[name] = (parameter.detach().cpu() - state[name].cpu()).clone()
    parameter_names = set(dict(model.named_parameters()))
    buffers = {name: value.detach().cpu().clone()
               for name, value in model.state_dict().items()
               if name not in parameter_names}
    saved_optimizer_state = None
    if return_optimizer_state:
        # Keep persistent Adam moments on CPU while this actor is idle.
        def to_cpu(value):
            if torch.is_tensor(value):
                return value.detach().cpu().clone()
            if isinstance(value, dict):
                return {key: to_cpu(item) for key, item in value.items()}
            if isinstance(value, list):
                return [to_cpu(item) for item in value]
            if isinstance(value, tuple):
                return tuple(to_cpu(item) for item in value)
            return value
        saved_optimizer_state = to_cpu(optimizer.state_dict())
    model.to('cpu')
    torch.cuda.empty_cache()
    result = (dict(coordinates=coordinates, candidates=candidates,
                   dense=dense, buffers=buffers), total_loss / seen)
    if return_optimizer_state:
        return result + (saved_optimizer_state,)
    return result

import torch
#@ray.remote(num_cpus=1,num_gpus=num_gpus_per)
@ray.remote(num_gpus=num_gpus_per)
class DataWorker(object):

    def __init__(self, pid, data_idx, num_workers, lr, batch_size, alg, data_name, selection):
        self.alg = alg
        print(
            f"[Worker {pid}] CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')}, "
            f"cuda_available={torch.cuda.is_available()}, "
            f"logical_cuda_count={torch.cuda.device_count()}",
            flush=True,
        )
        if args.CNN == 'roberta_base':
            model_path = args.model_path
            self.model = build_roberta_classifier(model_path, num_labels)

        if args.lora == 1:
            self.model = get_peft_model(self.model, lora_config)
            print(args.lora)
        self.pid = pid
        self.num_workers = num_workers
        self.data_iterator = None
        self.batch_size = batch_size
        self.criterion = nn.CrossEntropyLoss()
        self.loss = 0
        self.lr_decay = lr_decay
        self.alg = alg
        self.data_idx = data_idx
        self.pre_ps_weight = None
        self.pre_loc_weight = None
        self.flag = False
        self.ci = {}
        self.selection = selection
        # Actors are pooled and can serve different logical clients. Keep one
        # optimizer state per client id when --consis 1 is enabled.
        self.fedlore_optimizer_states = {}
        self.Li = None
        self.hi = None
        self.t ={k:  torch.tensor([0], dtype=torch.float32, device='cpu') for k, v in self.model.named_parameters()}
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=0.01)

    def data_id_loader(self, index):
        '''
        在每轮的开始，该工人装载数据集，以充当被激活的第index个客户端
        '''
        self.data_iterator = get_data_loader(index, self.data_idx, batch_size, data_name)

    def state_id_loader(self, index, shared_state):
        '''
        在每轮的开始，该工人装载状态，以充当被激活的第index个客户端，使用外部的状态字典
        '''
        # c_dict = ray.get(c_dict_id)
        self.ci = ray.get(shared_state.get_ci_dict.remote(index))

    def get_train_loss(self):
        return self.loss

    def get_param_name(self, param):
        # 获取参数的名称
        for name, p in self.model.named_parameters():
            if p is param:
                return name
        return None

    def sync_FedLore(self, state, bases, increment, round_idx):
        """Receive the complete server model and the round-shared bases."""
        if not hasattr(self, 'fedlore_cache'):
            self.fedlore_cache = FedLoreCache()
        self.fedlore_cache.synchronize(state, bases, increment, round_idx)
        return round_idx

    def update_FedLore(self, weights, E, index, lr, round_idx,
                       optimizer_state=None):
        if not hasattr(self, 'fedlore_cache') or self.fedlore_cache.round_idx != round_idx:
            raise RuntimeError('FedLore actor was not synchronized for this round')
        self.data_id_loader(index)
        previous_optimizer_state = optimizer_state
        if previous_optimizer_state is None and args.consis:
            previous_optimizer_state = self.fedlore_optimizer_states.get(index)
        result = train_llm_fedlore(
            self.model, self.fedlore_cache.state, self.data_iterator,
            self.fedlore_cache.bases, device=device, epochs=E, steps=args.K, lr=lr,
            optimizer_state=previous_optimizer_state,
            return_optimizer_state=bool(args.consis))
        if args.consis:
            payload, self.loss, optimizer_state = result
            self.fedlore_optimizer_states[index] = optimizer_state
        else:
            payload, self.loss = result
        if index % 4 == 0:
            print('loss:', self.loss)
        if args.consis:
            return payload, self.loss, optimizer_state
        return payload


    def update_FedIT(self, weights, E, index, lr, freeze_lora_a=False):
        self.model.load_state_dict(weights)
        self.model.to(device)
        self.data_id_loader(index)
        if freeze_lora_a:
            for name, parameter in self.model.named_parameters():
                if 'lora_A' in name:
                    parameter.requires_grad_(False)
                elif 'lora_B' in name:
                    parameter.requires_grad_(True)
        self.optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, self.model.parameters()), lr=lr, weight_decay=0.01)
        step = 0  # 新增步数计数
        self.loss =0
        for e in range(E):
            for batch in tqdm(self.data_iterator, disable=True):
                if step >= args.K:
                    break
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                target = batch["label"].to(device)
                self.model.zero_grad()
                output = self.model(input_ids, attention_mask=attention_mask)
                logits = output.logits
                loss = self.criterion(logits, target.long())
                self.loss += loss.item() / args.K
                loss.backward()
                torch.nn.utils.clip_grad_norm_(parameters=self.model.parameters(), max_norm=1)
                self.optimizer.step()
                step += 1  # 步数+1
        delta_w = {
            k: v.detach().cpu() - weights[k].detach().cpu()
            for k, v in self.model.state_dict().items()
            if args.lora != 1 or 'lora' in k
        }
        if index % 4 == 0:
            print('loss:',self.loss)
        # 6. 模型迁回 CPU，清显存（如果后面这一段时间不用它算梯度的话）
        self.model.to("cpu")
        torch.cuda.empty_cache()
        return delta_w




    def update_Local_Galore(self, weights, E, index, lr):
        self.model.load_state_dict(weights)
        self.data_id_loader(index)
        self.model.to(device)
        # Local GaLore uses one projector constructed from a separate
        # round-start minibatch.  The projector is fixed for all K local steps;
        # only (P, Delta Z) is uploaded to the server.
        head_keywords = ["classifier", "head"]
        head_params = []
        galore_params = []
        other_params = []
        for name, p in self.model.named_parameters():
            if not p.requires_grad:
                continue
            name_lower = name.lower()
            # 1) 分类头参数
            if any(k in name_lower for k in head_keywords):
                head_params.append(p)
            # 2) 其余二维参数 -> GaLore
            elif p.ndim == 2:
                galore_params.append(p)
            # 3) 其他参数
            else:
                other_params.append(p)

        # Construction batch is deliberately not reused for local optimization.
        # This follows the Local-GaLore communication algorithm and avoids
        # coupling the projector to the first optimization draw.
        batch_iterator = iter(self.data_iterator)
        try:
            construction_batch = next(batch_iterator)
        except StopIteration as exc:
            raise ValueError('Local GaLore client has no construction batch') from exc
        input_ids = construction_batch["input_ids"].to(device)
        attention_mask = construction_batch["attention_mask"].to(device)
        target = construction_batch["label"].to(device).long()
        self.model.zero_grad(set_to_none=True)
        construction_output = self.model(input_ids, attention_mask=attention_mask)
        construction_loss = self.criterion(construction_output.logits, target)
        construction_loss.backward()
        projectors = {}
        for parameter in galore_params:
            if parameter.grad is None:
                raise ValueError('Local GaLore construction batch produced no gradient')
            gradient = parameter.grad.detach().flatten(1)
            projectors[id(parameter)] = compute_projection(
                gradient, min(args.r, *gradient.shape), method='full').to(device)
        self.model.zero_grad(set_to_none=True)

        # Dense Adam is used for heads and non-matrix parameters.  Matrix
        # parameters are updated manually in the fixed low-rank coordinates.
        dense_optimizer = torch.optim.AdamW(head_params + other_params, lr=lr,
                                            weight_decay=0)
        moments = {}
        coordinates = {}
        for parameter in galore_params:
            shape = (projectors[id(parameter)].shape[1], parameter.flatten(1).shape[1])
            moments[id(parameter)] = [torch.zeros(shape, device=device),
                                      torch.zeros(shape, device=device), 0]
            coordinates[id(parameter)] = torch.zeros(shape, device=device)
        step = 0
        self.loss =0
        for e in range(E):
            while step < args.K:
                try:
                    batch = next(batch_iterator)
                except StopIteration:
                    # Recycle the loader only after exhausting it; the
                    # construction batch above is never used as step zero.
                    batch_iterator = iter(self.data_iterator)
                    batch = next(batch_iterator)
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                target = batch["label"].to(device)
                self.model.zero_grad()
                output = self.model(input_ids, attention_mask=attention_mask)
                logits = output.logits
                loss = self.criterion(logits, target.long())
                self.loss += loss.item() / args.K
                loss.backward()
                clip_norm = float(getattr(args, 'fedlore_grad_clip', 0.0))
                if clip_norm > 0:
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), max_norm=clip_norm,
                        error_if_nonfinite=True,
                    )
                dense_optimizer.step()
                beta1, beta2 = 0.9, 0.999
                for parameter in galore_params:
                    if parameter.grad is None:
                        continue
                    projector = projectors[id(parameter)]
                    grad = projector.T @ parameter.grad.detach().float().flatten(1)
                    first, second, count = moments[id(parameter)]
                    count += 1
                    first.mul_(beta1).add_(grad, alpha=1 - beta1)
                    second.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)
                    first_hat = first / (1 - beta1 ** count)
                    second_hat = second / (1 - beta2 ** count)
                    direction = first_hat / (second_hat.sqrt() + 1e-8)
                    delta_z = -lr * direction
                    coordinates[id(parameter)].add_(delta_z)
                    # The projected update is an optimizer-style parameter
                    # mutation and must not be tracked by autograd.
                    with torch.no_grad():
                        parameter.add_((projector @ delta_z).reshape_as(parameter).to(parameter.dtype))
                    moments[id(parameter)][2] = count
                step += 1  # 步数+1
                self.model.zero_grad(set_to_none=True)
            if step >= args.K:
                break
        if not step:
            raise ValueError('Local GaLore client has no optimization batches')
        delta_w = {}
        parameter_names = dict(self.model.named_parameters())
        for name, parameter in parameter_names.items():
            if id(parameter) in coordinates:
                projector = projectors[id(parameter)].detach().cpu()
                delta_z = coordinates[id(parameter)].detach().cpu()
                delta_w[f'{LOCAL_GALORE_PREFIX}{name}::P'] = projector
                delta_w[f'{LOCAL_GALORE_PREFIX}{name}::Z'] = delta_z
            elif parameter.requires_grad:
                delta_w[name] = parameter.detach().cpu() - weights[name].detach().cpu()
        if index % 4 == 0:
            print('loss:', self.loss)
        # 6. 模型迁回 CPU，清显存（如果后面这一段时间不用它算梯度的话）
        self.model.to("cpu")
        torch.cuda.empty_cache()
        return delta_w



    def update_func(self, alg, weights, E, index, lr, ps_c=None, v=None, step=None, shared_state=None):
        handlers = {
            'FedAvg': self.update_FedIT,
            'FedIT': self.update_FedIT,
            'Local_Galore': self.update_Local_Galore,
            'FFA_LoRA': lambda w, e, i, rate: self.update_FedIT(w, e, i, rate, freeze_lora_a=True),
            # These LoRA algorithms use the LLaMA-compatible adapter update
            # path. Their specialized vision-only correction terms are not
            # applicable to a causal language-model loss.
            'FlexLoRA': self.update_FedIT,
            'LORA_FAIR': self.update_FedIT,
            'RoLoRA': self.update_FedIT,
            'FLORA': self.update_FedIT,
            'FRLoRA': self.update_FedIT,
            'Fedfull': self.update_FedIT,
        }
        try:
            return handlers[alg](weights, E, index, lr)
        except KeyError as exc:
            raise ValueError(f'Unsupported algorithm: {alg}') from exc


@torch.no_grad()
def apply_weights_fedavg(num_workers, weights, model):
    """Average client parameter deltas and apply them to the server model."""
    if not weights:
        return {name: value.detach().cpu().clone()
                for name, value in model.state_dict().items()}

    state = {name: value.detach().cpu().clone()
             for name, value in model.state_dict().items()}
    scale = 1.0 / len(weights)
    for delta in weights:
        for name, value in delta.items():
            if name in state and torch.is_floating_point(state[name]):
                state[name].add_(value.detach().cpu(), alpha=scale)
    model.load_state_dict(state, strict=False)
    return state


if __name__ == "__main__":
    gpu_idx = args.gpu
    # Re-apply the allow-list immediately before Ray starts.  This prevents a
    # stale shell/Ray setting from exposing a different physical GPU set.
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu_idx
    os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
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
    alpha_value = args.alpha_value
    extra_name = args.extname
    import time

    if alg not in {
        "FedAvg", "FedIT", "Local_Galore", "FedLore", "FFA_LoRA",
        "FlexLoRA", "LORA_FAIR", "RoLoRA", "FLORA", "FRLoRA", "Fedfull",
    }:
        raise ValueError(f"Unsupported algorithm: {alg}")

    logger = logging.getLogger(__name__)
    logger.setLevel(logging.INFO)
    handler = logging.FileHandler(
        "./log/{}-{}-{}-{}-{}-{}-{}.txt".format(
            alg, data_name, lr, num_workers, batch_size, E, lr_decay))
    handler.setFormatter(logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s'))
    logger.addHandler(handler)
    writer = SummaryWriter(comment=alg)

    nums_cls = 3 if data_name in {'MNLI', 'SNLI', 'ANLI'} else num_labels
    nums_sample = 500
    dataset_sizes = {
        'sst2': 67349, 'cola': 8551, 'qnli': 104743, 'MRPC': 5801,
        'RTE': 2490, 'MNLI': 392702, 'QQP': 363846, 'SNLI': 363846,
        'AG_News': 120000, 'DBPedia_14': 560000, 'IMDB': 50000,
    }
    if data_name in dataset_sizes:
        nums_sample = int(dataset_sizes[data_name] / num_workers)
    if data_name == 'ANLI':
        nums_sample = int(len(tokenized_dataset['train']) / num_workers)

    import pickle
    filename = 'data_idx.data'
    if args.alpha_value == 1:
        with open(filename, 'rb') as f:
            data_idx = pickle.load(f)
    else:
        partition_labels = np.asarray(tokenized_dataset['train']['label'], dtype=np.int64)
        data_idx, _ = data_from_dirichlet(
            data_name, alpha_value, num_labels, num_workers, nums_sample,
            labels=partition_labels)

    # Force a new local Ray runtime.  Without address='local', RAY_ADDRESS or a
    # previously started cluster can schedule actors on unrelated GPUs.
    ray.init(address='local', ignore_reinit_error=True, num_gpus=num_gpus)
    if args.CNN == 'bert':
        model_path = '../glfl/BERT'
        model = BertForSequenceClassification.from_pretrained(model_path)
    elif args.CNN == 'roberta_base':
        model = build_roberta_classifier(args.model_path, num_labels)
    else:
        raise ValueError(f'Unsupported CNN: {args.CNN}')

    model = model.to(device)
    workers = [DataWorker.remote(
        i, data_idx, num_workers, lr, batch_size=batch_size, alg=alg,
        data_name=data_name, selection=selection)
        for i in range(int(num_workers * selection))]

    logger.info(
        'extra_name:%s alg:%s E:%s data_name:%s epoch:%s lr:%s CNN:%s',
        extra_name, alg, E, data_name, epoch, lr, args.CNN)
    test_loader = get_data_loader_test(data_name)
    train_loader = get_data_loader_train(data_name)
    print("@@@@@ Running synchronous parameter server training @@@@@@")

    if args.lora == 1:
        model = get_peft_model(model, lora_config)
    current_weights = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    fedlore_bases = None
    if alg == 'FedLore':
        fedlore_bases = initialize_llm_bases(model, args.r, seed, args.fedlore_scope)
        model.to('cpu')
        current_weights = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    result_list, X_list = [], []
    result_list_loss, test_list_loss = [], []
    start = time.time()
    best_acc, no_improve = 0, 0
    # Driver-owned per-client optimizer states make inheritance independent of
    # which pooled Ray actor happens to execute a client next round.
    fedlore_optimizer_states = {}
    for epochidx in range(epoch):
        start_time1 = time.time()
        if args.lr_decay == 2:
            # Cosine decay with a floor at 10% of the initial learning rate.
            progress = epochidx / max(args.epoch - 1, 1)
            cosine = 0.5 * (1 + math.cos(math.pi * progress))
            lr = args.lr * (0.1 + 0.9 * cosine)
        else:
            lr = lr * lr_decay
        index = np.arange(num_workers)
        np.random.shuffle(index)
        index = np.sort(index[:int(num_workers * selection)])
        if alg == 'FedLore':
            bases_cpu = {k: v.cpu().clone() for k, v in fedlore_bases.items()}
            ray.get([
                worker.sync_FedLore.remote(current_weights, bases_cpu, None, epochidx)
                for worker in workers
            ])
            round_results = ray.get([
                worker.update_FedLore.remote(
                    current_weights, E, int(idx), lr, epochidx,
                    fedlore_optimizer_states.get(int(idx)) if args.consis else None)
                for worker, idx in zip(workers, index)
            ])
            if args.consis:
                weights = []
                for idx, result in zip(index, round_results):
                    payload, _, optimizer_state = result
                    fedlore_optimizer_states[int(idx)] = optimizer_state
                    weights.append(payload)
            else:
                weights = round_results
            model.load_state_dict(current_weights, strict=True)
            current_weights, fedlore_bases, _ = aggregate_clients(
                model, weights, fedlore_bases, counts=[1.0] * len(weights),
                svd_method=args.fedlore_svd_method)
            model.load_state_dict(current_weights, strict=True)
        elif alg == 'Local_Galore':
            # Local GaLore clients upload only (P_i, Delta Z_i) for projected
            # matrices; reconstruct and average those updates on the server.
            weights = ray.get([
                worker.update_func.remote(alg, current_weights, E, int(idx), lr)
                for worker, idx in zip(workers, index)
            ])
            current_weights = aggregate_local_galore(
                model, weights, counts=[1.0] * len(weights))
            model.load_state_dict(current_weights, strict=True)
        else:
            weights = ray.get([
                worker.update_func.remote(alg, current_weights, E, int(idx), lr)
                for worker, idx in zip(workers, index)
            ])
            current_weights = apply_weights_fedavg(num_workers, weights, model)
            model.load_state_dict(current_weights, strict=True)

        end_time1 = time.time()
        print(epochidx, '    ', end_time1 - start_time1)
        args.i = 1
        if epochidx % args.preprint == 0:
            start_time1 = time.time()
            print('测试')
            test_loss = 0
            train_loss = 0
            accuracy, test_loss, train_loss = evaluate(model, test_loader, train_loader)
            model.to('cpu')
            torch.cuda.empty_cache()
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
            writer.add_scalar('loss median', loss_train_median, epochidx * E)
            logger.info(
                "Iter %s: accuracy=%.2f train_loss=%.5f test_loss=%.5f no_improve=%s alg=%s lr=%.7f CNN=%s data=%s",
                epochidx, accuracy, loss_train_median, test_loss, no_improve,
                args.alg, lr, args.CNN, args.data_name)
            print(
                f"Iter {epochidx}: accuracy={accuracy:.2f}, train_loss={loss_train_median:.5f}, "
                f"test_loss={test_loss:.5f}, no_improve={no_improve}, alg={args.alg}, "
                f"data={args.data_name}, lr={lr:.7f}")

            if np.isnan(loss_train_median):
                logger.info('nan~~')
                break
            X_list.append(epochidx)
            result_list.append(accuracy)
            result_list_loss.append(loss_train_median)
            test_list_loss.append(test_loss)

logger.info("Final accuracy is {:.2f}.".format(accuracy))
endtime = time.time()
logger.info('time is pass:{}'.format(endtime - start))
x = np.array(X_list)
result = np.array(result_list)
result_loss = np.array(result_list_loss)
test_list_loss = np.array(test_list_loss)
save_name = './plot/alg_{}-data_{}-E_{}-workers_{}-rounds_{}-lr_{}-selection_{}-{}-r{}-CNN{}-optimizer{}-time{}.npy'.format(
    alg, args.data_name, E, num_workers, epoch, lr, selection,
    extra_name, args.r, args.CNN, args.optimizer, endtime)
np.save(save_name, (x, result, result_loss, test_list_loss))
ray.shutdown()
