# 导入模块
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets, transforms
import pandas as pd
from collections import Counter
from copy import deepcopy
import dataset as local_datasets
from datasets import load_dataset

import numpy as np
import matplotlib.pyplot as plt



#dataset_path = './data/cola'
#dataset = load_dataset(dataset_path)
#train_dataset = dataset["train"]

def find_cls(inter_sum, rnd):
    for i in range(len(inter_sum)):
        if rnd<inter_sum[i]:
            break
    return i - 1

def get_tag(data_name):
    transform_train = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])

    if data_name == 'SVHN':
        transform_train = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))  # 归一化
        ])
        train_dataset = datasets.SVHN(root='./data', split='train', download=True, transform=transform_train)


    if data_name == 'FashionMNIST':
        transform_train = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))])
        train_dataset= datasets.FashionMNIST(root='./data', train=True, download=True, transform=transform_train)
    if data_name =='CIFAR10':
        train_dataset = datasets.CIFAR10(
            "./data",
            train=True,
            download=True,
            transform=transform_train)
    elif data_name == 'CIFAR100':
        train_dataset = datasets.cifar.CIFAR100(
            "./data",
            train=True,
            download=True,
            transform=transform_train)
    elif data_name =='EMNIST1':
        train_dataset = datasets.EMNIST(
            "./data",
            split='byclass',
            train=True,
            download=True,
            transform=transforms.ToTensor())
    elif data_name =='EMNIST':
        train_dataset = datasets.EMNIST(
            "./data",
            #split='mnist',
            split='balanced',
            #split='byclass',
            train=True,
            download=True,
            transform=transforms.ToTensor())
    elif data_name =='MNIST':
        train_dataset = datasets.EMNIST(
            "./data",
            split='mnist',
            #split='balanced',
            #split='byclass',
            train=True,
            download=True,
            transform=transforms.ToTensor())
    if data_name == 'tiny-imagenet':
        transform_train = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize([0.4802, 0.4481, 0.3975], [0.2770, 0.2691, 0.2821]),
        ])
        train_dataset = local_datasets.TinyImageNetDataset(
            root=os.path.join('./data', 'tiny_imagenet'),
            split='train',
            transform=transform_train
        )
    if data_name == 'imagenet':
        transform_train = transforms.Compose([
            transforms.RandomRotation(10),  # RandomRotation 추가
            transforms.RandomCrop(64, padding=4),
            transforms.RandomResizedCrop((224, 224)),
            # resize 256_comb_coteach_OpenNN_CIFAR -> random_crop 224 ==> crop 32, padding 4
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize([0.4802, 0.4481, 0.3975], [0.2770, 0.2691, 0.2821]),
        ])
        train_dataset = local_datasets.TinyImageNetDataset(
            root=os.path.join('./data', 'tiny-imagenet-200'),
            split='train',
            transform=transform_train
        )


    if data_name == 'sst2':
        dataset_path = './data/sst2'
        dataset = load_dataset(dataset_path)
        train_dataset = dataset["train"]
        #train_dataset.set_format(type="torch", columns=["input_ids", "attention_mask", "label"])
    if data_name == 'QQP':
        dataset_path = './data/QQP'
        dataset = load_dataset(dataset_path)
        train_dataset = dataset["train"]


    if data_name == 'MNLI':
        dataset_path = './data/MNLI'
        dataset = load_dataset(dataset_path)
        train_dataset = dataset["train"]

    if data_name == 'STS-B':
        dataset_path = './data/sts-b'
        dataset = load_dataset(dataset_path)
        train_dataset = dataset["train"]

    if data_name == 'WNLI':
        dataset_path = './data/WNLI'
        dataset = load_dataset(dataset_path)
        train_dataset = dataset["train"]

    if data_name == 'RTE':
        dataset_path = './data/RTE'
        dataset = load_dataset(dataset_path)
        train_dataset = dataset["train"]

    if data_name == 'MRPC':
        dataset_path = './data/MRPC'
        dataset = load_dataset(dataset_path)
        train_dataset = dataset["train"]

    if data_name == 'qnli':
        dataset_path = './data/qnli'
        dataset = load_dataset(dataset_path)
        train_dataset = dataset["train"]
    if data_name == 'cola':
        dataset_path = './data/cola'
        dataset = load_dataset(dataset_path)
        dataset = dataset.rename_column("Acceptability", "label")
        train_dataset = dataset["train"]
    if data_name == 'SNLI':
        dataset_path = './data/SNLI'
        dataset = load_dataset(dataset_path)
        train_dataset = dataset["train"]
        train_dataset = train_dataset.filter(lambda example: example["label"] != -1)
    if data_name == 'AG_News':
        dataset_path = './data/AG_News'
        dataset = load_dataset(dataset_path)
        train_dataset = dataset["train"]
    if data_name == 'DBPedia_14':
        dataset_path = './data/DBPedia_14'
        dataset = load_dataset(dataset_path)
        train_dataset = dataset["train"]
        #train_dataset = train_dataset.filter(lambda example: example["label"] != -1)
    if data_name == 'IMDB':
        dataset_path = './data/IMDB'
        dataset = load_dataset(dataset_path)
        train_dataset = dataset["train"]
    if data_name == 'ANLI':
        dataset_path = './data/ANLI'
        dataset = load_dataset(dataset_path)
        train_dataset = dataset["train"]



    if data_name in['sst2','qnli','MRPC','RTE','WNLI','STS-B','MNLI','STS-B','cola', 'QQP','SNLI','AG_News','DBPedia_14','IMDB','ANLI']:
        id2targets = [train_dataset[i]['label'] for i in range(len(train_dataset))]
    else:
        id2targets =[train_dataset[i][1] for i in range(len(train_dataset))]
    targets = np.array(id2targets)
    # counter = Counter(targets)
    # print(counter)
    sort_index = np.argsort(targets)

    return id2targets, sort_index


import numpy as np
from collections import Counter
from typing import List, Tuple

def data_from_dirichlet(
        data_name: str,
        alpha_value: float,
        nums_cls: int,
        nums_wk: int,
        nums_sample: int = None,
        seed: int = 42,
        labels=None
) -> Tuple[List[List[int]], List[float]]:
    """Official-style class-wise Dirichlet partition.

    For every class, a Dirichlet(alpha) vector over clients is sampled and
    the complete class index list is split without replacement. Consequently
    every training example is assigned exactly once and client sizes may vary.
    ``nums_sample`` is retained only for API compatibility and is ignored.
    """
    if alpha_value <= 0 or nums_cls < 1 or nums_wk < 1:
        raise ValueError('alpha_value, nums_cls and nums_wk must be positive')
    rng = np.random.default_rng(seed)
    if labels is None:
        id2targets, sorted_indices = get_tag(data_name)
    else:
        id2targets = np.asarray(labels, dtype=np.int64).tolist()
        sorted_indices = np.argsort(np.asarray(id2targets))

    # Project convention: alpha=1 denotes random IID partition rather than
    # Dirichlet(alpha=1). Shuffle all examples once, then split without
    # replacement; client sizes differ by at most one sample.
    if alpha_value == 1:
        shuffled = rng.permutation(len(id2targets))
        data_idx = [part.astype(np.int64).tolist()
                    for part in np.array_split(shuffled, nums_wk)]
        std_list = []
        labels_array = np.asarray(id2targets)
        for indices in data_idx:
            counts = np.bincount(labels_array[indices], minlength=nums_cls)
            std_list.append(float(counts.std(ddof=0)))
        for idx, samples in enumerate(data_idx[:min(5, nums_wk)]):
            print(f'Client {idx} label histogram →', Counter(labels_array[samples].tolist()))
        print('IID client sample sizes:', [len(x) for x in data_idx])
        print('mean label std:', float(np.mean(std_list)))
        return data_idx, std_list

    class_indices = [[] for _ in range(nums_cls)]
    for idx in sorted_indices:
        label = int(id2targets[int(idx)])
        if label < 0 or label >= nums_cls:
            raise ValueError(f'label {label} outside [0, {nums_cls})')
        class_indices[label].append(int(idx))

    n_total = len(id2targets)
    capacities = np.full(nums_wk, n_total // nums_wk, dtype=np.int64)
    capacities[:n_total % nums_wk] += 1
    data_idx = [[] for _ in range(nums_wk)]
    for cls_indices in class_indices:
        if not cls_indices: continue
        cls_indices = np.asarray(cls_indices, dtype=np.int64); rng.shuffle(cls_indices)
        remaining = len(cls_indices)
        proportions = rng.dirichlet(np.full(nums_wk, alpha_value, dtype=np.float64))
        proportions[capacities <= 0] = 0; proportions /= proportions.sum()
        expected = proportions * remaining
        counts = np.minimum(np.floor(expected).astype(np.int64), capacities)
        left = remaining - int(counts.sum())
        while left:
            candidates = np.flatnonzero(capacities - counts > 0)
            scores = expected[candidates] - counts[candidates] + rng.random(len(candidates))*1e-12
            counts[int(candidates[np.argmax(scores)])] += 1; left -= 1
        offset = 0
        for client, count in enumerate(counts):
            count = int(count); data_idx[client].extend(cls_indices[offset:offset+count].tolist()); capacities[client] -= count; offset += count
    if np.any(capacities): raise RuntimeError(f'Unfilled capacities: {capacities.tolist()}')
    for indices in data_idx: rng.shuffle(indices)

    std_list = []
    for indices in data_idx:
        counts = np.bincount(np.asarray(id2targets)[indices], minlength=nums_cls)
        std_list.append(float(counts.std(ddof=0)))
    for idx, samples in enumerate(data_idx[:min(5, nums_wk)]):
        print(f'Client {idx} label histogram →', Counter(np.asarray(id2targets)[samples].tolist()))
    print('client sample sizes:', [len(x) for x in data_idx])
    print('mean label std:', float(np.mean(std_list)))
    return data_idx, std_list

