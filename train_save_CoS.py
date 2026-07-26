#!/usr/bin/env python
# -*- coding: utf-8 -*-
# Python version: 3.6
import random

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import copy
import numpy as np
from torchvision import datasets, transforms
from torchvision.models import resnet18
import torchvision
import torch
from datetime import datetime
from time import strftime
import os
import time
import json
import torch.nn as nn
from pynvml import *

from client_split_sample.sampling import mnist_iid, mnist_noniid, cifar_iid,cifar_noniid, tiny_imagenet_iid, tiny_imagenet_noniid
from client_split_sample.Dirichlet_split_datasets import split_noniid
from utils.options import args_parser
from models.Update import LocalUpdate
from models.Nets import MLP, CNNMnist, CNNCifar, CharLSTM
from models.Fed import FedWeightAvg, weight_agg
from models.test import test_img
from models.qFed import weight_agg, gradient_agg
from utils.dataset import FEMNIST, ShakeSpeare
from utils.tiny_imagenet import TinyImageNet
from utils.utils import exp_details, worst_fraction, best_fraction


# def get_available_gpus():
#     nvmlInit()
#     device_count = nvmlDeviceGetCount()
#     gpu_info = []
#     for i in range(device_count):
#         handle = nvmlDeviceGetHandleByIndex(i)
#         info = nvmlDeviceGetMemoryInfo(handle)
#         # print(f"GPU {i}:")
#         # print(f"  Total: {info.total / 1024**3:.2f} GB")
#         # print(f"  Free:  {info.free / 1024**3:.2f} GB")
#         # print(f"  Used:  {info.used / 1024**3:.2f} GB\n")
#         gpu_info.append((i, info.free/ 1024**3))
#     nvmlShutdown()
#     # print(sorted(gpu_info, key=lambda x: -x[1]))
#     return sorted(gpu_info, key=lambda x: -x[1])

# def select_gpu(min_memory=25):
#     """选择剩余内存最多的GPU"""
#     gpu_info = []
#     memory_map = get_available_gpus()
#     for gpu_id, mem_info in memory_map:
#         # print(gpu_id)
#         # print(mem_info)
#         if mem_info > min_memory:
#             gpu_info.append((gpu_id, mem_info))
#     # print(gpu_info)
#     return gpu_info

def imshow(img):
    img = img / 2 + 0.5  # 反归一化
    npimg = img.numpy()
    plt.imshow(np.transpose(npimg, (1, 2, 0)))
    plt.show()

# 可视化时反归一化（针对CIFAR10的示例）
def reverse_normalize(tensor, mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)):
    if isinstance(tensor, torch.Tensor):
        tensor = tensor.clone()
        for t, m, s in zip(tensor, mean, std):
            t.mul_(s).add_(m)  # t = t*s + m
        return tensor.permute(1, 2, 0).numpy()
    else:  # numpy array
        tensor = tensor.copy()
        for c in range(tensor.shape[-1]):
            tensor[..., c] = tensor[..., c] * std[c] + mean[c]
        return tensor

def compare_datasets(original_dataset, modified_dataset, dict_users, args, num_samples=10):
    """
    对比原始数据集和修改后数据集的可视化
    :param original_dataset: 原始数据集
    :param modified_dataset: 修改后的数据集
    :param dict_users: 用户数据索引字典
    :param args: 命令行参数
    :param num_samples: 每个客户端显示的样本数
    """
    os.makedirs('./setup/visualization/comparison', exist_ok=True)
    
    # 选择前几个客户端进行可视化
    for client_id in range(args.num_users):  # 只看前3个客户端
        indices = dict_users[client_id]
        sample_indices = random.sample(indices, min(num_samples, len(indices)))
        
        plt.figure(figsize=(15, 4))
        plt.suptitle(f'Client {client_id} Data Quality Comparison ({args.data_quality_mode})')
        
        for i, idx in enumerate(sample_indices):
            # 获取原始和修改后的样本
            orig_img, orig_label = original_dataset[idx]
            mod_img, mod_label = modified_dataset[idx]

            # orig_img = reverse_normalize(orig_img)
            # mod_img = reverse_normalize(mod_img) if torch.is_tensor(mod_img) else np.array(mod_img)
            # print(mod_img)

            # 确保值在[0,1]范围内
            orig_img = np.clip(orig_img, 0, 1)
            mod_img = np.clip(mod_img, 0, 1) if isinstance(mod_img, np.ndarray) else mod_img

            orig_img = orig_img.permute(1, 2, 0).numpy() if isinstance(orig_img, torch.Tensor) else orig_img
            mod_img = mod_img.permute(1, 2, 0).numpy() if isinstance(mod_img, torch.Tensor) else mod_img
            
            # 原始数据
            plt.subplot(2, num_samples, i+1)
            plt.imshow(orig_img)
            plt.title(f"Original\nLabel: {orig_label}")
            plt.axis('off')
            
            # 修改后数据
            plt.subplot(2, num_samples, num_samples+i+1)
            plt.imshow(mod_img)
            plt.title(f"Modified\nLabel: {mod_label}")
            plt.axis('off')
        
        plt.tight_layout()
        plt.savefig(f'./setup/visualization/comparison/client_{client_id}_comparison.png')
        plt.close()

def save_gradient(gradient, path):
    """
    保存梯度到文件
    :param gradient: 梯度
    :param path: 保存路径
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(gradient, path)

def cifar_label_skew_extreme_shard(dataset, num_users, classes_per_user=2, seed=1, num_classes=10):
    """
    Extreme label-skew partition for CIFAR-like datasets.

    Args:
        dataset: torchvision dataset with 'targets' (list/int labels) or 'train_labels'
        num_users: number of clients
        classes_per_user: how many classes each client owns (e.g., 1 or 2)
        seed: random seed for reproducibility
        num_classes: number of classes (CIFAR-10 -> 10)

    Returns:
        dict_users: {user_id: np.array(sample_indices, dtype=int)}
        user_classes: {user_id: list_of_classes}  # useful for debugging/plotting
    """
    rng = np.random.default_rng(seed)

    # 1) read labels
    if hasattr(dataset, "targets"):
        labels = np.array(dataset.targets)
    elif hasattr(dataset, "train_labels"):
        labels = np.array(dataset.train_labels)
    else:
        raise ValueError("Dataset must have 'targets' or 'train_labels' attribute.")

    n = len(labels)
    all_idxs = np.arange(n)

    # 2) collect indices per class
    class_idxs = {}
    for c in range(num_classes):
        idxs_c = all_idxs[labels == c]
        idxs_c = idxs_c.copy()
        rng.shuffle(idxs_c)
        class_idxs[c] = idxs_c.tolist()

    # 3) assign classes to users (balanced slots)
    total_slots = num_users * classes_per_user
    if total_slots < num_classes:
        raise ValueError("total_slots < num_classes: cannot cover all classes at least once.")

    base = total_slots // num_classes
    rem = total_slots % num_classes

    # each class appears 'base' times, and first 'rem' classes appear one extra time
    slots = []
    for c in range(num_classes):
        slots.extend([c] * base)
    if rem > 0:
        extra_classes = np.arange(num_classes)
        rng.shuffle(extra_classes)
        slots.extend(extra_classes[:rem].tolist())

    slots = np.array(slots, dtype=int)
    rng.shuffle(slots)

    # assign slots to users, enforce distinct classes within each user if possible
    user_classes = {u: [] for u in range(num_users)}
    ptr = 0
    for u in range(num_users):
        chosen = []
        attempts = 0
        while len(chosen) < classes_per_user:
            if ptr >= len(slots):
                # fallback: sample a class uniformly
                c = int(rng.integers(0, num_classes))
            else:
                c = int(slots[ptr])
                ptr += 1

            # enforce distinct classes within a user (only if possible)
            if c not in chosen or num_classes < classes_per_user:
                chosen.append(c)

            attempts += 1
            if attempts > 10000:
                raise RuntimeError("Failed to assign classes to users. Check parameters.")
        user_classes[u] = chosen

    # 4) distribute samples per class to the users who own that class
    dict_users = {u: [] for u in range(num_users)}

    owners = {c: [] for c in range(num_classes)}
    for u, cls in user_classes.items():
        for c in cls:
            owners[c].append(u)

    # sanity: every class must have at least one owner
    for c in range(num_classes):
        if len(owners[c]) == 0:
            raise RuntimeError(f"Class {c} has no owner. Increase total_slots or adjust assignment.")

    # split each class's indices among its owners
    for c in range(num_classes):
        idxs_c = class_idxs[c]
        us = owners[c]
        k = len(us)

        # split sizes as evenly as possible
        splits = np.array_split(np.array(idxs_c, dtype=int), k)
        for u, part in zip(us, splits):
            dict_users[u].extend(part.tolist())

    # 5) finalize: shuffle each user's indices, convert to numpy arrays
    for u in range(num_users):
        rng.shuffle(dict_users[u])
        dict_users[u] = np.array(dict_users[u], dtype=int)

        # optional sanity check: verify labels only from assigned classes
        allowed = set(user_classes[u])
        if not set(np.unique(labels[dict_users[u]])).issubset(allowed):
            raise RuntimeError(f"User {u} got labels outside assigned classes: {user_classes[u]}")

    return dict_users, user_classes

def apply_label_flip_attack(args, dataset, dict_users):
    """
    模拟恶意客户端标签反转攻击
    """
    print("=" * 50)
    print("应用标签反转攻击")
    print(f"恶意客户端比例: {args.malicious_ratio}")
    print(f"攻击模式: {args.flip_mode}")
    print(f"反转策略: {args.flip_strategy}")
    
    # 1. 设置恶意客户端数量
    num_malicious = max(1, int(args.num_users * args.malicious_ratio))
    num_malicious = min(num_malicious, args.num_users - 1)  # 至少保留一个诚实客户端
    
    # 随机选择恶意客户端
    malicious_clients = random.sample(range(args.num_users), num_malicious)
    print(f"恶意客户端ID: {sorted(malicious_clients)}")
    
    # 2. 确保标签是张量
    if isinstance(dataset.targets, list):
        dataset.targets = torch.tensor(dataset.targets)
    
    # 3. 统计原始标签分布（用于验证）
    original_labels = dataset.targets.clone()
    
    # 4. 预定义混淆对（针对MNIST，模拟常见误分类）
    # 例如：3↔8, 7↔1, 5↔6 是MNIST中常见的混淆对
    # confusion_pairs = {0:6, 1:7, 2:8, 3:5, 4:9, 5:3, 6:0, 7:1, 8:2, 9:4}
    confusion_pairs = {
    0: 6,  # 0和6形状相似（圆形/椭圆形）
    1: 7,  # 1和7在某些字体下相似
    2: 7,  # 2和7有时混淆
    3: 8,  # 3和8形状相似
    4: 9,  # 4和9相似
    5: 6,  # 5和6相似
    6: 5,  # 双向混淆
    7: 1,  # 双向混淆
    8: 3,  # 双向混淆
    9: 4   # 双向混淆
}
    
    total_flipped = 0
    
    # 5. 对每个恶意客户端执行攻击
    for client_id in malicious_clients:
        indices = dict_users[client_id]
        
        # 修复：确保indices是Python列表格式
        if isinstance(indices, np.ndarray):
            indices = indices.tolist()
        elif torch.is_tensor(indices):
            indices = indices.tolist()
        elif isinstance(indices, range):
            indices = list(indices)
        # 确保indices是可迭代的Python列表
        indices = list(indices)
        
        # 6. 确定反转比例
        if args.flip_mode == 'full':
            flip_ratio = 1.0  # 完全反转
        else:
            flip_ratio = args.flip_ratio  # 部分反转
        
        flip_count = int(flip_ratio * len(indices))
        flip_count = min(flip_count, len(indices))  # 防止超过数据量
        
        if flip_count > 0:
            # 随机选择要反转的样本
            flip_indices = random.sample(indices, flip_count)
            
            # 7. 执行标签反转
            for idx in flip_indices:
                original_label = dataset.targets[idx].item()
                
                # 选择反转策略
                if args.flip_strategy == 'symmetric':
                    # 对称反转：0↔9, 1↔8, 2↔7, ...
                    new_label = args.num_classes - 1 - original_label
                
                elif args.flip_strategy == 'targeted':
                    # 定向反转：使用预定义的混淆对
                    new_label = confusion_pairs.get(original_label, 
                                                   (original_label + 1) % args.num_classes)
                
                else:  # random
                    # 随机但确保错误
                    candidates = list(range(args.num_classes))
                    candidates.remove(original_label)
                    new_label = random.choice(candidates)
                
                dataset.targets[idx] = new_label
            
            total_flipped += len(flip_indices)
            
            # 打印客户端攻击统计
            client_flip_ratio = len(flip_indices) / len(indices) * 100
            print(f"客户端 {client_id:2d}: 反转了 {len(flip_indices):4d}/{len(indices):4d} 个样本 ({client_flip_ratio:.1f}%)")
    
    # 8. 统计攻击效果
    attacked_count = (dataset.targets != original_labels).sum().item()
    attack_ratio = attacked_count / len(dataset) * 100
    
    print("-" * 50)
    print(f"总共反转标签: {total_flipped} 个样本")
    print(f"数据集整体受影响比例: {attack_ratio:.2f}%")
    print("=" * 50)
    return dataset, malicious_clients

def split_noniid_simple(train_labels, alpha, n_clients, min_samples=10):
    '''
    稳定的Dirichlet分布划分，避免NaN和样本过少的问题
    '''
    n_classes = train_labels.max() + 1
    n_samples = len(train_labels)
    
    # 初始化结果
    client_idcs = [np.array([], dtype=np.int64) for _ in range(n_clients)]
    
    # 按类别分组样本索引
    class_idcs = [np.argwhere(train_labels == y).flatten() 
                  for y in range(n_classes)]
    
    # 第一步：确保每个客户端至少从每个类别获得1个样本（如果有）
    for class_idx in range(n_classes):
        indices = class_idcs[class_idx]
        if len(indices) > 0:
            np.random.shuffle(indices)
            # 每个客户端分配至少1个该类别的样本
            for client_idx in range(min(n_clients, len(indices))):
                if len(indices) > 0:
                    sample_idx = indices[0]
                    client_idcs[client_idx] = np.append(client_idcs[client_idx], sample_idx)
                    indices = indices[1:]
                    class_idcs[class_idx] = indices
    
    # 第二步：使用Dirichlet分布分配剩余样本
    for class_idx in range(n_classes):
        indices = class_idcs[class_idx]
        if len(indices) < 2:  # 如果样本太少，直接分配给随机客户端
            if len(indices) == 1:
                client_idx = np.random.randint(n_clients)
                client_idcs[client_idx] = np.append(client_idcs[client_idx], indices[0])
            continue
        
        # 生成Dirichlet分布
        while True:
            try:
                fracs = np.random.dirichlet([alpha] * n_clients)
                break
            except:
                # 如果生成失败，使用均匀分布
                fracs = np.ones(n_clients) / n_clients
                break
        
        # 确保概率有效
        if np.any(np.isnan(fracs)) or fracs.sum() <= 0:
            fracs = np.ones(n_clients) / n_clients
        
        # 分配样本
        counts = (fracs * len(indices)).astype(int)
        total_allocated = counts.sum()
        
        # 调整分配数量
        if total_allocated < len(indices):
            # 补充分配
            remainder = len(indices) - total_allocated
            # 按概率分配剩余样本
            for _ in range(remainder):
                client_idx = np.random.choice(n_clients, p=fracs/fracs.sum() if fracs.sum() > 0 else None)
                counts[client_idx] += 1
        elif total_allocated > len(indices):
            # 减少分配
            while total_allocated > len(indices) and counts.sum() > 0:
                idx = np.random.choice(np.where(counts > 0)[0])
                counts[idx] -= 1
                total_allocated -= 1
        
        # 执行分配
        np.random.shuffle(indices)
        start = 0
        for client_idx in range(n_clients):
            if counts[client_idx] > 0:
                end = start + counts[client_idx]
                if end <= len(indices):
                    client_idcs[client_idx] = np.append(client_idcs[client_idx], indices[start:end])
                    start = end
    
    # 第三步：确保每个客户端有最小样本数
    for client_idx in range(n_clients):
        if len(client_idcs[client_idx]) < min_samples:
            # 从其他客户端借样本
            needed = min_samples - len(client_idcs[client_idx])
            borrowed = 0
            
            # 随机从其他客户端借样本
            other_clients = [i for i in range(n_clients) if i != client_idx]
            np.random.shuffle(other_clients)
            
            for other_idx in other_clients:
                if len(client_idcs[other_idx]) > min_samples:
                    available = len(client_idcs[other_idx]) - min_samples
                    to_borrow = min(available, needed - borrowed)
                    
                    if to_borrow > 0:
                        borrow_idx = np.random.choice(
                            client_idcs[other_idx], 
                            to_borrow, 
                            replace=False
                        )
                        client_idcs[client_idx] = np.append(client_idcs[client_idx], borrow_idx)
                        client_idcs[other_idx] = np.setdiff1d(client_idcs[other_idx], borrow_idx)
                        borrowed += to_borrow
                        
                        if borrowed >= needed:
                            break
    
    # 第四步：打乱每个客户端的样本顺序
    for client_idx in range(n_clients):
        np.random.shuffle(client_idcs[client_idx])
    
    return {i: set(client_idcs[i]) for i in range(n_clients)}

if __name__ == '__main__':
    # os.environ["CUDA_VISIBLE_DEVICES"] = "1"  # 只使用 GPU 1
    # print(torch.cuda.device_count())  # 应该 >= 2
    # print(torch.cuda.get_device_name(1))  # 应该返回第二张 GPU 的名称
    # parse args
    args = args_parser()
    args.method = "train_save_model"
    
    # available_gpus = select_gpu()
    # # 使用剩余内存最多的GPU作为主GPU
    # args.gpu = available_gpus[0][0]
    # exp_details(args)  # 打印超参数
    # available_gpus = select_gpu()
    # print(available_gpus)
    # if not available_gpus:
    #     raise RuntimeError("No available GPUs found")
    
    # # 使用剩余内存最多的GPU作为主GPU
    # main_gpu = available_gpus[0][0]
    # args.device = torch.device(f'cuda:{main_gpu}')
    # torch.cuda.set_device(main_gpu)
    # print(f"Using GPU {main_gpu} as main device")
    args.device = torch.device('cuda:{}'.format(args.gpu) if torch.cuda.is_available() and args.gpu != -1 else 'cpu')
    if args.dataset == 'tiny_imagenet':
        args.num_classes = 200
        args.bs_test = 1024
        args.bs_train = 1024
        args.local_ep = 5
    print(args.device)
    # load dataset and split users
    if args.dataset == 'mnist':
        trans_mnist = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])
        dataset_train = datasets.MNIST('./data/mnist/', train=True, download=True, transform=trans_mnist)  #训练集
        dataset_test = datasets.MNIST('./data/mnist/', train=False, download=True, transform=trans_mnist)  #测试集
        # sample users
        if args.iid:
            print("iid")
            dict_users = mnist_iid(dataset_train, args.num_users)  # 为用户分配iid数据
        else:
            if args.dirichlet != 0:
                print("non-iid->dirichlet")
                labels_train = np.array(dataset_train.targets)
                dict_users = split_noniid(labels_train, args.dirichlet, args.num_users)
            else:
                print("non-iid->shard")
                dict_users = mnist_noniid(dataset_train, args.num_users)  # 否则为用户分配non-iid数据
    elif args.dataset == 'cifar':
        trans_cifar = transforms.Compose([transforms.ToTensor()])    # , transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        dataset_train = datasets.CIFAR10('./data/cifar', train=True, download=True, transform=trans_cifar)  #训练集
        dataset_test = datasets.CIFAR10('./data/cifar', train=False, download=True, transform=trans_cifar)  #测试集
        if args.iid:
            print("iid")
            dict_users = cifar_iid(dataset_train, args.num_users)  # 为用户分配iid数据
        else:
            if args.dirichlet != 0:
                if hasattr(args, 'malicious_ratio') and args.malicious_ratio > 0:
                    print("non-iid->dirichlet")
                    labels_train = np.array(dataset_train.targets)
                    dict_users = split_noniid_simple(labels_train, args.dirichlet, args.num_users)
                    # print(dict_users)
                else:
                    print("dirichlet:", args.dirichlet)
                    labels_train = np.array(dataset_train.targets)
                    # print(labels_train)
                    dict_users = split_noniid_simple(labels_train, args.dirichlet, args.num_users)
            else:
                print("shard")
                # dict_users = cifar_label_skew_extreme_shard(dataset_train, args.num_users)
                dict_users, user_classes = cifar_label_skew_extreme_shard(dataset_train, num_users=10, classes_per_user=3, seed=0)
                print(user_classes)  # 看看每个客户端拿到哪两类
    elif args.dataset == 'tiny_imagenet':
        trans_tiny_imagenet = transforms.Compose([transforms.ToTensor(),transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])])
        dataset_train = TinyImageNet('./data/tiny-imagenet-200', split='train', download=False, transform=trans_tiny_imagenet)
        dataset_test = TinyImageNet('./data/tiny-imagenet-200', split='val', download=False, transform=trans_tiny_imagenet)
        if args.iid:
            print("iid")
            dict_users = tiny_imagenet_iid(dataset_train, args.num_users)  # 为用户分配iid数据
        else:
            if args.dirichlet != 0:
                print("dirichlet:", args.dirichlet)
                labels_train = np.array(dataset_train.targets)
                # print(labels_train)
                dict_users = split_noniid(labels_train, args.dirichlet, args.num_users)
            else:
                print("shard")
                dict_users = tiny_imagenet_noniid(dataset_train, args.num_users)

    elif args.dataset == 'shakespeare':
        dataset_train = ShakeSpeare(train=True)
        dataset_test = ShakeSpeare(train=False)
        dict_users = dataset_train.get_client_dic()
        args.num_users = len(dict_users)
        if args.iid:
            exit('Error: ShakeSpeare dataset is naturally non-iid')
        else:
            print("Warning: The ShakeSpeare dataset is naturally non-iid, you do not need to specify iid or non-iid")
    else:
        exit('Error: unrecognized dataset')

    original_train = copy.deepcopy(dataset_train)

    for key,value in dict_users.items():
        print(key, len(dict_users[key]))
    
    # 应用标签反转攻击（如果启用）
    if hasattr(args, 'malicious_ratio') and args.malicious_ratio > 0:
        dataset_train, malicious_clients = apply_label_flip_attack(args, dataset_train, dict_users)
        
        # 将恶意客户端信息保存到args中，供后续使用
        args.malicious_clients = malicious_clients
        
        # 验证攻击效果
        # print("\n验证攻击效果:")
        # changed_indices = (dataset_train.targets != original_train.targets).nonzero(as_tuple=True)[0]
        # if len(changed_indices) > 0:
        #     sample_idx = changed_indices[0].item()
        #     print(f"示例: 索引 {sample_idx}")
        #     print(f"  原始标签: {original_train.targets[sample_idx].item()}")
        #     print(f"  攻击后标签: {dataset_train.targets[sample_idx].item()}")
        
        print("\n验证攻击效果:")
        # 确保是 Tensor 格式
        targets_now = torch.as_tensor(dataset_train.targets)
        targets_orig = torch.as_tensor(original_train.targets)

        # 使用 torch.where 替代 .nonzero() 更加稳健
        diff = (targets_now != targets_orig)
        changed_indices = torch.where(diff)[0] 

        if len(changed_indices) > 0:
            sample_idx = changed_indices[0].item()
            print(f"示例: 索引 {sample_idx}")
            print(f"  原始标签: {targets_orig[sample_idx].item()}")
            print(f"  攻击后标签: {targets_now[sample_idx].item()}")
        
        # 统计各客户端攻击情况
        print("\n各客户端数据统计:")
        for i in range(args.num_users):
            client_indices = dict_users[i]
            if torch.is_tensor(client_indices):
                client_indices = client_indices.tolist()
            
            # 统计该客户端被修改的样本数
            client_changed = sum(1 for idx in client_indices 
                                if dataset_train.targets[idx] != original_train.targets[idx])
            
            client_type = "恶意" if i in malicious_clients else "诚实"
            print(f"客户端 {i:2d} ({client_type}): {len(client_indices):4d} 个样本, "
                f"被修改: {client_changed:4d} 个")

        

    # 更新后的字典保存
    # print(dict_users)
    new_dict_users = {}
    for key,value in dict_users.items():
        new_dict_users[key] = [int(x) for x in value]
    # 打印每个用户的数据量
    for key in new_dict_users.keys():
        print(key, len(new_dict_users[key]))
    # print(new_dict_users)
    with open('./setup/dict_users.json', 'w') as f:
        f.truncate(0)
        json.dump(new_dict_users, f)
    with open('dict_users.txt', 'a') as f:  # 备份dict_users.json文件到txt
        f.write('seed:' + str(args.seed) + '\n')
        f.write('dataset:' + str(args.dataset) + '\n')
        f.write('model:' + str(args.model) + '\n')
        json.dump(new_dict_users, f)
    

    if args.dataset == 'mnist':
        img_size = [1,28,28]
    elif args.dataset == 'cifar':
        img_size = [3,32,32]
    elif args.dataset == 'tiny_imagenet':
        img_size = [3,64,64]  # Tiny ImageNet 的图像大小通常是 64x64
    # print(img_size)

    # build model
    if args.model == 'cnn' and args.dataset == 'cifar':
        net_glob = CNNCifar(args=args).to(args.device)
    elif args.model == 'cnn' and (args.dataset == 'mnist' or args.dataset == 'fashion-mnist'):
        net_glob = CNNMnist(args=args).to(args.device)
    elif args.model == 'resnet' and args.dataset == 'tiny_imagenet':
        # resnet18_model = resnet18(pretrained=True, num_classes=args.num_classes)
        # resnet18_model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        # resnet18_model.maxpool = nn.Identity()
        resnet18_model = resnet18(pretrained=True)
        resnet18_model.fc = torch.nn.Linear(512, args.num_classes)
        net_glob = resnet18_model.to(args.device)
    elif args.dataset == 'shakespeare' and args.model == 'lstm':
        net_glob = CharLSTM().to(args.device)
    elif args.model == 'mlp':
        len_in = 1
        for x in img_size:
            len_in *= x
        net_glob = MLP(dim_in=len_in, dim_hidden=64, dim_out=args.num_classes).to(args.device)
    else:
        exit('Error: unrecognized model')
    print(net_glob)
    # print('Number of clients: {:3d}'.format(args.num_users))

    # torch.save(net_glob, './setup/model.pth')

    # print("初始化完成！")

    # loaded_model = torch.load('./setup/model.pth')

    # 创建梯度保存目录
    
    gradient_dir = './gradient_cache'
    os.makedirs(gradient_dir, exist_ok=True)

    w_glob = net_glob.state_dict()
    torch.save(net_glob.state_dict(), f'{gradient_dir}/global_model/model_epoch_0.pth')

    
    for iter in range(args.epochs):

        loss_locals = []  # 对于每一个epoch，初始化worker的损失
        gradient_locals = []  # 存储客户端本地权重

        net_glob.train()
        idxs_users = [i for i in range(args.num_users)]
        
        for idx in idxs_users:  # 对于选取的m个worker
            print(idx)
            local = LocalUpdate(args=args, dataset=dataset_train, idxs=dict_users[int(idx)]) # 对每个worker进行本地更新
            update, loss = local.gradient_train(net=copy.deepcopy(net_glob).to(args.device)) # 本地训练的weight和loss  ##第5行完成
            # 保存梯度到文件
            grad_path = os.path.join(gradient_dir, f'epoch_{iter}_client_{idx}.pt')
            save_gradient(update, grad_path)
 
            gradient_locals.append(copy.deepcopy(update))
            loss_locals.append(copy.deepcopy(loss))

        local_data_volume = [len(dict_users[int(cid)]) for cid in idxs_users]
        total_data_volume = sum(local_data_volume)
        weights = [l_d_v / total_data_volume for l_d_v in local_data_volume]

        w_glob = gradient_agg(gradient_locals, weights, w_glob)
        net_glob.load_state_dict(w_glob)
        # print(gradient_locals)

        # print loss
        loss_avg = sum(loss_locals) / len(loss_locals)
        print('Round {:3d}, Average loss {:.3f}'.format(iter, loss_avg))
        # loss_train_list.append(loss_avg)

        # acc
        net_glob.eval()
        
        acc_test, loss_test = test_img(net_glob, dataset_test, args, "test_dataset")
        print("###############")
        # acc_train, loss_train = test_img(net_glob, dataset_train, args, "train_dataset")
        # print(acc_test, acc_train, loss_train, loss_test)
        # print("Epoch {} Training accuracy: {:.2f}".format(iter, acc_train))
        print("Epoch {} Testing accuracy: {}".format(iter, acc_test))

        torch.save(net_glob.state_dict(), f'{gradient_dir}/global_model/model_epoch_{iter+1}.pth')
        print("Training completed. Gradients saved to", gradient_dir)



        