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


def get_available_gpus():
    nvmlInit()
    device_count = nvmlDeviceGetCount()
    gpu_info = []
    for i in range(device_count):
        handle = nvmlDeviceGetHandleByIndex(i)
        info = nvmlDeviceGetMemoryInfo(handle)
        # print(f"GPU {i}:")
        # print(f"  Total: {info.total / 1024**3:.2f} GB")
        # print(f"  Free:  {info.free / 1024**3:.2f} GB")
        # print(f"  Used:  {info.used / 1024**3:.2f} GB\n")
        gpu_info.append((i, info.free/ 1024**3))
    nvmlShutdown()
    # print(sorted(gpu_info, key=lambda x: -x[1]))
    return sorted(gpu_info, key=lambda x: -x[1])

def select_gpu(min_memory=25):
    """选择剩余内存最多的GPU"""
    gpu_info = []
    memory_map = get_available_gpus()
    for gpu_id, mem_info in memory_map:
        # print(gpu_id)
        # print(mem_info)
        if mem_info > min_memory:
            gpu_info.append((gpu_id, mem_info))
    # print(gpu_info)
    return gpu_info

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

if __name__ == '__main__':
    # os.environ["CUDA_VISIBLE_DEVICES"] = "1"  # 只使用 GPU 1
    # print(torch.cuda.device_count())  # 应该 >= 2
    # print(torch.cuda.get_device_name(1))  # 应该返回第二张 GPU 的名称
    # parse args
    args = args_parser()
    args.method = "train_save_model"
    available_gpus = select_gpu()
    # 使用剩余内存最多的GPU作为主GPU
    args.gpu = available_gpus[0][0]
    exp_details(args)  # 打印超参数
    available_gpus = select_gpu()
    print(available_gpus)
    if not available_gpus:
        raise RuntimeError("No available GPUs found")
    
    # 使用剩余内存最多的GPU作为主GPU
    main_gpu = available_gpus[0][0]
    args.device = torch.device(f'cuda:{main_gpu}')
    torch.cuda.set_device(main_gpu)
    print(f"Using GPU {main_gpu} as main device")
    # args.device = torch.device('cuda:{}'.format(args.gpu) if torch.cuda.is_available() and args.gpu != -1 else 'cpu')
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
                print("dirichlet")
                labels_train = np.array(dataset_train.targets)
                print(labels_train)
                dict_users = split_noniid(labels_train, args.dirichlet, args.num_users)
            else:
                print("shard")
                dict_users = cifar_noniid(dataset_train, args.num_users)
    elif args.dataset == 'tiny_imagenet':
        trans_tiny_imagenet = transforms.Compose([transforms.ToTensor(),transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])])
        dataset_train = TinyImageNet('./data/tiny-imagenet-200', split='train', download=True, transform=trans_tiny_imagenet)
        dataset_test = TinyImageNet('./data/tiny-imagenet-200', split='val', download=True, transform=trans_tiny_imagenet)
        if args.iid:
            print("iid")
            dict_users = tiny_imagenet_iid(dataset_train, args.num_users)  # 为用户分配iid数据
        else:
            if args.dirichlet != 0:
                print("dirichlet")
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



        