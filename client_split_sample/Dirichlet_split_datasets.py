import torch
import numpy as np
from torchvision import datasets
import matplotlib.pyplot as plt


def split_noniid(train_labels, alpha, n_clients):
    '''
    参数为alpha的Dirichlet分布将数据索引划分为n_clients个子集
    '''
    n_classes = train_labels.max()+1  # 共有多少类
    label_distribution = np.random.dirichlet([alpha]*n_clients, n_classes)
    # (K, N)的类别标签分布矩阵X，记录每个client占有每个类别的多少   每一行是一类

    class_idcs = [np.argwhere(train_labels==y).flatten() 
           for y in range(n_classes)]
    # 记录每个K个类别对应的样本下标

    client_idcs = [[] for _ in range(n_clients)]
    # 记录N个client分别对应样本集合的索引
    for c, fracs in zip(class_idcs, label_distribution):
        # np.split按照比例将类别为k的样本划分为了N个子集
        # for i, idcs 为遍历第i个client对应样本集合的索引
        for i, idcs in enumerate(np.split(c, (np.cumsum(fracs)[:-1]*len(c)).astype(int))):
            client_idcs[i] += [idcs]

    client_idcs = [np.concatenate(idcs) for idcs in client_idcs]
    return {i: set(client_idcs[i]) for i in range(n_clients)}
    # return client_idcs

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

def dirichlet_noniid(train_labels, alpha, n_clients):
    '''
    参数为alpha的Dirichlet分布将数据索引划分为n_clients个子集
    '''
    n_classes = train_labels.max()+1  # 共有多少类
    label_distribution = np.random.dirichlet([alpha]*n_clients, n_classes)
    # (K, N)的类别标签分布矩阵X，记录每个client占有每个类别的多少   每一行是一类

    class_idcs = [np.argwhere(train_labels==y).flatten() 
           for y in range(n_classes)]
    # 记录每个K个类别对应的样本下标

    client_idcs = [[] for _ in range(n_clients)]
    # 记录N个client分别对应样本集合的索引
    for c, fracs in zip(class_idcs, label_distribution):
        # np.split按照比例将类别为k的样本划分为了N个子集
        # for i, idcs 为遍历第i个client对应样本集合的索引
        for i, idcs in enumerate(np.split(c, (np.cumsum(fracs)[:-1]*len(c)).astype(int))):
            client_idcs[i] += [idcs]

    client_idcs = [np.concatenate(idcs) for idcs in client_idcs]
    # return {i: set(client_idcs[i]) for i in range(n_clients)}
    return client_idcs


if __name__ == "__main__":

    N_CLIENTS = 10
    DIRICHLET_ALPHA = 1.0

    train_data = datasets.MNIST('./data/mnist/', train=True, download=True)
    test_data = datasets.MNIST('./data/mnist/', download=True, train=False)
    n_channels = 1


    input_size, num_class = train_data.data[0].shape[0],  len(train_data.classes)


    train_labels = np.array(train_data.targets)

    # 我们让每个client不同label的样本数量不同，以此做到Non-IID划分
    client_idcs = split_noniid(train_labels, alpha=DIRICHLET_ALPHA, n_clients=N_CLIENTS)

    print(client_idcs)
    a = np.array(client_idcs)
    # new_array=[]

    print(a.shape)
    print(a)
    # for i in range(N_CLIENTS):
    #     new_array.append(len(a[i]))
    # print(new_array)
    # new_array=list(new_array)


    # # 展示不同client的不同label的数据分布
    # plt.figure(figsize=(20,3))
    # plt.hist([train_labels[idc]for idc in client_idcs], stacked=True, 
    #         bins=np.arange(min(train_labels)-0.5, max(train_labels) + 1.5, 1),
    #         label=["Client {}".format(i) for i in range(N_CLIENTS)], rwidth=0.5)
    # plt.xticks(np.arange(num_class), train_data.classes)
    # plt.legend()
    # plt.show()

    # plt.figure(figsize=(20,3))
    # plt.hist(new_array, stacked=True, 
    #         bins=100,
    #          rwidth=0.5)
    # plt.xticks(np.arange(num_class), train_data.classes)
    # plt.legend()
    # plt.show()