# sourcery skip: identity-comprehension
from scipy.special import comb
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import copy
import numpy as np
from torchvision import datasets, transforms
import torch
from datetime import datetime
from time import strftime
import time
from tqdm import tqdm
from collections import defaultdict
import random
from pynvml import *

from client_split_sample.sampling import mnist_iid, mnist_noniid, cifar_iid, cifar_noniid
from utils.options import args_parser
from client_split_sample.Dirichlet_split_datasets import split_noniid, split_noniid_simple
from client_split_sample.sampling_by_proportion import sample_by_proportion
from models.Update import LocalUpdate
from utils.weight_cal import para_diff_cal, float_mulpty_OrderedDict, normal_test
from models.Nets import MLP, CNNMnist, CNNCifar, CharLSTM
from models.qFed import weight_agg, gradient_agg
from models.test import test_img
from utils.dataset import ShakeSpeare
from utils.utils import exp_details, worst_fraction, best_fraction
from utils.shapley import all_subsets, list2str, cal_shapley, shapley_rank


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

def select_gpu(min_memory=10):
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

def cal_contribution_of_stratum(utility, N):
    """
    :param utility: a dictionary with keys being tuples. (1,2,3) means that the trainset 1,2 and 3 are used,
    and the values are the accuracies from training on a combination of these trainsets
    :param N: total number of data contributors
    :returns the dictionary with the shapley values of the data, eg: {1: 0.2, 2: 0.4, 3: 0.4}
    """
    contribution = [[]for _ in range(N)]
    
    for client in range(N):
        stratum_contribution = {idx: 0 for idx in range(N)}
        print(client)
        iterable = [i for i in range(N)]
        print(iterable)
        new_iterable = list(filter(lambda x: x != client, iterable))
        print(new_iterable)
        powerset = all_subsets(new_iterable)
        print(powerset)
        stratum = []
        for j in range(N):
            lst = []
            for element in powerset:
                if len(element) == j:
                    lst.append(element)
            stratum.append(lst)
        print(stratum)
        for j in range(N):   # 计算分层
            if j == 0:
                marginal_contribution = utility[str(client)] - utility['NULL']
                stratum_contribution[j] = marginal_contribution / comb(N-1,j)
            else:
                con = 0
                for coalition in stratum[j]:
                    print(coalition)
                    new_coalition = copy.deepcopy(coalition)
                    new_coalition.append(client)
                    print(sorted(new_coalition))
                    marginal_contribution = utility[list2str(sorted(new_coalition))] - utility[list2str(coalition)]
                    print(marginal_contribution)
                    con += marginal_contribution / comb(N-1,j)
                    print(con)
                stratum_contribution[j] = con
            print(stratum_contribution)
        contribution[client].append(stratum_contribution)
        print(contribution)
    print(contribution)
    CoS = {idx: 0 for idx in range(N)}
    for i in contribution:
        for j in i:
            for key, value in j.items():
                CoS[key]+=value
    print(CoS)
    return CoS

def sum_rounds_data(file_path):
    # 初始化一个默认值为0的字典来存储求和结果
    sum_dict = defaultdict(float)
    
    with open(file_path, 'r') as file:
        for line in file:
            # 检查是否是有效行
            if 'Training round' in line and '{' in line:
                # 提取字典部分
                dict_str = line.split('{')[1].split('}')[0]
                # 将字符串转换为字典
                current_dict = eval(f'{{{dict_str}}}')
                # 累加每个键的值
                for key, value in current_dict.items():
                    sum_dict[key] += value
    
    return dict(sum_dict)

if __name__ == '__main__':
    args = args_parser()
    args.method = "contribution_of_stratum"
    args.num_users = 10
    args.dataset = 'mnist'
    args.model = 'mlp'
    args. dirichlet = 0.001 # 0.00001
    args.epochs = 30

    args.malicious_ratio = 0.0       # '恶意客户端比例 (0.1-0.3)'
    args.flip_mode = 'full'          #  choices=['full', 'partial'], full=完全反转, partial=部分反转'
    args.flip_ratio = 1.0            # '当flip_mode = partial时使用的反转比例'
    args.flip_strategy = 'targeted'    # choices=['symmetric', 'targeted', 'random'], '标签反转策略'

    exp_details(args)  # 打印超参数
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
    # args.device = torch.device('cuda:{}'.format(args.gpu) if torch.cuda.is_available() and args.gpu != -1 else 'cpu') # 使用cpu还是gpu 赋值args.device

    # load dataset and split users
    trans_mnist = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])
    dataset_train = datasets.MNIST('./data/mnist/', train=True, download=True, transform=trans_mnist)  #训练集
    dataset_test = datasets.MNIST('./data/mnist/', train=False, download=True, transform=trans_mnist)  #测试集
    original_train = copy.deepcopy(dataset_train)

    # sample users
    if args.iid:
        print("iid")
        dict_users = mnist_iid(dataset_train, args.num_users)  # 为用户分配iid数据
    else:
        if args.dirichlet != 0:
            print("non-iid->dirichlet")
            print(args.dirichlet)
            labels_train = np.array(dataset_train.targets)
            # dict_users = split_noniid(labels_train, args.dirichlet, args.num_users)
            dict_users = split_noniid_simple(labels_train, args.dirichlet, args.num_users)
        else:
            print("non-iid->shard")
            dict_users = mnist_noniid(dataset_train, args.num_users)  # 否则为用户分配non-iid数据

    for key,value in dict_users.items():
        print(key, len(dict_users[key]))
    
    # 应用标签反转攻击（如果启用）
    if hasattr(args, 'malicious_ratio') and args.malicious_ratio > 0:
        dataset_train, malicious_clients = apply_label_flip_attack(args, dataset_train, dict_users)
        
        # 将恶意客户端信息保存到args中，供后续使用
        args.malicious_clients = malicious_clients
        
        # 验证攻击效果
        print("\n验证攻击效果:")
        changed_indices = (dataset_train.targets != original_train.targets).nonzero(as_tuple=True)[0]
        if len(changed_indices) > 0:
            sample_idx = changed_indices[0].item()
            print(f"示例: 索引 {sample_idx}")
            print(f"  原始标签: {original_train.targets[sample_idx].item()}")
            print(f"  攻击后标签: {dataset_train.targets[sample_idx].item()}")
        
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

    img_size = dataset_train[0][0].shape  # 图像的size

    # build model
    if args.model == 'cnn' and args.dataset == 'cifar':
        net_glob = CNNCifar(args=args).to(args.device)
    elif args.model == 'cnn' and args.dataset == 'mnist':
        net_glob = CNNMnist(args=args).to(args.device)
    elif args.dataset == 'shakespeare' and args.model == 'lstm':
        net_glob = CharLSTM().to(args.device)
    elif args.model == 'mlp':
        len_in = 1
        for x in img_size:
            len_in *= x
        net_glob = MLP(dim_in=len_in, dim_hidden=64, dim_out=args.num_classes).to(args.device)
    else:
        exit('Error: unrecognized model')
    # print(net_glob)

    # with open('./save/Contribution_of_Stratum_dirichlet.txt', 'a') as f:
    #     f.truncate(0)

    net_glob.train()
    w_glob = net_glob.state_dict()
    # 所有子集
    iterable = [i for i in range(args.num_users)]
    powerset = all_subsets(iterable)    # e.g. [[],[0],[1],[0.1]]
    # print(powerset)
    # 初始化全部子模型
    submodel_dict = {}
    # submodel_name_list = []

    # training
    # loss_train_list = []

    # # 本地数据量
    # local_data_volume = [len(dict_users[cid]) for cid in range(args.num_users)]
    # total_data_volume = sum(local_data_volume)
    # print(local_data_volume)
    # print(total_data_volume)

    start_time = time.time()
    
    for iter in range(args.epochs):
        """
        Shapley Calculation
        """
        for subset in powerset:
            # print(subset)
            # tuple_subset = tuple(subset)
            str_subset = list2str(subset)
            # print(str_subset)
            # submodel_name_list.append(str_subset)
            submodel_dict[str_subset] = copy.deepcopy(net_glob)
            submodel_dict[str_subset].to(args.device)
            submodel_dict[str_subset].train()
        # print(submodel_name_list)
        # print(submodel_dict)
        w_glob_shapley = copy.deepcopy(w_glob)
        """
        Shapley Calculation
        """

        loss_locals = []  # 对于每一个epoch，初始化worker的损失
        gradient_locals = []  # 存储客户端本地权重

        net_glob.train()
        # m = max(int(args.frac * args.num_users), 1)
        # print(m)
        # idxs_users = np.random.choice(range(args.num_users), m, replace=False)
        # print(idxs_users)
        idxs_users = [i for i in range(args.num_users)]
        
        for idx in idxs_users:  # 对于选取的m个worker
            local = LocalUpdate(args=args, dataset=dataset_train, idxs=dict_users[idx]) # 对每个worker进行本地更新
            update, loss = local.gradient_train(net=copy.deepcopy(net_glob).to(args.device)) # 本地训练的weight和loss  ##第5行完成
            # torch.save(update, './cache/gradient_{}.pt'.format(idx))
 
            gradient_locals.append(copy.deepcopy(update))
            loss_locals.append(copy.deepcopy(loss))

        local_data_volume = [len(dict_users[cid]) for cid in idxs_users]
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
        

        # set = [i for i in range(args.num_users)]
        # ldv = [len(dict_users[cid]) for cid in set]
        # tdv = sum(ldv)
        # agg_weights = [i / tdv for i in ldv]
        # agg_parameter = [copy.deepcopy(gradient_locals[cid]) for cid in set]
        # # print(agg_parameter[0]['layer_input.weight'])
        # global_parameter = gradient_agg(agg_parameter, agg_weights, w_glob_shapley)
        # submodel_dict[list2str(set)].load_state_dict(global_parameter)
        # test_acc, test_loss = test_img(submodel_dict[list2str(set)], dataset_test, args, "test_dataset")
        # print(test_acc)



        """
        Shapley Calculation
        """

        accuracy_dict = {}
        # print(len(w_locals))
        for set in tqdm(powerset):
            # print(set)
            if not set:
                ### 空集合就直接测试原始模型的性能
                test_acc, test_loss = test_img(submodel_dict[list2str(set)], dataset_test, args, "test_dataset")
                # print("not set")
            else:    
                # print(set)
                # 聚合权重计算
                ldv = [len(dict_users[cid]) for cid in set]
                # print(ldv)
                tdv = sum(ldv)
                # print(tdv)
                agg_weights = [i / tdv for i in ldv]
                # print(agg_weights)
                # 聚合参数
                agg_parameter = [copy.deepcopy(gradient_locals[cid]) for cid in set]
                # print(agg_parameter)
                global_parameter = gradient_agg(agg_parameter, agg_weights, w_glob_shapley)
                submodel_dict[list2str(set)].load_state_dict(global_parameter)
                test_acc, test_loss = test_img(submodel_dict[list2str(set)], dataset_test, args, "test_dataset")
            accuracy_dict[list2str(set)] = test_acc
            
        print(accuracy_dict)
        cos = cal_contribution_of_stratum(accuracy_dict, args.num_users)
        # 边际贡献写入txt文件
        with open('./save/Contribution_of_Stratum_filp.txt', 'a') as f:
            f.write('Training round ' + str(iter) + ':' + '\t' + str(cos) + '\n')
            
        """
        Shapley Calculation
        """


    # # plot loss curve
    # plt.figure()
    # plt.plot(range(len(loss_train)), loss_train)
    # plt.ylabel('train_loss')
    # plt.savefig('./save/fedavg_{}_{}_{}_C{}_iid{}_{}.png'.format(args.dataset, args.model, args.epochs, args.frac, args.iid, datetime.now().strftime("%H_%M_%S")))

    # testing  测试集上进行测试
    net_glob.eval()
    acc_train, loss_train = test_img(net_glob, dataset_train, args, "train_dataset")
    acc_test, loss_test = test_img(net_glob, dataset_test, args, "test_dataset")

    print("Training accuracy: {:.2f}".format(acc_train))
    print("Testing accuracy: {:.2f}".format(acc_test))

    end_time =  time.time()
    execution_time = end_time - start_time
    print("程序运行时间为：", execution_time, "秒")

    # with open('./shapley_result/running_time.txt', 'a') as f:
    #     f.write('Stratified_shapley: client number_' + str(args.num_users)  + ' running_time: ' + str(execution_time) + 's'+'\n')
    # with open('./shapley_result/shapley_rank.txt', 'a') as f:
    #     f.write('Stratified_shapley: client number_' + str(args.num_users) + ' shapley_rank: ' + str(shapley_rank(total_shapley_dict)) + '\n')


    # 求和分层贡献
    file_path = './save/Contribution_of_Stratum_filp.txt'  
    result = sum_rounds_data(file_path)
    print("各客户端贡献值总和:", result)