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
import json
import math

from client_split_sample.sampling import mnist_iid, mnist_noniid, cifar_iid, cifar_noniid
from utils.options import args_parser
from client_split_sample.Dirichlet_split_datasets import split_noniid
from client_split_sample.sampling_by_proportion import sample_by_proportion
from models.Update import LocalUpdate
from utils.weight_cal import para_diff_cal, float_mulpty_OrderedDict, normal_test
from models.Nets import MLP, CNNMnist, CNNCifar, CharLSTM
from models.qFed import weight_agg, gradient_agg
from models.test import test_img
from utils.dataset import ShakeSpeare
from utils.utils import exp_details, worst_fraction, best_fraction
from utils.shapley import all_subsets, list2str, cal_shapley, shapley_rank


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

def load_gradient(path, location):
    """加载梯度"""
    gradient = torch.load(path, weights_only=False, map_location=f'cuda:{location}')
    return gradient


if __name__ == '__main__':
    args = args_parser()
    args.method = "contribution_of_stratum"
    if args.dataset == 'tiny_imagenet':
        args.num_classes = 200
        args.bs_test = 1024
        args.bs_train = 1024
        args.local_ep = 5
    exp_details(args)  # 打印超参数
    args.device = torch.device('cuda:{}'.format(args.gpu) if torch.cuda.is_available() and args.gpu != -1 else 'cpu') # 使用cpu还是gpu 赋值args.device

    # load dataset and split users
    if args.dataset == 'mnist':
        trans_mnist = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])
        dataset_train = datasets.MNIST('./data/mnist/', train=True, download=True, transform=trans_mnist)  #训练集
        dataset_test = datasets.MNIST('./data/mnist/', train=False, download=True, transform=trans_mnist)  #测试集
        # # sample users
        # if args.iid:
        #     print("iid")
        #     dict_users = mnist_iid(dataset_train, args.num_users)  # 为用户分配iid数据
        # else:
        #     if args.dirichlet != 0:
        #         print("non-iid->dirichlet")
        #         labels_train = np.array(dataset_train.targets)
        #         dict_users = split_noniid(labels_train, args.dirichlet, args.num_users)
        #     else:
        #         print("non-iid->shard")
        #         dict_users = mnist_noniid(dataset_train, args.num_users)  # 否则为用户分配non-iid数据
    elif args.dataset == 'cifar':
        trans_cifar = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])
        dataset_train = datasets.CIFAR10('./data/cifar', train=True, download=True, transform=trans_cifar)  #训练集
        dataset_test = datasets.CIFAR10('./data/cifar', train=False, download=True, transform=trans_cifar)  #测试集
        # if args.iid:
        #     dict_users = cifar_iid(dataset_train, args.num_users)  # 为用户分配iid数据
        # else:
        #     if args.dirichlet != 0:
        #         print("dirichlet")
        #         labels_train = np.array(dataset_train.targets)
        #         dict_users = split_noniid(labels_train, args.dirichlet, args.num_users)
        #     else:
        #         print("shard")
        #         dict_users = cifar_noniid(dataset_train, args.num_users)
    elif args.dataset == 'shakespeare':
        dataset_train = ShakeSpeare(train=True)
        dataset_test = ShakeSpeare(train=False)
        # dict_users = dataset_train.get_client_dic()
        # args.num_users = len(dict_users)
        # if args.iid:
        #     exit('Error: ShakeSpeare dataset is naturally non-iid')
        # else:
        #     print("Warning: The ShakeSpeare dataset is naturally non-iid, you do not need to specify iid or non-iid")
    else:
        exit('Error: unrecognized dataset')

    with open('./setup/dict_users.json', 'r') as f:
        read_dict_users = json.load(f)
    for key in read_dict_users.keys():
        print(key, len(read_dict_users[key]))
    
    if args.dataset == 'mnist':
        img_size = [1,28,28]
    elif args.dataset == 'cifar':
        img_size = [3,32,32]
    elif args.dataset == 'tiny_imagenet':
        img_size = [3,64,64]  # Tiny ImageNet 的图像大小通常是 64x64

    # build model
    if args.model == 'cnn' and args.dataset == 'cifar':
        net_glob = CNNCifar(args=args).to(args.device)
    elif args.model == 'cnn' and args.dataset == 'mnist':
        net_glob = CNNMnist(args=args).to(args.device)
    elif args.dataset == 'shakespeare' and args.model == 'lstm':
        net_glob = CharLSTM().to(args.device)
    elif args.model == 'resnet' and args.dataset == 'tiny_imagenet':
        # resnet18_model = resnet18(pretrained=True, num_classes=args.num_classes)
        # resnet18_model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        # resnet18_model.maxpool = nn.Identity()
        resnet18_model = resnet18(pretrained=True)
        resnet18_model.fc = torch.nn.Linear(512, args.num_classes)
        net_glob = resnet18_model.to(args.device)
    elif args.model == 'mlp':
        len_in = 1
        for x in img_size:
            len_in *= x
        net_glob = MLP(dim_in=len_in, dim_hidden=64, dim_out=args.num_classes).to(args.device)
    else:
        exit('Error: unrecognized model')
    # print(net_glob)

    # with open('./save/Contribution_of_Stratum.txt', 'a') as f:
    #     f.truncate(0)

    # net_glob.train()
    # w_glob = net_glob.state_dict()
    # # 所有子集
    iterable = [i for i in range(args.num_users)]
    powerset = all_subsets(iterable)    # e.g. [[],[0],[1],[0.1]]
    # print(powerset)
    # 初始化全部子模型
    submodel_dict = {}
    # submodel_name_list = []
    for subset in powerset:
        # print(subset)
        # tuple_subset = tuple(subset)
        str_subset = list2str(subset)
        # print(str_subset)
        # submodel_name_list.append(str_subset)
        submodel_dict[str_subset] = copy.deepcopy(net_glob)
        submodel_dict[str_subset].to(args.device)
        # submodel_dict[str_subset].train()
    # print(powerset)
    # 初始化全部子模型
    # submodel_dict = {}
    # submodel_name_list = []

    # training
    # loss_train_list = []

    # # 本地数据量
    # local_data_volume = [len(dict_users[cid]) for cid in range(args.num_users)]
    # total_data_volume = sum(local_data_volume)
    # print(local_data_volume)
    # print(total_data_volume)

    start_time = time.time()
    total_shapley_dict = {}
    for i in range(args.num_users):
        total_shapley_dict[i] = 0

    start_time = time.time()
    gradient_dir = './gradient_cache'
    
    for iter in range(args.epochs):
        print("Evaluation round: {}".format(iter))
        w_glob = load_gradient(f'{gradient_dir}/global_model/model_epoch_{iter}.pth', args.gpu)
        net_glob.load_state_dict(w_glob)
        w_glob_shapley = copy.deepcopy(w_glob)

        # loss_locals = []  # 对于每一个epoch，初始化worker的损失
        gradient_locals = []  # 存储客户端本地权重

        idxs_users = [i for i in range(args.num_users)]
        
        for cid in idxs_users:
            gradient_locals.append(load_gradient(f'{gradient_dir}/epoch_{iter}_client_{cid}.pt', args.gpu))

        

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
                ldv = [len(read_dict_users[str(cid)]) for cid in set]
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
            
        # print(accuracy_dict)
        cos = cal_contribution_of_stratum(accuracy_dict, args.num_users)
        # 边际贡献写入txt文件
        with open('./save/CoS_experiment.txt', 'a') as f:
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
    file_path = './save/CoS_experiment.txt'  
    result = sum_rounds_data(file_path)
    print("各客户端贡献值总和:", result)