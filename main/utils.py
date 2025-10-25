"""
工具函数模块
包含数据处理、图处理、数据集加载等实用工具函数
"""

import math
import numpy as np
import scipy.sparse as sp
import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
import networkx as nx
import random
from sklearn.model_selection import train_test_split


class S2VGraph(object):
    """
    Structure2Vec图对象
    用于存储图的结构信息和节点特征
    """
    def __init__(self, g, label=None, node_tags=None, node_features=None):
        '''
        初始化图对象
        
        参数:
            g: networkx图对象
            label: 图标签（整数）
            node_tags: 节点标签列表（整数）
            node_features: 节点特征（torch张量），通常是one-hot编码
        
        属性:
            edge_mat: 边列表张量，用于创建torch稀疏张量
            neighbors: 邻居列表（不包含自环）
            max_neighbor: 最大邻居数
        '''
        self.label = label
        self.g = g
        self.node_tags = node_tags
        self.neighbors = []
        self.node_features = node_features
        self.edge_mat = 0

        self.max_neighbor = 0
        

class SparseDropout(nn.Module):
    """
    稀疏张量的Dropout层
    用于对稀疏矩阵应用dropout正则化
    """
    def __init__(self, p):
        """
        参数:
            p: dropout概率
        """
        super().__init__()
        self.p = p

    def forward(self, input):
        """前向传播，对稀疏张量的值应用dropout"""
        input_coal = input.coalesce()
        drop_val = F.dropout(input_coal._values(), self.p, self.training)
        return torch.sparse.FloatTensor(input_coal._indices(), drop_val, input.shape)


class MixedDropout(nn.Module):
    """
    混合Dropout层
    自动识别输入是稀疏还是密集张量，并应用相应的dropout
    """
    def __init__(self, p):
        """
        参数:
            p: dropout概率
        """
        super().__init__()
        self.dense_dropout = nn.Dropout(p)
        self.sparse_dropout = SparseDropout(p)

    def forward(self, input):
        """根据输入类型选择合适的dropout"""
        if input.is_sparse:
            return self.sparse_dropout(input)
        else:
            return self.dense_dropout(input)


class MixedLinear(nn.Module):
    """
    混合线性层
    支持稀疏和密集输入的线性变换
    """
    def __init__(self, in_features, out_features, bias=True):
        """
        参数:
            in_features: 输入特征维度
            out_features: 输出特征维度
            bias: 是否使用偏置
        """
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.Tensor(in_features, out_features))
        if bias:
            self.bias = nn.Parameter(torch.Tensor(out_features))
        else:
            self.register_parameter('bias', None)
        self.reset_parameters()

    def reset_parameters(self):
        """初始化参数"""
        # Our fan_in is interpreted by PyTorch as fan_out (swapped dimensions)
        nn.init.kaiming_uniform_(self.weight, mode='fan_out', a=math.sqrt(5))
        if self.bias is not None:
            _, fan_out = nn.init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1 / math.sqrt(fan_out)
            nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, input):
        """
        前向传播
        自动处理稀疏和密集输入
        """
        if self.bias is None:
            if input.is_sparse:
                res = torch.sparse.mm(input, self.weight)
            else:
                res = input.matmul(self.weight)
        else:
            if input.is_sparse:
                res = torch.sparse.addmm(self.bias.expand(input.shape[0], -1), input, self.weight)
            else:
                res = torch.addmm(self.bias, input, self.weight)
        return res

    def extra_repr(self):
        """返回层的描述信息"""
        return 'in_features={}, out_features={}, bias={}'.format(
                self.in_features, self.out_features, self.bias is not None)


# ============================================================================
# 数据格式转换函数
# ============================================================================

def sparse_matrix_to_torch(X):
    """
    将scipy稀疏矩阵转换为torch稀疏张量
    
    参数:
        X: scipy稀疏矩阵
    
    返回:
        torch稀疏张量
    """
    coo = X.tocoo()
    indices = np.array([coo.row, coo.col])
    return torch.sparse.FloatTensor( # torch.sparse
            torch.LongTensor(indices),
            torch.FloatTensor(coo.data),
            coo.shape)


def matrix_to_torch(X):
    """
    将矩阵转换为torch张量
    自动识别稀疏和密集矩阵
    
    参数:
        X: numpy数组或scipy稀疏矩阵
    
    返回:
        torch张量（稀疏或密集）
    """
    if sp.issparse(X):
        return sparse_matrix_to_torch(X)
    else:
        return torch.FloatTensor(X)


def to_torch(X):
    """
    将矩阵转换为torch密集张量
    
    参数:
        X: numpy数组或scipy稀疏矩阵
    
    返回:
        torch密集张量
    """
    if sp.issparse(X):
        X = to_nparray(X)
    return torch.FloatTensor(X)

def to_nparray(X):
    """
    将稀疏矩阵转换为numpy密集数组
    
    参数:
        X: scipy稀疏矩阵或numpy数组
    
    返回:
        numpy密集数组
    """
    if sp.isspmatrix(X):
        return X.toarray()
    else: return X

def sp2adj_lists(X):
    """
    将稀疏邻接矩阵转换为邻接列表
    
    参数:
        X: 稀疏邻接矩阵
    
    返回:
        邻接列表，每个元素是一个节点的邻居列表
    """
    assert sp.isspmatrix(X), 'X should be sp.sparse'
    adj_lists = []
    if sp.isspmatrix(X):
        for i in range(X.shape[0]):
            neighs = list( X[i,:].nonzero()[1] )
            adj_lists.append(neighs)
        return adj_lists
    else:
        return None


# ============================================================================
# 数据加载和处理函数
# ============================================================================

def load_dataset(dataset, data_dir='data'):
    """
    加载预处理好的数据集
    
    参数:
        dataset: 数据集名称（不含后缀）
        data_dir: 数据目录
    
    返回:
        graph对象，包含邻接矩阵、扩散数据等
    """
    from pathlib import Path
    import pickle
    import sys

    sys.path.append('data') # for pickle.load

    data_dir = Path(data_dir)
    suffix = '_25c.SG'
    graph_name = dataset + suffix
    path_to_file = data_dir / graph_name
    with open(path_to_file, 'rb') as f:
        graph = pickle.load(f)
    return graph


def load_latest_ckpt(model_name, dataset, ckpt_dir='./checkpoints'):
    """
    加载最新的模型检查点
    
    参数:
        model_name: 模型名称
        dataset: 数据集名称
        ckpt_dir: 检查点目录
    
    返回:
        模型的state_dict
    """
    from pathlib import Path
    ckpt_dir = Path(ckpt_dir)
    ckpt_files = []
    for p in ckpt_dir.iterdir():
        if model_name in str(p) and dataset in str(p):
            ckpt_files.append(str(p)) 
    if len(ckpt_files) > 0:
        ckpt_file = sorted(ckpt_files, key=lambda x: x[-22:])[-1] 
    else: raise FileNotFoundError
    print('checkpoint file:', ckpt_file)
    import torch
    state_dict = torch.load(ckpt_file)
    return state_dict  


def normalize(mx):
    """
    对稀疏矩阵进行行归一化
    
    参数:
        mx: 稀疏矩阵
    
    返回:
        归一化后的稀疏矩阵
    """
    rowsum = np.array(mx.sum(1))
    r_inv = np.power(rowsum, -1).flatten()
    r_inv[np.isinf(r_inv)] = 0.
    r_mat_inv = sp.diags(r_inv)
    mx = r_mat_inv.dot(mx)
    return mx

def sparse_mx_to_torch_sparse_tensor(sparse_mx):
    """
    将scipy稀疏矩阵转换为torch稀疏张量
    
    参数:
        sparse_mx: scipy稀疏矩阵
    
    返回:
        torch稀疏张量
    """
    sparse_mx = sparse_mx.tocoo().astype(np.float32)
    indices = torch.from_numpy(
        np.vstack((sparse_mx.row, sparse_mx.col)).astype(np.int64))
    values = torch.from_numpy(sparse_mx.data)
    shape = torch.Size(sparse_mx.shape)
    return torch.sparse.FloatTensor(indices, values, shape)


def adj_process(adj):
    """
    处理邻接矩阵
    1. 构建对称邻接矩阵
    2. 添加自环
    3. 归一化
    4. 转换为torch稀疏张量
    
    参数:
        adj: 原始邻接矩阵
    
    返回:
        处理后的torch稀疏张量
    """
    # 构建对称邻接矩阵
    adj = adj + adj.T.multiply(adj.T > adj) - adj.multiply(adj.T > adj)
    # 添加自环并归一化
    adj = normalize(adj + sp.eye(adj.shape[0]))
    # 转换为torch稀疏张量
    adj = sparse_mx_to_torch_sparse_tensor(adj)
    return adj
    
def gin_data_preparation(dataset, num_classes=2):
    """
    为GIN（Graph Isomorphism Network）准备数据
    
    该函数将扩散数据处理为图神经网络可用的格式
    
    参数:
        dataset: 数据集名称
        num_classes: 节点类别数（通常为2：种子节点和非种子节点）
    
    返回:
        train_g_list: 训练图列表
        test_g_list: 测试图列表
        train_x: 训练种子节点向量
        test_x: 测试种子节点向量
        train_y: 训练扩散结果向量
        test_y: 测试扩散结果向量
    """
    graph = load_dataset(dataset)
    
    influ_mat_list = copy.copy(graph.influ_mat_list)
    G = nx.from_scipy_sparse_matrix(graph.adj_matrix)
    degrees = np.array([val for (node, val) in G.degree()])
    
    # 提取种子节点向量（第一个时间步）
    seed_vec = influ_mat_list[:, :, 0]
    # 提取扩散结果向量（最后一个时间步）
    influ_vec = influ_mat_list[:, :, -1]
    
    seed_vec = [torch.FloatTensor(i) for i in seed_vec]
    influ_vec = [torch.FloatTensor(i) for i in influ_vec]
    
    # 为每个种子节点配置创建图对象
    g_list = []
    for x in seed_vec:
        # 将种子节点向量转换为one-hot特征
        temp_feature = F.one_hot(x.to(torch.long), num_classes).to(torch.float)
        g_list.append(S2VGraph(G, 0, node_tags=None, node_features=temp_feature))
    
    # 为每个图添加邻居信息和边矩阵
    for g in g_list:
        g.neighbors = [[] for i in range(len(g.g))]
        for i, j in g.g.edges():
            g.neighbors[i].append(j)
            g.neighbors[j].append(i)
        degree_list = []
        for i in range(len(g.g)):
            g.neighbors[i] = g.neighbors[i]
            degree_list.append(len(g.neighbors[i]))
        g.max_neighbor = max(degree_list)

        # 构建边矩阵（双向边）
        edges = [list(pair) for pair in g.g.edges()]
        edges.extend([[i, j] for j, i in edges])

        g.edge_mat = torch.LongTensor(edges).transpose(0,1)
    
    # 划分训练集和测试集
    train_g_list, test_g_list, train_x, test_x, train_y, test_y = train_test_split(g_list, seed_vec, influ_vec, test_size=0.13)
    
    return train_g_list, test_g_list, train_x, test_x, train_y, test_y


class InverseProblemDataset(torch.utils.data.Dataset):
    """
    逆问题数据集类
    用于加载和处理信息扩散的逆问题数据
    
    数据格式：每个样本包含（种子节点向量，扩散结果向量）对
    """
    def __init__(self, dataset):
        """
        参数:
            dataset: 数据集名称
        """
        self.dataset = dataset
        self.graph = load_dataset(dataset)
        
        self.data = self.cache(self.graph)
        
    def cache(self, graph):
        """
        缓存并预处理数据
        
        参数:
            graph: 图对象
        
        返回:
            处理后的数据对张量
        """
        # 限制使用前50个样本（可根据需要调整）
        graph.influ_mat_list = graph.influ_mat_list[:50]
        influ_mat_list = copy.copy(graph.influ_mat_list)
        
        # 提取种子节点向量（t=0时刻）
        seed_vec = influ_mat_list[:, :, 0]
        # 提取扩散结果向量（最后时刻）
        influ_vec = influ_mat_list[:, :, -1]
        # 将两者组合成数据对
        vec_pairs = torch.Tensor(np.stack((seed_vec, influ_vec), -1))
        return vec_pairs
        
    def __getitem__(self, item):
        """
        获取单个数据样本
        
        返回:
            (种子节点向量, 扩散结果向量)对
        """
        vec_pair = self.data[item]
        return vec_pair
    
    def __len__(self):
        """返回数据集大小"""
        return len(self.data)
    