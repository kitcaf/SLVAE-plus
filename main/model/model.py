# -*- coding: utf-8 -*-
"""
深度学习模型定义模块
包含GNN、VAE、编码器、解码器和扩散传播等核心组件
"""

import torch
import torch.nn as nn
from torch.nn import init
from torch.autograd import Variable
import torch.nn.functional as F
from torch.nn.parameter import Parameter
import numpy as np
import scipy.sparse as sp
import time
import random
from sklearn.metrics import f1_score, accuracy_score
from collections import defaultdict
from typing import List
import math

from .graphcnn import GraphCNN


class GNNModel(nn.Module):
    """
    基于扩散概率矩阵的图神经网络模型
    
    该模型通过扩散概率矩阵捕获网络中的信息传播动态，
    使用多层全连接网络预测节点的最终扩散状态
    """
    def __init__(self, input_dim, hiddenunits: List[int], num_classes, prob_matrix, bias=True, drop_prob=0.5):
        """
        参数:
            input_dim: 输入特征维度(通常为扩散时间步数+1)
            hiddenunits: 隐藏层维度列表
            num_classes: 输出类别数(通常为1，表示扩散概率)
            prob_matrix: 扩散概率矩阵 [节点数, 节点数]
            bias: 是否使用偏置
            drop_prob: Dropout概率
        """
        super(GNNModel, self).__init__()

        self.input_dim = input_dim
        
        # 如果输入是稀疏矩阵，转换为密集矩阵
        if sp.isspmatrix(prob_matrix):
            prob_matrix = prob_matrix.toarray()
        
        # 扩散概率矩阵(不可学习)    
        self.prob_matrix = nn.Parameter((torch.FloatTensor(prob_matrix)), requires_grad=False)
        
        # 构建全连接层
        fcs = [nn.Linear(input_dim, hiddenunits[0], bias=bias)]
        for i in range(1, len(hiddenunits)):
            fcs.append(nn.Linear(hiddenunits[i-1], hiddenunits[i]))
        fcs.append(nn.Linear(hiddenunits[-1], num_classes))

        self.fcs = nn.ModuleList(fcs)

        # Dropout层
        if drop_prob == 0:
            self.dropout = lambda x: x
        else:
            self.dropout = nn.Dropout(drop_prob)
        
        self.act_fn = nn.ReLU()

    def forward(self, seed_vec):
        """
        前向传播
        
        参数:
            seed_vec: 种子节点向量 [batch_size, 节点数] 或 [batch_size, 节点数, 1]
        
        返回:
            res: 预测的扩散结果 [batch_size, 节点数, 1]
        """
        # 处理不同的输入形状
        if seed_vec.dim() == 3:
            # 推理阶段: [batch_size, N, 1] -> [batch_size, N]
            seed_vec = seed_vec.squeeze(-1)
        
        # 通过扩散概率矩阵构建多步扩散特征
        for i in range(self.input_dim - 1):
            if i == 0:
                # 第一步: 从种子节点扩散
                # seed_vec: [batch_size, N], 转置为 [N, batch_size]
                seed_vec_t = seed_vec.transpose(0, 1)
                # prob_matrix.T: [N, N], seed_vec_t: [N, batch_size] -> mat: [N, batch_size]
                mat = torch.matmul(self.prob_matrix.T, seed_vec_t)
                # 拼接种子向量和第一步扩散结果
                attr_mat = torch.stack([seed_vec_t, mat], dim=0)  # [2, N, batch_size]
            else:
                # 后续步: 继续扩散
                mat = torch.matmul(self.prob_matrix.T, attr_mat[-1])
                attr_mat = torch.cat((attr_mat, mat.unsqueeze(0)), 0)
        
        # 通过全连接层预测最终扩散状态
        # attr_mat shape: [input_dim, N, batch_size]
        # 转置: [input_dim, N, batch_size] -> [N, batch_size, input_dim]
        attr_mat_transposed = attr_mat.permute(1, 2, 0)
        # Reshape: [N, batch_size, input_dim] -> [batch_size*N, input_dim]
        batch_size = attr_mat.size(2)
        n_nodes = attr_mat.size(1)
        attr_mat_flat = attr_mat_transposed.reshape(n_nodes * batch_size, self.input_dim)
        
        # 通过全连接层
        layer_inner = self.act_fn(self.fcs[0](self.dropout(attr_mat_flat)))
        for fc in self.fcs[1:-1]:
            layer_inner = self.act_fn(fc(layer_inner))
        # 输出层使用sigmoid确保输出在[0,1]
        output = torch.sigmoid(self.fcs[-1](self.dropout(layer_inner)))
        
        # Reshape回 [batch_size, N, 1]
        res = output.reshape(batch_size, n_nodes, -1)
        return res
    
    def loss(self, y, y_hat):
        """
        计算损失
        
        参数:
            y: 真实扩散结果
            y_hat: 预测扩散结果
        
        返回:
            forward_loss: MSE损失
        """
        forward_loss = F.mse_loss(y_hat, y)
        return forward_loss


class Encoder(nn.Module):
    """
    VAE编码器
    
    将输入数据编码为潜在空间的均值和对数方差
    """
    def __init__(self, input_dim, hidden_dim, latent_dim):
        """
        参数:
            input_dim: 输入维度
            hidden_dim: 隐藏层维度
            latent_dim: 潜在空间维度
        """
        super(Encoder, self).__init__()
        self.FC_input = nn.Linear(input_dim, hidden_dim)
        self.FC_input2 = nn.Linear(hidden_dim, hidden_dim)
        self.FC_mean = nn.Linear(hidden_dim, latent_dim)
        self.FC_var = nn.Linear(hidden_dim, latent_dim)
        
        self.bn = nn.BatchNorm1d(num_features=latent_dim)
        
    def forward(self, x):
        """
        前向传播
        
        参数:
            x: 输入数据
        
        返回:
            mean: 潜在变量的均值
            log_var: 潜在变量的对数方差
        """
        h_ = F.relu(self.FC_input(x))
        h_ = F.relu(self.FC_input2(h_))
        h_ = F.relu(self.FC_input2(h_))
        mean = self.FC_mean(h_)
        log_var = self.FC_var(h_)
        return mean, log_var


class GCNConv(nn.Module):
    """
    图卷积层
    
    实现基本的图卷积操作: H' = AHW
    """
    def __init__(self, in_features, out_features):
        """
        参数:
            in_features: 输入特征维度
            out_features: 输出特征维度
        """
        super(GCNConv, self).__init__()
        self.linear = nn.Linear(in_features, out_features, bias=False)

    def forward(self, x: torch.Tensor, adjacency_hat: torch.sparse_coo_tensor):
        """
        前向传播
        
        参数:
            x: 节点特征矩阵 [batch_size, 节点数, 特征维度]
            adjacency_hat: 归一化的邻接矩阵
        
        返回:
            x_hat: 更新后的节点特征
        """
        # 线性变换
        x = self.linear(x)
        # 图卷积: 对每个batch使用邻接矩阵聚合邻居特征
        x_hat = torch.stack([torch.sparse.mm(adjacency_hat, i) for i in x])
        #x = torch.sparse.mm(adjacency_hat, x)
        return x_hat


class GCNEncoder(nn.Module):
    """
    基于GCN的编码器(图级编码)
    
    使用两层GCN提取图特征，然后通过全连接层编码为潜在变量
    注意: 此版本硬编码了某些维度，可能需要根据具体数据调整
    """
    """
    Simple GCN-structured Encoder
    """
    def __init__(self, input_dim, hidden_dim, latent_dim, gcn_outdim, out_dim, dropout=0.0):
        """
        参数:
            input_dim: 输入节点特征维度
            hidden_dim: 第一层GCN输出维度
            latent_dim: 第二层GCN输出维度
            gcn_outdim: 未使用
            out_dim: 潜在空间维度
            dropout: Dropout概率
        """
        super(GCNEncoder, self).__init__()
        self.gc1 = GCNConv(input_dim, hidden_dim)
        self.gc2 = GCNConv(hidden_dim, latent_dim)
        # 注意: 2810是硬编码的节点数，需要根据实际数据修改
        self.FC_mean = nn.Linear(2810*latent_dim, out_dim)
        self.FC_var = nn.Linear(2810*latent_dim, out_dim)
        
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x, adj):
        """
        前向传播
        
        参数:
            x: 节点特征 [batch_size, 节点数, 特征维度]
            adj: 邻接矩阵
        
        返回:
            mean: 潜在变量均值
            log_var: 潜在变量对数方差
        """
        # x = self.dropout(x)
        x = F.relu(self.gc1(x, adj))
        x = self.dropout(x)
        x = F.relu(self.gc2(x, adj))
        '''
        # 可选: 使用max pooling聚合节点特征
        # max pooling over nodes
        x = torch.max(x, dim=1)[0].squeeze()
        '''
        # 展平并通过全连接层
        mean = self.FC_mean(x.view(8, -1))
        log_var = self.FC_var(x.view(8, -1))
        return mean, log_var
        #return x
    
class GCNEncoder_nodeemb(nn.Module):
    """
    基于GCN的编码器(节点级编码)
    
    使用多层GCN提取节点嵌入，输出每个节点的潜在表示
    """
    """
    Simple GCN-structured Encoder
    """
    def __init__(self, input_dim, hidden_dim, latent_dim, out_dim, dropout=0.0):
        """
        参数:
            input_dim: 输入节点特征维度
            hidden_dim: 第一层GCN输出维度
            latent_dim: 第二层GCN输出维度
            out_dim: 最终潜在空间维度(每个节点)
            dropout: Dropout概率
        """
        super(GCNEncoder_nodeemb, self).__init__()
        self.gc1 = GCNConv(input_dim, hidden_dim)
        self.gc2 = GCNConv(hidden_dim, latent_dim)
        self.gc3 = GCNConv(latent_dim, latent_dim)
        
        self.FC_mean = nn.Linear(latent_dim, out_dim)
        self.FC_var = nn.Linear(latent_dim, out_dim)
        
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x, adj):
        """
        前向传播
        
        参数:
            x: 节点特征
            adj: 邻接矩阵
        
        返回:
            mean: 每个节点的潜在变量均值
            log_var: 每个节点的潜在变量对数方差
        """
        x = F.relu(self.gc1(x, adj))
        x = self.dropout(x)
        x = F.relu(self.gc2(x, adj))
#         x = self.dropout(x)
#         x = F.relu(self.gc3(x, adj))
        '''
        # 可选: 使用max pooling
        # max pooling over nodes
        x = torch.max(x, dim=1)[0].squeeze()
        '''
        mean = self.FC_mean(x)
        log_var = self.FC_var(x)
        return mean, log_var
        # return x
        
        
class GINEncoder(nn.Module):
    """
    基于GIN的编码器
    
    使用Graph Isomorphism Network作为编码器骨干网络
    """
    """
    Simple GCN-structured Encoder
    """
    def __init__(self, num_layers, num_mlp_layers, input_dim, hidden_dim, output_dim, 
                 output_dim_vae, final_dropout, learn_eps, graph_pooling_type, 
                 neighbor_pooling_type, device):
        """
        参数:
            num_layers: GIN层数
            num_mlp_layers: 每层MLP的层数
            input_dim: 输入节点特征维度
            hidden_dim: 隐藏层维度
            output_dim: GIN输出维度
            output_dim_vae: VAE潜在空间维度
            final_dropout: Dropout概率
            learn_eps: 是否学习epsilon参数
            graph_pooling_type: 图级聚合方式
            neighbor_pooling_type: 邻居聚合方式
            device: 计算设备
        """
        super(GINEncoder, self).__init__()
        # GIN网络
        self.gin = GraphCNN(num_layers, num_mlp_layers, input_dim, hidden_dim, output_dim, 
                            output_dim_vae, final_dropout, learn_eps, graph_pooling_type, 
                            neighbor_pooling_type, device)
        
        # 编码为潜在变量的均值和对数方差
        self.linear_out_mu = nn.Linear(output_dim, output_dim_vae)
        self.linear_out_logvar = nn.Linear(output_dim, output_dim_vae)
        
    def forward(self, batch_graph):
        """
        前向传播
        
        参数:
            batch_graph: 图列表
        
        返回:
            mean: 潜在变量均值
            log_var: 潜在变量对数方差
        """
        # 通过GIN获取节点嵌入
        node_embs = self.gin(batch_graph)
        
        # 编码为潜在变量的均值和方差
        mean = self.linear_out_mu(node_embs)
        log_var = self.linear_out_logvar(node_embs)
        return mean, log_var
            

class Decoder(nn.Module):
    """
    VAE解码器
    
    从潜在空间重构原始数据
    """
    def __init__(self, input_dim, latent_dim, hidden_dim, output_dim):
        """
        参数:
            input_dim: 潜在空间维度
            latent_dim: 第一隐藏层维度
            hidden_dim: 后续隐藏层维度
            output_dim: 输出维度(重构数据维度)
        """
        super(Decoder, self).__init__()
        self.FC_input = nn.Linear(input_dim, latent_dim)
        self.FC_hidden_1 = nn.Linear(latent_dim, hidden_dim)
        self.FC_hidden_2 = nn.Linear(hidden_dim, hidden_dim)
        self.FC_output = nn.Linear(hidden_dim, output_dim)
        
        #self.prelu = nn.PReLU()
        
    def forward(self, x):
        """
        前向传播
        
        参数:
            x: 潜在变量
        
        返回:
            x_hat: 重构的数据
        """
        h = F.relu(self.FC_input(x))
        h = F.relu(self.FC_hidden_1(h))
        h = F.relu(self.FC_hidden_2(h))
        # Sigmoid确保输出在[0,1]
        x_hat = torch.sigmoid(self.FC_output(h))
        return x_hat


class VAEModel(nn.Module):
    """
    变分自编码器(VAE)模型
    
    结合编码器和解码器，使用重参数化技巧实现VAE
    """
    def __init__(self, Encoder, Decoder):
        """
        参数:
            Encoder: 编码器模块
            Decoder: 解码器模块
        """
        super(VAEModel, self).__init__()
        self.Encoder = Encoder
        self.Decoder = Decoder
        
    def reparameterization(self, mean, var):
        """
        重参数化技巧
        
        从N(mean, var)采样，通过重参数化使其可微分:
        z = mean + std * epsilon, 其中epsilon ~ N(0, 1)
        
        参数:
            mean: 均值
            var: 对数方差
        
        返回:
            z: 采样的潜在变量
        """
        std = torch.exp(0.5*var) # standard deviation
        epsilon = torch.randn_like(var)
        return mean + std*epsilon

    def forward(self, x, adj=None):
        """
        前向传播
        
        参数:
            x: 输入数据
            adj: 邻接矩阵(GCN编码器需要)
        
        返回:
            x_hat: 重构的数据
            mean: 潜在变量均值
            log_var: 潜在变量对数方差
        """
        if adj != None:
            # 使用GCN编码器
            mean, log_var = self.Encoder(x, adj)
        else:
            # 使用MLP编码器
            mean, log_var = self.Encoder(x)
        # 重参数化采样
        z = self.reparameterization(mean, log_var) # takes exponential function (log var -> var)
        # 解码
        x_hat = self.Decoder(z)
        
        return x_hat, mean, log_var


class DiffusionPropagate(nn.Module):
    """
    扩散传播模块
    
    模拟信息在网络中的传播过程
    使用独立级联模型(Independent Cascade Model)
    """
    def __init__(self, prob_matrix, niter):
        """
        参数:
            prob_matrix: 扩散概率矩阵 [节点数, 节点数]
                        prob_matrix[i,j]表示从节点i到节点j的扩散概率
            niter: 扩散迭代次数
        """
        super(DiffusionPropagate, self).__init__()
        
        self.niter = niter 
        
        # 如果是稀疏矩阵，转换为密集矩阵
        if sp.isspmatrix(prob_matrix):
            prob_matrix = prob_matrix.toarray()
        
        # 注册为buffer(不参与梯度更新)
        self.register_buffer('prob_matrix', torch.FloatTensor(prob_matrix))
    
    def forward(self, preds, seed_idx):
        """
        前向传播: 模拟扩散过程 - 优化版本
        
        参数:
            preds: 节点的初始扩散概率 [batch_size, 节点数, 1]
            seed_idx: 种子节点索引
        
        返回:
            prop_preds: 扩散后的节点感染概率 [batch_size, 节点数]
        """
        device = preds.device
        batch_size = preds.shape[0]
        n_nodes = preds.shape[1]
        
        # 初始化结果列表（避免inplace修改）
        prop_preds_list = []
        
        # 对每个样本进行扩散模拟（逐样本处理避免显存溢出）
        for i in range(batch_size):
            prop_pred = preds[i].squeeze(-1).clone()  # [n_nodes] - clone避免修改原始数据
            
            # 迭代扩散niter次
            for j in range(self.niter):
                # 计算每条边的传播概率: p_edge * p_source
                # 使用广播避免创建大矩阵
                # P2[i,j] = prob_matrix[i,j] * prop_pred[i]
                P2 = self.prob_matrix.T * prop_pred.unsqueeze(0)  # [n_nodes, n_nodes]
                
                # 计算每条边不传播的概率: 1 - p_edge * p_source
                # 直接计算，避免创建全1矩阵
                P3 = 1.0 - P2
                
                # 计算每个节点被感染的概率: 1 - prod(1 - p_edge)
                prop_pred = 1.0 - torch.prod(P3, dim=1)  # [n_nodes]
            
            # 添加到结果列表
            prop_preds_list.append(prop_pred.unsqueeze(0))
        
        # 拼接所有样本的结果
        prop_preds = torch.cat(prop_preds_list, dim=0)  # [batch_size, n_nodes]
                
        return prop_preds