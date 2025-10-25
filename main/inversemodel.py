
# coding: utf-8

"""
逆问题模型定义
包含两个主要模型：
1. InverseModel: 完整的逆问题模型，包含VAE、GNN和扩散传播
2. ForwardModel: 前向模型，仅包含GNN和扩散传播，用于推理阶段
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np 
import ipdb
import scipy.sparse as sp



class InverseModel(nn.Module):
    """
    逆问题模型：从观察到的扩散结果推断源节点
    
    该模型结合了三个组件：
    1. VAE模型：学习种子节点的概率分布
    2. GNN模型：预测节点的扩散概率
    3. 扩散传播模块：模拟信息在网络中的传播
    """
    def __init__(self, vae_model: nn.Module, gnn_model: nn.Module, propagate: nn.Module):
        """
        参数:
            vae_model: 变分自编码器，用于学习种子节点分布
            gnn_model: 图神经网络，用于预测扩散概率
            propagate: 扩散传播模块
        """
        super(InverseModel, self).__init__()
        
        self.vae_model = vae_model
        self.gnn_model = gnn_model 
        self.propagate = propagate
    
        # 提取需要正则化的参数
        self.reg_params = list(filter(lambda x: x.requires_grad, self.gnn_model.parameters()))
    
    def forward(self, input_pair, seed_vec):
        """
        前向传播
        
        参数:
            input_pair: 输入数据对（用于VAE）
            seed_vec: 种子节点向量
        
        返回:
            seed_hat: VAE重构的种子节点向量
            mean: 潜在变量的均值
            log_var: 潜在变量的对数方差
            predictions: 预测的扩散结果
        """
        device = next(self.gnn_model.parameters()).device
        # 找出种子节点的索引（值为1的节点）
        seed_idx = torch.LongTensor(np.argwhere(seed_vec.cpu().detach().numpy() == 1)).to(device)
        
        # VAE重构种子节点
        seed_hat, mean, log_var = self.vae_model(input_pair)
        # GNN预测节点扩散概率
        predictions = self.gnn_model(seed_hat)
        # 从种子节点开始传播
        predictions = self.propagate(predictions, seed_idx)
        
        return seed_hat, mean, log_var, predictions
    
    def loss(self, x, x_hat, mean, log_var, y, y_hat):
        """
        计算训练损失
        
        参数:
            x: 真实种子节点向量
            x_hat: 重构的种子节点向量
            mean: 潜在变量均值
            log_var: 潜在变量对数方差
            y: 真实扩散结果
            y_hat: 预测扩散结果
        
        返回:
            KLD: KL散度损失
            reproduction_loss: 重构损失
            forward_loss: 前向预测损失
            total_loss: 总损失
        """
        # 前向损失：预测扩散结果与真实值的MSE
        forward_loss = F.mse_loss(y_hat, y)
        # 重构损失：VAE重构种子节点的二元交叉熵
        reproduction_loss = F.binary_cross_entropy(x_hat, x, reduction='mean')
        # KL散度：正则化潜在空间
        KLD = -0.5*torch.sum(1+ log_var - mean.pow(2) - log_var.exp())
        # 总损失（KLD权重较小）
        total_loss = forward_loss+reproduction_loss+ 1e-3 * KLD
        return KLD, reproduction_loss, forward_loss, total_loss
    
    
class ForwardModel(nn.Module):
    """
    前向模型：从种子节点预测扩散结果
    
    该模型仅包含GNN和扩散传播，用于推理阶段
    给定种子节点，预测信息如何在网络中扩散
    """
    def __init__(self, gnn_model: nn.Module, propagate: nn.Module):
        """
        参数:
            gnn_model: 图神经网络，预测节点扩散概率
            propagate: 扩散传播模块
        """
        super(ForwardModel, self).__init__()
        self.gnn_model = gnn_model 
        self.propagate = propagate
        self.relu = nn.ReLU(inplace=True)
    
        # 提取需要正则化的参数
        self.reg_params = list(filter(lambda x: x.requires_grad, self.gnn_model.parameters()))
    
    def forward(self, seed_vec):
        """
        前向传播：从种子节点预测扩散结果
        
        参数:
            seed_vec: 种子节点向量（概率值，不一定是二值）
        
        返回:
            predictions: 预测的扩散结果（每个节点被感染的概率）
        """
        device = next(self.gnn_model.parameters()).device
        # 找出种子节点索引（值为1的节点）
        # 使用nonzero避免numpy转换，提高效率
        seed_idx = (seed_vec==1).nonzero(as_tuple=False)
        
        # GNN预测节点扩散概率
        predictions = self.gnn_model(seed_vec)
        # 从种子节点开始传播
        predictions = self.propagate(predictions, seed_idx)
        
        # 使用ReLU确保预测值非负
        predictions = self.relu(predictions)
        
        return predictions
    
    def loss(self, y, y_hat):
        """
        计算前向预测损失
        
        参数:
            y: 真实扩散结果
            y_hat: 预测扩散结果
        
        返回:
            forward_loss: MSE损失
        """
        forward_loss = F.mse_loss(y_hat, y)
        return forward_loss