"""
多层感知机(MLP)模块
提供灵活的多层神经网络实现，支持线性模型和深度模型
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

###MLP with lienar output
class MLP(nn.Module):
    """
    多层感知机模型
    
    可配置的全连接神经网络，输出层为线性变换(无激活函数)
    支持单层线性模型和多层深度模型
    """
    def __init__(self, num_layers, input_dim, hidden_dim, output_dim):
        '''
        参数:
            num_layers: 网络层数(不包括输入层)
                       如果num_layers=1，退化为线性模型
            input_dim: 输入特征维度
            hidden_dim: 所有隐藏层的维度
            output_dim: 输出维度(类别数或预测值维度)
        '''
        '''
            num_layers: number of layers in the neural networks (EXCLUDING the input layer). If num_layers=1, this reduces to linear model.
            input_dim: dimensionality of input features
            hidden_dim: dimensionality of hidden units at ALL layers
            output_dim: number of classes for prediction
            device: which device to use
        '''
    
        super(MLP, self).__init__()

        self.linear_or_not = True #default is linear model
        self.num_layers = num_layers

        if num_layers < 1:
            # 层数必须至少为1
            raise ValueError("number of layers should be positive!")
        elif num_layers == 1:
            # 单层线性模型: 直接从输入映射到输出
            #Linear model
            self.linear = nn.Linear(input_dim, output_dim)
        else:
            # 多层模型
            #Multi-layer model
            self.linear_or_not = False
            self.linears = torch.nn.ModuleList()
            self.batch_norms = torch.nn.ModuleList()
        
            # 输入层到第一个隐藏层
            self.linears.append(nn.Linear(input_dim, hidden_dim))
            # 中间隐藏层
            for layer in range(num_layers - 2):
                self.linears.append(nn.Linear(hidden_dim, hidden_dim))
            # 最后隐藏层到输出层
            self.linears.append(nn.Linear(hidden_dim, output_dim))

            # 为除输出层外的每一层添加批归一化
            for layer in range(num_layers - 1):
                self.batch_norms.append(nn.BatchNorm1d((hidden_dim)))

    def forward(self, x):
        """
        前向传播
        
        参数:
            x: 输入特征 [batch_size, input_dim]
        
        返回:
            输出 [batch_size, output_dim]
        """
        if self.linear_or_not:
            # 线性模型: 直接返回线性变换结果
            #If linear model
            return self.linear(x)
        else:
            # 多层模型: 依次通过各隐藏层
            #If MLP
            h = x
            for layer in range(self.num_layers - 1):
                # 线性变换 -> 批归一化 -> ReLU激活
                h = F.relu(self.batch_norms[layer](self.linears[layer](h)))
            # 输出层: 仅线性变换，无激活函数
            return self.linears[self.num_layers - 1](h)