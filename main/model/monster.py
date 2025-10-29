"""
MONSTOR模型实现
Multi-scale Online Network for Source Tracing on Realistic networks

该模型用于网络中的信息源定位，考虑了网络拓扑和扩散动态
"""

import torch
from dgl import function as fn
from torch import nn
from torch.nn import functional as F

class Conv(nn.Module):
    """
    改进的图卷积层
    
    基于DGL的GraphSAGE实现进行修改，使用加权聚合邻居特征
    参考: https://github.com/dmlc/dgl/blob/master/python/dgl/nn/pytorch/conv/sageconv.py
    """
    r"""We modified existing implementation of GraphSAGE from DGL
    (https://github.com/dmlc/dgl/blob/master/python/dgl/nn/pytorch/conv/sageconv.py)
    """
    def __init__(self, in_feats, out_feats, norm=None, activation=None):
        """
        参数:
            in_feats: 输入特征维度
            out_feats: 输出特征维度
            norm: 归一化函数(可选)
            activation: 激活函数(可选)
        """
        super(Conv, self).__init__()
        
        self._in_feats = in_feats
        self._out_feats = out_feats
        self.norm = norm
        self.activation = activation
        
        # 邻居特征池化的全连接层
        self.fc_pool = nn.Linear(in_feats, in_feats, bias=True)
        # 聚合邻居特征和中心节点特征的全连接层
        self.fc_neigh = nn.Linear(in_feats + in_feats, out_feats, bias=True)
        self.reset_parameters()

    def reset_parameters(self):
        """
        重新初始化可学习参数
        使用Xavier初始化
        """
        """Reinitialize learnable parameters."""
        gain = nn.init.calculate_gain('relu')
        nn.init.xavier_uniform_(self.fc_pool.weight, gain=gain)
        nn.init.xavier_uniform_(self.fc_neigh.weight, gain=gain)

    def forward(self, graph, feat):
        """
        前向传播
        
        参数:
            graph: DGL图对象，包含边权重信息
            feat: 节点特征矩阵 [节点数, 特征维度]
        
        返回:
            rst: 更新后的节点特征 [节点数, 输出特征维度]
        """
        # 使用局部变量避免修改原图
        graph = graph.local_var()
        # 对节点特征进行池化变换
        graph.ndata['h'] = self.fc_pool(feat)
        # 提取边权重
        graph.edata['_w'] = graph.edata['weight'].unsqueeze(1)
        # 消息传递: 节点特征与边权重相乘
        # 聚合函数: 对邻居消息取最大值(max pooling)
        graph.update_all(message_func = fn.u_mul_e('h', '_w', 'm'),
                         reduce_func = fn.max('m', 'neigh'))
        
        # 获取聚合后的邻居特征
        h_neigh = graph.ndata['neigh']
        # 对于没有邻居的节点(入度为0)，将邻居特征设为0
        degs = graph.in_degrees()
        h_neigh[degs == 0, :] = 0
        
        # 拼接中心节点特征和邻居聚合特征
        rst = self.fc_neigh(torch.cat((feat, h_neigh), dim=1))
        # 应用激活函数
        if self.activation is not None:
            rst = self.activation(rst)
        # 应用归一化
        if self.norm is not None:
            rst = self.norm(rst)
        return rst

class MONSTOR(torch.nn.Module):
    """
    MONSTOR模型: 多尺度在线网络源追踪模型
    
    该模型通过多层图卷积网络学习节点的扩散影响，
    同时计算基于扩散动态的影响上界
    """
    def __init__(self, in_feats, n_hidden, n_layers):
        """
        参数:
            in_feats: 输入特征维度
            n_hidden: 隐藏层维度
            n_layers: 卷积层数量
        """
        super(MONSTOR, self).__init__()
        self.layers = torch.nn.ModuleList()
        self.acts = torch.nn.ModuleList()
        # 构建层维度: [输入维度, 隐藏维度 x (n_layers-1), 1]
        dims = [in_feats, *[n_hidden for _ in range(n_layers - 1)], 1]
        
        # 创建多层卷积，每层后接ReLU激活
        for i in range(n_layers):
            self.layers.append(Conv(dims[i], dims[i+1]))
            self.acts.append(nn.ReLU())
        
    def forward(self, g, features):
        """
        前向传播
        
        参数:
            g: DGL图对象，包含网络结构和边权重
            features: 节点特征，最后两列为历史扩散状态
                     features[:, -2]: 上一时刻的扩散差值
                     features[:, -1]: 当前时刻的扩散状态
        
        返回:
            预测的节点扩散概率，限制在[0,1]且不超过基于拓扑的上界
        """
        # 使用局部变量避免修改原图
        graph = g.local_var()
        h = features.clone()
        # 依次通过各层
        for act, layer in zip(self.acts, self.layers):
            h = act(layer(graph, h))
        
        # 计算影响上界(基于扩散概率的理论上界)
        # prv_diff: 上一时刻的扩散增量
        prv_diff, now = features[:, -2], features[:, -1]
        graph.ndata['prv'] = prv_diff
        # 计算从邻居传播过来的最大可能影响
        graph.update_all(fn.u_mul_e('prv', 'weight', 'm'), fn.sum('m', 'delta_ub'))
        # 下界: 当前已感染状态
        lb = now
        # 上界: 当前状态 + 可能的新增影响，限制在[0,1]
        ub = torch.clamp((lb + graph.ndata['delta_ub'].squeeze()), min=0, max=1)
        
        # 模型预测不超过理论上界
        return torch.min(lb + h.squeeze(), ub)