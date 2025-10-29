"""
图注意力网络(Graph Attention Network, GAT)实现
包含密集版本和稀疏版本的GAT模型

参考论文: https://arxiv.org/abs/1710.10903
GAT通过注意力机制学习节点邻居的重要性权重，相比GCN更加灵活
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

class GAT(nn.Module):
    """
    GAT密集版本
    
    使用密集矩阵运算实现的图注意力网络，适合小规模图
    包含多个注意力头(multi-head attention)和输出层
    """
    def __init__(self, nfeat, nhid, nclass, dropout, alpha, nheads):
        """
        参数:
            nfeat: 输入节点特征维度
            nhid: 隐藏层维度
            nclass: 输出类别数
            dropout: Dropout比例
            alpha: LeakyReLU的负斜率
            nheads: 注意力头数量
        """
        """Dense version of GAT."""
        super(GAT, self).__init__()
        self.dropout = dropout

        # 创建多个注意力头
        self.attentions = [GraphAttentionLayer(nfeat, nhid, dropout=dropout, alpha=alpha, concat=True) for _ in range(nheads)]
        for i, attention in enumerate(self.attentions):
            self.add_module('attention_{}'.format(i), attention)

        # 输出注意力层，输入维度为所有注意力头的拼接结果
        self.out_att = GraphAttentionLayer(nhid * nheads, nclass, dropout=dropout, alpha=alpha, concat=False)

    def forward(self, x, adj):
        """
        前向传播
        
        参数:
            x: 节点特征矩阵 [节点数, 特征维度]
            adj: 邻接矩阵 [节点数, 节点数]
        
        返回:
            输出节点表示 [节点数, 类别数]
        """
        # Dropout输入特征
        x = F.dropout(x, self.dropout, training=self.training)
        # 拼接所有注意力头的输出
        x = torch.cat([att(x, adj) for att in self.attentions], dim=1)
        # 再次Dropout
        x = F.dropout(x, self.dropout, training=self.training)
        # 输出层注意力
        x = F.elu(self.out_att(x, adj))
        # Sigmoid激活得到最终输出
        return torch.sigmoid(x)


class SpGAT(nn.Module):
    """
    GAT稀疏版本
    
    使用稀疏矩阵运算实现的图注意力网络，适合大规模图
    结构与密集版本相同，但使用稀疏注意力层
    """
    def __init__(self, nfeat, nhid, nclass, dropout, alpha, nheads):
        """
        参数:
            nfeat: 输入节点特征维度
            nhid: 隐藏层维度
            nclass: 输出类别数
            dropout: Dropout比例
            alpha: LeakyReLU的负斜率
            nheads: 注意力头数量
        """
        """Sparse version of GAT."""
        super(SpGAT, self).__init__()
        self.dropout = dropout

        # 创建多个稀疏注意力头
        self.attentions = [SpGraphAttentionLayer(nfeat, 
                                                 nhid, 
                                                 dropout=dropout, 
                                                 alpha=alpha, 
                                                 concat=True) for _ in range(nheads)]
        for i, attention in enumerate(self.attentions):
            self.add_module('attention_{}'.format(i), attention)

        # 稀疏输出注意力层
        self.out_att = SpGraphAttentionLayer(nhid * nheads, 
                                             nclass, 
                                             dropout=dropout, 
                                             alpha=alpha, 
                                             concat=False)

    def forward(self, x, adj):
        """
        前向传播
        
        参数:
            x: 节点特征矩阵 [节点数, 特征维度]
            adj: 稀疏邻接矩阵
        
        返回:
            输出节点表示 [节点数, 类别数]
        """
        x = F.dropout(x, self.dropout, training=self.training)
        x = torch.cat([att(x, adj) for att in self.attentions], dim=1)
        x = F.dropout(x, self.dropout, training=self.training)
        x = F.elu(self.out_att(x, adj))
        return torch.sigmoid(x)


class GraphAttentionLayer(nn.Module):
    """
    图注意力层(密集版本)
    
    实现GAT的核心注意力机制：
    1. 线性变换节点特征
    2. 计算节点对之间的注意力系数
    3. 使用注意力系数加权聚合邻居特征
    
    参考论文: https://arxiv.org/abs/1710.10903
    """
    """
    Simple GAT layer, similar to https://arxiv.org/abs/1710.10903
    """
    def __init__(self, in_features, out_features, dropout, alpha, concat=True):
        """
        参数:
            in_features: 输入特征维度
            out_features: 输出特征维度
            dropout: Dropout比例
            alpha: LeakyReLU的负斜率
            concat: 如果为True，应用ELU激活；否则不应用(用于输出层)
        """
        super(GraphAttentionLayer, self).__init__()
        self.dropout = dropout
        self.in_features = in_features
        self.out_features = out_features
        self.alpha = alpha
        self.concat = concat

        # 权重矩阵W，用于特征变换
        self.W = nn.Parameter(torch.empty(size=(in_features, out_features)))
        nn.init.xavier_uniform_(self.W.data, gain=1.414)
        # 注意力参数a，用于计算注意力系数
        self.a = nn.Parameter(torch.empty(size=(2*out_features, 1)))
        nn.init.xavier_uniform_(self.a.data, gain=1.414)

        self.leakyrelu = nn.LeakyReLU(self.alpha)

    def forward(self, h, adj):
        """
        前向传播
        
        参数:
            h: 节点特征矩阵 [节点数N, 输入特征维度]
            adj: 邻接矩阵 [N, N]
        
        返回:
            h_prime: 更新后的节点特征 [N, 输出特征维度]
        """
        # 特征变换: h.shape: (N, in_features), Wh.shape: (N, out_features)
        Wh = torch.mm(h, self.W)
        # 计算注意力系数
        e = self._prepare_attentional_mechanism_input(Wh)

        # 屏蔽非邻居节点(将注意力设为负无穷，softmax后为0)
        zero_vec = -9e15*torch.ones_like(e)
        attention = torch.where(adj > 0, e, zero_vec)
        # 归一化注意力系数
        attention = F.softmax(attention, dim=1)
        # Dropout注意力系数
        attention = F.dropout(attention, self.dropout, training=self.training)
        # 使用注意力系数加权聚合邻居特征
        h_prime = torch.matmul(attention, Wh)

        if self.concat:
            # 中间层使用ELU激活
            return F.elu(h_prime)
        else:
            # 输出层不使用激活
            return h_prime

    def _prepare_attentional_mechanism_input(self, Wh):
        """
        计算注意力系数
        
        对于每对节点(i,j)，计算注意力得分 e_ij = LeakyReLU(a^T [Wh_i || Wh_j])
        其中||表示拼接操作
        
        参数:
            Wh: 变换后的节点特征 [N, out_features]
        
        返回:
            e: 注意力得分矩阵 [N, N]
        """
        # Wh.shape (N, out_feature)
        # self.a.shape (2 * out_feature, 1)
        # Wh1&2.shape (N, 1)
        # e.shape (N, N)
        
        # Wh1[i] = a^T[前半部分] * Wh[i]，对应节点i的自注意力部分
        Wh1 = torch.matmul(Wh, self.a[:self.out_features, :])
        # Wh2[j] = a^T[后半部分] * Wh[j]，对应节点j的自注意力部分
        Wh2 = torch.matmul(Wh, self.a[self.out_features:, :])
        # 广播相加: e[i,j] = Wh1[i] + Wh2[j]
        e = Wh1 + Wh2.T
        return self.leakyrelu(e)

    def __repr__(self):
        """返回层的描述信息"""
        return self.__class__.__name__ + ' (' + str(self.in_features) + ' -> ' + str(self.out_features) + ')'
    
    
class SpecialSpmmFunction(torch.autograd.Function):
    """
    特殊的稀疏矩阵乘法函数(仅在稀疏区域反向传播)
    
    用于优化稀疏图注意力网络的计算效率
    只对稀疏矩阵的非零元素计算梯度
    """
    """Special function for only sparse region backpropataion layer."""
    @staticmethod
    def forward(ctx, indices, values, shape, b):
        """
        前向传播: 计算稀疏矩阵与密集矩阵的乘积
        
        参数:
            indices: 稀疏矩阵的索引 [2, E]，E是边数
            values: 稀疏矩阵的值 [E]
            shape: 稀疏矩阵的形状
            b: 密集矩阵
        
        返回:
            稀疏矩阵与密集矩阵的乘积
        """
        assert indices.requires_grad == False
        # 从COO格式构建稀疏张量
        a = torch.sparse_coo_tensor(indices, values, shape)
        # 保存用于反向传播的张量
        ctx.save_for_backward(a, b)
        ctx.N = shape[0]
        return torch.matmul(a, b)

    @staticmethod
    def backward(ctx, grad_output):
        """
        反向传播: 计算梯度
        
        只计算稀疏矩阵值和密集矩阵的梯度
        索引和形状不需要梯度
        """
        a, b = ctx.saved_tensors
        grad_values = grad_b = None
        if ctx.needs_input_grad[1]:
            # 计算稀疏矩阵值的梯度
            grad_a_dense = grad_output.matmul(b.t())
            # 只提取边对应位置的梯度
            edge_idx = a._indices()[0, :] * ctx.N + a._indices()[1, :]
            grad_values = grad_a_dense.view(-1)[edge_idx]
        if ctx.needs_input_grad[3]:
            # 计算密集矩阵的梯度
            grad_b = a.t().matmul(grad_output)
        return None, grad_values, None, grad_b


class SpecialSpmm(nn.Module):
    """
    特殊稀疏矩阵乘法模块
    封装SpecialSpmmFunction以便在网络中使用
    """
    def forward(self, indices, values, shape, b):
        """
        前向传播
        
        参数:
            indices: 稀疏矩阵的索引
            values: 稀疏矩阵的值
            shape: 稀疏矩阵的形状
            b: 密集矩阵
        
        返回:
            矩阵乘积
        """
        return SpecialSpmmFunction.apply(indices, values, shape, b)

    
class SpGraphAttentionLayer(nn.Module):
    """
    稀疏图注意力层
    
    使用稀疏矩阵运算优化的GAT层，适合大规模图
    只对图中存在的边计算注意力，内存和计算效率更高
    
    参考论文: https://arxiv.org/abs/1710.10903
    """
    """
    Sparse version GAT layer, similar to https://arxiv.org/abs/1710.10903
    """

    def __init__(self, in_features, out_features, dropout, alpha, concat=True):
        """
        参数:
            in_features: 输入特征维度
            out_features: 输出特征维度
            dropout: Dropout比例
            alpha: LeakyReLU的负斜率
            concat: 是否应用ELU激活
        """
        super(SpGraphAttentionLayer, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.alpha = alpha
        self.concat = concat

        # 权重矩阵W，用于特征变换
        self.W = nn.Parameter(torch.zeros(size=(in_features, out_features)))
        nn.init.xavier_normal_(self.W.data, gain=1.414)
        
        # 注意力参数a        
        self.a = nn.Parameter(torch.zeros(size=(1, 2*out_features)))
        nn.init.xavier_normal_(self.a.data, gain=1.414)

        self.dropout = nn.Dropout(dropout)
        self.leakyrelu = nn.LeakyReLU(self.alpha)
        # 使用特殊的稀疏矩阵乘法
        self.special_spmm = SpecialSpmm()

    def forward(self, input, adj):
        """
        前向传播
        
        参数:
            input: 节点特征矩阵 [N, in_features]
            adj: 稀疏邻接矩阵 [N, N]
        
        返回:
            h_prime: 更新后的节点特征 [N, out_features]
        """
        # 判断运行设备
        dv = 'cuda' if input.is_cuda else 'cpu'

        N = input.size()[0]
        # 获取边的索引 [2, E]
        edge = adj.nonzero().t()

        # 特征变换
        h = torch.mm(input, self.W)
        # h: N x out
        assert not torch.isnan(h).any()

        # 自注意力机制 - 共享的注意力参数
        # 对每条边，拼接源节点和目标节点的特征
        edge_h = torch.cat((h[edge[0, :], :], h[edge[1, :], :]), dim=1).t()
        # edge: 2*D x E

        # 计算边的注意力系数(未归一化)
        edge_e = torch.exp(-self.leakyrelu(self.a.mm(edge_h).squeeze()))
        assert not torch.isnan(edge_e).any()
        # edge_e: E

        # 计算每个节点的注意力系数和(用于归一化)
        e_rowsum = self.special_spmm(edge, edge_e, torch.Size([N, N]), torch.ones(size=(N,1), device=dv))
        # e_rowsum: N x 1

        # Dropout注意力系数
        edge_e = self.dropout(edge_e)
        # edge_e: E

        # 使用注意力系数加权聚合邻居特征
        h_prime = self.special_spmm(edge, edge_e, torch.Size([N, N]), h)
        assert not torch.isnan(h_prime).any()
        # h_prime: N x out
        
        # 归一化注意力聚合结果
        h_prime = h_prime.div(e_rowsum)
        # h_prime: N x out
        assert not torch.isnan(h_prime).any()

        if self.concat:
            # 中间层使用ELU激活
            # if this layer is not last layer,
            return F.elu(h_prime)
        else:
            # 输出层不使用激活
            # if this layer is last layer,
            return h_prime

    def __repr__(self):
        """返回层的描述信息"""
        return self.__class__.__name__ + ' (' + str(self.in_features) + ' -> ' + str(self.out_features) + ')'