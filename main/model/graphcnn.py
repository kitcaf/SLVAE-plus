"""
Graph Isomorphism Network (GIN) 实现
基于WL测试的图神经网络，具有强大的图表示能力

GIN通过可学习的聚合函数捕获图结构信息，
理论上能够区分WL测试能够区分的任意图结构
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

import sys
sys.path.append("models/")


###MLP with lienar output
class MLP(nn.Module):
    """
    多层感知机
    
    GIN中用于更新节点表示的MLP模块
    输出层为线性变换(无激活函数)
    """
    def __init__(self, num_layers, input_dim, hidden_dim, output_dim):
        '''
        参数:
            num_layers: 网络层数(不包括输入层)
                       如果num_layers=1，退化为线性模型
            input_dim: 输入特征维度
            hidden_dim: 所有隐藏层的维度
            output_dim: 输出维度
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
            # 单层线性模型
            #Linear model
            self.linear = nn.Linear(input_dim, output_dim)
        else:
            # 多层MLP模型
            #Multi-layer model
            self.linear_or_not = False
            self.linears = torch.nn.ModuleList()
            self.batch_norms = torch.nn.ModuleList()
        
            # 构建各层
            self.linears.append(nn.Linear(input_dim, hidden_dim))
            for layer in range(num_layers - 2):
                self.linears.append(nn.Linear(hidden_dim, hidden_dim))
            self.linears.append(nn.Linear(hidden_dim, output_dim))

            # 为除输出层外的每一层添加批归一化
            for layer in range(num_layers - 1):
                self.batch_norms.append(nn.BatchNorm1d((hidden_dim)))

    def forward(self, x):
        """
        前向传播
        
        参数:
            x: 输入特征
        
        返回:
            输出特征
        """
        if self.linear_or_not:
            # 线性模型
            #If linear model
            return self.linear(x)
        else:
            # 多层模型
            #If MLP
            h = x
            for layer in range(self.num_layers - 1):
                h = F.relu(self.batch_norms[layer](self.linears[layer](h)))
            return self.linears[self.num_layers - 1](h)
        

class GraphCNN(nn.Module):
    """
    Graph Isomorphism Network (GIN)
    
    基于图同构的图卷积神经网络，用于学习整图或节点的表示
    
    核心思想:
    1. 使用可学习的epsilon参数区分中心节点和邻居节点
    2. 通过MLP更新节点表示
    3. 支持多种邻居聚合方式(sum/average/max)
    4. 支持多种图级pooling方式(sum/average)
    """
    def __init__(self, num_layers, num_mlp_layers, input_dim, hidden_dim, output_dim, output_dim_vae, final_dropout, learn_eps, graph_pooling_type, neighbor_pooling_type, device):
        '''
        参数:
            num_layers: GIN层数(包括输入层)
            num_mlp_layers: 每个GIN层中MLP的层数(不包括输入层)
            input_dim: 输入节点特征维度
            hidden_dim: 所有隐藏层的维度
            output_dim: 节点级输出维度
            output_dim_vae: VAE输出维度(未使用)
            final_dropout: 最后一层的dropout比例
            learn_eps: 是否学习epsilon参数来区分中心节点和邻居节点
                      如果为False，则一起聚合中心节点和邻居节点
            neighbor_pooling_type: 邻居聚合方式(sum/average/max)
            graph_pooling_type: 图级聚合方式(sum/average)
            device: 计算设备
        '''
        '''
            num_layers: number of layers in the neural networks (INCLUDING the input layer)
            num_mlp_layers: number of layers in mlps (EXCLUDING the input layer)
            input_dim: dimensionality of input features
            hidden_dim: dimensionality of hidden units at ALL layers
            output_dim: number of classes for prediction
            final_dropout: dropout ratio on the final linear layer
            learn_eps: If True, learn epsilon to distinguish center nodes from neighboring nodes. If False, aggregate neighbors and center nodes altogether. 
            neighbor_pooling_type: how to aggregate neighbors (sum, average, or max)
            graph_pooling_type: how to aggregate entire nodes in a graph (sum, average)
            device: which device to use
        '''

        super(GraphCNN, self).__init__()

        self.final_dropout = final_dropout
        self.device = device
        self.num_layers = num_layers
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.graph_pooling_type = graph_pooling_type
        self.neighbor_pooling_type = neighbor_pooling_type
        self.learn_eps = learn_eps
        # epsilon参数，用于重加权中心节点
        self.eps = nn.Parameter(torch.zeros(self.num_layers-1))

        ### 每一层的MLP列表
        ###List of MLPs
        self.mlps = torch.nn.ModuleList()

        ### 每一层的批归一化列表
        ###List of batchnorms applied to the output of MLP (input of the final prediction linear layer)
        self.batch_norms = torch.nn.ModuleList()

        # 为每一层创建MLP和批归一化
        for layer in range(self.num_layers-1):
            if layer == 0:
                # 第一层: 输入维度 -> 隐藏维度
                self.mlps.append(MLP(num_mlp_layers, input_dim, hidden_dim, hidden_dim))
            else:
                # 其他层: 隐藏维度 -> 隐藏维度
                self.mlps.append(MLP(num_mlp_layers, hidden_dim, hidden_dim, hidden_dim))

            self.batch_norms.append(nn.BatchNorm1d(hidden_dim))
        
        # 节点级预测层
        # 输入: 所有层的特征拼接
        # 输出: 节点表示
        self.linear_perediction_node = nn.Sequential(nn.Linear(input_dim+hidden_dim*(num_layers-1), output_dim),
                                                     nn.ReLU(),
                                                     nn.Linear(output_dim, output_dim))
        '''
        # 图级预测的线性层(可选，此版本未使用)
        #Linear function that maps the hidden representation at dofferemt layers into a prediction score
        self.linears_prediction = torch.nn.ModuleList()
        for layer in range(num_layers):
            if layer == 0:
                self.linears_prediction.append(nn.Linear(input_dim, output_dim))
            else:
                self.linears_prediction.append(nn.Linear(hidden_dim, output_dim))
        '''
        

    def __preprocess_neighbors_maxpool(self, batch_graph):
        """
        预处理邻居列表用于max pooling
        
        为批次中的所有图创建填充的邻居列表
        
        参数:
            batch_graph: 图列表
        
        返回:
            padded_neighbor_list: 填充后的邻居列表张量
        """
        ###create padded_neighbor_list in concatenated graph

        # 计算当前批次中图的最大邻居数
        #compute the maximum number of neighbors within the graphs in the current minibatch
        max_deg = max([graph.max_neighbor for graph in batch_graph])

        padded_neighbor_list = []
        start_idx = [0]


        for i, graph in enumerate(batch_graph):
            # 累计节点数，用于确定每个图的节点索引偏移
            start_idx.append(start_idx[i] + len(graph.g))
            padded_neighbors = []
            for j in range(len(graph.neighbors)):
                # 给邻居索引添加偏移值
                #add off-set values to the neighbor indices
                pad = [n + start_idx[i] for n in graph.neighbors[j]]
                # 填充到最大邻居数，使用-1表示虚拟节点
                #padding, dummy data is assumed to be stored in -1
                pad.extend([-1]*(max_deg - len(pad)))

                # 如果不学习epsilon，将中心节点也加入聚合
                #Add center nodes in the maxpooling if learn_eps is False, i.e., aggregate center nodes and neighbor nodes altogether.
                if not self.learn_eps:
                    pad.append(j + start_idx[i])

                padded_neighbors.append(pad)
            padded_neighbor_list.extend(padded_neighbors)

        return torch.LongTensor(padded_neighbor_list)


    def __preprocess_neighbors_sumavepool(self, batch_graph):
        """
        预处理邻居关系用于sum/average pooling
        
        创建块对角稀疏邻接矩阵，用于高效批处理
        
        参数:
            batch_graph: 图列表
        
        返回:
            Adj_block: 块对角稀疏邻接矩阵
        """
        ###create block diagonal sparse matrix

        edge_mat_list = []
        start_idx = [0]
        for i, graph in enumerate(batch_graph):
            # 累计节点数
            start_idx.append(start_idx[i] + len(graph.g))
            # 给边索引添加偏移
            edge_mat_list.append(graph.edge_mat + start_idx[i])
        # 拼接所有图的边
        Adj_block_idx = torch.cat(edge_mat_list, 1)
        Adj_block_elem = torch.ones(Adj_block_idx.shape[1])

        # 如果不学习epsilon，在邻接矩阵中添加自环
        #Add self-loops in the adjacency matrix if learn_eps is False, i.e., aggregate center nodes and neighbor nodes altogether.

        if not self.learn_eps:
            num_node = start_idx[-1]
            self_loop_edge = torch.LongTensor([range(num_node), range(num_node)])
            elem = torch.ones(num_node)
            Adj_block_idx = torch.cat([Adj_block_idx, self_loop_edge], 1)
            Adj_block_elem = torch.cat([Adj_block_elem, elem], 0)

        # 创建稀疏张量
        Adj_block = torch.sparse.FloatTensor(Adj_block_idx, Adj_block_elem, torch.Size([start_idx[-1],start_idx[-1]]))

        return Adj_block.to(self.device)


    def __preprocess_graphpool(self, batch_graph):
        """
        预处理图级pooling矩阵
        
        创建稀疏矩阵用于将节点特征聚合为图级特征
        
        参数:
            batch_graph: 图列表
        
        返回:
            graph_pool: 图级pooling稀疏矩阵 [图数量 x 总节点数]
        """
        ###create sum or average pooling sparse matrix over entire nodes in each graph (num graphs x num nodes)
        
        start_idx = [0]

        # 计算每个图的节点索引范围
        #compute the padded neighbor list
        for i, graph in enumerate(batch_graph):
            start_idx.append(start_idx[i] + len(graph.g))

        idx = []
        elem = []
        for i, graph in enumerate(batch_graph):
            ### 平均pooling
            ###average pooling
            if self.graph_pooling_type == "average":
                elem.extend([1./len(graph.g)]*len(graph.g))
            
            else:
            ### 求和pooling
            ###sum pooling
                elem.extend([1]*len(graph.g))

            # 创建索引: (图ID, 节点ID)
            idx.extend([[i, j] for j in range(start_idx[i], start_idx[i+1], 1)])
        elem = torch.FloatTensor(elem)
        idx = torch.LongTensor(idx).transpose(0,1)
        # 创建稀疏pooling矩阵
        graph_pool = torch.sparse.FloatTensor(idx, elem, torch.Size([len(batch_graph), start_idx[-1]]))
        
        return graph_pool.to(self.device)

    def maxpool(self, h, padded_neighbor_list):
        """
        Max pooling聚合邻居特征
        
        参数:
            h: 节点特征 [节点数, 特征维度]
            padded_neighbor_list: 填充的邻居列表 [节点数, max_deg]
        
        返回:
            pooled_rep: 聚合后的特征 [节点数, 特征维度]
        """
        ### 元素级最小值不会影响max pooling
        ###Element-wise minimum will never affect max-pooling

        # 创建虚拟节点(值为特征最小值)
        dummy = torch.min(h, dim = 0)[0]
        h_with_dummy = torch.cat([h, dummy.reshape((1, -1)).to(self.device)])
        # 对每个节点的邻居取最大值
        pooled_rep = torch.max(h_with_dummy[padded_neighbor_list], dim = 1)[0]
        return pooled_rep


    def next_layer_eps(self, h, layer, padded_neighbor_list = None, Adj_block = None):
        """
        使用可学习的epsilon更新下一层节点表示
        
        通过epsilon参数重加权中心节点，将其与聚合的邻居特征区分开
        
        参数:
            h: 当前层节点特征
            layer: 当前层索引
            padded_neighbor_list: max pooling用的邻居列表
            Adj_block: sum/average pooling用的邻接矩阵
        
        返回:
            h: 更新后的节点特征
        """
        ### 分别聚合邻居节点和中心节点，通过epsilon重加权
        ###pooling neighboring nodes and center nodes separately by epsilon reweighting. 

        if self.neighbor_pooling_type == "max":
            ## Max pooling
            ##If max pooling
            pooled = self.maxpool(h, padded_neighbor_list)
        else:
            # Sum或average pooling
            #If sum or average pooling
            pooled = torch.spmm(Adj_block, h)
            if self.neighbor_pooling_type == "average":
                # Average pooling需要除以度数
                #If average pooling
                degree = torch.spmm(Adj_block, torch.ones((Adj_block.shape[0], 1)).to(self.device))
                pooled = pooled/degree

        # 使用epsilon重加权中心节点: (1 + epsilon) * h + pooled
        #Reweights the center node representation when aggregating it with its neighbors
        pooled = pooled + (1 + self.eps[layer])*h
        # 通过MLP更新
        pooled_rep = self.mlps[layer](pooled)
        # 批归一化
        h = self.batch_norms[layer](pooled_rep)

        # ReLU非线性激活
        #non-linearity
        h = F.relu(h)
        return h


    def next_layer(self, h, layer, padded_neighbor_list = None, Adj_block = None):
        """
        更新下一层节点表示(不使用epsilon)
        
        将中心节点和邻居节点一起聚合
        
        参数:
            h: 当前层节点特征
            layer: 当前层索引
            padded_neighbor_list: max pooling用的邻居列表
            Adj_block: sum/average pooling用的邻接矩阵
        
        返回:
            h: 更新后的节点特征
        """
        ### 一起聚合邻居节点和中心节点
        ###pooling neighboring nodes and center nodes altogether  
            
        if self.neighbor_pooling_type == "max":
            ## Max pooling
            ##If max pooling
            pooled = self.maxpool(h, padded_neighbor_list)
        else:
            # Sum或average pooling
            #If sum or average pooling
            pooled = torch.spmm(Adj_block, h)
            if self.neighbor_pooling_type == "average":
                # Average pooling需要除以度数
                #If average pooling
                degree = torch.spmm(Adj_block, torch.ones((Adj_block.shape[0], 1)).to(self.device))
                pooled = pooled/degree

        # 邻居和中心节点的表示
        #representation of neighboring and center nodes 
        pooled_rep = self.mlps[layer](pooled)

        # 批归一化
        h = self.batch_norms[layer](pooled_rep)

        # ReLU非线性激活
        #non-linearity
        h = F.relu(h)
        return h


    def forward(self, batch_graph):
        """
        前向传播
        
        参数:
            batch_graph: 图列表，每个图包含节点特征和边信息
        
        返回:
            node_embeddings: 节点嵌入 [图数量, 节点数, 输出维度]
        """
        # 拼接所有图的节点特征
        X_concat = torch.cat([graph.node_features for graph in batch_graph], 0).to(self.device)
        # 预处理图级pooling矩阵
        graph_pool = self.__preprocess_graphpool(batch_graph)

        if self.neighbor_pooling_type == "max":
            # 预处理max pooling的邻居列表
            padded_neighbor_list = self.__preprocess_neighbors_maxpool(batch_graph)
        else:
            # 预处理sum/average pooling的邻接矩阵
            Adj_block = self.__preprocess_neighbors_sumavepool(batch_graph)

        # 存储每一层的节点表示(包括输入)
        #list of hidden representation at each layer (including input)
        hidden_rep = [X_concat]
        h = X_concat
        
        # 逐层更新节点表示        
        for layer in range(self.num_layers-1):
            if self.neighbor_pooling_type == "max" and self.learn_eps:
                h = self.next_layer_eps(h, layer, padded_neighbor_list = padded_neighbor_list)
            elif not self.neighbor_pooling_type == "max" and self.learn_eps:
                h = self.next_layer_eps(h, layer, Adj_block = Adj_block)
            elif self.neighbor_pooling_type == "max" and not self.learn_eps:
                h = self.next_layer(h, layer, padded_neighbor_list = padded_neighbor_list)
            elif not self.neighbor_pooling_type == "max" and not self.learn_eps:
                h = self.next_layer(h, layer, Adj_block = Adj_block)
            hidden_rep.append(h)
        
        # 拼接所有层的节点表示，通过预测层得到最终节点嵌入
        node_embeddings = self.linear_perediction_node(
                                torch.cat(hidden_rep, dim=1).view(graph_pool.shape[0], -1, self.input_dim+self.hidden_dim*(self.num_layers-1)))
        return node_embeddings
        '''
        # 图级预测(可选，此版本未使用)
        score_over_layer = 0
    
        # 对每一层的节点表示进行图级pooling
        #perform pooling over all nodes in each graph in every layer
        for layer, h in enumerate(hidden_rep):
            pooled_h = torch.spmm(graph_pool, h)
            score_over_layer += F.dropout(self.linears_prediction[layer](pooled_h), self.final_dropout, training = self.training)
            
        return hidden_rep, graph_pool
        #return hidden_rep
        '''
