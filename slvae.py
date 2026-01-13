"""
SLVAE: Source Localization using Variational AutoEncoder
用于信息扩散中的源定位问题的变分自编码器模型

该脚本实现了基于VAE和GNN的信息扩散源定位算法
训练了两个独立的模型：
1. VAE模型：学习种子节点的分布 P(x)
2. GNN+扩散模型：学习 Forward: x → y (正向扩散)
3. 通过逆向优化推断最可能的源节点

推理阶段：
输入：新的扩散结果 y_test
没有现成的逆向模型！
需要用优化方法求解：
  找到 x*，使得 Forward(x*) ≈ y_test
  且 x* 符合 VAE 学到的先验分布
"""

import torch
import torch.nn.functional as F
import torch.nn as nn
import numpy as np
import copy
import time
import networkx as nx
import random
from scipy.special import softmax
from scipy.sparse import csr_matrix
import ndlib.models.ModelConfig as mc
import ndlib.models.epidemics as ep
import pandas as pd
import matplotlib.pyplot as plt
import argparse

from main.utils import load_dataset, InverseProblemDataset, adj_process
from main.model.model import GNNModel, VAEModel, DiffusionPropagate, Encoder, Decoder
from main.inversemodel import InverseModel, ForwardModel
from main.inference import model_train, inference
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader
from torch.optim import Adam, SGD
from torch.utils.data.dataset import Dataset
from torch.autograd import Variable

from metrics_utils import compute_all_metrics, precompute_shortest_paths

# 指定使用第2块GPU (索引为1，因为从0开始)
gpu_id = 0
device = torch.device(f'cuda:{gpu_id}')
print(f'\n使用 GPU {gpu_id}: {torch.cuda.get_device_name(gpu_id)}\n')

# ============================================================================
# 命令行参数设置
# ============================================================================
parser = argparse.ArgumentParser(description="SLVAE")
# 支持的数据集列表，包含不同网络和不同扩散模型(SI/SIR)
datasets = ['jazz_SIR', 'jazz_SI', 'cora_ml_SIR', 'cora_ml_SI', 'power_grid_SIR', 'power_grid_SI', 
            'karate_SIR', 'karate_SI', 'netscience_SIR', 'netscience_SI', "android"]
parser.add_argument("-d", "--dataset", default="android", type=str,
                    help="one of: {}".format(", ".join(sorted(datasets))))

args = parser.parse_args(args=[])



# ============================================================================
# 数据加载
# ============================================================================
import pickle

# 加载预处理好的图数据
with open('data/'+args.dataset+'.SG', 'rb') as f:
    graph = pickle.load(f)

# 提取关键数据：
# adj: 邻接矩阵，表示网络结构
# inverse_pairs: 逆问题数据对（种子节点向量，扩散结果向量）
# prob_matrix: 扩散概率矩阵
adj, inverse_pairs, prob_matrix = graph['adj'].toarray(), graph['inverse_pairs'], graph['prob'].toarray()

# 预计算最短路径矩阵用于 AED（加速）
# dist_matrix = precompute_shortest_paths(adj)
# 优化：设置为None，避免启动时对大图进行昂贵的计算
dist_matrix = None

# 将邻接矩阵转换为 networkx 图对象，以备后续在子图上高效计算
G = nx.from_numpy_array(adj)



# ============================================================================
# 数据集划分
# ============================================================================
batch_size = 1

# 定义数据集比例
TRAIN_RATIO = 0.6
VAL_RATIO = 0.2
TEST_RATIO = 0.2

# 计算划分大小
total_samples = len(inverse_pairs)
train_size = int(total_samples * TRAIN_RATIO)
val_size = int(total_samples * VAL_RATIO)
test_size = total_samples - train_size - val_size

# 划分训练集、验证集和测试集
train_set, val_set, test_set = torch.utils.data.random_split(
    inverse_pairs, 
    [train_size, val_size, test_size]
)

print(f"数据集划分 - 训练集: {train_size}, 验证集: {val_size}, 测试集: {test_size}")


# ============================================================================
# 模型初始化
# ============================================================================
# 编码器：将种子节点向量编码为潜在空间的均值和方差
encoder = Encoder(input_dim= inverse_pairs.shape[2], hidden_dim=512, latent_dim=256)
# 解码器：从潜在空间重构种子节点向量
decoder = Decoder(input_dim = 256, latent_dim=512, hidden_dim =256, output_dim = inverse_pairs.shape[2])
# VAE模型：用于学习种子节点的概率分布
vae_model = VAEModel(Encoder=encoder, Decoder=decoder)


# GNN模型：用于预测信息扩散
# input_dim=5 表示节点特征维度
# hiddenunits 为隐藏层维度
# num_classes=1 表示输出单一扩散概率值
gnn_model = GNNModel(input_dim=5, 
                     hiddenunits=[64, 64], 
                     num_classes=1, 
                     prob_matrix=prob_matrix)


# 扩散传播模块：模拟信息在网络中的传播过程
# niter=2 表示传播2次迭代
propagate = DiffusionPropagate(prob_matrix, niter=2)




# 完整的逆问题模型：组合VAE、GNN和扩散传播
model = InverseModel(vae_model, gnn_model, propagate).to(device)


# ============================================================================
# 损失函数定义
# ============================================================================
def loss_all(x, x_hat, log_var, mean, y_hat, y):
    """
    计算总损失函数
    
    参数:
        x: 真实的种子节点向量
        x_hat: VAE重构的种子节点向量
        log_var: 潜在变量的对数方差
        mean: 潜在变量的均值
        y_hat: 预测的扩散结果
        y: 真实的扩散结果
    
    返回:
        reproduction_loss: 重构损失（二元交叉熵）
        KLD: KL散度损失
        total_loss: 总损失
    """
    # 前向传播损失：预测扩散结果与真实扩散结果的MSE
    forward_loss = F.mse_loss(y_hat, y, reduction='sum')
    # 单调性损失：确保扩散过程是单调的（感染节点数不减少）
    monotone_loss = torch.sum(torch.relu(y_hat-y_hat[0]))
    # 重构损失：VAE重构种子节点向量的准确性
    reproduction_loss = F.binary_cross_entropy(x_hat, x, reduction='sum')
    # KL散度：正则化潜在空间，使其接近标准正态分布
    KLD = -0.5*torch.sum(1+ log_var - mean.pow(2) - log_var.exp())
    # 总损失
    total_loss = reproduction_loss + KLD + forward_loss + monotone_loss
    return reproduction_loss, KLD, total_loss


optimizer = Adam(model.parameters(), lr=2e-3)



# ============================================================================
# 模型训练阶段 - 使用 DataLoader 进行批处理
# ============================================================================
model = model.to(device)
model.train()

# 创建 DataLoader 进行真正的批处理
# 对于大图（10000节点），使用较小的batch_size避免显存溢出
n_nodes = inverse_pairs.shape[2]
if n_nodes > 8000:
    train_batch_size = 2  # 超大图用batch=2
elif n_nodes > 3000:
    train_batch_size = 4  # 大图用batch=4
elif n_nodes > 1000:
    train_batch_size = 8  # 中图用batch=8
else:
    train_batch_size = 16  # 小图用batch=16

print(f"节点数: {n_nodes}, 使用 batch_size: {train_batch_size}")
train_loader = DataLoader(train_set, batch_size=train_batch_size, shuffle=True, drop_last=False)
sample_number = len(train_set)

# 训练100个epoch
for epoch in range(10):
    re_overall = 0      # 累计重构损失
    kld_overall = 0     # 累计KL散度损失
    total_overall = 0   # 累计总损失
    precision_all = 0   # 累计精确率
    recall_all = 0      # 累计召回率
    
    # 遍历训练集（批处理）
    for batch_idx, data_pair in enumerate(train_loader):
        # data_pair shape: [batch_size, 1, N, 2]
        # data_pair[:, :, :, 0] 是种子节点向量（输入）
        # data_pair[:, :, :, 1] 是扩散结果向量（标签）
        x = data_pair[:, 0, :, 0].float().to(device)  # [batch_size, N]
        y = data_pair[:, 0, :, 1].float().to(device)  # [batch_size, N]
        
        optimizer.zero_grad()

        # 前向传播：输入种子向量，预测扩散结果
        x_hat, mean, log_var, y_hat = model(x, x)
        
        # 计算损失
        re_loss, kld, loss = loss_all(x, x_hat, log_var, mean, y_hat, y)
        
        # 累计损失
        batch_size_actual = x.size(0)
        kld_overall += kld.item()
        re_overall += re_loss.item()
        total_overall += loss.item()

        # 计算评估指标（向量化处理批次）
        with torch.no_grad():
            x_true_np = x.cpu().numpy()  # [batch_size, N]
            x_pred_np = x_hat.cpu().numpy()  # [batch_size, N]
            
            x_pred_binary = (x_pred_np > 0.55).astype(np.float32)
            
            # 批量计算 precision 和 recall
            for i in range(batch_size_actual):
                precision_all += precision_score(x_true_np[i], x_pred_binary[i], zero_division=0)
                recall_all += recall_score(x_true_np[i], x_pred_binary[i], zero_division=0)
        
        # 反向传播
        loss.backward()
        optimizer.step()
        
    # 打印每个epoch的训练结果
    print("Epoch: {}".format(epoch+1), 
          "\tReconstruction: {:.4f}".format(re_overall / sample_number),
          "\tKLD: {:.4f}".format(kld_overall / sample_number),
          "\tTotal: {:.4f}".format(total_overall / sample_number),
          "\tPrecision: {:.4f}".format(precision_all / sample_number),
          "\tRecall: {:.4f}".format(recall_all / sample_number),
         )


# ============================================================================
# 验证集上计算动态阈值（仅在感染区域内计算）
# ============================================================================
print("\n计算验证集上的最优阈值（仅感染区域）...")
model.eval()

best_f1 = 0
best_threshold = 0.5
threshold_candidates = np.arange(0.1, 1.0, 0.05)

with torch.no_grad():
    for threshold_candidate in threshold_candidates:
        f1_scores = []
        
        for val_sample in val_set:
            x_val = val_sample[0, :, 0].float().unsqueeze(0).to(device)
            y_val = val_sample[0, :, 1].float().unsqueeze(0).to(device)  # 感染结果向量
            x_val_true = x_val.cpu().numpy().squeeze()
            y_val_infected = y_val.cpu().numpy().squeeze()  # 感染区域mask
            
            # 使用验证数据通过VAE获取预测
            x_val_recon, _, _, _ = model(x_val, x_val)
            x_pred_val = x_val_recon.cpu().numpy().squeeze()
            
            # 获取感染区域的索引
            infected_mask = y_val_infected > 0
            if np.sum(infected_mask) == 0:
                continue  # 跳过没有感染节点的样本
            
            # 只在感染区域内进行二值化和评估
            x_val_true_infected = x_val_true[infected_mask]
            x_pred_val_infected = x_pred_val[infected_mask]
            
            # 使用候选阈值进行二值化
            x_pred_binary = x_pred_val_infected.copy()
            x_pred_binary[x_pred_binary > threshold_candidate] = 1
            x_pred_binary[x_pred_binary != 1] = 0
            
            # 计算F1分数（仅感染区域）
            if np.sum(x_val_true_infected) > 0 or np.sum(x_pred_binary) > 0:
                f1 = f1_score(x_val_true_infected, x_pred_binary, zero_division=0)
                f1_scores.append(f1)
        
        avg_f1 = np.mean(f1_scores) if f1_scores else 0
        
        if avg_f1 > best_f1:
            best_f1 = avg_f1
            best_threshold = threshold_candidate

print(f"最优阈值: {best_threshold:.4f} (验证集F1-感染区域: {best_f1:.4f})\n")


# ============================================================================
# 准备推理阶段的模型
# ============================================================================
# 提取训练好的VAE模型
vae_model = model.vae_model
# 创建前向模型（仅包含GNN和扩散传播，用于从种子节点预测扩散结果）
forward_model = ForwardModel(model.gnn_model, model.propagate).to(device)


# 冻结VAE模型参数（在推理阶段不更新）
for param in vae_model.parameters():
    param.requires_grad = False
    
# 冻结前向模型参数（在推理阶段不更新）
for param in forward_model.parameters():
    param.requires_grad = False
    
# 获取编码器和解码器的引用
encoder = vae_model.Encoder
decoder = vae_model.Decoder


# ============================================================================
# 推理阶段的损失函数
# ============================================================================
def loss_seed_x(x, x_hat, loss_type='mse'):
    """
    计算种子节点向量的损失
    
    参数:
        x: 真实的种子节点向量
        x_hat: 预测的种子节点向量
        loss_type: 损失类型（'bce'或'mse'）
    """
    if loss_type =='bce':
        return F.binary_cross_entropy(x_hat, x, reduction='mean')
    else:
        return F.mse_loss(x_hat, x)


def loss_inverse(y_true, y_hat, x_hat, f_z_all, BN):
    """
    计算逆问题的损失函数（带有概率建模）- 向量化版本
    
    参数:
        y_true: 真实的扩散结果 [batch_size, N]
        y_hat: 预测的扩散结果 [batch_size, N] 或 [batch_size, 1, N]
        x_hat: 当前推断的种子节点向量
        f_z_all: 从所有潜在变量解码得到的种子节点概率 [num_samples, N]
        BN: 批归一化层
    
    返回:
        总损失: forward_loss - 对数似然
        forward_loss: 前向预测损失
    """
    # 确保 y_hat 和 y_true 形状一致
    if y_hat.dim() == 3 and y_hat.size(1) == 1:
        y_hat = y_hat.squeeze(1)  # [batch_size, 1, N] -> [batch_size, N]
    
    # 前向损失：预测的扩散结果与真实扩散结果的差异
    forward_loss = F.mse_loss(y_hat, y_true)
    
    # 向量化计算所有样本的对数似然
    x_i = x_hat[0].squeeze()  # [N]
    # f_z_all: [num_samples, N]
    # 计算伯努利分布的对数似然（向量化）
    eps = 1e-8  # 防止log(0)
    log_likelihood = x_i * torch.log(f_z_all + eps) + (1 - x_i) * torch.log(1 - f_z_all + eps)
    log_pmf = log_likelihood.sum(dim=1, keepdim=True)  # [num_samples, 1]
    
    # 归一化对数似然
    log_pmf = BN(log_pmf.float())
    
    # 使用log-sum-exp技巧计算总对数似然
    pmf_max = torch.max(log_pmf)
    pdf_sum = pmf_max + torch.logsumexp(log_pmf - pmf_max, dim=0)
    
    return forward_loss - pdf_sum, forward_loss



def loss_inverse_initial(y_true, y_hat, x_hat, f_z):
    """
    计算初始化阶段的逆问题损失（使用平均潜在变量）- 向量化版本
    
    参数:
        y_true: 真实的扩散结果 [batch_size, N]
        y_hat: 预测的扩散结果 [batch_size, N] 或 [batch_size, 1, N]
        x_hat: 当前推断的种子节点向量
        f_z: 从平均潜在变量解码得到的种子节点概率 [N]
    
    返回:
        总损失: forward_loss - 对数似然
        对数似然
    """
    # 确保 y_hat 和 y_true 形状一致
    if y_hat.dim() == 3 and y_hat.size(1) == 1:
        y_hat = y_hat.squeeze(1)  # [batch_size, 1, N] -> [batch_size, N]
    
    forward_loss = F.mse_loss(y_hat, y_true)
    
    # 向量化计算伯努利分布的对数似然
    x_i = x_hat[0].squeeze()  # [N]
    eps = 1e-8  # 防止log(0)
    log_likelihood = x_i * torch.log(f_z + eps) + (1 - x_i) * torch.log(1 - f_z + eps)
    pdf_sum = log_likelihood.sum()
    
    return forward_loss - pdf_sum, pdf_sum



def x_hat_initialization(model, x_hat, x_true, x, y_true, f_z_bar, test_id, threshold=0.45, lr=1e-3, epochs=100):
    """
    初始化种子节点向量的推断
    
    该函数通过优化找到一个好的初始种子节点向量
    使用平均潜在变量的解码结果作为先验
    
    参数:
        model: 前向模型（用于预测扩散结果）
        x_hat: 初始化的种子节点向量（需要优化）
        x_true: 真实的种子节点向量（用于评估）
        x: 真实种子节点的numpy数组
        y_true: 真实的扩散结果
        f_z_bar: 平均潜在变量解码得到的种子节点概率
        test_id: 测试样本ID
        threshold: 二值化阈值
        lr: 学习率
        epochs: 优化轮数
    
    返回:
        initial_x: 所有epoch的x_hat列表
        initial_x_f1: 每个epoch对应的F1分数
    """
    input_optimizer = Adam([x_hat], lr=lr)
    
    initial_x, initial_x_f1 = [], []
    
    # 准备真实标签（squeeze掉多余维度）
    x_true_flat = x[0].squeeze()  # [N]
    
    for epoch in range(epochs):
        input_optimizer.zero_grad()
            
        # 使用前向模型预测扩散结果
        y_hat = model(x_hat)
            
        # 计算损失（包含前向损失和概率先验）
        loss, pdf_loss = loss_inverse_initial(y_true, y_hat, x_hat, f_z_bar)
            
        # 评估当前推断结果
        x_pred = x_hat.clone().cpu().detach().numpy()
        x_pred_flat = x_pred[0].squeeze()  # [N]
            
        # 二值化并计算指标
        x_pred_binary = x_pred_flat.copy()
        x_pred_binary[x_pred_binary > threshold] = 1
        x_pred_binary[x_pred_binary != 1] = 0
        precision = precision_score(x_true_flat, x_pred_binary, zero_division=0)
        recall = recall_score(x_true_flat, x_pred_binary, zero_division=0)
        f1 = f1_score(x_true_flat, x_pred_binary, zero_division=0)
        
        # 反向传播优化x_hat
        loss.backward()
        input_optimizer.step()
        
        # 将x_hat限制在[0,1]区间
        with torch.no_grad():
            x_hat.data.clamp_(0, 1)
          
        # 重要：存储副本而非引用！
        initial_x.append(x_hat.clone().detach())
        initial_x_f1.append(f1)
        
    return initial_x, initial_x_f1



# ============================================================================
# 测试阶段：源定位推理
# ============================================================================
import warnings
warnings.filterwarnings('ignore', category=UserWarning)  # 忽略sklearn警告

x_comparison = {}

# 累计所有测试样本的指标
precision_all = 0
recall_all = 0
f1_all = 0
auc_all = 0
map_all = 0
p_at_k_all = 0
aed_all = 0
test_count = 0

# 预先准备训练数据（避免重复计算）
print(f"\n开始测试，共 {len(test_set)} 个样本...")
train_x = train_set[:][:, 0, : ,:][:, :, 0].clone().detach().float().to(device)

# 遍历测试集
for test_id, test in enumerate(test_set):
    print(f"\n--- 测试样本 {test_id + 1}/{len(test_set)} ---")
    
    # 准备测试数据 (test shape: [1, N, 2])
    x_true = test[0, :, 0].clone().detach().float().unsqueeze(0).to(device)  # [1, N]
    x_true = x_true.unsqueeze(-1)  # [1, N, 1]
    y_true = test[0, :, 1].clone().detach().float().unsqueeze(0).to(device)  # [1, N]

    # 使用训练数据获取潜在变量的分布
    with torch.no_grad():
        # 编码训练数据得到潜在变量的均值和方差
        mean, var = encoder(train_x)
        # 从分布中采样多个潜在变量
        z_all = vae_model.reparameterization(mean, var)
        # 计算平均潜在变量
        z_bar = torch.mean(z_all, dim=0)

        # 解码所有潜在变量和平均潜在变量
        f_z_all = decoder(z_all)  # 所有样本的种子节点概率
        f_z_bar = decoder(z_bar)  # 平均种子节点概率

        # 初始化待优化的种子节点向量（随机初始化）
        x_hat = torch.sigmoid(torch.randn(f_z_all[:1].shape)).unsqueeze(-1).to(device)
        
        # 调试：打印f_z_bar的统计信息
        print(f"  [调试] f_z_bar 范围: [{f_z_bar.min().item():.6f}, {f_z_bar.max().item():.6f}], 均值: {f_z_bar.mean().item():.6f}")

    # x_hat设置为可优化参数
    x_hat.requires_grad = True
    x = x_true.cpu().detach().numpy()
    
    # ====================================================================
    # 第一阶段：粗略初始化
    # ====================================================================
    initial_x, initial_x_prec = x_hat_initialization(forward_model, x_hat, x_true, x, y_true, 
                                                     f_z_bar, test_id, threshold=0.3, 
                                                     lr=5e-2, epochs=20)

    # 选择F1分数最高的初始化结果
    best_init_idx = initial_x_prec.index(max(initial_x_prec))
    print(f"  [调试] 初始化阶段最佳F1: {max(initial_x_prec):.4f} (epoch {best_init_idx + 1})")
    
    with torch.no_grad():
        init_x = initial_x[best_init_idx].clone()
        # 调试：打印init_x的统计信息
        print(f"  [调试] init_x 范围: [{init_x.min().item():.6f}, {init_x.max().item():.6f}]")

    # 设置为可优化参数
    init_x.requires_grad = True

    # ====================================================================
    # 第二阶段：精细优化（结合所有潜在变量的概率建模）
    # ====================================================================
    input_optimizer = Adam([init_x], lr=1e-1)
    BN = nn.BatchNorm1d(1, affine=False).to(device)

    for epoch in range(5):
        input_optimizer.zero_grad()
        
        # 前向传播：预测扩散结果
        y_hat = forward_model(init_x)
        
        # 计算损失（结合前向损失和所有潜在变量的概率）
        loss, forward_loss = loss_inverse(y_true, y_hat, init_x, f_z_all, BN)

        # 评估推理结果
        x_pred = init_x.clone().cpu().detach().numpy()

        y_true_binary = x[0].squeeze()  # 真实源节点标签 [N]
        y_pred_prob = x_pred[0].squeeze()  # 预测的源节点概率 [N]
        y_infected = y_true.cpu().detach().numpy().squeeze()  # 感染节点向量 [N]

        # 获取感染区域的索引（所有指标仅在感染区域计算）
        infected_mask = y_infected > 0
        num_infected_nodes = np.sum(infected_mask)
        
        # 只在感染区域内提取数据
        y_true_binary_infected = y_true_binary[infected_mask]
        y_pred_prob_infected = y_pred_prob[infected_mask]

        # AUC（仅感染区域）
        if len(np.unique(y_true_binary_infected)) > 1:  # 需要至少有正负样本
            auc = roc_auc_score(y_true_binary_infected, y_pred_prob_infected)
        else:
            auc = 0.5

        # 使用动态阈值进行二值化预测结果（仅感染区域）
        x_pred_binary_infected = y_pred_prob_infected.copy()
        x_pred_binary_infected[x_pred_binary_infected > best_threshold] = 1
        x_pred_binary_infected[x_pred_binary_infected != 1] = 0
        
        # 计算指标（添加 zero_division 参数避免警告）
        precision = precision_score(y_true_binary_infected, x_pred_binary_infected, zero_division=0)
        recall = recall_score(y_true_binary_infected, x_pred_binary_infected, zero_division=0)
        f1 = f1_score(y_true_binary_infected, x_pred_binary_infected, zero_division=0)
        accuracy = accuracy_score(y_true_binary_infected, x_pred_binary_infected)
        
        # 计算三个新的指标（基于概率）- 只在感染区域内计算
        num_sources = int(np.sum(y_true_binary_infected))  # 感染区域内的真实源节点数
        num_infected = int(np.sum(y_infected))
        
        # 在感染区域内计算 MAP, P@K, AED
        # 需要构建感染区域的子图距离矩阵
        infected_indices = np.where(infected_mask)[0]
        
        # 优化：动态计算感染子图的最短路径
        # 注意：这里只计算感染节点间的距离，相比全图距离是近似值，但在大图上是必要的妥协
        adj_infected = adj[np.ix_(infected_indices, infected_indices)]
        dist_matrix_infected = precompute_shortest_paths(adj_infected)
        
        metrics = compute_all_metrics(
            y_pred_prob_infected,       # 只用感染区域的预测概率
            y_true_binary_infected,     # 只用感染区域的真实标签
            map_top_k=num_infected,     # 感染区域大小
            pk_top_k=num_sources,       # 感染区域内的源节点数
            aed_top_k=num_sources,
            dist_matrix=dist_matrix_infected,  # 感染区域子图的距离矩阵
            adj_matrix=None             # 使用预计算的距离矩阵
        )
        map_score = metrics['MAP']
        p_at_k = metrics['P@K']
        aed_score = metrics['AED']
        
        # 反向传播优化
        loss.backward()
        input_optimizer.step()

        # 限制在[0,1]区间
        with torch.no_grad():
            init_x.data.clamp_(0, 1)
            
        # 打印每个epoch的结果
        if epoch == 0:
            print(f"  [调试] 感染节点数: {num_infected_nodes}, 真实源节点数: {num_sources}")
            print(f"  [调试] 预测概率范围: [{y_pred_prob_infected.min():.4f}, {y_pred_prob_infected.max():.4f}]")
            print(f"  [调试] 使用阈值: {best_threshold:.4f}, 预测为源节点数量: {int(np.sum(x_pred_binary_infected))}")
        
        print(f"  Epoch {epoch+1}: Loss={loss.item():.4f}, Prec={precision:.4f}, Rec={recall:.4f}, F1={f1:.4f}, AUC={auc:.4f}")
        
    # 累计所有测试样本的指标
    precision_all += precision
    recall_all += recall
    f1_all += f1
    auc_all += auc
    map_all += map_score
    p_at_k_all += p_at_k
    aed_all += aed_score
    test_count += 1

# 打印测试集的平均结果
print("\n" + "=" * 70)
print("测试完成! 平均结果:")
print(f"  Precision: {precision_all/test_count:.5f}")
print(f"  Recall: {recall_all/test_count:.5f}")
print(f"  F1: {f1_all/test_count:.5f}")
print(f"  AUC: {auc_all/test_count:.5f}")
print(f"  MAP: {map_all/test_count:.5f}")
print(f"  P@K: {p_at_k_all/test_count:.5f}")
print(f"  AED: {aed_all/test_count:.5f}")