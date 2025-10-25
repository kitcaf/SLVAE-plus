
# coding: utf-8

"""
推理模块
包含模型训练和推理的相关函数
"""

import logging
import numpy as np
import torch
import torch.nn.functional as F
import torch.nn as nn
from torch.autograd import Variable
from torch.optim import Adam, SGD




def loss_seed(y, y_hat):
    """
    计算扩散结果的损失
    
    参数:
        y: 真实扩散结果
        y_hat: 预测扩散结果
    
    返回:
        MSE损失
    """
    loss = F.mse_loss(y_hat, y)
    return loss

def loss_seed_x(x, x_hat, loss_type='mse'):
    """
    计算种子节点向量的损失
    
    参数:
        x: 真实种子节点向量
        x_hat: 预测种子节点向量
        loss_type: 损失类型，'bce'（二元交叉熵）或'mse'（均方误差）
    
    返回:
        计算的损失值
    """
    if loss_type == 'bce':
        return F.binary_cross_entropy(x_hat, x, reduction='mean')
    else:
        return F.mse_loss(x_hat, x)


def model_train(model, learning_rate, epochs, train_loader, batch_size, device):
    """
    训练完整的逆问题模型
    
    该函数训练包含VAE、GNN和扩散传播的完整模型
    
    参数:
        model: 逆问题模型（InverseModel）
        learning_rate: 学习率
        epochs: 训练轮数
        train_loader: 训练数据加载器
        batch_size: 批次大小
        device: 计算设备（CPU或GPU）
    
    返回:
        训练好的模型
    """
    optimizer = Adam(model.parameters(), lr=learning_rate)
    model.train()
    
    for epoch in range(epochs):
        overall_loss = 0
        for batch_idx, data_pair in enumerate(train_loader):
            # 拼接种子节点和扩散结果作为输入
            input_pair = torch.cat((data_pair[:, :, 0], data_pair[:, :, 1]), 1).to(device)
            # 种子节点向量
            x = data_pair[:, :, 0].to(device)
            # 扩散结果向量
            y = data_pair[:, :, 1].to(device)
            optimizer.zero_grad()

            # 前向传播
            x_hat, mean, log_var, y_hat = model(input_pair, x)
            # 计算损失
            loss = model.loss(x, x_hat, mean, log_var, y, y_hat)


            overall_loss += loss.item()

            # 反向传播
            loss.backward()
            optimizer.step()
 
        print("\tEpoch", epoch+1, "complete!", "\tAverage Loss: ", overall_loss / (batch_idx*batch_size))

    print("Training Finished!!")
    model.eval()
    
    return model


def inference(deepis, train_set, test_set, learning_rate, epochs, device, loss_type='mse'):
    """
    源定位推理函数（早期版本，主脚本使用了更复杂的推理方法）
    
    该函数通过优化种子节点向量来最小化预测扩散结果与真实扩散结果的差异
    
    参数:
        deepis: 训练好的逆问题模型
        train_set: 训练集（用于获取VAE的先验分布）
        test_set: 测试集
        learning_rate: 优化学习率
        epochs: 优化轮数
        device: 计算设备
        loss_type: 损失类型（'mse'或'bce'）
    
    返回:
        x_comparison: 字典，包含每个测试样本的预测和真实种子节点向量
    """
    # 冻结模型参数
    for p in deepis.parameters():
        p.requires_grad = False
        
    # 提取模型组件
    vae_model = deepis.vae_model
    gnn_model = deepis.gnn_model
    propagate = deepis.propagate
    
    x_comparison = {}
    
    # 遍历测试集
    for test_id, test in enumerate(test_set):
        # 随机选择一个训练样本用于VAE
        rand_idx = np.random.randint(0, len(train_set) - 1)
        input_pair = torch.cat((train_set[rand_idx][:, 0], train_set[rand_idx][:, 1])).unsqueeze(0).to(device)
        
        # 测试样本的真实种子节点和扩散结果
        x_true = test[:, 0].unsqueeze(0).to(device)
        y_true = test[:, 1].unsqueeze(0).to(device)
        
        # 使用VAE生成初始种子节点估计
        x_hat, mean, log_var = vae_model(input_pair)
        
        # 设置x_hat为可优化变量
        x_hat = Variable(x_hat.cuda(), requires_grad=True)
        
        # 使用SGD优化x_hat
        input_optimizer = SGD([x_hat], lr=learning_rate)
        
        for epoch in range(epochs):
            input_optimizer.zero_grad()
            
            # 找出当前估计的种子节点索引
            seed_idx = torch.LongTensor(np.argwhere(x_hat.cpu().detach().numpy() == 1)).to(device)
            
            # 使用GNN和传播模块预测扩散结果
            y_hat = propagate(gnn_model(x_hat), seed_idx)
            
            # 计算扩散结果的损失
            loss = loss_seed(y_true, y_hat)
            
            # 反向传播优化x_hat
            loss.backward()
            input_optimizer.step()
            
            # 每5个epoch打印一次结果
            if (epoch+1)%5 == 0:
                print("Test #{} Epoch: {}".format(test_id+1, epoch+1),
                      "\tAverage y Loss: {:.6f}".format(loss.item()), 
                      "\tAverage x Loss: {:.6f}".format(loss_seed_x(x_true, x_hat, loss_type).item()))
                
        # 保存预测结果和真实值
        x_comparison[test_id] = [x_hat.cpu().detach().numpy(), x_true.cpu().detach().numpy()]
        print("Test #{} Completed!\n".format(test_id))
        
    return x_comparison
