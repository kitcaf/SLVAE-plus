# -*- coding: utf-8 -*-
"""
GIN数据加载器模块
为Graph Isomorphism Network (GIN)提供数据加载和数据集划分功能
"""

import math
import numpy as np
import torch
from torch.utils.data.sampler import SubsetRandomSampler
from sklearn.model_selection import StratifiedKFold
import dgl
from dgl.dataloading import GraphDataLoader


class GINDataLoader():
    """
    GIN模型的数据加载器
    
    该类负责数据集的划分和批次加载，支持两种划分方式：
    1. 10折交叉验证 (fold10)
    2. 随机划分 (rand)
    """
    def __init__(self,
                 dataset,
                 batch_size,
                 device,
                 collate_fn=None,
                 seed=0,
                 shuffle=True,
                 split_name='fold10',
                 fold_idx=0,
                 split_ratio=0.7):
        """
        初始化数据加载器
        
        参数:
            dataset: 图数据集，每个元素为(图, 标签)对
            batch_size: 批次大小
            device: 计算设备(CPU/GPU)
            collate_fn: 数据整理函数，用于将多个图样本组合成一个批次
            seed: 随机种子，保证结果可复现
            shuffle: 是否打乱数据
            split_name: 数据划分方式，'fold10'为10折交叉验证，'rand'为随机划分
            fold_idx: 当使用10折交叉验证时，指定使用哪一折（0-9）
            split_ratio: 当使用随机划分时，训练集所占比例
        """

        self.shuffle = shuffle
        self.seed = seed
        # 根据设备类型设置内存固定参数，GPU训练时可加速数据传输
        self.kwargs = {'pin_memory': True} if 'cuda' in device.type else {}

        # 提取所有图的标签
        labels = [l for _, l in dataset]

        # 根据指定方式划分训练集和验证集
        if split_name == 'fold10':
            # 10折交叉验证划分
            train_idx, valid_idx = self._split_fold10(
                labels, fold_idx, seed, shuffle)
        elif split_name == 'rand':
            # 随机划分
            train_idx, valid_idx = self._split_rand(
                labels, split_ratio, seed, shuffle)
        else:
            raise NotImplementedError()

        # 创建训练集和验证集的采样器
        train_sampler = SubsetRandomSampler(train_idx)
        valid_sampler = SubsetRandomSampler(valid_idx)

        # 创建训练集和验证集的数据加载器
        self.train_loader = GraphDataLoader(
            dataset, sampler=train_sampler,
            batch_size=batch_size, collate_fn=collate_fn, **self.kwargs)
        self.valid_loader = GraphDataLoader(
            dataset, sampler=valid_sampler,
            batch_size=batch_size, collate_fn=collate_fn, **self.kwargs)

    def train_valid_loader(self):
        """
        返回训练集和验证集的数据加载器
        
        返回:
            train_loader: 训练集数据加载器
            valid_loader: 验证集数据加载器
        """
        return self.train_loader, self.valid_loader

    def _split_fold10(self, labels, fold_idx=0, seed=0, shuffle=True):
        """
        10折交叉验证划分数据集
        
        使用StratifiedKFold确保每一折中各类别样本的比例与原数据集一致
        
        参数:
            labels: 样本标签列表
            fold_idx: 当前使用的折索引（0-9）
            seed: 随机种子
            shuffle: 是否打乱数据
        
        返回:
            train_idx: 训练集索引数组
            valid_idx: 验证集索引数组
        """
        ''' 10 flod '''
        assert 0 <= fold_idx and fold_idx < 10, print(
            "fold_idx must be from 0 to 9.")

        # 创建10折分层交叉验证器
        skf = StratifiedKFold(n_splits=10, shuffle=shuffle, random_state=seed)
        idx_list = []
        # split需要输入特征X和标签y，这里X用零向量占位，只使用y来划分
        for idx in skf.split(np.zeros(len(labels)), labels):    # split(x, y)
            idx_list.append(idx)
        # 获取指定折的训练集和验证集索引
        train_idx, valid_idx = idx_list[fold_idx]

        print(
            "train_set : test_set = %d : %d",
            len(train_idx), len(valid_idx))

        return train_idx, valid_idx

    def _split_rand(self, labels, split_ratio=0.7, seed=0, shuffle=True):
        """
        随机划分数据集为训练集和验证集
        
        参数:
            labels: 样本标签列表
            split_ratio: 训练集所占比例（0-1之间的浮点数）
            seed: 随机种子
            shuffle: 是否打乱数据
        
        返回:
            train_idx: 训练集索引列表
            valid_idx: 验证集索引列表
        """
        num_entries = len(labels)
        indices = list(range(num_entries))
        # 设置随机种子并打乱索引
        np.random.seed(seed)
        np.random.shuffle(indices)
        # 根据划分比例确定训练集大小
        split = int(math.floor(split_ratio * num_entries))
        # 前split个作为训练集，其余作为验证集
        train_idx, valid_idx = indices[:split], indices[split:]

        print(
            "train_set : test_set = %d : %d",
            len(train_idx), len(valid_idx))

        return train_idx, valid_idx