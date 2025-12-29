"""
评测指标计算模块
计算源定位任务中的专用指标：MAP、P@K_true、AED
"""

import numpy as np
import torch
import networkx as nx
from scipy.sparse import csr_matrix
from scipy.spatial.distance import cdist


def calculate_map(y_true_prob, y_true_binary, num_sources):
    """
    计算平均精度均值 (Mean Average Precision, MAP)
    
    参数：
        y_true_prob: 预测的概率值，numpy数组 (n_nodes,)
        y_true_binary: 真实的二值标签，numpy数组 (n_nodes,)
        num_sources: 真实源点的数量
    
    返回：
        map_score: MAP分数（0-1之间）
    
    说明：
        - 只在前 num_sources 个节点范围内计算
        - 根据概率降序排列，计算精度曲线下的面积
    """
    # 获取预测概率排序的索引
    sorted_indices = np.argsort(-y_true_prob)  # 降序排列
    
    # 只取前 num_sources 个节点进行评估
    top_k_indices = sorted_indices[:num_sources]
    
    # 计算精度-召回曲线
    tp = 0
    ap = 0.0
    
    for idx, node_idx in enumerate(top_k_indices):
        if y_true_binary[node_idx] == 1:
            tp += 1
            # 精度 = 目前为止找到的正样本数 / 当前位置
            precision_at_k = tp / (idx + 1)
            ap += precision_at_k
    
    # 计算平均精度（除以真实源点数）
    num_true_sources = int(np.sum(y_true_binary))
    map_score = ap / num_true_sources if num_true_sources > 0 else 0.0
    
    return float(map_score)


def calculate_precision_at_k(y_true_prob, y_true_binary, k):
    """
    计算 P@K (Precision at K)
    
    参数：
        y_true_prob: 预测的概率值，numpy数组 (n_nodes,)
        y_true_binary: 真实的二值标签，numpy数组 (n_nodes,)
        k: 评估的前K个节点
    
    返回：
        p_at_k: 前K个节点中真实源点的精度
    
    说明：
        - k 等于真实源点的数量
        - P@K = 前K个节点中正样本数 / K
    """
    # 获取预测概率排序的索引
    sorted_indices = np.argsort(-y_true_prob)  # 降序排列
    
    # 只取前 k 个节点
    top_k_indices = sorted_indices[:k]
    
    # 计算精度：前k个中有多少个是真实源点
    tp = np.sum(y_true_binary[top_k_indices])
    p_at_k = tp / k if k > 0 else 0.0
    
    return float(p_at_k)


def calculate_aed(y_true_prob, y_true_binary, adj_matrix, num_sources):
    """
    计算拓扑容错性 - 平均欧氏距离 (Average Euclidean Distance, AED)
    
    参数：
        y_true_prob: 预测的概率值，numpy数组 (n_nodes,)
        y_true_binary: 真实的二值标签，numpy数组 (n_nodes,)
        adj_matrix: 邻接矩阵，numpy数组或scipy sparse matrix (n_nodes, n_nodes)
        num_sources: 真实源点的数量
    
    返回：
        aed_score: 平均欧氏距离（跳数）
    
    说明：
        - 计算预测错误的节点到最近真实源点的最短路径距离
        - 在长度为 num_sources 的区间内进行判断
        - 如果一个预测的节点不是真实源点，则累加其到最近源点的距离
    """
    # 转换为密集矩阵（如果是sparse）
    if hasattr(adj_matrix, 'toarray'):
        adj_array = adj_matrix.toarray()
    else:
        adj_array = adj_matrix
    
    # 获取预测的节点（概率降序排列）
    sorted_indices = np.argsort(-y_true_prob)
    predicted_sources = set(sorted_indices[:num_sources])
    
    # 获取真实源点的索引
    true_sources = set(np.where(y_true_binary == 1)[0])
    
    # 如果没有真实源点，返回0
    if len(true_sources) == 0:
        return 0.0
    
    # 构建NetworkX图计算最短路径
    n_nodes = adj_array.shape[0]
    G = nx.from_numpy_array(adj_array)
    
    # 计算预测错误的节点的距离
    total_distance = 0.0
    error_count = 0
    
    for pred_node in predicted_sources:
        if pred_node not in true_sources:
            # 这是一个预测错误的节点
            error_count += 1
            min_distance = float('inf')
            
            # 找到到最近真实源点的最短距离
            for true_node in true_sources:
                try:
                    distance = nx.shortest_path_length(G, pred_node, true_node)
                    min_distance = min(min_distance, distance)
                except nx.NetworkXNoPath:
                    # 如果没有路径，使用节点数作为上界
                    min_distance = min(min_distance, n_nodes)
            
            total_distance += min_distance
    
    # 计算平均距离
    aed_score = total_distance / error_count if error_count > 0 else 0.0
    
    return float(aed_score)


def compute_all_metrics(y_true_prob, y_true_binary, adj_matrix):
    """
    一次性计算所有三个指标
    
    参数：
        y_true_prob: 预测的概率值，numpy数组 (n_nodes,)
        y_true_binary: 真实的二值标签，numpy数组 (n_nodes,)
        adj_matrix: 邻接矩阵，numpy数组或scipy sparse matrix
    
    返回：
        dict: 包含 MAP、P@K、AED 的字典
    """
    num_sources = int(np.sum(y_true_binary))
    
    if num_sources == 0:
        return {
            'MAP': 0.0,
            'P@K': 0.0,
            'AED': 0.0,
            'num_sources': 0
        }
    
    map_score = calculate_map(y_true_prob, y_true_binary, num_sources)
    p_at_k = calculate_precision_at_k(y_true_prob, y_true_binary, num_sources)
    aed_score = calculate_aed(y_true_prob, y_true_binary, adj_matrix, num_sources)
    
    return {
        'MAP': map_score,
        'P@K': p_at_k,
        'AED': aed_score,
        'num_sources': num_sources
    }
