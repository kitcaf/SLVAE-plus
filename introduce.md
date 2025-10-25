# SLVAE — 项目简介

## 概览
本项目实现了基于 VAE + GNN 的信息扩散源定位（Source Localization）方法，核心思想是用 VAE 学习源（seed）节点的潜在分布，用 GNN 预测扩散过程，并通过逆向优化推断最可能的源节点集合。

主要目录/文件：
- `slvae.py`：主脚本，包含训练与推理流水线（数据加载 → 模型构建 → 训练 → 推理）。
- `main/inversemodel.py`：定义 `InverseModel`（VAE + GNN + propagate）和 `ForwardModel`（GNN + propagate，用于推理）。
- `main/inference.py`：训练与早期版本的推理函数（`model_train`, `inference`）。
- `main/utils.py`：数据加载、格式转换、处理函数及 `InverseProblemDataset`。
- `main/model/`：模型构件（GNN、VAE 的 Encoder/Decoder、传播模块等）。
- `data/`：预处理后的数据文件（`.SG` 文件）。


## 数据格式（data/*.SG）
每个 `.SG` 文件是用 pickle 保存的图对象（项目中的脚本通过 `pickle.load` 加载）。常见字段：
- `adj`：图的邻接矩阵（scipy 稀疏矩阵或 dense），脚本中通常通过 `.toarray()` 获取 dense 矩阵。
- `prob`：传播概率矩阵（用于构建传播模块）。
- `inverse_pairs`：用于逆问题的样本对张量，形状为 `(N_samples, N_nodes, 2)`，其中最后一维是 `(seed_vector, influence_vector)`：
  - `seed_vector`：t=0 时刻的二值或概率向量，表示源节点（种子）。
  - `influence_vector`：最终/给定时刻的感染（扩散）状态向量。

其他辅助字段（在一些数据集中会存在）：
- `influ_mat_list`：按时间序列保存每个样本的影响矩阵（time × nodes × feature），用于构建训练/测试对。
- `adj_matrix`：有时名字不同用于图构建。

注意：在 `main/utils.py` 中定义的 `InverseProblemDataset.cache` 会将 `seed_vec` 与 `influ_vec` 以 `np.stack((seed_vec, influ_vec), -1)` 的方式合并为 `(N, nodes, 2)` 的张量，这与 `slvae.py` 中对 `inverse_pairs` 的使用匹配。


## 代码调用流程（高层）
下面以 `slvae.py` 的流程为主，说明主要步骤与数据流向：

1. 配置与数据加载
   - 通过 `pickle.load('data/<dataset>.SG')` 加载图对象。
   - 从 graph 中取出 `adj`, `inverse_pairs`, `prob` 等。
   - 使用 `torch.utils.data.random_split` 将 `inverse_pairs` 划分为训练集和测试集（脚本中通常将测试集设为 1 个样本）。

2. 模型构建
   - 用 `Encoder` / `Decoder` 构建 `VAEModel`。
   - 用 `GNNModel` 构建图神经网络预测模块（输入特征维度、隐藏单元、输出维等由定义决定）。
   - 用 `DiffusionPropagate` 构建传播仿真模块（基于 `prob_matrix`）。
   - 将它们组合成 `InverseModel(vae_model, gnn_model, propagate)`。

3. 训练（在 `slvae.py` 内）
   - 对训练集中每个样本：
     - 使用 VAE 重构 seed 向量，使用 GNN + propagate 得到预测扩散 `y_hat`。
     - 计算重构损失（BCE）、KL 散度、前向预测损失（MSE）及其他正则项，合成总损失并反向传播更新模型参数。
   - 打印并跟踪 reconstruction、KLD、precision、recall 等指标。

4. 推理准备
   - 从训练好的 `InverseModel` 中取出 `vae_model`（Encoder/Decoder）和 `ForwardModel`（仅 GNN + propagate）。
   - 冻结这两部分参数以进入推理阶段。

5. 推理流程（两阶段）
   - 阶段 A（初始化）：
     - 使用训练集通过 encoder/vae 采样多个 z（z_all），并解码获得对应的 seed 概率 `f_z_all` 与平均 `f_z_bar`。
     - 随机初始化一个 `x_hat`（seed 向量的概率表示），并通过最小化 `loss_inverse_initial`（结合前向预测误差和基于 `f_z_bar` 的对数似然）优化若干步，得到多个候选初始化结果并根据 F1 选择最好的一个。
   - 阶段 B（精细优化）：
     - 将最好的初始化 `init_x` 作为可优化变量，结合所有 `f_z_all`（通过批归一化 + log-sum-exp 近似求和）构建更稳健的目标 `loss_inverse`，再优化若干步得到最终的 seed 向量估计。
   - 输出评估指标：Precision、Recall、F1、AUC、Accuracy 等。

6. 结果
   - 脚本在控制台打印每次测试与 epoch 的结果；内部用 `x_comparison` 字典可保存预测与真实的 seed 向量（当前脚本默认不把该字典写出到磁盘）。


## 主要脚本 / 文件说明（快捷参考）
- `slvae.py`：主入口（训练 + 推理）。重点函数/流程：数据加载、模型定义、训练循环、推理 `x_hat_initialization` 与优化流程。
- `main/inversemodel.py`：给出 `InverseModel.forward(input_pair, seed_vec)`（返回 seed_hat, mean, log_var, predictions）和 `ForwardModel.forward(seed_vec)`（只做前向传播）。
- `main/inference.py`：提供 `model_train`（训练一整套模型的辅助函数）和 `inference`（旧版/备选推理流程）。
- `main/utils.py`：提供数据读取（`load_dataset`）、邻接矩阵处理（`adj_process`）、数据集类（`InverseProblemDataset`）、以及一些张量转换工具。
- `main/model/`：包含 GNN、VAE、传播模块等具体实现（该目录内文件未修改）。


## 输入与输出
- 输入：
  - 数据文件：`data/<dataset>.SG`（pickle 格式）—— 包含 `adj` / `prob` / `inverse_pairs` 或 `influ_mat_list` 等字段。
  - 可选：脚本可接受 `-d/--dataset` 参数指定加载的文件（不过当前脚本内的 `argparse` 在代码中使用了 `args=[]`，见下面的运行提示）。

- 输出：
  - 控制台打印训练与推理过程中的指标（loss、precision、recall、F1、AUC 等）。
  - 内存变量 `x_comparison` 可保留预测/真实对；如果需要可以修改脚本将该字典保存为文件（例如使用 `pickle.dump`）。


## 运行提示 / 注意事项
1. 依赖（主要）
   - Python 3.7+
   - numpy, scipy, networkx, pandas, matplotlib
   - PyTorch（与 CUDA 版本相匹配，如需 GPU）
   - scikit-learn
   - ndlib（脚本中导入了 ndlib 的模块）

2. 运行命令（在 PowerShell 中示例）：
```powershell
# 进入项目目录
cd "c:\Users\Administrator\Desktop\diffuse\diff_true\Source localization in information diffusion\code\SLVAE\SLVAE-main"

# 运行主脚本（注意：当前 slvae.py 内部使用了 parser.parse_args(args=[])，会忽略命令行参数）
python .\slvae.py
```

3. 如果希望通过命令行指定数据集，需要将 `slvae.py` 中的 `parser.parse_args(args=[])` 修改为 `parser.parse_args()`，然后使用：
```powershell
python .\slvae.py -d cora_ml_SIR
```

4. 数据文件命名：`main/utils.py` 的 `load_dataset` 默认寻找后缀 `_25c.SG` 的文件；但 `slvae.py` 里直接读取 `data/<dataset>.SG`。请确认数据文件名与脚本读取方式一致（本仓库实际 data/ 下的文件名为 `cora_ml_SI.SG` 等）。


## 建议的后续改进（可选）
- 将 `x_comparison` 写入磁盘（pickle/npz），便于离线分析。
- 让 `slvae.py` 使用真实的 CLI 参数（移除 `args=[]`），并加入 `--epochs --lr` 等参数以便快速调参。
- 增加保存/加载模型 checkpoint 的逻辑，便于中断恢复训练。
- 将推理阶段封装成函数并添加单元测试以便验证不同数据集上的表现。


---
如果你希望，我可以：
- 把 `slvae.py` 的 `args=[]` 改为 `parse_args()`（允许从命令行指定数据集），
- 或者把 `x_comparison` 的结果自动保存到 `results/` 目录下。
告诉我你想先执行哪一项，我来继续实现。