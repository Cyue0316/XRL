# `sae.train` 写入 TensorBoard 的指标说明

以下对应 [`sae/train.py`](../train.py) 中 `SummaryWriter` 记录的标量与直方图（需已安装 `tensorboard`）。输入激活在训练前已按训练集做逐维标准化，故 **loss 与直方图均在标准化空间** 下。

## 标量（Scalars）

| Tag | 含义 |
|-----|------|
| `loss/train_total` | 训练集上本 epoch 的平均 **总损失**：`train_recon + l1_coef × train_l1`。 |
| `loss/train_recon` | 训练集上本 epoch 的平均 **重构 MSE**：\(\mathbb{E}[(x-\hat{x})^2]\)，\(x\) 为标准化后的 batch。 |
| `loss/train_l1` | 训练集上本 epoch 的平均 **L1**：\(\mathbb{E}[|h|]\)，\(h\) 为 ReLU 后的隐变量（非负，即平均激活强度）。 |
| `loss/val_recon` | **验证集**上整表一次前向的 **重构 MSE**（无 batch 平均，但等价于对 val 的期望）。 |
| `loss/val_l1` | 验证集上 **L1**：\(\mathbb{E}[|h|]\)。 |
| `sparsity/val_fraction_zero` | 验证集隐变量中 **数值为 0 的维度占比**（ReLU 后理论上非负，用于看「死零」比例）。 |
| `hidden/val_mean` | 验证集隐变量 **逐元素均值**（标量汇总）。 |
| `hidden/val_std` | 验证集隐变量 **逐元素标准差**（标量汇总）。 |

**阅读提示**：`train_*` 是 **按 batch 累加再除以 batch 数** 的 epoch 平均；`val_*` 是 **每个 epoch 末** 在 **整张验证集** 上算一次。对比 train/val 时留意是否过拟合（train 持续降而 val_recon 反弹）。

## 直方图（Histograms）

| Tag | 含义 |
|-----|------|
| `weights/encoder_weight` | 编码器权重矩阵 **所有元素** 的分布（每 epoch 一个快照）。 |
| `weights/decoder_weight` | 解码器权重矩阵 **所有元素** 的分布。 |
| `activations/val_hidden` | **验证集** ReLU 后隐变量 \(h\) **所有元素** 的分布（反映稀疏与激活强度）。 |
| `activations/val_reconstruction` | **验证集** 重构 \(\hat{x}\) **所有元素** 的分布（可与输入分布对照）。 |

直方图体量较大时，TensorBoard 可能较慢；若只关心收敛，以 **Scalars** 为主即可。

## 相关代码位置

记录逻辑见 [`sae/train.py`](../train.py) 中 `writer.add_scalar` / `writer.add_histogram` 调用；`step` 为 epoch 编号（从 1 开始）。
