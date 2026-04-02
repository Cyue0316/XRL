# 路径与产物说明

## 目录约定（默认）

以「模型根目录」`checkpoints/<model>/` 为锚点（具体名称取决于你本地的 checkpoint 布局）：

| 路径 | 说明 |
|------|------|
| `checkpoints/<model>/sae/activations/` | `extract_activations` 默认输出目录 |
| `checkpoints/<model>/sae/train/` | `sae.train` 默认 SAE 权重目录（`--output` 为空时） |
| `checkpoints/<model>/sae/tensorboard/<layer_tag>/` | `sae.train` 默认 TensorBoard 日志目录 |
| `sae/report/` | `python -m sae` 生成 HTML 的常用输出位置 |

`layer_tag` 由选中的激活张量名派生（例如 `activations.activations.layer_14` → 目录名类似 `activations_activations_layer_14`）。

## 激活 bundle（`extract_activations` 产出）

- 格式：PyTorch `torch.save` 的字典 + 张量；可用 `sae.loader.load_tensor_bundle` 读取。
- 典型键名：各层隐藏状态，名称中包含 `layer_<idx>`，供 `--layer` 子串匹配或 `auto` 取中间层。
- 元数据：通常含 `checkpoint`（来源权重路径）、数据集与采样信息、`tokenizer_mode`（`official` 或 `hash_fallback`）等，HTML 报告中的「Activation Context」会展示其中可读字段。

## SAE 训练 bundle（`sae.train` 产出）

保存字段（逻辑名，实际为 state_dict 风格键）包括：

- `encoder.weight` / `encoder.bias`、`decoder.weight` / `decoder.bias`
- `input_mean` / `input_std`（按训练划分计算的逐维归一化）
- `loss_history`：每 epoch 的训练/验证标量列表
- `meta`：含 `source_metadata`（链回原始激活与 checkpoint）、`tensorboard_dir`、`selected_tensor` 等

训练目标为 **重构 MSE + L1（稀疏）**；隐层宽度 `hidden_dim` 默认为 0 时由输入维度自动缩放（见 `train.py` 中 `min(max(input_dim * 4, 512), 8192)`）。

## 与报告器的关系

- `python -m sae` 会把多个文件合并为统计与图表；若 SAE bundle 的 `meta` 中带原始 HF checkpoint 路径，报告可解析 **Model Structure**（与基座模型目录下的 `config.json` 一致）。
