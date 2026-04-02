# 命令行要点

三个入口均可从仓库根目录执行；`setup.py` 也注册了 `sae-train`、`sae-extract-activations` 等 console script（与 `python -m` 等价）。

## `python -m sae.extract_activations`

| 参数 | 含义 |
|------|------|
| `--checkpoint` | 权重文件路径（如 `model.safetensors`） |
| `--dataset` | Parquet 路径 |
| `--text-column` | 用作前向的文本列名 |
| `--num-samples` | 读取的行数（从头顺序取） |
| `--max-length` | 每条序列最大 token 长度 |
| `--batch-size` | 前向 batch |
| `--layers` | `all` 或逗号分隔的层索引 |
| `--max-layers` | `all` 时最多导出多少 block |
| `--max-tokens-per-layer` | 每层保留的 token 激活上限 |
| `--output` | 输出 `.pt`；**空**则写入 `checkpoints/<model>/sae/activations/`，文件名随数据集与列名等自动生成 |

## `python -m sae.train`

| 参数 | 含义 |
|------|------|
| `--activations` | 激活 bundle 路径（**必填**） |
| `--layer` | `auto` 或子串；`auto` 在有 `layer_N` 键时取**中间层** |
| `--batch-size` / `--epochs` | 训练规模 |
| `--learning-rate` / `--l1-coef` | AdamW 与学习项权重 |
| `--val-split` | 验证集比例 |
| `--max-samples` | 最多使用的激活行数（超出则随机子采样） |
| `--hidden-dim` | 0 表示自动 |
| `--output` | SAE `.pt`；**空**则默认 `.../sae/train/sae_<layer_tag>.pt` |
| `--tensorboard-dir` | **空**则默认 `.../sae/tensorboard/<layer_tag>/` |
| `--log-every` | 每 N 个 epoch 写 TensorBoard 标量 |

未安装 `tensorboard` 时训练仍会完成，但会跳过 SummaryWriter（终端会有提示）。

## `python -m sae`（可视化报告）

| 参数 | 含义 |
|------|------|
| `--checkpoint` | 一个或多个 checkpoint 路径（**必填**，可多项） |
| `--activations` | 可选，零个或多个激活/SAE bundle |
| `--include` / `--exclude` | 张量名子串过滤 |
| `--max-tensors` | 每个 section 最多展示数量 |
| `--bins` | 直方图 bin 数 |
| `--output` | 输出 HTML |
| `--title` | 报告标题 |

`--include` 示例：`encoder decoder input_mean input_std activations.layer` 可同时覆盖 SAE 权重与某层激活统计。
