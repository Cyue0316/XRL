# 更严肃的数学语料 SAE 流程

在「玩具」单数据集、小 token 上限、隐层有 8192 cap 的基础上，本页说明如何用 `datasets/` 下**多份数学 Parquet** 串联抽激活，并训练**更宽**的稀疏自编码器。

## 仍须明确的边界

- 实现仍是 **ReLU + L1** 的浅层 SAE，与工业界/论文里 TopK、JumpReLU、AuxK 等完整设定不同；「更严肃」主要指 **数据覆盖面 + token 量 + 隐层宽度**，不是声称达到某篇论文的复现标准。
- `--max-tokens-per-layer` 越大，**内存与 `.pt` 体积**越大；百万级 token × 多层的 float32 张量可能占用数 GB 到数十 GB，请按机器调整。

## 1. 多数据集串联抽取

脚本：`python -m sae.extract_math_corpus`（亦注册为 `sae-extract-math-corpus`）。

默认会按顺序读取 [sae/math_corpus_manifest.py](../math_corpus_manifest.py) 中的 `DEFAULT_MATH_CORPUS_SOURCES`（`openr1_math`、`gsm8k`、`math`、`dapo_math`、`minervamath`、`math500`、`aime2024`、`amc`、`olympiadbench` 等顶层 `train.parquet` / `test.parquet`），对每个文件用 `prompt` / `problem` / `question` 中合适的列做前向，直到每层累计 token 数达到 `--max-tokens-per-layer` 或文件耗尽。

常用参数：

| 参数 | 含义 |
|------|------|
| `--checkpoint` | 权重路径（如 `model.safetensors`） |
| `--repo-root` | 清单里相对路径的根目录，一般为仓库根 |
| `--max-tokens-per-layer` | 每层最多保留多少条 **token 行** 的激活 |
| `--max-length` | tokenizer 截断长度；数学语料可设 256–512 |
| `--shuffle-rows` | 每个 Parquet 内打乱行顺序再前向 |
| `--output` | 输出 `.pt`；默认在 `checkpoints/<model>/sae/activations/` |

示例（仓库根目录、50 万 token/层）：

```bash
python -m sae.extract_math_corpus \
  --checkpoint checkpoints/qwen2.5-math-1.5b/model.safetensors \
  --repo-root . \
  --max-tokens-per-layer 500000 \
  --max-length 256 \
  --batch-size 32 \
  --shuffle-rows \
  --seed 0 \
  --output checkpoints/qwen2.5-math-1.5b/sae/activations/activations_math_corpus_500k.pt
```

产物 `meta` 中含 `source_logs`，可核对每个文件贡献了多少 token。

## 2. 更宽的 SAE 训练

`sae.train` 新增：

- `--expansion-factor`：`--hidden-dim 0` 时，自动隐层宽度约为 `input_dim * expansion_factor`（再受 cap 限制）。
- `--hidden-dim-cap`：自动隐层上界；**设为 0 表示不截断**（可与 `--expansion-factor 8` 或 `16` 联用得到很大的字典）。
- `--max-samples`：**设为 0 表示不对激活矩阵再随机子采样**（使用抽取结果中的全部行，注意显存）。

示例（8× 扩展、无 cap、多 epoch、全量样本）：

```bash
python -m sae.train \
  --activations checkpoints/qwen2.5-math-1.5b/sae/activations/activations_math_corpus_500k.pt \
  --layer auto \
  --batch-size 512 \
  --epochs 30 \
  --learning-rate 3e-4 \
  --l1-coef 3e-4 \
  --max-samples 0 \
  --expansion-factor 8 \
  --hidden-dim-cap 0 \
  --output checkpoints/qwen2.5-math-1.5b/sae/train/sae_math_corpus_serious.pt

python -m sae.train \
  --activations checkpoints/qwen2.5-math-1.5b/sae/activations/activations_math_corpus_tok150k_L256.pt \
  --layer auto \
  --batch-size 512 \
  --epochs 20 \
  --learning-rate 3e-4 \
  --l1-coef 3e-4 \
  --max-samples 0 \
  --expansion-factor 8 \
  --hidden-dim-cap 0 \
  --output checkpoints/qwen2.5-math-1.5b/sae/train/sae_math_corpus_150k_x8.pt
```

隐层变大时建议略**降低** `learning_rate` / `l1_coef` 并观察 TensorBoard 上的 `val_recon` 与稀疏度。

## 3. 一键脚本

[scripts/run_sae_serious_math.sh](../../scripts/run_sae_serious_math.sh) 将上述两步串起来，可通过环境变量覆盖，例如：

```bash
CKPT=checkpoints/qwen2.5-math-1.5b/model.safetensors \
MAX_TOKENS=500000 \
MAX_LENGTH=256 \
EXPANSION=8 \
HIDDEN_CAP=0 \
EPOCHS=30 \
bash scripts/run_sae_serious_math.sh
```

## 4. 扩展清单

若需把 `gsm8k/Qwen*/` 等子目录 Parquet 纳入，请编辑 [sae/math_corpus_manifest.py](../math_corpus_manifest.py) 中的 `DEFAULT_MATH_CORPUS_SOURCES`，或后续为 `extract_math_corpus` 增加 `--sources-from-json` 类选项。
