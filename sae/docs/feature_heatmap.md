# SAE 稀疏维度按 token 热力图

[`sae/feature_heatmap.py`](../feature_heatmap.py) 在给定 **LLM 输入**、**基座 checkpoint**、**已训练的 SAE `.pt`** 时，对指定 **层 L** 与 **稀疏维度 k**，计算每个 token 位置上 SAE 第 k 维的 **ReLU 后激活**，并输出 **自包含 HTML**（着色 token 串 + 简易 colorbar）。可选 `--png` 导出 matplotlib 一行热力图。

## 指标定义（v1：局部读数）

对序列位置 \(t\)（非 padding）：

1. 取基座模型 `hidden_states[L+1][0, t, :]`，与 [`sae.extract_activations`](../extract_activations.py) 中「第 L 个 block 输出」一致。
2. 用 SAE bundle 中的 `input_mean`、`input_std` 做逐维标准化（与 [`sae/train.py`](../train.py) 训练时一致）。
3. \(h_{t,k} = \mathrm{ReLU}(W_\mathrm{enc} \hat{x}_t + b_\mathrm{enc})_k\)。

**含义**：「在该层、该位置上，当前表示经 SAE 编码后第 k 个特征有多强」。**不是**对输入 token 的梯度归因或因果分解；若需后者，要对 LM 反传或做干预实验（可作为后续 v2）。

## 可视化说明

- 着色粒度为 **子词 token**（BPE/SentencePiece），不是按自然词或汉字切分。
- HTML 报告中会把常见占位符换成可读形式：`Ġ`→空格、`Ċ`→换行、`▁`→空格（SentencePiece）；悬停色块仍可见 tokenizer 原始 piece。
- Padding 位置显示为灰色，不参与 min–max 颜色缩放。
- 颜色在 **本句有效 token** 的 min–max 间线性映射，跨句对比时数值需看 tooltip 或 meta。

## 默认不 pad 满长度

单条文本默认使用 **`padding=False`**：序列长度 = 实际 token 数（上限 `--max-length`），页面上**不会**再出现几百个 pad / `<|endoftext|>` 占位。若你需要与固定长度训练对齐，可显式加 **`--pad-to-max-length`**（会再次把页面拉长）。

## 程序化接口

- [`compute_sae_hidden_matrix`](../feature_heatmap.py) 对整条序列做一次 LM + SAE 前向，返回 `(hidden, tokens, mask, meta)`，其中 `hidden` 形状为 `(seq_len, hidden_dim)`（ReLU 后）。
- Web Playground 通过 `POST /api/playground/sae-activations` 返回同一数据的 **base64 float32** 与 `tokens_display`，供浏览器滑块切换特征维并本地着色（见 [server/README.md](../../server/README.md)）。

## 命令示例

仓库根目录、`conda activate verl`：

```bash
python -m sae.feature_heatmap \
  --checkpoint checkpoints/qwen2.5-math-1.5b/model.safetensors \
  --sae checkpoints/qwen2.5-math-1.5b/sae/train/sae_math_corpus_150k_x8.pt \
  --layer 14 \
  --feature 42 \
  --text "Solve: If x+2=5, what is x?" \
  --output sae/report/feature_demo.html
```

可选导出 PNG（需安装 `matplotlib`；未安装时会跳过并提示）：

```bash
python -m sae.feature_heatmap ... --png sae/report/feature_demo.png
```

## 注意

- **层 L** 必须与抽激活、训 SAE 时使用的层一致，否则语义不对齐。
- **k** 必须在 `[0, hidden_dim)` 内；`hidden_dim` 见 SAE 训练日志或 bundle `meta`。
- 需要 checkpoint 目录下存在 **官方 tokenizer**（与 `extract_activations` 相同要求）。
