# 端到端流程

## 关系概览

```mermaid
flowchart LR
  subgraph extract [抽激活]
    DS[Parquet 数据集]
    CKPT[HF 权重目录]
    ACT[activations .pt]
    DS --> extract_activations
    CKPT --> extract_activations
    extract_activations --> ACT
  end
  subgraph train [训 SAE]
    ACT --> sae_train
    sae_train --> SAE[sae_*.pt]
    sae_train --> TB[TensorBoard 事件]
  end
  subgraph viz [可视化]
    SAE --> sae_viz
    ACT --> sae_viz
    CKPT --> sae_viz
    sae_viz --> HTML[HTML 报告]
  end
```

## 推荐顺序

1. **准备模型目录**：`checkpoints/<model>/` 下需有 `config.json`、`model.safetensors`（或等价权重）及官方 tokenizer 相关文件；缺失时 `extract_activations` 会退化为 hash tokenizer（元数据会标明 `tokenizer_mode`）。
2. **抽取激活**（一次可导出多层 block）：

   ```bash
   python -m sae.extract_activations \
     --checkpoint checkpoints/<model>/model.safetensors \
     --dataset datasets/openr1_math/train.parquet \
     --text-column problem \
     --num-samples 64 \
     --layers all \
     --output ""   # 空则自动写到 checkpoints/<model>/sae/activations/
   ```

3. **训练 SAE**（当前实现为**单层**；`--layer auto` 选名称中含 `layer_XX` 的**中间**那一层）：

   ```bash
   python -m sae.train \
     --activations checkpoints/<model>/sae/activations/<your_activations>.pt \
     --layer auto \
     --batch-size 256 \
     --epochs 8 \
     --output ""   # 空则默认 checkpoints/<model>/sae/train/sae_<layer_tag>.pt
   ```

4. **生成 HTML 报告**（可同时载入原始权重、激活 bundle、训练好的 SAE bundle）：

   ```bash
   python -m sae \
     --checkpoint checkpoints/<model>/model.safetensors \
     --activations checkpoints/<model>/sae/activations/<your_activations>.pt \
     --include encoder decoder input_mean input_std activations.layer \
     --max-tensors 1024 \
     --output sae/report/<name>.html
   ```

5. **本地预览报告**（可选）：`python -m server --reports-root sae/report --datasets-root datasets --port 8000`，浏览器访问 `http://<host>:8000/reports/...`。

## 术语

- **block**：本仓库语境下指一层完整的 Transformer block（如 `model.layers.<i>`），即一次 attention + MLP 的输出作为下一层输入。
- **激活 bundle**：`extract_activations` 写出的 `.pt`，内含多层 `activations.layer_*` 及元数据（数据集路径、tokenizer 模式等）。
- **SAE bundle**：`sae.train` 写出的 `.pt`，内含 `encoder`/`decoder`、归一化统计、`meta`、`loss_history` 等（见 [artifacts.md](artifacts.md)）。
