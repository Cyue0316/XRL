# mix@k 分桶（gsm8k / Qwen2.5-Math-1.5B）

> 实验组：用 `main_selection3.py` 的 mix@k 难度轴分桶产出 gsm8k 训练数据。
> 第一个 run 为 smoke（64 题 × 8 次采样），全量 1,024-rollout run 待跑后追加到本文档。

## EXP-001：smoke run（2026-08-20）

**类型**：smoke

### 目标

验证 `main_selection3.py` 端到端链路：在线 rollout → 逐题正确计数 → 无参数 mix@k 分桶 →
分桶 parquet 与 `mix_summary.json`。是全量 1,024-rollout run 的前置验证。

### 命令与配置

```bash
# 子集（全量 train.parquet 的前 64 行）
python3 -c "
import pandas as pd
df = pd.read_parquet('/ossfs/workspace/XRL/datasets/gsm8k/train.parquet')
df.head(64).to_parquet('/ossfs/workspace/XRL/datasets/gsm8k/train_smoke.parquet')"

python3 -m verl.trainer.main_selection3 \
    trainer.nnodes=1 trainer.n_gpus_per_node=8 \
    data.path=/ossfs/workspace/XRL/datasets/gsm8k/train_smoke.parquet \
    data.prompt_key=prompt \
    data.n_samples=8 \
    data.output_path=/tmp/mix_smoke \
    data.batch_size=64 \
    model.path=/mnt/amedelastic-et117-aidc/common/binzhou.cy/models/Qwen2.5-Math-1.5B \
    +model.trust_remote_code=True \
    rollout.temperature=0.7 rollout.top_k=20 rollout.top_p=0.8 \
    rollout.prompt_length=1024 rollout.response_length=3072 \
    rollout.tensor_model_parallel_size=2 rollout.gpu_memory_utilization=0.8
```

- 数据：`datasets/gsm8k/train_smoke.parquet`（64 行；全量 train 为 7,473 行）
- 模型：`Qwen2.5-Math-1.5B`
- 环境：8×H20-3e（143GB），ray 2.47.1，torch 2.6.0+cu124，vllm 0.8.5.post1
- 代码：`verl/trainer/main_selection3.py` + `verl/trainer/difficulty.py`（`add_mix_metadata`）

### 产物

`/tmp/mix_smoke/`：`mix_difficulty.parquet`（全量标注）、7 个非空桶 parquet、`mix_summary.json`。
日志 `/tmp/mix_smoke.log`。均为临时位置，全量 run 产物以 `select_samples.sh` 的 `save_path` 为准。

### 核心指标

耗时约 3.5 分钟（引擎启动约 1.5 min，生成+判分约 2 min）。分桶分布：

| 桶 | 数量 | 占比 | 平均原始成功率 |
|---|---|---|---|
| intractable@8 | 2 | 3.1% | 0.0 |
| hard@8 | 3 | 4.7% | 0.125 |
| hard@4 | 4 | 6.3% | 0.3125 |
| hard@2 | 0 | 0% | —（结构恒空） |
| mix@2 | 2 | 3.1% | 0.5 |
| easy@2 | 0 | 0% | —（结构恒空） |
| easy@4 | 23 | 35.9% | 0.679 |
| easy@8 | 12 | 18.8% | 0.875 |
| trivial@8 | 18 | 28.1% | 1.0 |

### 观察与校验

- 每个答对次数 c → 标签的映射逐条校验通过（c=0→intractable@8，c=1→hard@8，c=2/3→hard@4，
  c=4→mix@2，c=5/6→easy@4，c=7→easy@8，c=8→trivial@8）；
- 桶互斥且穷尽：7 个非空桶行数之和 = 64 = 全量；
- `hard@2` / `easy@2` 按定义结构恒空，不写 parquet（符合设计，非 bug）；
- 分布符合先验：Qwen2.5-Math-1.5B 在 gsm8k 上偏易（easy 侧 55%，trivial@8 28%）。

### 改变边界的修复

- `train_scripts/select_samples.sh` 的 `data_path` 从失效路径
  `/ossfs/workspace/verl/datasets/gsm8k/train.parquet` 修正为
  `/ossfs/workspace/XRL/datasets/gsm8k/train.parquet`——影响全量 run 的实际输入。

### 结论

mix@k 分桶流水线端到端可用，可以进入全量 run。

## 全量 run 第一次尝试（2026-08-20 晚，失败）

`bash train_scripts/select_samples.sh`（`n_samples=1024`，`batch_size=128`，59 个 batch）。

- 生成与判分 **100% 完成**（59/59 batch，`total number of dataset: 7473` 已打印）；
- 失败在产物写出：写 `mix_difficulty.parquet` 时 pyarrow 报 `OSError: [Errno 5] Input/output error`；
- 根因：`save_path` 原指向 `/mnt/amedelastic-et117-aidc/...`，该挂载**系统性不支持 parquet 写入**
  （空文件可创建，数据 flush 即 EIO；事后用 1,000 行测试 parquet 复现，排除瞬态故障）。
  `/ossfs/workspace` 挂载 parquet 写读验证正常；
- 代价：全部生成结果随 Ray task 异常丢失，需重跑；
- 修复：`select_samples.sh` 的 `save_path` 改为
  `/ossfs/workspace/XRL/datasets/gsm8k/Qwen2.5-Math-1.5B_mixk`。

## EXP-001b：全量 run（2026-08-23 完成）

**类型**：baseline（全量数据产出）

### 命令与配置

`bash train_scripts/select_samples.sh`，实际生效配置：

- `data.path=/ossfs/workspace/XRL/datasets/gsm8k/train.parquet`（7,473 题）
- `data.n_samples=1024`，`data.batch_size=128`（59 个 batch）
- `data.output_path=/ossfs/workspace/XRL/datasets/gsm8k/Qwen2.5-Math-1.5B_mixk`（首次尝试 EIO 后修正的落盘路径）
- 模型 `Qwen2.5-Math-1.5B`，rollout 参数同 smoke（temperature 0.7 / top_k 20 / top_p 0.8，prompt 1024 / response 3072）

注：仓库中的 `train_scripts/select_samples.sh` 此后已被改指向 `datasets/math/train.parquet`（math 全量 run 用），
以上配置以本次 gsm8k run 的实际记录为准。run 的 wall-clock 日志未留存，耗时未记录。

### 产物

生成时写入 `/ossfs/workspace/XRL/datasets/gsm8k/Qwen2.5-Math-1.5B_mixk`，随后**人工移动**至：

`/mnt/amedelastic-et117-aidc/common/binzhou.cy/dataset/gsm8k/Qwen2.5-Math-1.5B_mixk/`

- `mix_difficulty.parquet`：7,473 行全量标注（含 `mix_label` / `mix_onset` / `difficulty_num_correct` 等列）；
- 22 个非空桶 parquet + `mix_summary.json`；
- 2026-08-23 在读回侧逐文件校验：全部 parquet 可读，22 个桶行数之和 = 7,473 = 全量，无丢失。
- 注意：首次尝试的 EIO 限于 pyarrow 向该 /mnt 挂载的流式写；成品 parquet 经人工拷贝到同一挂载后
  读回正常，不影响后续从该路径读数训练。

### 核心指标（来自 `mix_summary.json`，n=1024）

| 桶 | 数量 | 占比 | 平均原始成功率 |
|---|---|---|---|
| intractable@1024 | 63 | 0.84% | 0.0 |
| hard@1024 | 13 | 0.17% | 0.0010 |
| hard@512 | 30 | 0.40% | 0.0024 |
| hard@256 | 28 | 0.37% | 0.0053 |
| hard@128 | 51 | 0.68% | 0.0117 |
| hard@64 | 67 | 0.90% | 0.0219 |
| hard@32 | 100 | 1.34% | 0.0477 |
| hard@16 | 147 | 1.97% | 0.0927 |
| hard@8 | 309 | 4.13% | 0.1889 |
| hard@4 | 876 | 11.72% | 0.3852 |
| hard@2 | 0 | 0% | —（结构恒空） |
| mix@2 | 2 | 0.03% | 0.5 |
| easy@2 | 0 | 0% | —（结构恒空） |
| easy@4 | 1606 | 21.49% | 0.6422 |
| easy@8 | 1616 | 21.62% | 0.8192 |
| easy@16 | 1204 | 16.11% | 0.9087 |
| easy@32 | 718 | 9.61% | 0.9535 |
| easy@64 | 318 | 4.26% | 0.9769 |
| easy@128 | 156 | 2.09% | 0.9887 |
| easy@256 | 87 | 1.16% | 0.9945 |
| easy@512 | 35 | 0.47% | 0.9975 |
| easy@1024 | 24 | 0.32% | 0.9990 |
| trivial@1024 | 23 | 0.31% | 1.0 |

聚合：hard 侧合计 1,621（21.7%），easy 侧合计 5,764（77.1%），intractable 63（0.84%），
trivial 23（0.31%），mix@2 仅 2（精确 512/1024 答对的题目极少）。

### 结论

gsm8k 全量 7,473 题 × 1,024 次采样的 mix@k 分桶数据集已产出并通过读回校验，
分布与 smoke 先验一致（easy 侧偏重、intractable/trivial 均不足 1%），
可作为后续课程化与混合采样实验的输入数据。

## 下一步

- 基于 `mix_difficulty.parquet` 的 `mix_onset` 列做课程排序，产出 `curriculum_1.parquet`（筛选脚本仍不直接产出）；
- math 数据集的全量 mix@k run（`select_samples.sh` 当前已指向 math train）待跑，跑前确认 `save_path` 落盘点；
- 用本分桶数据启动首个 RL 训练 run 时，按 CLAUDE.md 流程另建实验组文档。
