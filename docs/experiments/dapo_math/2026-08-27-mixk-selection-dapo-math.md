# mix@k 分桶（dapo_math / Qwen2.5-Math-1.5B）

> 实验组：用 `main_selection3.py` 的 mix@k 难度轴分桶产出 dapo_math 训练数据。
> 对应 `experiment-index.md` 数据筛选主线的「离线难度筛选」层；math 侧同流程见
> [`../math/2026-08-23-mixk-selection-math.md`](../math/2026-08-23-mixk-selection-math.md)。
>
> 本次 run 同步改用「逐 batch 落盘 annotated shard」实现（见下），中途可查部分结果，
> 续跑不再回填标注。

## EXP-004：全量 run（2026-08-27）

**类型**：baseline（全量数据筛选 run）

### 目标

对 dapo_math 全量 train（17,917 题）逐题做 **512 次采样**，按答对计数做无参数 mix@k 分桶，
产出分桶 parquet、全量标注 `mix_difficulty.parquet` 与 `mix_summary.json`，
作为后续课程化与混合采样实验的输入数据。

> 注：本 run 起初按 1,024 次采样启动（见"观察与校验"）。1,024 run 起来后实测单 batch
> 约 98 min，140 batch 推算 ETA ≈ 226h，对单机 8 卡过重，遂改为 512（rollout 减半，
> ETA 约减半）。改动语义见下。

### 命令与配置

```bash
bash train_scripts/select_samples.sh
```

脚本实际执行（`train_scripts/select_samples.sh` 当前指向 dapo_math）：

```bash
python3 -m verl.trainer.main_selection3 \
    trainer.nnodes=1 trainer.n_gpus_per_node=8 \
    data.path=/ossfs/workspace/XRL/datasets/dapo_math/train.parquet \
    data.prompt_key=prompt \
    data.n_samples=512 \
    data.output_path=/ossfs/workspace/XRL/datasets/dapo_math/Qwen2.5-Math-1.5B_mixk \
    data.batch_size=128 \
    model.path=/mnt/amedelastic-et117-aidc/common/binzhou.cy/models/Qwen2.5-Math-1.5B \
    +model.trust_remote_code=True \
    rollout.temperature=0.7 rollout.top_k=20 rollout.top_p=0.8 \
    rollout.prompt_length=1024 rollout.response_length=3072 \
    rollout.tensor_model_parallel_size=2 rollout.gpu_memory_utilization=0.8
```

- 数据：`datasets/dapo_math/train.parquet`（17,917 行；列为 `prompt` / `data_source` /
  `ability` / `reward_model` / `extra_info`，与 `datasets/math/` 同 schema，判分走 math_verify）
  → 140 个 batch（`ceil(17917/128)`）
- 模型：`Qwen2.5-Math-1.5B`。/mnt 侧原为指向 `/.aistudio/aistudio-modelhub/...` 的失效符号链接，
  本次用 `modelhub download -mid 114003 -vid 61100149`（repoId `Qwen/Qwen2.5-Math-1.5B`，base 非伪 Instruct）
  下载实体到 `.../models/Qwen2.5-Math-1.5B/`（3.1 GB safetensors 齐全）后启动
- 环境：8×H20-3e（143GB），ray + vllm，TP=2；conda base，torch 2.6.0+cu124，vllm 0.8.5.post1
- 代码：`verl/trainer/main_selection3.py` + `verl/trainer/difficulty.py`
- 落盘：`output_path` 指 /ossfs（/mnt 挂载不支持 pyarrow 流式写，详见 math 实验组）
- 日志：`outputs/2026-08-27/select_samples_qwen25math15b_n512.log`（1,024 旧 run 见
  `select_samples_qwen25math15b.log`）

### 改动：逐 batch 落盘 annotated shard

`main_selection3.py` 在原有逐 batch `correct_counts.ckpt.npz` 之上，新增每 batch 落盘整批
标注行（`mix_label` 等列由单批 counts 即可算出——`mix_label` 是每行正确计数 `c` 的纯函数，
见 `difficulty.py:add_mix_metadata`）。目的：长 run（本批 140 batch 估算数十小时）中途可
直接读 `mix_shards/` 查部分结果，且续跑不重标已完成 batch。改动点：

1. 循环内：每个 batch 算完 counts 后，用 `add_mix_metadata` 标注该 batch 行，写到
   `output_path/mix_shards/shard_<batch>_<start>_<end>.parquet`（tmp + rename 原子写）；
2. **先写 shard，再推进 counts ckpt**：保证 `next_batch==B` ⟹ 前 B 个 shard 已落盘，
   崩溃后 shard 集与 counts ckpt 一致；
3. **resume 回填**：若 ckpt 由旧代码写出（已完成 batch 无 shard），续跑时用 ckpt 的
   counts 直接标注缺片，GPU-free，旧 ckpt 可无缝过渡；
4. 跑完后 `pd.concat` 全部 shard 成 `mix_difficulty.parquet`，并校验 shard 数 == `num_batch`
   （缺片报错而非静默丢数据）；下游各 bucket parquet / `mix_summary.json` 逻辑不变。

等价关系：只新增中间状态持久化，不改生成/判分语义；采样有随机性，续跑与不间断跑统计等价
而非逐位一致（与既有 checkpoint 机制相同）。

### 预期产物

`/ossfs/workspace/XRL/datasets/dapo_math/Qwen2.5-Math-1.5B_mixk/`：

- `correct_counts.ckpt.npz`：续跑用（每 batch 推进 `next_batch`）；
- `mix_shards/shard_*.parquet`：逐 batch annotated shard，中途可查；
- `mix_difficulty.parquet`：17,917 行全量标注（跑完 concat 全部 shard 产出）；
- 每个非空桶一个 parquet（intractable@512 / hard@k / mix@2 / easy@k / trivial@512）；
- `mix_summary.json`：各桶数量、占比、平均原始成功率。

### 核心指标

（待 run 结束后回填：各桶分布、wall-clock 耗时、shard 数校验。）

### 观察与校验

- 2026-08-27 00:08 首次启动（旧代码）：Ray 起来、vllm/FSDP/flashinfer 初始化完成，
  进入 rollout（tqdm `0/140`），8 卡显存 ~116–120 GB、利用率 68–86%。模型符号链接此前
  断裂，`modelhub` 下载后修复。
- 同日为启用「逐 batch 落盘 shard」改动，于 batch 0 完成（ckpt 尚未落盘，已完成 batch=0）
  前主动停止该 run、重启新代码 run（00:54 起）。重启无已完成 batch 损失。
- 02:27 新代码 run 的 batch 0 在判分阶段崩溃——`math_verify` 未安装
  （`verl/utils/reward_score/math_verify.py` 的 `try/except ImportError` 吞掉 import 异常，
  判分时 `NameError: math_metric is not defined`，日志含 "To use Math-Verify, please
  install it first"）。batch 0 跑了约 1.5h（00:55→02:27）才到判分，`mix_shards/` 仍空、无落盘损失。
  dapo_math 的 `data_source` 为 `DigitalLearningGmbH/MATH-lighteval`，与 math 同分支走 math_verify。
- 修复：`pip install math-verify`（0.9.0，与 EXP-002 math 侧修复一致，本环境此前未装/被清）。
  `default_compute_score("DigitalLearningGmbH/MATH-lighteval", ...)` 对正确/错误用例分别返回
  1.0 / 0.0，判分路径可用。07:19 重启 run。
  注：`default_compute_score` 内 `except Exception: pass` 会把判分异常吞成 0 分，
  存在"全量 intractable"隐性失败风险，run 结束后需用分布合理性（对照 gsm8k/math 先验）复核。
- 07:19 起的 1,024 run 修复后判分正常，逐 batch 落盘 shard 与 ckpt 机制工作正常（截至 10:37
  已落 `shard_00000`、`shard_00001` 与 `correct_counts.ckpt.npz` next_batch=2）。但实测单 batch
  ≈98 min（`5888 s/it`），140 batch 推算 ETA ≈ 226h，过重。
- **方案调整（n_samples 1,024 → 512）**：rollout 预算减半，单 batch 生成耗时约减半，ETA 降至
  约 115h。等价关系：mix@k 难度轴与采样预算绑定——`n_samples` 从 1,024 改 512 后，桶标签上界
  从 `@1024` 变 `@512`，最高 mix 档 `K` 从 1,024 降到 512，桶集合（`mix_label_order(512)`）与
  1,024 run 不互通，故旧 1,024 shard + ckpt 不可复用。
  改动与验证：`train_scripts/select_samples.sh` 改 `data.n_samples=512`；清空
  `Qwen2.5-Math-1.5B_mixk/` 下旧 1,024 产物（`mix_shards/`、`correct_counts.ckpt.npz`）；
  13:50 用 512 重启（新日志 `select_samples_qwen25math15b_n512.log`）。续跑机制照旧按 512 推进。
- 512 run 稳定推进，单 batch ≈39 min（`2513 s/it`）。2026-08-29 09:08 在 batch 62 生成阶段崩溃：
  NCCL ALLREDUCE watchdog 超时（`Timeout(ms)=1800000`，Rank 6 `ncclCommWatchdog` 报 ALLREDUCE
  跑满 30 min 后 timeout）→ worker pid 293852 (`ActorRolloutRefWorker_0:7`) 退出（`ActorDiedError`，
  connection error code 2 / EOF）。dmesg 另见 libcublasLt `cublaslt_gemm trap divide error`
  记录（系统级偶发）。与 EXP-002 math run2 当时撞的 NCCL watchdog 同根因，属长 run 偶发挂起，不能排除复发。
- **断点续跑机制生效**：崩溃时 ckpt 停在 `next_batch=62`，62 个 shard 落盘（~33h 算力保全），
  仅 batch 62 本身（约 40 min）丢失。本次验证了逐 batch ckpt+shard 的抗崩溃价值。
  重启将从 batch 62 续跑（采样随机性，统计等价于连续跑）。
  注：判分期 vllm worker 进 sleep mode 释放显存（GPU util 0%），属正常；本次崩溃发生在生成期而非判分，
  当时判断与 sleep mode 无关。
- 2026-08-30 22:27 从 batch 62 续跑（`select_samples_qwen25math15b_n512.log`），约 55 min 后
  （23:21）又在 batch 62 崩，同根因 NCCL ALLREDUCE watchdog 超时（Rank 6，`SeqNum=399` 很靠前），
  worker `ActorRolloutRefWorker_0:6` 退出。ckpt 仍停 `next_batch=62`，未落新 shard（batch 62 再次丢失）。
  复核硬件：GPU6 ECC 错误为 0、温度正常、NV18 全互联正常；dmesg 仅见开机期 nvswitch SXid 22013
  非致命记录。排除 GPU6 硬件故障。两次都点 Rank 6、且都卡在 batch 62、第二次崩点很靠前，
  改判为 **vLLM sleep-mode 唤醒时第一次 NCCL collective 偶发卡死**（sleep/wake 频繁切换的脆弱点），
  而非常规偶发。
- **方案调整（关闭 vLLM sleep mode）**：`verl/workers/rollout/vllm_rollout/vllm_rollout_spmd.py`
  原 `enable_sleep_mode=True` 硬编码，改为可被 config 控制 (`config.get("enable_sleep_mode", True)`)，
  默认仍 `True`（不影响训练侧——sleep mode 本用于训练时 rollout 后腾显存给 policy/update）；
  `train_scripts/select_samples.sh` 加 `+rollout.enable_sleep_mode=False` 显式关闭。
  等价关系：只关中间态显存释放，不改生成/判分语义；代价是判分期显存常驻 ~116GB 不释放，但本 run
  判分在主进程跑、worker 仅常驻权重，无 OOM 风险。改动与验证：代码 + 脚本改后；
  2026-08-31 11:29 从 batch 62 重启（新日志 `select_samples_qwen25math15b_n512_nosleep.log`），
  tqdm 确认从 `62/140` 起、8 卡显存常驻 ~116–120GB、日志无任何 `Sleep mode`/`fall asleep`/`wake up`
  事件，确认 `enable_sleep_mode=False` 生效。

（后续待回填：单 batch 耗时估计、首个 shard 落盘确认、bucket 互斥穷尽校验、读回校验。）

### 结论

（待回填。）