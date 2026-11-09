# XRL Runbook（Math RLVR × RAGEN 样本难度/机制归因）

> 状态：基础链路可用（mix@k 静态难度采样、GRPO RL、rollout/gradient 产物、xrl_analysis 分析层）；SAE / J-Lens / MDA 已接线、尚未正式实验。
> 执行顺序：**先 Math（EXP-004～EXP-006）通过 Gate M3，再启动 RAGEN（EXP-007～EXP-009）正式实验**。
> 上位方案：[`experiments/2026-08-31-rlvr-difficulty-mechanism-attribution-plan.md`](experiments/2026-08-31-rlvr-difficulty-mechanism-attribution-plan.md)
> 接线细节：[`analysis-integration.md`](analysis-integration.md)
> 本手册只记录当前实际可运行的链路；新机制的命令与配置随代码落地后再补充。

## 目录

1. 框架速览
2. 环境配置（一次性）
3. 配置文件
4. Math：mix@k 难度采样
5. Math：GRPO RL 训练
6. RAGEN：agentic 难度采样
7. 分析层：xrl_analysis 与第三方工具
8. 产物路径
9. 可观测性
10. 日志自检清单

---

## 1. 框架速览

- 统一入口：
  - `python -m verl.trainer.main_selection3` —— Math 静态难度 mix@k 采样（`train_scripts/select_samples.sh` 包装）。
  - `python -m verl.trainer.main_ppo` —— GRPO/PPO RL 训练（`train_scripts/*.sh` 包装）。
  - `python -m verl.trainer.main_generation` / `main_eval` —— 通用生成/评测入口。
  - `bash train_scripts/ragen_agentic_{mixk_,}selection.sh` —— RAGEN agentic 难度采样。
  - `python -m xrl_analysis` —— 轻量分析层（doctor / init-artifacts / fit-jlens / command / run）。
- 主链路：

```text
mix@k 静态难度采样（p0 / mix_label / mix_onset）
        ↓
natural / easy / frontier / hard 子集 parquet
        ↓
GRPO RL（rollout → advantage → actor update）
        ↓
rollouts / gradients / checkpoints / 固定 probe
        ↓
SAE / Jacobian Lens / influence attribution（3rdparty）
        ↓
one-sample RL 与 remove/duplicate/replay 干预验证（EXP-006b）
```

- 稳定 ID（`xrl_analysis/identity.py`）：`sample_id` / `trajectory_id` / `turn_id`，所有日志与产物据此回连原始 prompt/state；训练框架内部临时 `uid` 不能替代。
- 三个不混用的难度概念：静态经验难度（`difficulty_*`，训练前处理变量）、在线可学习性（`4·p_t·(1-p_t)`，训练中介变量）、结构难度（题型/环境 geometry）。

## 2. 环境配置（一次性）

### 2.1 依赖

```bash
pip install -r requirements.txt      # verl 主依赖（Ray、vLLM、torch/FSDP 等）
```

- vLLM 生成/rollout 依赖本机 vLLM 服务（`rollout.name=vllm`），tensor 并行等按各脚本。
- `3rdparty/RAGEN` 携带自己的 verl vendor（`ragen/verl`），与根 verl 分环境更安全，详见接线手册 §2。

### 2.2 内网与存储约定

```bash
export HF_ENDPOINT=https://hf-mirror.com   # 内网无法直连 HF；RAGEN 脚本已默认
```

- 底座模型权重：`/mnt/amedelastic-et117-aidc/common/binzhou.cy/models/`（软链形式；
  2026-09-23 核对：执行机重装后该软链已失效 dangling，实际可用权重在
  `/mnt/amedelastic-et117-aidc/common/ckpt/Qwen2.5-Math-1.5B`，含完整 HF 布局与 tokenizer；
  新 run 在模型挂载修复前一律使用 `common/ckpt` 路径）。
- **ckpt 默认根目录：`/mnt/amedelastic-et117-aidc/common/binzhou.cy/ckpt/XRL`**。所有 RL ckpt 与 validation dump 默认落这里（`train_scripts/*.sh` 已统一）。
- 不要把大产物写进 `/ossfs`（仓库卷）：仓库路径只放代码与数据源码，训练产物一律走 /mnt。

### 2.3 GPU

- Math mix@k 与 GRPO：单节点 8 GPU（`CUDA_VISIBLE_DEVICES=0..7`、`trainer.n_gpus_per_node=8`）。
- RAGEN selection：默认单 GPU（`CUDA_VISIBLE_DEVICES=0`，`RAGEN_TP` 可调）。

## 3. 配置文件

Hydra 配置根：`verl/trainer/config/`

| 配置 | 用途 |
|---|---|
| `ppo_trainer.yaml` | RL 训练（算法、rollout、actor/ref/FSDP、checkpoint、trainer） |
| `selection.yaml` | mix@k 采样（`data.*` / `rollout.*` / `difficulty.*` / `actor.*`） |
| `generation.yaml` / `evaluation.yaml` | 生成/评测 |

`ppo_trainer.yaml` 关键字段（脚本以 `key=value` 覆盖）：

| 字段 | 说明 |
|---|---|
| `data.train_files` / `val_files` | 训练/验证 parquet |
| `data.max_prompt_length` / `max_response_length` | 长度限制与 `filter_overlong_prompts` |
| `actor_rollout_ref.model.path` | 底座 HF 模型（本机 /mnt 路径） |
| `actor_rollout_ref.actor.optim.lr` / `warmup_style` | 学习率（Math 正式臂常 3e-6 cosine） |
| `actor_rollout_ref.actor.ppo_mini_batch_size` / `ppo_micro_batch_size_per_gpu` | 优化 batch 拆块 |
| `actor_rollout_ref.actor.use_kl_loss` / `kl_loss_coef` / `kl_loss_type` / `entropy_coeff` | 正则项 |
| `actor_rollout_ref.rollout.n` | group size（Math 首轮 8） |
| `algorithm.adv_estimator` | Math 首轮 `grpo` |
| `trainer.save_freq` / `test_freq` / `val_before_train` | checkpoint 与评测频率 |
| `trainer.default_local_dir` / `validation_data_dir` | **默认已指 /mnt/.../ckpt/XRL/** |
| `trainer.xrl_analysis.gradient.*` | analysis-only 逐桶梯度分解 |

难度字段（`verl/trainer/difficulty.py` 生成）：`difficulty_raw_success_rate`、`difficulty_success_rate`（Beta 平滑）、`difficulty_rollout_variance_score`、`mix_label` / `mix_level` / `mix_side` / `mix_onset` / `mix_minority_count`。`mix_label` 用于分层抽样；统计建模优先连续 `mix_onset`，避免把相邻样本强行离散化。

## 4. Math：mix@k 难度采样

```bash
bash train_scripts/select_samples.sh
```

脚本内置：`data.path=datasets/math/train.parquet`、`n_samples=1024`、`model.path=/mnt/.../models/Qwen2.5-Math-1.5B`、rollout `t=0.7 / top_k=20 / top_p=0.8`、`skip_sleep_wake=True`；stdout/stderr 自动重定向 `logs/select_samples_{ts}_{benchmark}.log`。

产物：`datasets/math/Qwen2.5-Math-1.5B_mixk/`

- `mix_difficulty.parquet`、`mix_2.parquet`、`mix_summary.json`；
- `{easy,hard,intractable}_{4..1024}.parquet`（无参数分层）；
- `correct_counts.ckpt.npz` —— 采样进度 checkpoint，中断后重跑自动续采样。

> `skip_sleep_wake` 仅对静态权重任务（采样/生成）有效；**RL 训练永远不要开**。

## 5. Math：GRPO RL 训练

```bash
# EXP-004a：先短程 instrumentation smoke（8 步，验证 ID/逐 trajectory 指标/难度分桶梯度），通过后 full 从 step-8 ckpt 续跑
bash train_scripts/qwen2.5_math_1.5b_gsm8k_exp004a_smoke.sh   # 8 步 smoke
bash train_scripts/qwen2.5_math_1.5b_gsm8k_exp004a.sh         # full：1 epoch（≈116 步），resume_mode=auto 续 smoke step 8
```

- **reward 口径**：两脚本 `reward_model.method=flexible`（取响应末尾数字精确匹配，对齐默认选择入口 `qwen2.5math1.5b_gsm8k.sh`/`main_selection2` 的口径）。strict `####` 下 base 1.5B 首 batch 0/512 命中、梯度全 0。该口径与历史 strict run 不可直接对比，已在实验文档显式记账。
- 数据：`data.train_files=/mnt/.../dataset/gsm8k/EXP-004a/train.parquet`（`mix_difficulty.parquet` + `difficulty_layer` 5 层），`val_files=.../val_subset.parquet`（test 前 128 行轻量 held-out，**非固定 probe**）。
- **多 seed**：full 脚本 `train_scripts/qwen2.5_math_1.5b_gsm8k_exp004a.sh` 用 `SEED=n` env 跑；`SEED=42` 走 legacy 产物根 `${EXP_ROOT}/analysis_artifacts`，其他 seed 走 `${EXP_ROOT}/seeds/seed{n}/analysis_artifacts`。启动前先 `init-artifacts` 该 seed 根。
- **难度动态离线分析**：

  ```bash
  python3 scripts/exp004_dynamics_report.py \
    --seed-roots "42=/mnt/.../EXP-004a/analysis_artifacts,43=/mnt/.../EXP-004a/seeds/seed43/analysis_artifacts,44=/mnt/.../EXP-004a/seeds/seed44/analysis_artifacts" \
    --out /mnt/.../EXP-004a/reports/difficulty_dynamics_3seeds.html
  ```
  输出自包含 HTML：难度层 acc/entropy/advantage/length/分桶梯度轨迹 + 跨 seed bootstrap 95% CI + 每层学习前沿 onset 表 + 覆盖核查。

- 训练日志 → `logs/{ADV_ESTIMATOR}/{METHOD}_{DATASET}_{MODEL}.log`。
- ckpt → `trainer.default_local_dir`，即 `/mnt/.../ckpt/XRL/{ADV_ESTIMATOR}/{METHOD}_{DATASET}_{MODEL}/global_step_{N}/actor/`（+ `critic/`、`data.pt`、`latest_checkpointed_iteration.txt`）。
- validation dump → `{default_local_dir}/{...}/validation`。要离线 rollout JSONL 另设 `trainer.rollout_data_dir` / `validation_data_dir`（见接线手册 §4）。
- 逐难度桶 analysis-only 梯度：`trainer.xrl_analysis.gradient.enabled/every/bucket_field/buckets/artifact_dir`，产物 `analysis_artifacts/<exp>/gradients/step=<step>/bucket_metrics.jsonl`；analysis-only pass 置 `skip_optimizer_step=true`，不改变模型参数。
- **固定 probe**（EXP-005 起）：`trainer.probe.enabled/files/n/seed/temperature/top_p/top_k/every/output_dir`。
  probe parquet 由 `scripts/prep_exp005_probe.py` 生成（默认落 `/mnt/.../dataset/gsm8k/EXP-005/probe.parquet`，
  1,343 prompt = 5 层 × 256 + natural 256，`probe_exclude_index.json` 供各臂训练数据剔除）。
  采样默认 `temperature=1.0/top_p=1.0/top_k=-1`（对齐训练 rollout 分布）；per-request seed
  = `seed + rollout_group_index×n + rollout_index`，跨 checkpoint 逐请求一致（EXP-005 probe smoke
  已验证 3,072/3,072 逐字节一致）。dump → `rollouts/probe/{step}.jsonl`；聚合指标 `probe/{layer}/acc_mean`。
  `every=0` 跟随 `save_freq`；每步存 ckpt 时建议 `probe.every=8~16`（96 prompt ≈ 69s/次，1,343 prompt ≈ 15-20min/次）。
- **每步 ckpt 约定（EXP-005 起）**：`trainer.save_freq=1` +
  `actor_rollout_ref.actor.checkpoint.save_contents=['model','extra']`（不含 optimizer，~19GB→~4GB/步）。
  代价：resume 时 optimizer 状态重置，已在 EXP-005 实验记录记账；任意步权重可用于离线补测 probe。

> ⚠️ 方案 §4.2 要求按进度 0/1/5/10/20/40/70/100% 存 ckpt；脚本当前 `save_freq=1000` 而 `total_training_steps=116`，基本只有收尾 checkpoint，正式臂先按需调小 `save_freq/test_freq`。
> ⚠️ 部分脚本 `model.path=/mntnlp/binzhou/<MODEL>` 仍是旧挂载路径，确认跑的环境可见；当前 /mnt 下的正式模型路径见 §2.2。

## 6. RAGEN：agentic 难度采样

```bash
RAGEN_TASK=sokoban bash train_scripts/ragen_agentic_mixk_selection.sh  # 每条 initial state 采 1024 rollout 并打 mix@k
RAGEN_TASK=sokoban bash train_scripts/ragen_agentic_selection.sh       # 采样无难度标签
```

支持 `RAGEN_TASK=sokoban|frozenlake|bandit`（bandit 数据子目录 `two_armed_bandit`）。环境变量：`RAGEN_MODEL_PATH`（默认 `Qwen/Qwen2.5-3B-Instruct`）、`RAGEN_DATA_ROOT`（默认 `datasets/ragen`）、`RAGEN_SELECTION_OUTPUT`、`RAGEN_TP`、`CUDA_VISIBLE_DEVICES`。

产物：`${RAGEN_DATA_ROOT}/{task}/mixk_1024/`，除难度字段外额外含 `environment_fingerprint`、`sample_id`、`agentic_initial_state_sha256`、`selection_fingerprint`。

> RAGEN 正式 GPU 实验仍受 Math Gate M3 约束；当前只保证数据与代码契约一致。

## 7. 分析层：xrl_analysis 与第三方工具

```bash
python -m xrl_analysis doctor [--strict] [--json]
python -m xrl_analysis init-artifacts --root /mnt/.../ckpt/XRL/EXP-004a --experiment EXP-004a
python -m xrl_analysis fit-jlens \
    --model /mnt/.../hf-checkpoint \
    --rollout-jsonl '/mnt/.../rollouts/validation/*.jsonl' \
    --output /mnt/.../representations/jlens/step-100.pt --layers 7,14,21
python -m xrl_analysis command sae train -- /path/to/sae.yaml   # 仅打印隔离命令
python -m xrl_analysis run sae train -- /path/to/sae.yaml        # 在独立环境执行
python -m xrl_analysis path <project>                            # 打印 vendored 项目根
```

- 三方项目在 `3rdparty/`（SAE-Reasoning、temporal-saes、jacobian-lens、Mechanistic-Data-Attribution），run 前先用 `doctor` 检查 source/runtime。
- 目前上游 CLI 只允许运行各项目自身能力；跨 RL checkpoint 的 shared SAE、RL-aware influence 等适配完成（EXP-006）前，不能把其输出写成 RL 样本—特征因果结论。

## 8. 产物路径

| 内容 | 路径 |
|---|---|
| RL actor ckpt（默认） | `/mnt/amedelastic-et117-aidc/common/binzhou.cy/ckpt/XRL/{ADV_ESTIMATOR}/{METHOD}_{DATASET}_{MODEL}/global_step_{N}/actor/`（+ `critic/`、`data.pt`、`latest_checkpointed_iteration.txt`） |
| 训练日志 | `logs/{ADV_ESTIMATOR}/{METHOD}_{DATASET}_{MODEL}.log` |
| mix@k 采样日志 | `logs/select_samples_{ts}_{benchmark}.log` |
| Math mix@k 数据 | `datasets/math/Qwen2.5-Math-1.5B_mixk/` |
| rollout / validation JSONL | `trainer.rollout_data_dir` / `trainer.validation_data_dir`（默认 ckpt 根下 `.../validation`） |
| probe JSONL | `trainer.probe.output_dir`（约定 `analysis_artifacts/<exp>/rollouts/probe/{step}.jsonl`） |
| bucket 梯度指标 | `analysis_artifacts/<exp>/gradients/step=<step>/bucket_metrics.jsonl` |
| SAE / J-Lens 表征 | `analysis_artifacts/<exp>/representations/{sae,jlens}/...` |
| attribution / one-sample / interventions | `analysis_artifacts/<exp>/{attribution,one_sample,interventions}/...` |
| RAGEN 采样数据 | `datasets/ragen/{sokoban,frozenlake,two_armed_bandit}/mixk_1024/` |
| TensorBoard | `tensorboard_log/{project_name}/{experiment_name}/` |

统一产物目录先 `python -m xrl_analysis init-artifacts` 初始化（同路径已有不同 manifest 会拒绝写，防混配）。

## 9. 可观测性

```bash
tensorboard --logdir tensorboard_log --port 6006
```

主要指标（训练日志逐步打印；核心结论必须在离线产物上可复算，不能只依赖 W&B/TB）：

- `accuracy` / `reward mean|std`、`pass@k / val acc`；
- token 熵 `entropy mean|P10|P50|P90`，correct/incorrect 条件熵；
- `old/new logp`、`KL`、`clip_fraction`、`advantage mean|std`、非零 advantage 比例；
- `task/entropy/KL/total grad norm`，per-sample / per-token 归一化；
- 逐难度桶：`norm_b`、`alignment_b`、`update_align_b`、`conflict_b1_b2`、`gradient_snr_b`。

## 10. 日志自检清单

开跑后先扫日志，对照下表逐项确认，尽早发现环境类问题：

| 日志 / 现象 | 含义 | 异常时 |
|---|---|---|
| `local_global_step_folder: .../global_step_{N}` | ✅ verl 打印 ckpt 落盘目录 | 确认路径在 `/mnt/.../ckpt/XRL/` 下且持续写入 |
| `Training from scratch` | ✅ 无历史 ckpt，从头训练 | 若本应续跑 → 检查 `resume_mode` |
| `Setting global step to N` | ✅ 从历史 ckpt 续跑 | step 与预期不符 → 检查 resume 路径 |
| `select_samples ... skip_sleep_wake=True` | ✅ mix@k 采样命令展开 | 确认 `model.path` 在 /mnt 可见 |
| `correct_counts.ckpt.npz` 恢复 | ✅ 难度采样断点续跑 | 计数异常 → 核对采样参数再重跑 |
| `We did not manage to extract a prediction...` | ⚠️ 部分 rollout 格式解析失败（会有正常占比） | 占比异常高 → 排查 prompt / verifier |
| ckpt / rollout 试图写入 /ossfs | ⚠️ 违反存储约定 | 改走 `/mnt/.../ckpt/XRL` |
| `OSError: [Errno 122] Disk quota exceeded`（hydra `_save_config`） | ⚠️ /ossfs 配额打满 | hydra 输出目录重定向到 /mnt（同存储约定） |

评测口径提醒：Math verification 用 boxed 解析 + 数据集官方答案；改动 judge / scorer / 评测参数前，先确认是否需要与官方口径对齐，并在实验记录里显式记账。