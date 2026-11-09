# Math：样本难度、RL 训练动态与机制归因实验方案

> 状态（2026-09-20）：EXP-005a六臂×三seed已完成；EXP-005b当前seed42四臂进行中；EXP-006为设计与准备。
> 最新研究/SAE决策见 [统一方案](../../rlvr/README.md)，汇总结论见 [实验索引](../experiment-index.md)。
> 下方带日期的运行记录保留历史观察；早期“训练未启动”“seed43/44运行中”不再代表当前状态。
> 历史记录中的step优先解释为trainer/checkpoint step；真实optimizer计数、AdamW和统计口径按统一方案校准。
> 实验编号：EXP-004～EXP-006
> 上位方案：[`../2026-08-31-rlvr-difficulty-mechanism-attribution-plan.md`](../2026-08-31-rlvr-difficulty-mechanism-attribution-plan.md)
> 执行约束：本文件中的 Math 系列全部完成并通过 Gate M3 后，才启动 RAGEN 正式实验。

## 1. 范围与优先级

Math 系列按以下顺序执行：

1. EXP-004：用全量/natural 数据做 RL，建立真实混合分布下的训练动态基线；
2. EXP-005a：分别只用 easy、frontier、hard 子集做 RL，隔离并放大难度效应；
3. EXP-005b：再做不同难度配比和 adaptive curriculum，验证子集结论能否回到混合分布；
4. EXP-006a：用共享 SAE、J-Lens 和 influence 定位目标特征与候选样本；
5. EXP-006b：对单个目标 prompt 做短程 one-sample RL，放大并锁定样本—特征关系。

数据集实施顺序：

1. GSM8K / Qwen2.5-Math-1.5B：复用已经完成的 7,473 题 × 1,024 rollout `mix@k` 结果，作为最快闭环。
2. MATH / Qwen2.5-Math-1.5B：等待 EXP-002 全量分桶完成并通过读回与分布校验。
3. GSM8K + MATH 联合验证：只复现前两阶段中最有信息量的实验臂。

首轮固定：

- 算法：GRPO；
- rollout group size：8；
- 底座模型：Qwen2.5-Math-1.5B；
- generation：沿用现有训练脚本的 prompt/response length、temperature 和采样配置；
- 数据 treatment 之外的优化器、KL、batch、token budget 保持一致。

首轮不同时改变模型、RL 算法和难度配比；模型/算法泛化放在 Math 主结论形成之后。

## 2. 样本分层

保留完整 `mix@k` 标签用于溯源，同时为训练配比合并成五层：

| 分层 | 建议条件 | 用途 |
|---|---|---|
| intractable | `c=0` | 极难/无成功信号诊断 |
| hard | `0 < p0 <= 0.2` | 偏难样本 |
| frontier-hard | `0.2 < p0 < 0.5` | 学习前沿偏难侧 |
| frontier-easy | `0.5 <= p0 < 0.8` | 学习前沿偏易侧 |
| easy/trivial | `p0 >= 0.8` | 已掌握或接近饱和 |

主统计使用连续变量：

- `difficulty_raw_success_rate`；
- Beta 后验均值和 95% 区间；
- `mix_onset`；
- `difficulty_rollout_variance_score`。

`intractable` 和 `trivial` 不并入 hard/easy 主层，以便单独判断极端样本是否只提供 entropy、KL 或格式信号。

## 3. 固定 probe 集

从训练数据中划出、不参与任何实验臂更新的固定 probe：

- 每个五层难度桶最多 256 个 prompt；不足则全取；
- 另保留一个按原始数据分布采样的 natural probe；
- 每个 checkpoint 每个 prompt 固定采样 32 条 rollout；
- checkpoint 之间复用相同 rollout RNG seed；
- 记录逐 prompt 成功率、entropy、长度和输出文本。

测试集评测与 train-distribution probe 分开：

- GSM8K 主实验：`datasets/gsm8k/test.parquet`；
- MATH 主实验：沿用现有 Math 脚本中的 Math-500、AIME、AMC、MinervaMath、OlympiadBench；
- 固定 probe 用于动态分析，标准测试集用于泛化结论。

## 4. EXP-004：直接 RL 动态与观测闭环

### 4.1 目标

在不改变 natural training distribution 的情况下，回答：

- 不同静态难度层在训练过程中何时进入学习前沿；
- reward/accuracy、entropy、advantage、KL 和 grad norm 如何随难度变化；
- 高 grad norm 是否对应有效验证梯度对齐，还是样本间抵消。

### 4.2 训练设计

- 数据：先 GSM8K full train；
- 运行：3 seeds；
- 预算：1 epoch，并记录实际生成 token、有效 response token 和 optimizer token；
- checkpoint：至少保存训练进度约 `0%、1%、5%、10%、20%、40%、70%、100%`；
- 固定评测：训练前、每个 checkpoint、训练结束；
- 梯度分析：训练早期更密集，稳定后降低频率。

### 4.3 必需日志

逐 trajectory：

- `sample_id`、`trajectory_id`、source index、`mix_label`、`mix_onset`；
- reward、correctness、advantage；
- entropy mean/P10/P50/P90；
- old/new log-prob、KL、ratio、clip 状态；
- response token count、完整 output；
- 是否真正进入 actor update。

逐难度桶分析-only backward：

- task / entropy / KL / total loss；
- task / entropy / KL grad norm；
- per-sample / per-token norm；
- 与 full-batch gradient、validation gradient 的 cosine；
- pairwise difficulty-gradient cosine；
- gradient SNR。

### 4.4 代码接入点

1. `verl/utils/dataset/rl_dataset.py`
   - 保留 parquet 中的 difficulty 字段；
   - 生成稳定 `sample_id`，不依赖训练时随机 UUID。
2. `verl/trainer/ppo/ray_trainer.py`
   - advantage 计算后、过滤前后各写一份结构化信号；
   - rollout dump 增加 difficulty、identity、entropy、advantage、KL 和长度；
   - 固定 probe 评测支持逐样本落盘。
3. `verl/workers/actor/dp_actor.py`
   - 移植 RAGEN 的 `skip_optimizer_step + grad_component_analysis`；
   - 支持按 difficulty bucket 做 analysis-only backward；
   - 首轮只保存 bucket gradient metrics，候选步骤再保存随机投影梯度。
4. 已新增独立的 `xrl_analysis/` 包
   - Math 与后续 RAGEN 共用 schema、ID、JSONL/Parquet writer 和 artifact layout；
   - 实验聚合和画图逻辑在 EXP-004a 产生真实产物后按同一 schema 补充；
   - 避免在两个 vendored `verl` 中复制分析代码。

### 4.5 Gate M1

以下条件全部满足后进入 EXP-005：

- 3 个 seed 均能完整训练和读取 checkpoint；
- 每条 trajectory 可回连原始 prompt 和静态难度；
- pre-update/post-update/validation 数据数量一致或差异有明确过滤记录；
- bucket grad norm 在 analysis-only pass 前后不改变模型参数；
- 固定 probe 的逐样本结果和聚合结果可以相互复算；
- 没有只存在于 W&B/TensorBoard、无法离线复算的核心指标。

## 5. EXP-005：单难度子集、难度配比与课程因果实验

### 5.1 EXP-005a：单难度子集 RL

从 EXP-004 相同的底座 checkpoint 分叉，先执行 difficulty-isolated runs：

| 实验臂 | 训练数据 | 目的 |
|---|---|---|
| full-natural | 全量原始分布 | 自然混合基线，直接复用 EXP-004 |
| easy-only | 只含 easy/trivial 区域 | 放大已掌握样本的 entropy、格式和稳定作用 |
| frontier-only | 只含 frontier-hard/frontier-easy | 放大学习前沿样本的有效梯度 |
| hard-only | 只含 hard 区域 | 放大困难样本的探索、梯度冲突和高方差作用 |
| intractable-only | `c=0` | 短程诊断臂，检查无成功信号时是否只产生 entropy/KL 漂移 |
| trivial-only | 接近全对 | 短程诊断臂，检查饱和样本是否主要强化格式/长度模式 |

正式主比较为 easy-only、frontier-only、hard-only，每臂至少 3 seeds。极端两臂先跑短程，
出现稳定且非退化的信号后再扩展到完整预算。

为区分“难度效应”和“小数据集重复暴露效应”，每个 subset-only arm 必须配一个
`natural-size-matched` control：从全量分布抽取相同 unique prompt 数，并使用相同 exposure
次数、update 数和 token budget。主要比较为：

```text
subset-only - natural-size-matched
```

同时保留 `subset-only - full-natural` 作为效应放大展示。所有实验沿用 EXP-004 的固定 probe、
checkpoint 和逐难度分析，额外画出目标训练桶与非目标 probe 桶之间的迁移矩阵。

### 5.2 EXP-005b：难度混合与课程实验臂

每个实验臂都保留三大难度区域，避免数据覆盖范围完全不同；`intractable` 和 `trivial` 从相邻侧预算中单列抽样。

| 实验臂 | Easy 区域 | Frontier 区域 | Hard 区域 | 目的 |
|---|---:|---:|---:|---|
| natural | 原始分布 | 原始分布 | 原始分布 | 主基线 |
| easy-heavy | 60% | 30% | 10% | 检验已掌握样本的稳定/格式作用 |
| frontier-heavy | 20% | 60% | 20% | 检验最大可学习性假设 |
| hard-heavy | 10% | 30% | 60% | 检验困难样本的探索与梯度冲突 |
| adaptive-curriculum | 随 `pt` 动态调整 | 随 `pt` 动态调整 | 随 `pt` 动态调整 | 检验学习前沿移动 |

`frontier` 内部保持 hard/easy 两侧均衡。每个实验臂至少 3 seeds。

### 5.3 公平预算

必须共同对齐：

- optimizer update 数；
- 生成 prompt 数；
- 生成 token 数；
- 进入 loss 的有效 token 数；
- 每个 prompt 的 rollout 数。

当某个桶样本不足时允许有放回采样，但必须记录 `unique_sample_count`、重复率和每个样本的 exposure count。

subset-only 与 full-natural 的主要训练预算按 optimizer update、生成 token 和有效 token 对齐；
size-matched control 进一步对齐 unique prompt 数与 exposure 分布。两类比较必须分开报告。

### 5.4 Adaptive curriculum

每个 curriculum stage 在固定 probe 上估计 `pt`：

- 已经 `pt >= 0.8` 的样本降低权重；
- `0.2 < pt < 0.8` 的样本提高权重；
- `pt <= 0.2` 的样本保留探索配额，不能全部删除；
- 采样权重更新只发生在 stage 边界，避免每 step 的高噪声反馈。

### 5.5 主要结果

Primary：

- 固定测试集 performance AUC；
- 达到指定 performance 所需 optimizer token / generation token；
- 最终 accuracy/pass@k；
- 每个静态难度层的 `Delta p_i(t)`。

Secondary：

- entropy 和 KL 轨迹；
- gradient alignment/SNR；
- response length 和格式正确率；
- OOD benchmark 表现。

Subset amplification 另报告：

- `easy/frontier/hard-only` 相对各自 `natural-size-matched` control 的训练动态差值；
- 目标桶 → 其他难度 probe 桶的 accuracy/feature transfer matrix；
- 每个难度子集最先改变的 checkpoint、layer 和候选 SAE feature；
- feature change 对 exposure count 的敏感性。

统计以 prompt 为 cluster；报告 seed mean、spread 和 cluster bootstrap 95% CI。

### 5.6 Gate M2

以下条件满足后进入 EXP-006：

- easy-only、frontier-only、hard-only 及其 natural-size-matched controls 完成 3 seeds；
- 至少 natural、frontier-heavy、hard-heavy 三个混合实验臂完成 3 seeds；
- 找到至少一组可重复的优化动态差异，而不只是一条最终准确率差异；
- subset 差异在按 token budget、unique prompt 数和 exposure 对齐后仍存在；
- 已确定两条用于机制分析的主对比轨迹，优先选择差异最大且训练稳定的两臂；
- checkpoint 和固定 probe 产物完整。

## 6. EXP-006：SAE、J-Lens、样本归因与 one-sample RL

2026-09-07 的分析主线见 [不同难度的样本如何改变 RL 学习动态](2026-09-07-difficulty-conditioned-learning-dynamics.md)：
从难度实验出发，以 per-step decomposition 连接更新信号、跨题迁移、SAE 特征与样本干预。
顺序实施细则见 [SAE → influence → one-sample 设计](2026-09-07-sae-influence-one-sample-plan.md)。
该细则补充固定文本 target、共享字典质量、model-only checkpoint 的归因边界、Adam 一步校准、
one-prompt 分支与剂量定义；Gate M2/M3 仍按本文审核。以下为阶段概览，具体方法口径以细则为准。

### 6.1 EXP-006a：Checkpoint 选择与机制定位

从 EXP-005 的两条主对比轨迹选：

- `t0`：训练前；
- `tearly`：第一次出现稳定 performance 增长；
- `tfrontier`：最大量样本进入学习前沿；
- `tlate`：表现趋于稳定；
- `tfinal`：最终 checkpoint。

所有分数来自固定 probe，不依据单个 seed 的偶然峰值选择 checkpoint。

### 6.2 共享 SAE

在约 25%、50%、75% 深度的 `resid_post` 上各训练一个 SAE：

- 激活语料按 experiment arm、checkpoint、难度、correct/incorrect 均衡；
- 首轮使用标准或 BatchTopK SAE；
- 一个 layer 只训练一个共享字典；
- 字典冻结后编码所有 seed/checkpoint；
- reconstruction gate 不通过的 checkpoint 不进入 feature 结论。

候选 feature 排序：

```text
feature_score =
  difficulty_selectivity
  × temporal_stability
  × success/reward_effect_size
  × cross_seed_reproducibility
```

候选特征必须查看最大激活样本，并用 decoder ablation/steering 验证功能。

### 6.3 J-Lens

- 每个关键 checkpoint 使用相同 anchor corpus 拟合；
- 只选 SAE 候选 feature 所在层及少数控制层；
- 对数字/运算符/答案 token 计算 rank、logit margin 和 layer-of-first-readout；
- 同时报告 vanilla logit lens 作为方法对照；
- lens-quality gate 不通过时不解释具体词义。

### 6.4 Influence target

每个候选 feature `f` 至少定义一个可微 target：

```text
F_feature = mean_activation_f(fixed_probe)
F_selectivity = mean_activation_f(correct) - mean_activation_f(incorrect)
F_jlens = target_token_logit - logsumexp(control_token_logits)
```

归因顺序：

1. 保存并投影逐 trajectory RL gradient；
2. 计算 local gradient/concept attribution；
3. 聚合为 prompt-level score；
4. 对 top 候选做 RL-aware influence function；
5. 对少量 attention head/feature 做 EKFAC/MDA 验证。

### 6.5 EXP-006b：one-sample RL 放大实验

在 EXP-006a 完成共享 SAE/J-Lens 与 influence 排序后，对每个目标 feature 选择：

- 1 个 top-positive influence prompt；
- 1 个 top-negative influence prompt；
- 1 个同难度随机 prompt；
- 1 个相近 grad norm、低 influence prompt。

每条分支从同一个 `t_early` 或 feature emergence 前 checkpoint 开始，训练数据只保留该分支的
一个 prompt。每个 update 仍按正常 GRPO group size 重新随机生成 8 条 rollout，不重复缓存的
completion；优化器和 reward/verifier 与全量实验相同，只降低学习率并收紧 KL 保护。

采用 dose-response checkpoint：

```text
update = 0 / 1 / 4 / 16 / 64
```

每个 dose 测量：

- 该 prompt 自身的 reward、entropy、advantage 和 grad norm；
- 固定 probe 上目标 SAE feature 的 mean activation、firing rate 和 selectivity；
- 对应 J-Lens target logit margin；
- 同层 negative-control features；
- 固定 probe accuracy、全局 KL、response collapse 和灾难性遗忘。

每个条件至少 3 seeds。首轮可以每类只跑 1 个 prompt 做机制 smoke；正式结论应在至少 3 个
独立 top-positive prompt 上复现。若 feature 只在训练 prompt 上增强，而固定 probe 不变或整体
KL/退化同步爆炸，则记为 memorization/overfit，不记为“锁定了特征来源”。

### 6.6 组级干预实验

对每个最终结论特征，比较：

- top-positive prompt；
- top-negative prompt；
- 同难度随机 prompt；
- 相同 grad norm、低 influence prompt。

从同一 checkpoint 执行短程 remove / duplicate / replay，至少 3 seeds。主要检查目标 feature 变化，任务表现为共同结果；另选无关 feature 作 negative control。

one-sample RL 用于高信噪比锁定局部样本—特征联系；remove/duplicate/replay 用于验证这种联系
能否扩展到真实训练分布。两者不能互相替代。

### 6.7 Gate M3

Math 系列完成、可以启动 RAGEN 的条件：

- 至少一个共享 SAE feature 在 3 seeds 上表现出一致的形成动态；
- 该 feature 通过 ablation/steering 中至少一种功能验证；
- 至少一种 attribution 方法能稳定区分 top 与 random 对照；
- top-positive one-sample RL 相对三类 matched controls 呈现可重复的 feature dose-response；
- one-sample feature 变化能迁移到固定 probe，且不是由全局 KL 爆炸或模式坍缩解释；
- remove/duplicate/replay 的 feature 变化方向与 attribution 预测一致；
- 清楚标注哪些结果是 association、local attribution 或 causal intervention；
- 统一分析代码和 schema 足以被 RAGEN 复用。

## 7. 推荐的首个实际 run

第一条正式 run 应为：

```text
EXP-004a
dataset = GSM8K full train
model = Qwen2.5-Math-1.5B
algorithm = GRPO
arm = natural
seed = 第一个固定 seed
purpose = 验证稳定 ID、逐 trajectory 指标、固定 probe、difficulty gradient reporter
```

它是 instrumentation smoke，不用于发表难度结论。通过后再补齐另外两个 seed，并进入 EXP-004 baseline。

## 8. 预期产物与回填模板

每个 run 在本文追加：

```text
### EXP-00Xa / run-name
- 状态：planned/running/completed/failed
- commit：
- 数据 fingerprint：
- 模型 fingerprint：
- 配置：
- seed：
- 预算：prompts / generated tokens / optimizer tokens / updates
- 日志：
- checkpoint：
- analysis artifacts：
- 核心指标：
- 异常与修复：
- 结论边界：
```

---

## EXP-004a 运行记录

> 口径审计（执行前已明确并记账）：GRPO natural 全量 GSM8K；**reward method = flexible**（`reward_model.method=flexible`）。
> 依据：默认选择入口 `train_scripts/qwen2.5math1.5b_gsm8k.sh`（`main_selection2`）即用 flexible 打分；strict `####` 下
> base Qwen2.5-Math-1.5B 首 batch 0/512 命中、advantage/梯度全 0（历史 `logs/grpo/curriculum_gsm8k_*.log` 也以 0 起步），
> flexible 首 batch 22/512（≈4.3%）命中、step-0 验证 pass@1≈0.633，从 step 1 起有非零分桶梯度。**该口径与历史 strict run 不可直接对比，已记账。**
>
> 相关配置改动（commit `64bdca6^` 后新增）：
> - `verl/trainer/config/ppo_trainer.yaml`：`reward_model.method: strict`（默认，历史兼容）；
> - `verl/trainer/ppo/reward.py`：`load_reward_manager` 把 `method` 通过 `partial(default_compute_score, method=...)` 传入 train/val 两个 reward 点；
> - `xrl_analysis/artifacts.py`：`DIFFICULTY_FIELDS` 加入 `difficulty_layer`（此后 rollout dump 携带 5 层标签）。
>
> 数据 prep（`scripts/prep_exp004a.py`，产物 `/mnt/.../dataset/gsm8k/EXP-004a/`）：
> `train.parquet` = `mix_difficulty.parquet`(7,473)× `difficulty_layer` 5 层；`val_subset.parquet` = 官方 test 前 128 行（轻量 held-out，**非固定 probe**，probe 已 defer）；`_data_manifest.json` 记录各层计数。

### EXP-004a / smoke（instrumentation smoke，seed=42，flexible）

```text
- 状态：completed（8/8 完跑，exit 0；离线核验通过。补充核对：step-8 train rollout score 0:251 / 1:261（命中 51%），
  non-zero advantage 87.5%；validation pass@1 0.633→0.664→0.66 波动，entropy 0.274→0.201 收敛；分桶梯度每步 all+4~5 桶非零且互异，
  intractable 在样本≥8 的 step 出现（step1=1.223 少样本高方差）、不足 8 的 step 正确 skipped；ckpt global_step_{2,4,6,8} 全部可读）
- commit：工作树（未提交）+ 基线 64bdca6
- 数据 fingerprint：/mnt/.../dataset/gsm8k/EXP-004a/_data_manifest.json（train 7,473 / val 128）
- 模型 fingerprint：Qwen2.5-Math-1.5B（/mnt/.../models/），tokenizer chat_template 注入 "\boxed{}" system 提示，与数据侧 "####" 指令并存
- 配置：train_scripts/qwen2.5_math_1.5b_gsm8k_exp004a_smoke.sh；GRPO / gsm8k / base 1.5B；reward_model.method=flexible；
  train_batch_size=64 / rollout.n=8 / mini=32 / micro=4 / lr=3e-6 cosine / KL loss 0.001 low_var；total_training_steps=8；
  save_freq=2 / test_freq=2 / xrl_analysis.gradient.every=1（bucket_field=difficulty_layer, buckets=[intractable,hard,frontier-hard,frontier-easy,easy]）
- seed：42（data.seed 新增键，dataloader RandomSampler）
- 预算：8 optimizer steps ≈ 512/step × 8；generated tokens ≈ 355k/step；有效 response tokens ≈ 304k/step；update 数 = 8
- 日志：logs/grpo/exp004a_smoke_gsm8k_Qwen2.5-Math-1.5B_seed42.log
- checkpoint：/mnt/.../ckpt/XRL/EXP-004a/grpo_natural_gsm8k_Qwen2.5-Math-1.5B_seed42/global_step_{2,4,6,8}/（step 2 已验可读）
- analysis artifacts：/mnt/.../ckpt/XRL/EXP-004a/analysis_artifacts/{rollouts/{train,validation}/*.jsonl, gradients/step=*/bucket_metrics.jsonl}
- 核心指标（step 1 观测）：actor/pg_loss=0.121、actor/grad_norm=0.230、critic/rewards/mean=0.375；分桶 grad_norm/total=all:0.196 intractable:1.223 hard:0.171 frontier-hard:0.255 frontier-easy:0.381 easy:0.441；初始验证 pass@1=0.633 → step1=0.664
- 异常与修复：
  1) `data.seed=42` 不在 ppo_trainer.yaml `data` struct → 改 `+data.seed=`（hydra 强制新增）；
  2) strict 奖励全 0（0/512 命中）→ 与用户确认后改 `reward_model.method=flexible`（对齐默认选择脚本口径）并显式记账；
  3) 首版 pyarrow 直写本机新目录 OSSFS 报 errno5 → prep 脚本改 staging+copyfile；
  4) dump 缺失 difficulty_layer → `DIFFICULTY_FIELDS` 增加该列（自 full run 起生效）。
- 结论边界：instrumentation smoke，不发表难度结论；早期 strict 版 8-step 产物已作废清理；probe 未包含。
```

### EXP-004a / full（natural seed-1 baseline，seed=42，flexible）— 已完成；难度动态离线分析脚本与报告

```text
- 离线分析工具：scripts/exp004_dynamics_report.py（读 rollouts/train + gradients + validation dump，按 difficulty_layer 聚合每步指标，跨 seed 做 bootstrap CI，输出自包含 HTML）
- seed-1 报告（1 seed）：/mnt/.../ckpt/XRL/EXP-004a/reports/difficulty_dynamics_seed42.html
  （2026-08-31 重生成：新增 §8 标签质量诊断——official vs 归一化重打分 acc、格式陷阱分层×分阶段表、
  intractable 组级翻转时间线与逐 prompt 明细；§5 onset 表补「出现步数/最大单步 acc」）
- seed-1 关键动态：train acc by layer onset（smoothed acc≥0.5 且持续 5 步）→ easy 步1 / frontier-easy 6 / frontier-hard 17 / hard 32 / intractable 无持续 onset；最终 train acc easy 0.970 / frontier-easy 0.942 / frontier-hard 0.729 / hard 0.542 / intractable 0.000
    - ~~intractable（c=0）全程无有效 reward 信号~~ → **更正（2026-08-31，见下方「更正：intractable 翻转与格式陷阱」）**：
      该判断误读了稀疏层「最后出现步 acc=0」为全程无信号。实际上 63 个 intractable 题全部出现过，
      29/63（official）/ 37/63（重打分）曾得分；Plan §2「极端样本不并入主层」的处理仍成立，
      但理由从「无信号」改为「标签被格式陷阱污染、信号稀疏且噪声大」
- 3-seed 聚合报告：/mnt/.../ckpt/XRL/EXP-004a/reports/difficulty_dynamics_3seeds.html（seed 42/43/44 完成后生成）
- 状态：completed（116/116 步，wall 1:26:13，exit 0；自 smoke step-8 ckpt 续跑成功，读回验证通过）
- 配置：train_scripts/qwen2.5_math_1.5b_gsm8k_exp004a.sh；同 smoke，total_epochs=1（自动 116 步）；save_freq=10 / test_freq=10 / gradient.every=10
- 预算：116 optimizer steps；generated tokens / 有效 response tokens 全程落盘
- 日志：logs/grpo/exp004a_natural_gsm8k_Qwen2.5-Math-1.5B_seed42.log
- checkpoint：/mnt/.../EXP-004a/grpo_natural_gsm8k_Qwen2.5-Math-1.5B_seed42/global_step_{10,20,...,110,116}/（≈8.6% 粒度，覆盖 0/9/17/26/34/43/52/60/69/78/87/95/100%）。
  权重为 FSDP 分片 `actor/model_world_size_8_rank_*.pt` + optim/extra_state + `actor/huggingface/`(仅 config+tokenizer 元数据)；
  直接 HF 加载需先 FSDP→merge（run 已通过 step-8 ckpt 续跑证明 FSDP 读回路径可用）
- analysis artifacts：rollouts/train 116 个 step dump（含 difficulty_layer）、rollouts/validation 17 个、gradients/step={11,21,...,111} 11 次分桶分析
- 核心指标（final）：val greedy pass@1 = 0.664 → 0.891；训练 critic/rewards/mean 0.90；actor/entropy 0.177；response_length/mean 230；
  分桶 grad_norm/total（step 111）：all/hard/frontier-hard/frontier-easy/easy/intractable 见 bucket_metrics.jsonl
- 异常与修复：首起 full（step 9-10）被误 kill（清理残留进程时命中关键词）→ 已重起续跑，无参数影响
- 结论边界：natural baseline（flexible reward 口径）；为 EXP-005a easy/frontier/hard-only 与 natural-size-matched controls 提供 full-natural 对比；不发表难度结论。

#### 更正：intractable 翻转与格式陷阱（2026-08-31，离线诊断 run）

上面「intractable 全程无有效 reward 信号」系误读（稀疏层最后出现步 acc=0 ≠ 全程无信号），实际观测与机制：

1. **现象**：63 个 `c=0/1024` intractable 题在 116 步训练中全部出现过（每题约 1 次 ×8 rollout）；
   29/63（46%）曾取得 official score=1（单组 acc 最高 1.0，如 step 88、103），归一化重打分后 37/63（59%）。
   抽查 Ray/idx=5000、Rachel/idx=5147、Zach/idx=2317 等翻转输出：逐步推理与 \boxed{} 答案均真实正确，
   排除 reward hacking。
2. **机制（三层叠加）**：
   - ① 标签噪声（主因）：EXP-001b 分桶与 EXP-004a 训练共用 flexible scorer（`gsm8k.py`：取输出**最后一个数字**
     与 GT **字符串相等**）。base policy 对金额/度量题习惯输出 `\boxed{17.00}`、`$18.00`、`15,400`、`5.` 等
     带格式正确答案，字符串不等 → 判 0，`c=0` 不代表不可解（step-1 实例 idx=5127：8 条 rollout 中
     1 条 `\boxed{17}` 计 1、3 条 `\boxed{17.00}`/`\boxed{17.0}` 数值正确但计 0、4 条真实错误）。
   - ② 采样不对称（放大器）：selection 用 `T=0.7/top-k=20/top-p=0.8` 截断采样（`select_samples.sh`），
     训练用 `T=1.0/top-k=-1/top-p=1` 全采样（ppo_trainer.yaml 默认）。截断可把「裸整数答案」次模态的
     token 路径直接截零，把 selection 侧 flexible 成功率从 ~10% 压到字面 0；训练侧全采样保留该路径，
     部分伪 intractable 题在 step 1 即得分。
   - ③ RL 格式塑形 + 能力提升（时间维度）：reward 奖励裸整数/`\boxed{N}` 格式，晚期各层格式陷阱率趋 0
     （唯独 intractable 残留 7-10%——极少拿 reward，格式未被塑形，陷阱自我维持）；val pass@1 0.633→0.891。
     越晚被采到的伪 intractable 题得分率越高，翻转自 step 36 起频现（单组 acc 最高 1.0）。
3. **口径确认（strict 已排除）**：`main_selection2`（05c1306）与 `main_selection3`（1aa9f66 新文件，
   继承 selection2 管线）打分均 `method="flexible"`；reward_score 自 init commit 未变。经验判别：
   base policy（训练 step 1–8，4,096 条 rollout）按 strict 重打分命中 **0/4096**（从不写 `#### N`），
   若 EXP-001b 用 strict 则全量 7,473 题 c=0，与 `mix_summary.json` 实测分布（intractable 0.84%、
   easy 侧 77%）矛盾。另排除 batch 级故障：含 intractable 的 36 个 batch 的同批其他题 mean c=713.6
   与全局 721.0 无差异。
4. **量级（seed-1 重打分）**：score-0 输出中数值正确但被格式吞掉的比例——intractable 28%（early）/35%（mid）/10%（late），
   hard 16%/9%/1%，frontier/easy ≤5%。晚期各层趋 0，唯独 intractable 残留——这些题极少拿 reward，
   格式行为未被塑形，陷阱自我维持。诊断代码：`scripts/exp004_dynamics_report.py --train-parquet ...`（报告 §8）。
5. **对主线的影响**：
   - mix@k 标签≠纯静态难度：`intractable` 桶混有约一半「格式陷阱伪难样本」，`hard` 桶早期也含 ~16% 格式吞没。
     EXP-005 各 subset-only 臂的解释须扣除该噪声；后续分桶建议在 scorer 侧做数值归一化（去 .00/千分位/句点）后再计 c。
   - 「intractable-only 短程诊断臂」（Plan §5.1）预期观测需修正：该臂并非「无成功信号」，
     而是「标签噪声 + 稀疏信号」混合，设计时应先重打分清洗。
   - EXP-001b 的 c 计数未落盘逐 rollout 输出，无法回溯重打分；本诊断基于训练侧 dump 的下界估计。
```

### EXP-004a / full（natural seed-2 baseline，seed=43，flexible）— 已完成

```text
- 状态：completed（116/116 步；先跑 51 步后节点级外部终止，step-50 ckpt 完整，resume_mode=auto 续跑 50→116 完成）
- 配置：SEED=43 bash train_scripts/qwen2.5_math_1.5b_gsm8k_exp004a.sh（同 seed-1）；产物根 EXP-004a/seeds/seed43/analysis_artifacts
- 日志：logs/grpo/exp004a_natural_gsm8k_Qwen2.5-Math-1.5B_seed43.log
- checkpoint：/mnt/.../EXP-004a/grpo_natural_gsm8k_Qwen2.5-Math-1.5B_seed43/global_step_{10,20,...,116}（≈8.6% 粒度）
- 核心指标（final）：val greedy pass@1 ≈ 0.859（0.633 起步）
- 异常与修复：step ~51 处进程被外部终止（无 Python 错误、系统内存充足、同配置 seed-42/44 正常）→ 节点不稳定；step-50 ckpt 无缝续跑
- 结论边界：natural baseline（flexible 口径）；seed-2 弹。
```

### EXP-004a / full（natural seed-3 baseline，seed=44，flexible）— 已完成

```text
- 状态：completed（116/116 步；train dump 116 个、global_step_116 checkpoint 均在位，2026-08-31 读回核实）
- 配置：SEED=44 bash train_scripts/qwen2.5_math_1.5b_gsm8k_exp004a.sh；产物根 EXP-004a/seeds/seed44/analysis_artifacts
- 日志：logs/grpo/exp004a_natural_gsm8k_Qwen2.5-Math-1.5B_seed44.log
- 核心指标（final）：val greedy pass@1 = 0.633 → 0.828（128 题子集）
- 结论边界：natural baseline（flexible 口径）；seed-3 弹。
- 三 seed 汇总（final val pass@1）：seed42 0.891 / seed43 0.859 / seed44 0.828（起点均 0.633）。
```

### EXP-004b / full（reward 口径 A/B：strict，seeds 42/43/44）— 已完成

- 类型：ab（受控对比臂；相对 EXP-004a 唯一变量是 reward/val scorer 口径 flexible → strict）
- 目标：检验「strict 口径下 GRPO 能否自举 #### N 格式」——用户假设：模型可以学到正确格式；
  反方先验：base policy strict 命中 0/4096（EXP-004a step 1-8 重打分），reward 恒 0 时
  advantage 全 0、仅剩 KL 项，训练可能停滞。两种结局都有信息量。
- 口径声明（按评测口径纪律）：reward_model.method=strict 同时作用于训练 reward_fn 与
  val_reward_fn（main_ppo 同一 config 派生）；难度标签 difficulty_layer 仍为 EXP-001b
  flexible 口径产物，本臂不重定义难度轴，分桶梯度指标按「flexible 定义桶 × strict reward」解读。
- 配置：train_scripts/qwen2.5_math_1.5b_gsm8k_exp004b.sh；除 reward_model.method=strict 外
  与 EXP-004a 逐项一致（同数据 train/val parquet、同优化器/KL/batch/rollout 配置、同 instrumentation；
  save_freq=10 / test_freq=10 / gradient.every=10）
- 命令：SEED={42,43,44} bash train_scripts/qwen2.5_math_1.5b_gsm8k_exp004b.sh（三 seed 串行）
- 产物根：/mnt/.../ckpt/XRL/EXP-004b/{grpo_strict_gsm8k_Qwen2.5-Math-1.5B_seed*, seeds/seed*/analysis_artifacts}
  （注意：与 EXP-004a 不同，本臂 seed42 产物也在 `seeds/seed42/` 下，无 legacy 根）
- 3-seed 报告：/mnt/.../EXP-004b/reports/difficulty_dynamics_strict_3seeds_interactive.html（2026-09-01 生成）

#### EXP-004b / seed42

```text
- 状态：completed（116/116 步，wall 1:36:20；日志无异常，final ckpt 落盘正常）
- 数据 fingerprint：同 EXP-004a（/mnt/.../dataset/gsm8k/EXP-004a/_data_manifest.json，train 7,473 / val 128）
- 日志：logs/grpo/exp004b_strict_gsm8k_Qwen2.5-Math-1.5B_seed42.log
- checkpoint：/mnt/.../EXP-004b/grpo_strict_gsm8k_Qwen2.5-Math-1.5B_seed42/global_step_{10,20,...,110,116}
- analysis artifacts：/mnt/.../EXP-004b/seeds/seed42/analysis_artifacts（train dump 116 / val dump 13 / 分桶梯度 12 次）
- 核心指标：train score 首次非零 step 9（step 1-8 全 0）；val strict pass@1（step 0→116，test_freq=10）：
  0 / 0 / 0 / 0 / 0.109 / 0.766 / 0.805 / 0.812 / 0.805 / 0.828 / 0.820 / 0.820 / 0.820
```

#### EXP-004b / seed43

```text
- 状态：completed（116/116 步，wall 1:28:31；日志无异常）
- 日志：logs/grpo/strict_gsm8k_Qwen2.5-Math-1.5B_seed43.log（命名缺 exp004b_ 前缀，同一脚本产物）
- checkpoint：/mnt/.../EXP-004b/grpo_strict_gsm8k_Qwen2.5-Math-1.5B_seed43/global_step_{10,20,...,110,116}
- analysis artifacts：/mnt/.../EXP-004b/seeds/seed43/analysis_artifacts（116 / 13 / 12）
- 核心指标：train score step 1 即非零（0.002≈1/512，稀疏单发）；val strict pass@1：
  0 / 0 / 0.031 / 0.383 / 0.797 / 0.828 / 0.820 / 0.852 / 0.844 / 0.852 / 0.867 / 0.852 / 0.867
```

#### EXP-004b / seed44

```text
- 状态：completed（116/116 步，wall 1:51:54；日志无异常）
- 日志：logs/grpo/strict_gsm8k_Qwen2.5-Math-1.5B_seed44.log（命名缺 exp004b_ 前缀，同一脚本产物）
- checkpoint：/mnt/.../EXP-004b/grpo_strict_gsm8k_Qwen2.5-Math-1.5B_seed44/global_step_{10,20,...,110,116}
- analysis artifacts：/mnt/.../EXP-004b/seeds/seed44/analysis_artifacts（116 / 13 / 12）
- 核心指标：train score step 1 即非零（0.002≈1/512）；val strict pass@1：
  0 / 0.023 / 0.117 / 0.258 / 0.359 / 0.648 / 0.828 / 0.820 / 0.836 / 0.859 / 0.859 / 0.859 / 0.859
```

#### EXP-004b 决策点结论（2026-09-01）

- **用户假设成立：strict 口径下 GRPO 可以自举 `#### N` 格式。** 三 seed val strict pass@1
  均从 0.000 爬升至 0.820 / 0.867 / 0.859，无停滞、无格式坍缩（final actor/entropy 0.166-0.226，
  与 EXP-004a 的 0.177 同量级；final response_length/mean 159/180/330）。
  ⚠️ 口径告诫：本臂 val 为 strict 打分，EXP-004a final 0.891/0.859/0.828 为 flexible 打分，
  两组数字不具可比性；公平跨臂对比需离线互换口径重打分（列为下一步候选诊断 run）。
- 反方先验（reward 恒 0 → advantage 全 0 → 停滞）被证伪：冷启动并非严格全零——seed43/44 在
  step 1 即有稀疏命中（≈1/512），seed42 到 step 9 首次非零（与 EXP-004a 诊断的 0/4096 一致，
  差异来自不同 seed 的数据顺序）；稀疏非零 advantage 足以启动格式学习，随后 reward 对
  `####` 格式的正反馈自我强化，val pass@1 在 step 40-60 间快速爬升。
- 分层 onset 对照（smoothed acc ≥ 0.5 且持续 5 步，同 EXP-004a 口径；按 seed42/43/44 序）：
  easy 48/32/41、frontier-easy 49/34/46、frontier-hard 53/34/49、hard 69/40/68，
  intractable 三 seed 均无持续 onset。与 EXP-004a seed-42（easy 1 / frontier-easy 6 /
  frontier-hard 17 / hard 32）相比顺序不变，但整体后移约 30-45 步——前 ~30 步被格式学习占据，
  格式站稳后难度梯度才显现；intractable 在 strict 下没有自举种子（base 期命中率 ≈0）。
- 结论边界：本臂为口径对比，不进 Gate；难度轴仍是 EXP-001b flexible 标签。
- **遗留决策项**：是否以 strict（或先做数值归一化的 flexible）重开难度分桶——strict 可自举意味着
  格式轴可在训练中分离，但 EXP-001b flexible 标签的格式陷阱噪声（见 EXP-004a 更正）仍在；
  需在 EXP-005 子集边界冻结前决策。

### EXP-004 / strict 口径 natural 基线复跑（seed42，当前入口脚本，2026-09-01 启动 → 09-02 完成）

```text
- 状态：completed（116/116 步，wall 4:56:59，exit 0；日志无异常，final ckpt 落盘正常）
- 类型：baseline（strict 口径复跑；当前入口脚本的自然基线）
- 目的：以 strict 口径重跑 GSM8K natural 基线并带完整 instrumentation，产出
  分桶梯度 / 固定 probe 的严格口径基线；EXP-004b 旧臂仍只作口径 A/B 对比、不进 Gate
- 命令：SEED=42 bash train_scripts/qwen2.5_math_1.5b_gsm8k.sh
- 口径：reward_model.method=strict（ppo_trainer.yaml 默认，脚本未显式覆写）；
  data.val_files=/ossfs/workspace/XRL/datasets/gsm8k/test.parquet（完整 test，fixed eval）
- 配置：total_epochs=1（116 步）、train_batch_size=64、rollout.n=8、lr=3e-6 cosine、
  save_freq=1 + actor_rollout_ref.actor.checkpoint.save_contents=['model','extra']、
  test_freq=10、probe.files=$M/.../dataset/gsm8k/EXP-005/probe.parquet (n=32, every=10)、
  xrl_analysis.gradient.bucket_field=difficulty_layer (buckets=5, every=10)
- 产物根：/mnt/.../ckpt/XRL/gsm8k/natural/seeds/seed42/checkpoints
  （global_step_{1..116} 逐步 + global_step_116 actor 8 rank + huggingface）；
  /mnt/.../ckpt/XRL/EXP-004/seeds/seed42/analysis_artifacts
  （train dump 116 / val dump 13 / probe 13 / 分桶梯度 12 次）
- 日志：logs/grpo/natural_gsm8k_Qwen2.5-Math-1.5B_seed42.log
- 核心指标——val strict pass@1（完整 test，test_freq=10，step 0→116）：
  0.000(0) / 0.000(10) / 0.000(20) / 0.000(30) / 0.483(40) / 0.764(50) /
  0.825(60) / 0.835(70) / 0.845(80) / 0.845(90) / 0.848(100) / 0.857(110) / 0.845(116)
  —— 与 EXP-004b seed42 同规律：step 1–30 全 0 冷启动 → step 40–60 快速自举 → 平台回调
- probe 分层 acc（all/easy/frontier-easy/frontier-hard/hard/intractable，step 116）：
  0.806 / 0.960 / 0.860 / 0.748 / 0.566 / 0.330（难度梯度在全量 strict 基线正式出现，
  且各层单调递减，与 flexible 基线分层一致）
- 训练侧：train critic/score 首次非零 step 30（0.004，稀疏单发，此前全 0）；final 0.846，
  actor/entropy 0.246、response_length/mean ~500、perf/throughput ~41 tok/s
- 口径结论：strict 可自举在「全量 natural + 完整 test fixed eval + probe+梯度 instrumentation」
  这条正式基线上复现；与 EXP-004b（旧入口、128 题 val）数值不可直接跨口径对比，已分开记账
- 说明：早期旧版入口（flexible 口径）的同名 partial run（到 step 12，SIGTERM 中断）
  已归档为 env 侧 seeds/seed42.flexible-old 与 seed42.flexible-old.log，避免口径混用
```

### Gate M1 审计（2026-09-01，对 EXP-004a 三 seed + EXP-004b 三 seed 产物逐项核验）

| # | 条件（§4.5） | 结果 | 证据 |
|---|---|---|---|
| 1 | 3 seed 完整训练、ckpt 可读取 | ✅ 通过 | 三 seed 各 116/116 步 exit 0；seed42 共 16 个 global_step（含 smoke 2/4/6/8）、seed43/44 各 12 个（10..116）；`global_step_116/actor/model_world_size_8_rank_0.pt` torch.load 可读（339 keys）；seed43 step-50 ckpt 曾无缝续跑 50→116 |
| 2 | 每条 trajectory 可回连原始 prompt 与静态难度 | ✅ 通过 | 离线按 `make_sample_id(data_source, extra_info.index, prompt=list-of-messages)` 重算，seed44 step-4 train dump 64/64 个 prompt 组精确匹配；经 `index` join train.parquet 难度字段逐一一致。已知边界：seed42 smoke 步 1-8 dump 无 `difficulty_layer`（smoke 记录已记账），full 步 9-116 已 512/512 补齐 |
| 3 | pre-update/post-update/validation 数量一致或有明确过滤记录 | ✅ 通过 | 三 seed × 116 步 train dump 全部恰好 512 行（64 prompt × 8 rollout），无静默过滤；val dump 全部 128 行（seed42 17 个含 smoke test_freq=2 的 2/4/6/8，其余 13 个） |
| 4 | bucket grad norm analysis-only pass 不改模型参数 | ✅ 通过（代码强制 + 行为一致） | `dp_actor.py`：`grad_component_analysis` 在非 `skip_optimizer_step=True` 时直接 raise；`skip_step=True` 路径跳过 `optimizer.step()`，仅计算 clip 后 grad norm；分桶分析步（1,11,...,111）前后训练曲线连续无跳变 |
| 5 | 固定 probe 逐样本结果与聚合结果可互算 | ✅ 通过（2026-09-01 probe smoke 关闭 defer 项） | 固定 probe 已实现：`trainer.probe.*`（ppo_trainer.yaml）+ `_run_probe`（ray_trainer.py，step0/save点/末步触发）+ vLLM per-request seed（`probe_seed = base + group×n + rollout_index`，跨 ckpt 逐请求一致）。smoke 验证（见下方「EXP-005 / probe smoke」）：同一权重两次独立 run 的 probe 输出 3072/3072 逐字节一致；dump 逐样本重算分层 acc 与训练日志打印一致（如 step8 easy 0.720/0.7202）；`ground_truth` 回连 3072/3072 |
| 6 | 核心指标均可离线复算，不只存在于 W&B/TB | ✅ 通过 | val pass@1、分层 acc/onset、分桶梯度全部由落盘 JSONL 复算（本审计 #2/#3/#5 即复算过程）；两份 3-seed HTML 报告均由 `scripts/exp004_dynamics_report.py` 离线生成 |

**审计结论：Gate M1 六条件中 5 项通过、probe 项已于 2026-09-01 smoke 后关闭（见下）。** 进入 EXP-005 前剩余硬前置：
② 分桶口径决策（已定：归一化 flexible，见 EXP-004b 遗留决策项；重打分待执行）；
③ EXP-005 数据清单（easy/frontier/hard-only 子集 + natural-size-matched controls + curriculum_1）冻结，
   且各臂训练数据须剔除 `probe_exclude_index.json`（1,343 题，Plan §3）。

### EXP-005 / probe smoke（固定 probe instrumentation smoke，2026-09-01）

```text
- 状态：completed（RUN_ID=a/b 各 8/8 步，exit 0；确定性核验通过）
- 目的：验证固定 probe 机制（Gate M1 #5 的 defer 项），不发表训练结论
- commit：工作树（未提交）+ 基线 64bdca6；新增 trainer.probe 配置（ppo_trainer.yaml）、
  ray_trainer._run_probe、vllm_rollout_spmd per-request seed、scripts/prep_exp005_probe.py
- 数据：probe_smoke/probe.parquet = 5 层 × 16 + natural 16 = 96 prompt（选择 seed 7，
  与正式 1,343 题 probe 集同机制、小规模）；train 仍 EXP-004a train.parquet
- 配置：train_scripts/qwen2.5_math_1.5b_gsm8k_exp005_probe_smoke.sh；probe.n=32、
  probe.seed=1234、probe.temperature=1.0（对齐训练 rollout 分布）、probe.every=4
- 产物：/mnt/.../ckpt/XRL/EXP-005-probe-smoke-{a,b}/analysis_artifacts/rollouts/probe/{0,4,8}.jsonl
  （各 96×32=3,072 行，含 sample_id/trajectory_id/probe_seed/difficulty_layer/score/entropy/全文 output）
- 核心验证：
  1) 确定性：同一 base 权重下 run a/b 的 step-0 probe 输出 3,072/3,072 逐字节一致（score 亦全同）；
     step-4（各自独立训练 4 步后权重有漂移）0/3,072 一致 —— 证明 step-0 的一致性来自 seed 确定性而非常数化；
  2) seed 结构：dump 内 probe_seed = 1234 + group×32 + rollout_index，3,072 个 seed 全唯一；
  3) 互算：dump 逐样本重算分层 acc 与训练日志一致（step8 easy 0.7202 vs 0.720 等）；ground_truth 回连 3,072/3,072；
  4) 无干扰：probe 为 read-only pass（generate+reward+logp），timing_s/probe≈69s/次（96×32）；
     训练步指标与同配置历史 smoke 同量级
- 成本标尺：probe 每次约 69s（96 prompt）；正式 probe 集 1,343 prompt × 32 ≈ 43k rollout，
  估算每次 ~15-20 min，正式臂建议 probe.every=8~16（每步 ckpt 下任意步可离线补测）
- 结论边界：probe 机制成立，Gate M1 #5 关闭；smoke 用 96 小子集，正式 probe 集（1,343）未参与训练排除的
  影响在 EXP-005 数据清单冻结时处理
```

---

## EXP-005-math 分支（2026-09-04，定向改动记录）

> 状态：数据 prep 完成，训练未启动
> 决策：**不重采样、不归一化重新分桶（选 A）**。MATH 难度标签 = EXP-002 产物
> （7,500×1024，`DigitalLearningGmbH/MATH-lighteval`，`default_compute_score` math 分支走
> `math_verify` 符号打分、box 感知），实体完整核实过 `mix_summary.json`：total 7,500 /
> num_rollouts 1024。GSM8K 分支本轮不做任何修改。

### 数据产物（`/mnt/.../dataset/math/EXP-005/`，2026-09-04）

- `probe.parquet` + `probe_exclude_index.json` + `_probe_manifest.json`：固定 probe **1,455 题**
  （intractable 175 + hard/frontier-hard/frontier-easy/easy 各 256 + natural 256，seed 20250901），
  与训练数据同 schema（含 `difficulty_layer`），由 `scripts/prep_exp005_probe.py --src <math EXP-004 train>` 产出。
- `_data_manifest.json` + 各臂 `train.parquet`：由 `scripts/prep_exp005.py` 冻结
  （source = MATH EXP-004 train.parquet，probe 全臂剔除，seed 20250903）：
  | 臂 | unique | batch/update | eff_epochs / exposure |
  |---|---|---|---|
  | natural / curriculum_1 | 6,045 | 64×116 | 1.23 |
  | easy_only (+ matched) | 3,751 | 64×116 | 1.98 |
  | frontier_only (+ matched) | 1,634 | 64×116 | 4.54 |
  | hard_only (+ matched) | 660 | 64×116 | 11.25 |
  intractable-only / trivial-only 臂为空（intractable 175 题全部在 probe 内；trivial ⊂ easy），已标注。

### 训练脚本

- `train_scripts/qwen2.5_math_1.5b_math_exp005a.sh`：`ARM=<arm> SEED=<seed>`；
  GRPO / strict reward（ppo_trainer.yaml 默认）/ base Qwen2.5-Math-1.5B；`train_batch_size=64`
  （用户指定）+ `trainer.total_training_steps=116`（与 GSM8K EXP-004/EXP-005 同 update 数，跨系列可比）；
  rollout.n=8、lr=3e-6 cosine、KL 0.001 low_var；seed42 `save_freq=1`（逐步 ckpt）、其余每 10 步；
  `test_freq=10`、val = 5 个 MATH 官方 test（迁移后路径 `ckpt/XRL/datasets/{math500,aime2024,amc,minervamath,olympiadbench}/`）；
  probe 指向 1,455 题正式 probe（n=32、seed=1234、every=16）；分桶梯度 `difficulty_layer` every=10。
  hydra 配置已用 `--cfg job` 校验（batch 64 / 116 / probe / val 5 集解析正确）。

### 基础设施注意（2026-09-03 挂点根因，已规避）

1. Alluxio-FUSE `/mnt` 上 **pyarrow 直写报 errno 5**、**copyfile 直写可能留 0 字节**，只有
   rename 才提交字节 → `main_selection3.safe_to_parquet` / `prep_exp00{4a,5}.write_parquet`
   统一改 local staging + copyfile + `os.replace`（GPU smoke 验证过全产线在 /mnt 跑通）。
2. **TB 不允许落 `/mnt`**（高频小 append flush 报 errno5，09-03 seed42 崩两次）→ 训练脚本
   `TENSORBOARD_DIR` 落本地 `/home/admin/logs/XRL/tensorboard/...`。
3. hydra run.dir 显式落 `/mnt`（repo `/ossfs` 配额满，默认 `./outputs` 会 EDQUOT）。
4. `/ossfs` NAS 配额仍近满（可用 0~7M 抖动），repo 内写文件会偶发 EDQUOT；训练产物全落 /mnt。

（完成 run 后按 §8 模板回填 commit/配置/数据 fingerprint/checkpoint/指标。）

#### EXP-005a-math / 6 臂 seed42 —— 完成（2026-09-05）

```text
- 状态：completed（6/6 臂 exit 0；easy_only 起 ~09-04 00:35 → 09-05 19:36 收尾，串行）
- 实验：EXP-005a（单难度子集 RL）MATH 分支；逐 run 见 train dump global_step_{1..116}
- commit：工作树（未提交）；脚本 train_scripts/qwen2.5_math_1.5b_math_exp005a.sh
- 数据 fingerprint：/mnt/.../dataset/math/EXP-005/_data_manifest.json（probe 1,455；8 臂冻结；
  natural 6,045 / easy 3,751 / frontier 1,634 / hard 660，batch 64 × 116 update 对齐）
- 配置：GRPO / strict reward（ppo_trainer.yaml 默认）/ Qwen2.5-Math-1.5B / batch 64 / rollout.n=8 /
  lr 3e-6 cosine / KL 0.001 low_var / entropy 0；total_training_steps=116；
  save_freq=1 + save_contents=['model']（逐步 model-only ckpt）；test_freq=1；
  probe(n=32, seed=1234) every=16；分桶梯度 difficulty_layer every=10
- seed：42（6 臂：easy/frontier/hard-only + 3× natural-size-matched）
- 预算：每臂 116 optimizer updates；unique per 臂见 manifest；exposure easy 1.979 / frontier 4.543 / hard 11.25
- 产物：
  - ckpt：/mnt/.../ckpt/XRL/math/exp005a/<arm>/seeds/seed42/checkpoints/global_step_{1..116}/
  - analysis：/mnt/.../ckpt/XRL/EXP-005-math/<arm>/seeds/seed42/analysis_artifacts/
    {rollouts/{train,validation,probe}/*.jsonl, gradients/step=*/bucket_metrics.jsonl}
  - 日志：/mnt/.../logs/XRL/grpo/exp005a_<arm>_math_Qwen2.5-Math-1.5B_seed42.log
  - 报告：/mnt/.../ckpt/XRL/EXP-005-math/reports/exp005a_math_seed42_6arms.html（自包含）
- 核心指标（final greedy pass@1，val dump 复算；末步口径 = step116 最大步）
  | 臂 | MATH-500 | aime | amc | minerva | oly |
  |---|---|---|---|---|---|
  | easy_only | 0.716 | 0.133 | 0.482 | 0.272 | 0.344 |
  | matched_easy | 0.728 | 0.100 | 0.458 | 0.268 | 0.360 |
  | frontier_only | 0.706 | 0.200 | 0.470 | 0.268 | 0.350 |
  | matched_frontier | 0.716 | 0.133 | 0.494 | 0.254 | 0.350 |
  | hard_only | 0.674 | 0.167 | 0.494 | 0.239 | 0.342 |
  | matched_hard | 0.724 | 0.067 | 0.470 | 0.254 | 0.356 |
  probe final 分层 acc：(easy/frontier-easy/frontier-hard/hard/intractable)
  easy_only 0.937/0.726/0.415/0.089/0.001 · frontier_only 0.934/0.752/0.455/0.104/0.002 ·
  hard_only 0.901/0.679/0.376/0.095/0.005
  **更正（09-07）**：初版"末步"误取 os.listdir 顺序（撞 step115 值），已改为 step=116；
  三组 subset − matched 的 MATH-500 Δ 由 {easy +0.002, frontier +0.010, hard −0.036}
  更正为 {easy −0.012, frontier −0.010, hard −0.050}——**seed42 上所有子集端到端均 ≤ 其 matched 对照**。
- 阶段性观测（单 seed42，非结论）：
  1) size-matched 对照机制有效（同 unique/同 exposure，仅难度构成不同）；
  2) 端到端无难度隔离正效应：easy/frontier/hard-only 的 MATH-500 均 ≤ 各自 matched（−0.012/−0.010/−0.050）；
     aime/amc 的 ±0.03~0.10 属 30~500 题小样本噪声，不作结论；
  3) 难度效应主要体现在**优化动态与跨难度迁移**（下节复算）：probe 分层——
     frontier_only 把 frontier-hard/frontier-easy/hard 层抬到三臂最高（0.455/0.752/0.104）；
     hard_only 的易层/前沿层 acc 低于 matched（0.901/0.679/0.376 vs 0.929/0.707/0.409）→ 向易层迁移受损；
  4) intractable 三组 probe acc 均 ~0.001 不动。
- 异常：无；fuse 基础设施规避见上（pyarrow rename-commit、TB 落 /home/admin/logs、hydra /mnt——均未复现 09-03 挂点）
- 结论边界：单 seed（42），无 bootstrap CI；end-state acc 非主证据，主证据为分桶梯度/熵/KL/onset
  等优化动态（逐 step dump 已存可离线复算）；跨 seed 结论待 seed43/44 后形成。
```

#### EXP-005a-math / 优化动态主证据复算（2026-09-06 起，seed42 6 臂）

> 口径：Onset = 训练 acc（window=5 smoothed）首次持续 ≥0.5；bucket grad_norm = analysis-only
> backward 的 actor/grad_norm/total（every=10）。图并入 `reports/exp005a_math_seed42_6arms.html` §8；
> 复算数据 `/tmp/exp005a_dynamics.json`（scripts 未入库）。

```text
- Onset（训练桶内）：
  easy_only: easy=1 · matched_easy: easy=1,f-easy=5,f-hard=96,hard=— ·
  frontier_only: f-easy=5,f-hard=— · matched_frontier: easy=1,f-easy=6,f-hard=—,hard=— ·
  hard_only: hard=— · matched_hard: easy=1,f-easy=5,f-hard=108,hard=—
- grad_norm(all) step1→111：easy_only 0.180→0.077（坍缩最猛）；frontier_only 0.112→0.094；
  hard_only 0.050→0.057（最低且不坍缩）；matched_hard 0.145→0.107
- entropy step2→116：easy_only 0.452→0.145；frontier_only 0.526→0.158；hard_only 0.660→0.245（最发散）
- response tokens step2→116：easy_only 679→431；frontier_only 978→746；hard_only 1103→1118（不收敛）
- sub-bucket grad_norm@111：frontier_only 内 f-easy 0.128 > f-hard 0.106；matched_easy 终末仍平铺
  （easy 0.222 / f-hard 0.218 / f-easy 0.181 / hard 0.147）
- 机制读法（单 seed，待跨 seed 复现）：难度构成改变的是"优化怎么压缩"而非仅落点——
  ① easy 初始梯度最大、最快坍缩、step1 onset → 格式/信心塑形，不产新能力（端到端 Δ≈0/略负）；
  ② frontier 进入学习前沿（onset f-easy 5-6）、适度压缩，并抬升 probe 各前沿层 acc → 学习前沿的存在信号；
  ③ hard 梯度低且不随训练坍缩、熵居高不下、长度不收敛、训练 acc 从未持续 ≥0.5 → 纯 hard 训练卡在探索态，
     且挤压向易层迁移（probe easy 0.901 < matched 0.929）。
- 状态：seed43/44 12-run 舰队运行中（`/mnt/.../logs/_fleet_seeds43_44.log`）；
  easy_only seed43 已完成且 probe 分层轮廓与 seed42 逐层差 ≤0.015（0.931/0.724/0.401 vs
  0.937/0.726/0.415）——迁移模式跨 2 seed 可复现；完成后回填跨 seed 结论并重生成报告。
```

#### EXP-005b-math / 难度混合配比臂 —— 数据冻结 completed（2026-09-20），训练进行中

```text
- 目的：验证"子集难度效应能否回到混合分布"（§5.2）；Gate M2 条件②（natural/frontier-heavy/hard-heavy × 3 seeds）
- 臂（区域配比 Easy/Frontier/Hard，frontier 内部按行预算对半）：
  natural(62/27/11) · easy_heavy(60/30/10) · frontier_heavy(20/60/20) · hard_heavy(10/30/60) × seed42/43/44 = 12 run
- 数据：scripts/prep_exp005b.py（RNG=20250920），输入 EXP-005 natural pool（6,045，剔 1,455 probe）
  mixed 臂文件 = 116×64 = 7,424 行（RandomSampler 恰 1 完整排列，每步暴露=文件区域配比）；
  natural 臂 = EXP-005 natural/train.parquet 逐字节复制（wrap 1.228×）
  记账（manifest dataset/math/EXP-005b/_data_manifest.json）：unique 6045/4196/3313/2541，dup 0/0.43/0.55/0.66
  avg_exposure/prompt 1.228/1.769/2.241/2.922；hard_heavy 的 hard 层 exposure 6.75×（配比效应 ≠ size-matched）
- 校验：dry-run 区域行数==配比、probe 泄漏=0、natural 字节级一致、RandomSampler 仿真（mixed=1 epoch/natural wrap）全部通过
- 训练：train_scripts/qwen2.5_math_1.5b_math_exp005b.sh（fork exp005a，instrumentation 逐字节一致；
  MODEL_PATH 可指本地权重；TRAIN_STEPS/SAVE_FREQ 可覆写）+ scripts/launch_exp005b_fleet.sh（12 run 串行、RUN_DONE 打点）
- 产物根：ckpt/XRL/math/exp005b/<arm>/seeds/seed<n>/checkpoints + EXP-005b-math/<arm>/.../analysis_artifacts
- 状态：2026-09-20 数据冻结完成；1-step smoke / fleet 进行中（模型底座路径 modelhub symlink 曾失效，
  已用 hf-mirror 下载到 /home/admin/models/Qwen2.5-Math-1.5B 并让 MODEL_PATH 指向本地）
- 报告：EXP-005b 完成后用 analyze/report_math_exp005b_3seeds.py 出跨 seed 全量报告（Δ 口径 = heavy − natural）

- 结论（训练完成后回填）
```
