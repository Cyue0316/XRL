# RLVR 样本难度、训练动态与机制归因总方案

> 最新研究决策、开源依据与ChatGPT RLVR内容整合见 [2026-09-20统一方案](../rlvr/README.md)。
> 本文保留总体实验顺序与Gate；实际完成状态以 [实验索引](experiment-index.md) 为准。

> 状态：研究设计（2026-08-31）
> 执行顺序：**先完成 Math 系列（EXP-004～EXP-006），通过阶段门后再启动 RAGEN 系列（EXP-007～EXP-009）**。
> Math 细化方案：[`math/2026-08-31-difficulty-dynamics-attribution-plan.md`](math/2026-08-31-difficulty-dynamics-attribution-plan.md)
> RAGEN 细化方案：[`agentic/2026-08-31-ragen-difficulty-dynamics-attribution-plan.md`](agentic/2026-08-31-ragen-difficulty-dynamics-attribution-plan.md)
> 接线与运行手册：[`../analysis-integration.md`](../analysis-integration.md)

## 1. 研究目标

本研究希望回答一条完整的因果链：

```text
全量数据 RL：建立自然训练动态基线
        ↓
单难度子集 RL：隔离并放大难度效应
        ↓
样本的静态/结构难度
        ↓
当前策略下的在线可学习性
        ↓
accuracy / reward / entropy / gradient 等 RL 动态
        ↓
SAE 特征与 Jacobian Lens 可读出表征的形成和变化
        ↓
训练样本对目标内部特征的 influence attribution
        ↓
one-sample RL：定向放大候选样本—特征关系
        ↓
删除、增广、重放实验验证因果关系
```

核心问题包括：

1. 不同难度样本分别在 RL 的什么阶段发挥作用？
2. 它们贡献的是有效 task gradient、entropy/KL 稳定作用，还是高方差、相互抵消的梯度？
3. 随着训练推进，哪些内部特征最先形成，哪些只在模型进入某个难度前沿后形成？
4. 哪些 prompt、trajectory 或 turn 对特定内部特征具有正/负影响？
5. 这种影响能否通过重训或短程 replay 干预得到可重复的因果验证？
6. 单独使用某一难度子集、乃至单个目标样本训练时，目标动态和特征是否按预测方向被放大？

## 2. 不混用的三个难度概念

### 2.1 静态经验难度

对样本 `i`，使用底座模型和固定采样协议得到 `n` 次 rollout 中的成功次数 `c_i`：

```text
p0_i = c_i / n
p0_posterior_i ~ Beta(c_i + 1, n - c_i + 1)
```

仓库当前 `verl/trainer/difficulty.py` 已提供：

- `difficulty_raw_success_rate`；
- `difficulty_success_rate`（Beta 平滑）；
- `difficulty_rollout_variance_score = 4p(1-p)`；
- `mix_label` / `mix_onset` / `mix_side`。

`mix_label` 用于数据产物和分层抽样；统计建模优先使用连续的 `mix_onset`、成功率及其后验区间，避免把相邻样本强行离散化。

### 2.2 在线难度 / 可学习性

在 checkpoint `t` 上对固定 probe 样本重新 rollout，得到：

```text
pt_i = success_count_i(t) / rollout_count
learnability_i(t) = 4 * pt_i * (1 - pt_i)
```

静态难度是训练前处理变量；在线难度是训练产生的中介变量。两者必须分别记录，不能用训练后的在线难度倒推静态样本因果效应。

### 2.3 结构难度

结构难度不依赖当前模型：

- Math：题型、参考解长度、推理步数、答案类型；
- Sokoban：最短解长度、push 数、箱子数、deadlock 风险、状态分支因子；
- FrozenLake：最短安全路径、hole 密度、最优成功概率、slip rate；
- Bandit：期望 reward gap、最优 arm、奖励方差。

结构难度用于判断经验难度变化究竟来自任务结构，还是来自模型能力和提示格式。

## 3. 分析单位与稳定标识

### 3.1 分析单位

- Math 主单位：prompt group；同一 prompt 的多条 rollout 是组内观测。
- RAGEN 主单位：环境初始状态 group；trajectory 是组内观测。
- turn 只用于多轮机制分析和细粒度归因，不作为主要独立统计样本。

### 3.2 稳定 ID

所有日志、激活和 attribution 产物必须能通过以下 ID 回连：

```text
sample_id     = namespace + data_source + source_index + prompt + environment_fingerprint
trajectory_id = sample_id + checkpoint + global_step + exposure_index + rollout_index + rng_seed
turn_id       = trajectory_id + turn_index
```

训练框架内部用于 advantage grouping 的临时 `uid` 不能替代 `sample_id`。

## 4. 统一观测指标

### 4.1 任务和 rollout 指标

- accuracy / success、reward mean/std、pass@k；
- group 内 reward std、全成功/全失败比例；
- response length、有效 token 数；
- RAGEN 的 turn 数、有效/无效 action、任务进度和终局 success。

### 4.2 策略分布与优化指标

- token entropy 的 mean、P10、P50、P90；
- 正确/错误 trajectory 条件下的 entropy；
- old/new log-prob、KL、importance ratio、clip fraction；
- advantage mean/std、非零 advantage 比例；
- task / entropy / KL / total grad norm；
- per-sample、per-token 归一化 grad norm。

### 4.3 梯度关系指标

对难度层 `b` 的梯度 `g_b` 记录：

```text
norm_b          = ||g_b||
alignment_b     = cosine(g_b, g_validation)
update_align_b  = cosine(g_b, g_all)
conflict_b1_b2  = cosine(g_b1, g_b2)
gradient_snr_b  = ||mean_i(g_i)||^2 / mean_i(||g_i||^2)
```

高 grad norm 不等于正向影响；必须结合验证梯度对齐、样本间抵消和后续干预判断。

## 5. 三级实验放大链路

同一个结论必须尽量在三个互补尺度上观察，不能只对全量训练结果做事后分桶。

### 5.1 Level A：全量数据 RL

使用 natural/full training distribution 建立基线，训练后按静态难度和在线难度分层分析：

- 衡量真实数据分布下的 accuracy、reward、entropy、KL 和梯度动态；
- 定位候选 checkpoint、难度区间和内部特征；
- 估计不同难度之间的梯度协同/冲突。

这一层生态有效性最好，但各难度样本同时参与更新，只能提供组合训练中的条件动态。

### 5.2 Level B：单难度子集 RL

从同一底座 checkpoint 分叉，分别只使用 easy、frontier、hard 等单一难度子集做 RL，
作为 difficulty-isolated amplification：

- 每个子集至少 3 seeds；
- 对齐 optimizer update、生成 prompt/trajectory、生成 token 和进入 loss 的有效 token；
- rollout group size、优化器、KL、学习率和 checkpoint 位置保持一致；
- 同时报告 unique sample 数、重复率和 exposure count，避免小子集的重复训练被误认为难度效应；
- 极端 `intractable` / `trivial` 先作为短程诊断臂，稳定后再决定是否扩为正式训练臂；
- 每个 checkpoint 使用与全量 RL 完全相同的固定 probe、SAE 字典和 J-Lens protocol。

该层用于放大难度效应，但它引入了人为的训练分布偏移；结论应表述为“该难度子集在受控隔离训练中的作用”，
不能直接等同于自然混合分布中的边际效应。

### 5.3 Level C：SAE 定位后的 one-sample RL

只有在共享 SAE/J-Lens 定位候选特征、且 influence attribution 给出候选样本后，才进行
one-sample RL。这里的 one sample 指固定一个 Math prompt 或一个 RAGEN initial state；每个 update
仍重新采样完整 rollout group，而不是把一条固定 completion/trajectory 当成 RL 数据反复监督。

实验从同一个 pre-feature-emergence 或 pre-divergence checkpoint 分叉，采用短程、低学习率、
受 KL 约束的 dose-response 设计，例如在 `1/4/16/64` 个 update 后测量：

- 目标 SAE feature 的 activation/firing rate；
- J-Lens target logit margin；
- 该样本的 reward、entropy、advantage、grad norm 和 validation-gradient alignment；
- 固定 probe 上目标 feature 与 negative-control feature 的变化；
- 全局 KL、非目标任务性能和退化/模式坍缩指标。

每个目标样本至少配四类 matched control：

1. top-positive influence sample；
2. top-negative influence sample；
3. 同难度随机 sample；
4. 相近 grad norm、但低 influence sample。

每个条件至少 3 seeds，并对多个独立候选样本重复。one-sample RL 是机制放大镜，不用于单独证明
数据分布层面的泛化结论；如果只有目标样本的 training activation 上升、固定 probe 不变，则只能视为记忆或局部过拟合。

## 6. 统一数据产物

建议统一为 Parquet，文本展示和少量样本检查可另写 JSONL：

```text
analysis_artifacts/<experiment>/
  manifest/sample_manifest.parquet
  rollouts/step=<step>/*.parquet
  gradients/step=<step>/*.parquet
  checkpoints/checkpoint_manifest.parquet
  representations/sae/<layer>/checkpoint=<step>/*.parquet
  representations/jlens/checkpoint=<step>/*
  attribution/<target_id>/scores.parquet
  one_sample/<sample_id>/dose=<updates>/*.parquet
  interventions/<intervention_id>/results.parquet
```

`sample_manifest.parquet` 至少包含：

- 稳定 ID、dataset/task/split；
- 静态难度、Beta 区间、`mix_label`、`mix_onset`；
- 结构难度字段；
- 数据/环境/模型/采样配置 fingerprint；
- 是否属于训练集、固定 probe 集、SAE 激活集和 influence 验证集。

## 7. SAE 特征动态

不能在每个 RL checkpoint 独立训练 SAE 后直接比较 feature ID，因为独立字典没有天然对齐。

主方案是在约 25%、50%、75% 深度的 residual stream 上分别训练一个共享 SAE：

1. 激活训练集同时覆盖所有选定 RL checkpoint；
2. 对 checkpoint、难度、成功/失败、任务类型做均衡抽样；
3. SAE 训练结束后冻结 encoder；
4. 用同一字典编码全部 checkpoint；
5. 每个 checkpoint 单独报告 reconstruction loss、explained variance 和 firing sparsity。

每个 feature 跟踪：

- firing rate、mean/max activation；
- difficulty、success、reward、题型/turn selectivity；
- feature emergence time 和持续时间；
- `activation(success) - activation(failure)`；
- decoder ablation/steering 对任务表现的影响。

`3rdparty/temporal-saes` 的 temporal 指 token/上下文序列结构，适合 RAGEN 的“观察—思考—动作—反馈”序列；跨 RL checkpoint 的对齐仍使用上述共享字典。

## 8. Jacobian Lens 动态

Jacobian Lens 用于读取指定 layer/position 的 residual 当前倾向于让模型输出什么：

```text
lens_l(h) = unembed(J_l @ h)
```

每个关键 RL checkpoint 应使用相同 anchor corpus 单独拟合 lens，并先做 lens-quality gate。由于拟合开销大，首轮只分析 4～5 个 checkpoint 和少量关键层。

推荐目标：

- Math：数字、运算符、答案方向和可单 token 表示的中间概念；
- Sokoban/FrozenLake：方向、box、target、hole、局面/规划词；
- Bandit：arm 名称与选择倾向。

可以组合共享 SAE decoder direction `d_f` 与 checkpoint-specific J-Lens：

```text
feature_vocab_logits(f, t) = unembed(J_layer,t @ d_f)
```

用它观察同一 SAE 特征的可语言化语义是否随 RL 训练漂移。

## 9. Influence attribution 层级

### 9.1 第一层：局部梯度/Concept attribution

对 checkpoint `t` 附近的训练样本计算：

```text
score(z, f, t) = <R grad_theta L_RL(z), R grad_theta F_f>
```

其中 `R` 是固定稀疏随机投影，`F_f` 是固定 probe 集上的 SAE feature 激活、线性 probe 分数或 J-Lens logit margin。

这一层成本低，适合全量候选排序。参考：

- [A Snapshot of Influence: A Local Data Attribution Framework for Online Reinforcement Learning](https://arxiv.org/abs/2505.19281)
- [Concept Influence: Leveraging Interpretability to Improve Performance and Efficiency in Training Data Attribution](https://arxiv.org/abs/2602.14869)
- [Data-Efficient RLVR via Off-Policy Influence Guidance](https://arxiv.org/abs/2510.26491)

### 9.2 第二层：RL-aware influence function

对候选样本计算：

```text
I(z -> F) = - grad(F)^T H_RL^-1 grad(L_RL(z))
```

这里的 `L_RL` 必须是实际 PPO/GRPO actor objective，可分别研究 task、entropy 和 KL；不能直接使用 next-token cross entropy 代替。

### 9.3 第三层：MDA / EKFAC 小规模验证

`3rdparty/Mechanistic-Data-Attribution` 当前实现针对 Pythia 风格 next-token CE 和指定 attention head 的 Q/K/V/O。复用时需要：

- 把训练样本 loss 替换成冻结 advantage/old-log-prob 后的 RL objective；
- 把 probe 替换成 SAE 激活或 J-Lens logit margin；
- 使用 RL actor loss 的 empirical Fisher/GGN；
- 首轮只在少数 layer/head 和候选样本上运行。

## 10. 因果验证标准

任何“某样本产生了某特征”的结论，至少需要以下四类对照：

1. top-positive influence；
2. top-negative influence；
3. 同难度随机样本；
4. 相同 grad norm、但低 influence 的样本。

从同一 checkpoint 进行 remove、duplicate/upweight 或短程 replay，观察：

- 目标 feature 是否按预测方向变化；
- 与目标无关的 negative-control feature 是否基本不变；
- 任务表现和难度分层表现是否出现预测中的变化；
- 至少 3 个随机种子方向一致。

对通过 SAE/J-Lens 定位的最终候选，再执行 Level C one-sample RL。只有当目标样本相对 matched
controls 呈现可重复的 dose-response、变化能迁移到固定 probe、且 negative-control feature 没有
同幅度漂移时，才把它作为“该样本定向推动该特征”的强化证据。

没有干预验证时只能报告 association 或 local attribution，不能写成训练因果来源。

## 11. 严格执行顺序与阶段门

```text
EXP-004 Math 直接 RL 动态与日志闭环
        ↓ Gate M1
EXP-005a Math 单难度子集 RL 放大实验
        ↓
EXP-005b Math 难度配比/课程因果实验
        ↓ Gate M2
EXP-006a Math SAE + J-Lens + influence 定位
        ↓
EXP-006b Math one-sample RL + 干预验证
        ↓ Gate M3（Math 系列完成）
EXP-007 RAGEN 环境对齐、难度与日志闭环
        ↓ Gate R1
EXP-008a RAGEN 单难度 state 子集 RL
        ↓
EXP-008b RAGEN 难度配比 × 在线过滤因果实验
        ↓ Gate R2
EXP-009a RAGEN Temporal-SAE + J-Lens + influence 定位
        ↓
EXP-009b RAGEN one-state RL + 干预验证
```

在 Gate M3 通过前：

- 不启动新的 RAGEN GPU 正式实验；
- RAGEN 文档保留为设计状态；
- 已存在的 EXP-003 仅视作 integration，不作为难度效应结论。

## 12. 统计与报告规范

- 正式对照至少 3 seeds；关键结论建议 5 seeds。
- 训练预算按生成 token、optimizer token 和 update 数共同对齐，不能只对齐 epoch。
- 同一 prompt/state 的多条 rollout 使用 cluster bootstrap 或 grouped standard error。
- 主结果报告固定 probe 上的 performance AUC、达到阈值所需 token/update、最终表现和分难度变化。
- 在线 `p_t`、entropy、reward variance 属于中介变量；静态配比实验才是主要 treatment。
- 所有图同时展示 mean、seed spread 和有效 prompt/state 数。
- subset-only RL 同时报告难度 treatment 与 unique-sample/exposure 诊断；one-sample RL 同时报告
  sample-level replicate 和 seed-level replicate，不能把同一 prompt 的多条 rollout 当成独立样本量。

## 13. 相关仓库资产

- 统一接线：`xrl_analysis/`、`docs/analysis-integration.md`；
- Math 难度：`verl/trainer/main_selection3.py`、`verl/trainer/difficulty.py`；
- Math RL：`verl/trainer/ppo/ray_trainer.py`、`verl/workers/actor/dp_actor.py`；
- RAGEN 梯度：`3rdparty/RAGEN/ragen/trainer/gradient_reporter.py`；
- RAGEN trajectory：`3rdparty/RAGEN/ragen/trainer/agent_trainer.py`；
- SAE：`3rdparty/SAE-Reasoning`；
- 序列 SAE：`3rdparty/temporal-saes`；
- Jacobian Lens：`3rdparty/jacobian-lens`；
- 机制数据归因：`3rdparty/Mechanistic-Data-Attribution`。
