# RAGEN：样本难度、RL 训练动态与机制归因实验方案

> 状态：design-only / blocked by Math Gate M3
> 实验编号：EXP-007～EXP-009
> 上位方案：[`../2026-08-31-rlvr-difficulty-mechanism-attribution-plan.md`](../2026-08-31-rlvr-difficulty-mechanism-attribution-plan.md)
> 前置 Math 方案：[`../math/2026-08-31-difficulty-dynamics-attribution-plan.md`](../math/2026-08-31-difficulty-dynamics-attribution-plan.md)
> 已有接入：[`2026-08-24-ragen-selection.md`](2026-08-24-ragen-selection.md)

## 1. 启动条件

在 Math EXP-006 的 Gate M3 通过前：

- 本文件仅保留设计与接入检查；
- 不启动新的 RAGEN GPU 正式实验；
- 已存在的 EXP-003 只作为 trajectory selection integration，不用于难度效应或机制因果结论；
- Math 中形成的稳定 ID、日志 schema、梯度分析、SAE/J-Lens 和 attribution 代码必须先抽成可复用模块。

## 2. 数据资产与实验顺序

当前 `datasets/ragen/` 共 81,550 行：

- `sokoban`；
- `sokoban_hard`；
- `sokoban_large`；
- `sokoban_multi`；
- `sokoban_xhard`；
- `sokoban_xlarge`；
- `frozenlake`；
- `two_armed_bandit`。

注意：`sokoban_hard` 和 `sokoban_xhard` 的 train/test parquet SHA-256 分别完全相同，不能作为两个独立数据集或独立重复。

正式顺序：

1. 确定性 `CoordSokoban`：主要长程、多轮规划任务；
2. 确定性 `CoordFrozenLake(success_rate=1)`：状态跟踪与路径规划对照；
3. `Bandit/BanditTest`：单步、随机 reward 和语义先验负对照；
4. stochastic FrozenLake (`success_rate=0.8`)：环境随机性压力测试；
5. Sokoban multi/large/xlarge：在环境重建配置核验后扩展。

每个主任务内部沿用 Math 的三级放大顺序：先 full-natural trajectory RL，再做单难度 state
子集 RL，最后在 Temporal-SAE/J-Lens 与 influence 定位后做 one-state RL。RAGEN 的“one sample”
始终指一个固定 initial state group，而不是从该 state 生成的一条幸运 trajectory。

## 3. 必须先修复的环境对齐

当前离线 mix@k 与在线训练并非同一个 task distribution：

- Sokoban 离线使用 `SimpleSokoban`，在线使用 `CoordSokoban`；
- FrozenLake 离线使用默认 `FrozenLake`，在线使用 `CoordFrozenLake`，且在线覆盖 `success_rate=1`；
- parquet 中保留的是旧版 prompt，当前 RAGEN-2 实际根据 seed 和当前环境配置重新生成 prompt/state；
- 根目录 RAGEN 入口已经统一到 `3rdparty/RAGEN`；后续新增脚本必须通过 XRL third-party registry
  解析路径，禁止再次硬编码旧的 `third_party/RAGEN`。

EXP-007 必须引入 `environment_fingerprint`，至少包含：

```text
env_tag
env_config
prompt/observation format
reward config
max_turn
max_actions_per_turn
rollout sampling config
model/tokenizer revision
dataset source + source index
```

离线难度、在线训练和固定评测 fingerprint 不一致时直接拒绝运行或拒绝合并产物。

## 4. RAGEN 难度定义

### 4.1 静态经验难度

对同一初始状态执行多条完整 trajectory，使用环境终局 `*/success` 计算 `p0`。主分析以 success 为难度信号，而不是直接用 return：

- reward 可能包含 shaping；
- stochastic environment 中 realized return 同时受策略与环境随机性影响；
- Bandit 选中高期望 arm 的 success 与单次 realized reward 不是同一个变量。

### 4.2 在线可学习性

在固定 state probe 上计算 `pt`、`4pt(1-pt)`、reward std、turn-level progress。静态 success 难度与当前训练 batch 的 reward variance 必须同时保留。

### 4.3 结构难度

Sokoban：

- 最短 action/path 长度；
- push 数；
- 箱子数、网格大小；
- deadlock 数/风险；
- 合法动作分支数和状态空间代理量。

FrozenLake：

- 最短安全路径；
- hole 比例；
- 安全路径数量；
- deterministic optimal success；
- stochastic optimal success 与 slip rate。

Bandit：

- arm pair；
- 高低 arm 期望 reward gap；
- reward variance；
- train/test 名称 split。

## 5. EXP-007：环境对齐、难度与日志闭环

### 5.1 难度标定预算

不先对全部 10,000 状态固定运行 1,024 条 trajectory。首轮：

- 每个主任务选择 1,024 个代表状态；
- 每个状态 128 条 trajectory 建立主难度池；
- 其中 256 个 anchor 状态运行 1,024 条 trajectory，校准 128-rollout 标签误差；
- 完整记录 policy RNG 和 environment RNG；
- stochastic environment 使用 common random numbers 跨 checkpoint 对齐。

如果 128-rollout 和 1,024-rollout 的分层一致性不足，再增加 rollout budget 或采用基于 Beta 区间的自适应停止。

### 5.2 固定 probe

每个静态难度层最多 128 个初始状态，另加 natural-distribution probe。每个 checkpoint：

- 确定性任务每状态至少 32 条 policy rollout；
- stochastic 任务固定 policy seed × environment seed 网格；
- 保存完整 trajectory history，而不只保存拼接后的最终文本。

### 5.3 逐 trajectory/turn 日志

除 Math 统一字段外增加：

- `environment_fingerprint`、state seed、initial-state hash；
- group/episode/turn ID；
- 每轮 observation、think、answer/action、environment feedback；
- action valid/effective；
- turn reward、terminal reward、success；
- trajectory turn count、generated token count；
- prefilter/postfilter/selected-for-update；
- reward std bucket 和静态 difficulty bucket。

### 5.4 梯度分析

复用现有 `ragen/trainer/gradient_reporter.py` 的 analysis-only backward，并扩展两种切桶：

1. 静态 `mix_label` / success-rate bucket；
2. 静态难度 × 当前 reward-std quantile 二维 bucket。

每个桶记录 task/entropy/KL 梯度范数、per-token norm、与 validation gradient 的 cosine，以及 prefilter/postfilter 差异。

### 5.5 Gate R1

- 离线、在线、probe 的 environment fingerprint 一致；
- 同一 state group 的 initial-state hash 一致；
- deterministic/stochastic 随机源可分离；
- trajectory 和 turn 均能回连原始 state；
- prefilter/postfilter 数量、reward、advantage 可复算；
- Math 分析代码被复用，而非另写一套不兼容 schema。

## 6. EXP-008：单难度 state 子集、难度配比与在线过滤

### 6.1 EXP-008a：单难度 state 子集 RL

从 EXP-007 的同一底座 checkpoint 分叉，在环境 fingerprint 完全相同的前提下分别训练：

| 实验臂 | 训练 initial states | 目的 |
|---|---|---|
| full-natural | 全量原始分布 | agentic 自然混合基线 |
| easy-only | 只含高成功率 states | 放大已掌握轨迹的策略稳定/格式作用 |
| frontier-only | 只含中间成功率 states | 放大可学习状态的规划梯度 |
| hard-only | 只含低但非零成功率 states | 放大探索、长程 credit 和梯度冲突 |
| intractable-only | 成功数为零的 states | 短程诊断，不默认扩成正式长训 |

主比较 easy/frontier/hard-only 各至少 3 seeds。每个子集配一个 `natural-size-matched` control，
对齐 unique initial-state 数、每个 state 的 exposure、trajectory 数、turn 数、生成 token、有效 token
和 optimizer update。所有 state 每次暴露都重新采样完整 trajectory；不能复用缓存 history 充当 RL。

结果同时报告：

- `subset-only - natural-size-matched` 的净放大效应；
- `subset-only - full-natural` 的整体轨迹差异；
- 目标 state bucket 到其他固定 probe bucket 的 success/feature transfer matrix；
- 有效 action、turn efficiency、entropy、reward variance 和梯度对齐；
- 变化是否能跨 map/layout 或 held-out environment configuration 迁移。

### 6.2 EXP-008b：主 2×2 实验

每个任务至少比较：

| 静态数据分布 | 在线过滤 | 含义 |
|---|---|---|
| natural | none | RAGEN full baseline |
| frontier-heavy | none | 只改变静态训练状态组成 |
| natural | SNR Top-p | 只改变在线 trajectory 过滤 |
| frontier-heavy | SNR Top-p | 离线与在线选择联合 |

每格至少 3 seeds，按 trajectory 数、生成 token、optimizer token 和 update 数对齐。

`frontier-heavy` 沿用 Math 的 20/60/20 Easy/Frontier/Hard 配比；如果某个任务静态分布极度偏斜，则保持三侧覆盖并报告实际可实现配比。

### 6.3 扩展实验

主 2×2 形成结论后再考虑：

- easy-heavy；
- hard-heavy；
- adaptive curriculum；
- soft advantage reweight 与 hard filtering 对比；
- stochastic FrozenLake 的 slip-rate sweep。

### 6.4 RAGEN 特有结果

- terminal success 和 return AUC；
- 首次成功所需 trajectory/token；
- turn 数和有效 action 率；
- first-turn 与 full-trajectory entropy；
- reward-variance collapse；
- RAGEN 已有 collapse MI / retrieval accuracy；
- 同一 state 在不同 checkpoint 的策略路径变化；
- train environment 与 held-out configuration 的泛化。

### 6.5 Gate R2

- easy/frontier/hard-only 与各自 natural-size-matched controls 至少在 Sokoban 完成 3 seeds；
- 主 2×2 至少在 Sokoban 完成 3 seeds；
- 静态数据组成效应与在线过滤效应可以分别估计；
- subset 结果在 token、unique state 和 exposure 对齐后仍存在；
- 找到两条稳定且有明显动态差异的训练轨迹；
- 为 EXP-009 保留完整 checkpoint、trajectory history 和 projected gradients。

## 7. EXP-009：Temporal-SAE、J-Lens、trajectory attribution 与 one-state RL

### 7.1 EXP-009a：共享 SAE 与 Temporal-SAE

沿用 Math 的共享 checkpoint SAE，增加 RAGEN token/turn 分段：

```text
initial observation
think span
answer/action span
environment feedback
next observation
terminal decision
```

普通共享 SAE 回答“哪些局部 residual 特征形成”；Temporal-SAE 回答“哪些跨 token/turn 序列模式形成”。两者都必须跨 RL checkpoint 使用共享坐标系。

重点候选特征：

- observation/state encoding；
- direction/action selection；
- box/target/hole representation；
- progress/deadlock detection；
- retry/error correction；
- reward/termination prediction；
- template/format collapse。

### 7.2 J-Lens

读取目标包括：

- Up/Down/Left/Right；
- box/target/hole 等状态概念；
- 两个 bandit arm 名称；
- finish/success/failure 和规划相关单 token 概念。

对 action 前最后一个 think token、answer 起点和环境反馈后位置做固定 position protocol。跨 checkpoint 比较 rank、logit margin 和首次可读层。

### 7.3 Attribution 单位

依次计算：

1. turn-level score：定位 feature 与具体观察/动作的关系；
2. trajectory-level score：判断一次完整交互的净影响；
3. state/prompt-level score：汇总同一初始状态的全部 trajectory，用于训练数据干预。

正式因果干预以 state/prompt group 为单位，不能只挑一次幸运 trajectory 后宣称该初始状态有益。

### 7.4 Feature target

除 Math target 外增加：

```text
F_progress = activation(successful late-turn) - activation(failed late-turn)
F_action = target-action J-Lens margin at answer position
F_recovery = activation(after invalid feedback) - activation(normal transition)
F_state = probe accuracy for state property from SAE features
```

### 7.5 EXP-009b：one-state RL 放大实验

在 EXP-009a 定位目标 feature 后，每个目标 feature 选择四个 initial state：

- top-positive influence state；
- top-negative influence state；
- 同静态难度随机 state；
- 相近 trajectory grad norm、低 influence state。

每条分支只保留一个 initial state，从同一 pre-emergence checkpoint 开始短程 RL。每次 update
重新生成 rollout group 和完整多轮 history；确定性 Sokoban 只改变 policy RNG，stochastic
FrozenLake 则使用固定 policy-seed × environment-seed 网格区分策略变化与环境噪声。

推荐 dose：`0/1/4/16/64 updates`，每个 dose 测量：

- 固定 state 本身的 success、return、turn 数和 action efficiency；
- natural 与分难度固定 probe 上目标 SAE/Temporal-SAE feature；
- action-position J-Lens margin；
- progress/recovery feature 与无关 negative-control feature；
- 全局 KL、trajectory collapse、模板重复和 held-out layout 泛化。

每个条件至少 3 seeds；正式结果需在至少 3 个独立 top-positive states 上复现。只在被训练 state
上增强、但对固定 probe 和 held-out layout 无迁移的结果标记为 state memorization。

### 7.6 state-group 因果干预

从同一 checkpoint 比较：

- top-positive / top-negative influence states；
- 同静态难度随机 states；
- 相同 reward std 但低 influence states；
- 相同 grad norm 但低 influence states。

干预方式：state remove、upweight、短程 replay。报告目标 feature、任务 success、turn efficiency 和 OOD 泛化变化。

one-state RL 用于放大局部 state—feature 关系；state-group remove/upweight/replay 用于验证它能否
影响自然训练分布。正式机制结论必须同时包含 matched controls 和至少一种 state-group 干预。

### 7.7 EXP-009 完成条件

- one-state RL 对目标 feature 呈现跨 seed、跨多个 state 的 dose-response；
- 变化出现在固定 probe，而不只是训练 state；
- top-positive 与 top-negative 的变化方向符合 attribution 预测；
- negative-control feature、全局 KL 和 collapse 指标排除无选择性的参数漂移；
- state-group 干预复现局部 one-state 实验预测的方向。

## 8. 风险与结论边界

- reward variance 既包含策略不确定性，也可能包含环境随机性；必须分解 RNG。
- RAGEN 多轮 trajectory 的 token 数差异大，grad norm 必须同时报告 raw、per-trajectory、per-token。
- 旧 parquet 里的 prompt 不一定是当前模型实际看到的 prompt；以 environment fingerprint 和实际 history 为准。
- 当前 MDA 不能直接处理 RL trajectory objective，必须先完成 Math 中的 RL-aware 适配。
- Temporal-SAE 的序列特征不是跨 checkpoint feature alignment 的替代品。
- attribution 排名必须经过 state-level 干预才能提升为因果结论。

## 9. 预期产物与回填模板

每个 run 在本文追加：

```text
### EXP-00Xa / run-name
- 状态：planned/running/completed/failed
- Math Gate M3 证据：
- commit：
- environment fingerprint：
- state/trajectory/turn 数：
- policy RNG / environment RNG：
- 配置与 seed：
- 预算：trajectories / turns / generated tokens / optimizer tokens / updates
- prefilter/postfilter：
- 日志与 checkpoint：
- analysis artifacts：
- 核心指标：
- 异常与修复：
- 结论边界：
```
