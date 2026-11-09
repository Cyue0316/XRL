# EXP-006 机制链首轮 GPU smoke（target-check / cards / screening→score）

2026-09-22。类型：`smoke`（真实 GPU run，验证 `xrl_analysis.mechanisms` 链路在冻结正式产物上端到端可执行，
并校准单步成本；不作为机制结论或 feature 科学声称）。

## 目的

接续 [共享 SAE pilot](2026-09-22-shared-sae-pilot-smoke.md) 的"下一步候选 2"：使用冻结正式字典
k64 seed42（dict_id `8bace5658a…`，bank_id `619ceb62…`）与已冻结的 feature target（feature 1614），
在真实 Qwen2.5-Math-1.5B + CUDA/float32 上执行机制链首批命令：

1. `target-check`：autograd 梯度 vs 中心差分一致性、阈值 crossing 率（anchor=base）；
2. `cards`：feature 1614 高低激活上下文卡片（可解释材料，非科学命名）；
3. `sample`（screening）→ `score`：小子集端到端 GRPO 采样的 fresh groups + 局部 SGD 内积归因
   校准，并测量单组 GPU 成本，为全量 429 题初筛排产。

## 目标与数据

- **anchor / actor**：`/home/admin/models/Qwen2.5-Math-1.5B`（base）。归因问题是"从 base 出发，
  哪些训练题的 GRPO 更新驱动 feature 1614"，与 change 报告 base→frontier step4 的方向一致。
- **KL reference**：同一 base 权重（与原 RL 训练的 KL 参考一致，reference 与 anchor 同源）。
- **target**：`/tmp/sae_exec/formal/target.json`（feature 1614，split=discovery，segments=response，
  mode=hard，1028 response positions；target_id `f7f50b8b…`）。1614 选型依据：`change_k64`
  报告中 response 段四个难度 cell 一致正向变化的 top 特征（mean_delta 0.0027~0.0061）。
  选型在 discovery 完成；validation 同规格 target（`target_val.json`）留作后续独立验收。
- **bank / dictionary**：`/tmp/sae_exec/formal/bank`（bank_id `619ceb62…`，5570 responses）与
  `/tmp/sae_exec/formal/dict_k64_seed42_fixed`（dict_id `8bace5658a…`）。
- **训练候选**：`/tmp/sae_exec/formal/candidates.jsonl`，429 题（frontier-easy 365 / frontier-hard 64），
  来自六臂训练池、排除 bank fit 样本（`build_prompts.py`），带冻结模板 prompt_ids 与 train.parquet ground_truth。
- **配置**：`config/analysis/mechanisms_restart.json`（G=8、temp 1、PPO dual clip、low-var KL 1e-3、
  AdamW lr 1e-6、token-mean、microbatch=1）。
- **环境**：H20×8（96G/143G 空闲），torch 2.6.0+cu124 / transformers 4.51.3 / math-verify 可用。
  fp32、use_cache=False（干预语义优先，见 mechanism-experiments.md §2）。

## 预期产物（全部落 /tmp/sae_exec/formal/mech/，工程校准不写 /ossfs）

| 步骤 | 命令 | 产物 | 实际墙钟 |
|---|---|---|---|
| target-check | `mechanisms target-check --model base --device cuda --epsilon 0.01 0.003` | `mech/target-check.json` | ~104 min（单卡） |
| cards | `mechanisms cards --features 1614 --cache activations/base --split discovery` | `mech/cards-1614.json` | <1 min（有缓存） |
| screening 子集采样 | 8 题 × 4 组，按题拆 8 worker 散到 7 卡（`mech/workers/`，merge 脚本 `mech/merge_screening.py`） | `mech/screening-subset/`（256 条 / 32 组） | 88 min（8 卡并行） |
| score | `mechanisms score --groups screening-subset --target target.json --device cuda` | `mech/influence-smoke.json` | ~192 min（单卡） |

## 核心指标

- target-check：random/gradient 方向 × ε∈{0.01, 0.003} 的 relative_error、threshold_crossing_rate、
  gradient_norm、baseline 值。
- cards：1614 的 top 高/低激活文本片段（解释材料，非功能命名）。
- screening：单组采样墙钟、全量 429 题初筛排产外推、组内 advantage 有效率；
  score：per-question 局部 SGD 内积（task/KL/entropy/total 分项）非零且有限。

## 结果

### target-check（anchor=base，target_id `f7f50b8b…`）

- baseline value **1.767**，全参数（338 个张量）target 梯度范数 **13.144**（非零，可解析）。
- random 方向：ε=0.01 rel_err 13.0%、ε=0.003 rel_err **3.8%**，threshold crossing 均为 0 →
  autograd 梯度链路数值正确。
- gradient 方向：FD 17.99 vs autograd 13.14（rel_err ~27%），阈值 crossing 率 9.8%（ε=0.01）/ 2.9%（ε=0.003）
  ——hard 模式 target 的 ReLU×threshold 门在 ε 尺度位移下跨阈值，中心差分系统性偏大，
  属 hard target 的已知非线性而非缺陷；一步预测的权威校准以 `calibrate`（真实 optimizer step）
  为准，不用 target-check FD 数值。

### cards（1614，base 激活缓存，discovery）

高激活（12.6~13.0，出现在 hard/frontier-hard 题 response 中段）：算术枚举/校验类内容
（"which is not 24"、"need to check the next possible value"、模逆计算、分段枚举）；
低激活：prompt 尾部与 response 开头模板段（全 0）。候选解释：1614 或编码"逐候选校验/中间计算"
表达；仅为解释材料，未做功能命名或因果验证。

### screening 子集（8 题 × 4 组，seed 42）

- 组有效率（组内 reward 有区分→advantage 非零）：**20/32**；frontier-easy 15/16，
  frontier-hard 只有 5/16——base 在 frontier-hard 上 G=8 退化组（全错/全对）过半，
  与难度分层预期一致，也是全量初筛在 hard 侧需要更大 G 或更多组的信号。
- 单生成无 KV cache（fp32、干预语义优先），单题 4 组（32 条生成）墙钟 24~80 min（均值 ~40 min）。
- **全量 429 题初筛外推：≈286 GPU·h；8 卡分片 ≈ 36 h**（同卡 2 worker 可再压）。
- score（32 组，单卡）墙钟 ~192 min；其中 target 梯度与组梯度成本约 1:1，
  全量 1716 组 score 单卡外推 >50 h → **score 的 target 梯度共享 + 按组分片是全量前的必要工程项**。

### score 结果（influence-smoke.json）

- `baseline` 1.767 / `target_gradient_norm` 13.144 与 target-check 完全一致（跨进程可复现）。
- 8 题 mean_score（total，单步 lr=1e-6）：+6.6e-8 / +1.6e-8（两个 frontier-hard），
  6 题为负（−6e-9 ~ −1.0e-7）；组间 std 大（1.1~9.0，每题仅 4 组、退化组梯度为零）。
- 分量：task 项主导（|local_sgd| 1e-7~2.7e-7），KL 项 ~0
  ——机制信号路径为 task 梯度 × frozen target，符合结构预期。
- 数值为工程校准：smoke 规模（8 题）不构成任何"某题为正/负样本"的选择结论。

## 执行中的修复（影响解释边界）

1. **candidates tokenizer_id 口径不一致**：`build_prompts.py` 用的 16-hex 自造公式
   与 bank 沿用的 rollout hash 不同，首次 sample 全部 fail-fast。经 50 条往返
   decode→re-encode 校验（bank 与 candidates 均 0 mismatch）后统一改写为 bank 口径；
   token 空间同源，不影响 prompt_ids 语义。
2. worker 合并走 `save_groups` 重算 manifest/digest/artifact_id（merge 脚本校验共享
   anchor/reference/sampling/seed 派生），合并产物通过 score 端的 `load_groups` 全部校验。
3. score 结果的 baseline/grad_norm 与独立跑的 target-check 一致。

## 结论与边界

- **机制链首轮 GPU smoke 端到端跑通**：freeze-target(前次) → target-check → cards →
  screening sample（多卡分片+合并）→ score，全部在冻结正式产物（k64 seed42 字典、
  formal bank、feature 1614 target）上执行，fail-fast 校验无 bypass。
- target-check 数值门槛（random 方向 rel_err<5%）满足；hard 模式 gradient 方向 FD
  偏差为 target 定义固有非线性，交给 calibrate 做权威校准。
- 本 smoke 的 per-question 符号不构成机制结论；feature 1614 的语义仅是候选解释。

## target 1614 选型依据补记（2026-09-24 追加，freeze 时已有事实，此处固化书面依据）

四条预登记筛选判据（discovery split，change_k64 报告，base→frontier step4）：

1. **方向**：response 段四个难度层一致正向变化的 top 特征（Δ +0.0027 ~ +0.0061），
   是唯一在 easy/frontier-easy/frontier-hard/hard 四层都进 top-3 的正向特征；
2. **segment**：只有 response 段算数——last_prompt 幅度更大的 2045/92/1793 等集中在
   prompt 尾单位置，反映模板/格式编码且统计受限，不作为 target 候选；
3. **排序稳定性**：response 幅度第一的 1098 方向为负；603 正向但 hard 层跌出 top-3
   （0.0044 < 1614 的 0.0055）——1614 四层分别排 7/3/3/2；
4. **firing 同向增长**（+0.0008~0.0018 训练后新位置跨阈值）：hard 模式 target 更可归因。

正向方向选择与"哪类样本驱动模型多做校验类计算"的研究措辞对齐。
落选特征（1098/603/last_prompt 族）留在假设池，待 1614 闭环走通后按独立版本注册，不替换。
validation 上已冻结同规格 `target_val.json` 供独立验收，防 discovery 筛过偏。
边界：本选型是预登记启发式，**不构成"1614 即机制"的证据**；其科学地位取决于干预链。

## score 并行入口与真实尺度等价性验证（同日夜间追加）

为支撑全量 1716 组 score（单卡外推 >50 h），实现并验证了 target 梯度复用链路：

- **代码**（`xrl_analysis/mechanisms`）：`freeze-gradient` 命令（target 全参数梯度
  → 6.17GB `.pt` + hash sidecar，digest/参数集/有限性 fail-fast 校验）；
  `score --target-gradient` 复用同一梯度向量，跳过每 shard 重算。
  离线单测 `tests/analysis/test_mechanisms.py::test_frozen_gradient_reuse_matches_direct_score`
  （tiny 模型上复用与直算 bit 级一致）；pytest 66+5 subtests / ruff 规定范围全绿。
- **真实梯度冻结**（2026-09-22 21:35）：baseline 1.766799861009531 与 target-check/score
  完全一致，338 参数，sha256 `2935721a…`，~54 min。
- **真实尺度等价性**：同一 32 组 artifact 分别用进程内重算梯度（influence-smoke.json）
  与冻结梯度（influence-smoke-frozen.json）score：baseline 完全一致，
  per-question mean_score 相对差 ≤8e-6、per-group/component ≤2e-5（绝对差 ≤~3e-13），
  全部正负号与排序不变。该噪声与跨进程 group 梯度本底（norm 相对差 ~2e-8）一致，
  即任何两次独立 score 之间都存在的浮点非确定性，**不是 frozen gradient 引入的偏差**。
- 全量成本结论更新：score 每 shard 固定开销从"重算 target 梯度 ~50-100 min"降为
  "加载+digest 校验 6.4GB 约 2-3 min"；分片 score 用 `shard_score.py` +
  `merge_score_reports.py`（/tmp/sae_exec/formal/mech/，合并时校验各 shard 的
  frozen sha/actor/contract/target 一致性）。