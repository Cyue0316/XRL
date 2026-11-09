# Math：EXP-004 全量 natural 基线复跑（math 分支）

> 状态：**seed42 completed**（2026-09-04 03:49 存完 `global_step_117`，117/117 步，
> `train_batch_size=64` 口径）；逐步训练动态分析 + HTML 报告 completed（2026-09-04）。
> seed43/44 未启动。
> 实验编号：EXP-004（math 分支）
> 上位方案：[`../2026-08-31-rlvr-difficulty-mechanism-attribution-plan.md`](../2026-08-31-rlvr-difficulty-mechanism-attribution-plan.md)

## 实验类型

`baseline`——exp04 风格复跑：全量 MATH natural 分布 + 完整 instrumentation 的正式基线。

## 目标

- 用 MATH 数据集在 natural 混合分布上建立 EXP-004 训练动态基线（全量 7,500 题，1 epoch）；
- 沿用 gsm8k strict 复跑的口径与 instrumentation 约定：稳定 `sample_id`、逐 trajectory dump、
  分桶梯度分析；
- 保存频率：seed 42 每 step 存 ckpt（供后续机制定位 / 任意步离线补测），其它 seed 每 10 step
  存一次。

## 数据与前置

- 训练源：`/ossfs/workspace/XRL/datasets/math/Qwen2.5-Math-1.5B_mixk/mix_difficulty.parquet`
  （EXP-002 产物，7,500 题 × 1,024 rollout，带 mix@k 与 `difficulty_raw_success_rate` 等字段）。
- prep：`scripts/prep_math_exp004.py` 按 Plan §2 五层映射补 `difficulty_layer`，产物落
  `/mnt/amedelastic-et117-aidc/common/binzhou.cy/dataset/math/EXP-004/train.parquet`。
- manifest：`/mnt/.../dataset/math/EXP-004/_data_manifest.json`
  （train 7,500；difficulty_layer 分布 easy 4,159 / frontier-easy 1,396 / frontier-hard 830 /
  hard 940 / intractable 175，missing 0）。
- 固定评测：`datasets/math500|aime2024|amc|minervamath|olympiadbench/test.parquet`（官方完整 test，
  与训练数据同源；`filter_overlong_prompts=True` 后合计 1,557 题）。

## 命令与配置（b64 run 实际执行口径，2026-09-04 核实）

- 命令：`SEED=42 bash train_scripts/qwen2.5_math_1.5b_math.sh`（逐 seed 串行）。
  **注意：实际用的是通用脚本 `qwen2.5_math_1.5b_math.sh`；本文档早前引用的
  `qwen2.5_math_1.5b_math_exp04.sh` 不存在。**
- 关键配置：GRPO / math / natural / base 1.5B；
  **`train_batch_size=64`（与 gsm8k exp04 复跑口径一致）**，`rollout.n=8` / `mini=32` /
  `micro=4` / log_prob/ref log_prob micro=4 / `lr=3e-6 cosine` / `KL 0.001 low_var` /
  `entropy 0`；`max_prompt_length=1024` / `max_response_length=3072`；`total_epochs=1`。
- **总步数 = 117**（7,500 / 64，尾批 12 题丢弃）。
- instrumentation：`test_freq=1`（**每步**固定评测 1,557 题逐样本 dump）、
  `gradient.every=1`（**每步**分桶梯度，bucket_field=`difficulty_layer`，
  buckets=[intractable,hard,frontier-hard,frontier-easy,easy]，min_bucket_size=8）、
  `rollout_data_dir` / `validation_data_dir` 逐 trajectory dump（含 `difficulty_layer`）。
- 保存：seed42 → `save_freq=1` + `save_contents=['model']`（117 个逐步 ckpt、去 optimizer，
  HF config/tokenizer 仍随 `huggingface/` 子目录落盘）；seed43/44 → `save_freq=10`；
  `resume_mode=auto`。
- probe：未启用（math 固定 probe 集未冻结；117 个逐步 ckpt 已落盘，可任意步离线补测）。
- 每步耗时 ~190 s（其中固定评测 ~75 s、分桶梯度 ~55-63 s），全程 ~6.2 h。

## 运行记录（seed42，b64）

- 2026-09-03 21:34 启动（TensorBoard 已按 runbook 路由到本地块设备，无旧 run 的 EIO 崩溃），
  单次连续运行，2026-09-04 03:49 完成 step 117 并存档，exit 正常。
- 训练日志：`/mnt/.../logs/XRL/grpo/natural_math_Qwen2.5-Math-1.5B_seed42.log`。

## 产物

- checkpoint：`/mnt/.../ckpt/XRL/math/natural/seeds/seed42/checkpoints/global_step_{1..117}`
  （117 个逐步 ckpt，FSDP 8 分片 + HF tokenizer/config；权重合并需 `verl.model_merger`）。
- analysis：`/mnt/.../ckpt/XRL/EXP-004-math/seeds/seed42/analysis_artifacts/`
  `rollouts/train/{1..117}.jsonl`、`rollouts/validation/{0..117}.jsonl`、
  `gradients/step={1..117}/bucket_metrics.jsonl`。
- 报告与图表：`analysis_artifacts/reports/b64/exp004_b64_report.html`（自包含单文件，
  明暗双主题，hover 读数 + 表视图）+ `reports/b64/{validation_summary.csv, sample_onset.csv,
  correct_matrix.csv, train_layer_metrics.csv, gradient_buckets.csv, fig_*.png}`。
- 脚本：`scripts/analyze_math_exp004_b64.py`（分析 + CSV/PNG）、
  `scripts/report_math_exp004_b64.py`（HTML 报告，复用 dense 报告的样式与图表运行时）。
- 核心指标：val greedy pass@1（math500 / aime / amc / minervamath / olympiadbench，逐步）、
  逐样本 onset、分桶 grad_norm、分层 acc/nzadv。

## 结论（seed42，b64，单 seed）

训练 loop 内逐步固定评测（greedy pass@1，逐样本 dump 复算；step 117 分集数值与训练日志
val-core 指标逐项一致，step 116 抽检一致）：

| test 集 | n | step 0（base） | step 117（final） | 峰值（step） | Δ(final-base) |
|---|---|---|---|---|---|
| MATH-500 | 500 | 0.650 | 0.702 | 0.724（114） | +0.052 |
| AIME 2024 | 30 | 0.100 | 0.133 | 0.200（47） | +0.033 |
| AMC | 83 | 0.422 | 0.446 | 0.494（111） | +0.024 |
| MinervaMath | 272 | 0.177 | 0.254 | 0.272（114） | +0.077 |
| OlympiadBench | 672 | 0.320 | 0.362 | 0.374（103） | +0.042 |
| **整体** | 1,557 | 0.402 | **0.452** | **0.463（114）** | +0.050 |

1. **曲线形状**：整体增益不再集中于前半段——step 10 达 0.426 后缓慢爬升，峰值 0.463 出现在
   step 114（97% epoch），末 3 步轻微回落至 0.452；step 1 短暂下挖至 0.390
   （主因 AIME 0.100→0.033，小集噪声）。与旧 58 步 run（batch=128）按 epoch 进度对齐后形状与
   终点接近（旧 run 终点 0.465 TP1 / 0.463 TP8），但旧 run 增益在 ~43% epoch 即达终值水平，
   本 run 全程持续上行——更小批量（更多梯度步）把增益摊到了整个 epoch。
2. **分集动态**：MATH-500 / MinervaMath / OlympiadBench 到训练末尾仍在创新高或贴近峰值；
   AMC 峰值在 step 111（0.494）后回落；AIME 全程 0.033–0.200 波动（n=30，±1 题噪声），
   但本 run 有 3 题达到稳定 onset（旧 run 为 0）。
3. **逐样本 onset**（stay_frac=0.8，互斥且穷尽，n=1,557）：始终正确 489（31.4%）·
   学会 177（11.4%，中位 onset step 11）· 遗忘 88（5.7%）· base 正确但波动 49（3.1%）·
   始终未稳定掌握 754（48.4%）。学会样本中 116/177（66%）onset 后平均正确率 <0.9
   （含 ~6% 逐步翻转噪声成分，视为上限）。分集学会数（中位 onset）：MATH-500 60（5）/
   MinervaMath 35（14）/ OlympiadBench 68（20）/ AMC 11（80）/ AIME24 3（117）——
   新增掌握集中在 MATH-500 与 OlympiadBench，且 onset 时间比旧 run（中位 8）更分散。
4. **训练侧难度层动态**（train rollout，5 步滑动）：easy 层 acc 0.703→0.933、非零 advantage
   比例 0.875→0.244（掌握后信号塌缩）；frontier-easy acc 0.288→0.781、nzadv 0.923→0.625；
   frontier-hard acc 0.250→0.350、nzadv 1.000→0.800；hard acc 0.025→0.100、nzadv
   0.200→0.400；intractable 近全程无信号（89 个含样本的步中仅 step 13/63/111 有答对，
   单步 acc 4.2%–18.8%，全程均值 0.33%）。
   **学习前沿 onset**（滑动 acc 首次持续 5 步 ≥ 0.5，同 gsm8k exp004 报告口径）：
   **easy onset=1**（初始 0.703 即达标）→ **frontier-easy onset=6**（末步 0.781，峰值 0.854）→
   frontier-hard 未持续达标（末步 0.350，单步峰值 0.688 但无法维持）→ hard 未达标
   （末步 0.100，峰值 0.229）→ intractable 未达标（峰值 0.188，仅 89/117 步有样本）。
   对照 gsm8k seed42 的 easy(1)→frontier-easy(6)→frontier-hard(17)→hard(32)：math 上学习前沿
   只推进到 frontier-easy，frontier-hard 及以下整个 1 epoch 都未进入"稳定学会"区，
   与固定评测上 AIME 近零新增互证。
5. **分桶梯度动态**（每步各桶独立 backward 的 task grad_norm）：easy 桶 0.285→0.099
   随掌握衰减；frontier-easy 0.155→0.198 与 frontier-hard 0.270→0.191 全程保持高位；
   hard 0.102→0.151 缓升；intractable 仅在与答对重合的 step 13/63/111 出现非零梯度
   （0.193 / 0.093 / 0.728），其余步为 0 或桶内无样本。有效梯度信号随训练由 easy 向
   frontier 迁移，与固定评测的增益来源一致。
6. **intractable 标签的非恒定性**：base 模型 1,024 次采样 0 对的 intractable 样本，训练中
   在 step 13/63/111 被当时策略偶然解出（单步 8-rollout 组内 acc 4.2%–18.8%），并立即产生
   组内非零 advantage 与对应梯度尖峰——静态难度标签是 base 策略的快照，不是样本的固有属性，
   为 EXP-005 按层隔离训练提供了直接干预靶点。

### 诊断：intractable 偶发答对的归因（2026-09-04）

逐条检查了 3 个"intractable 被答对"事件（train dump 中全部 6 条 score=1 轨迹，共 3 个样本），
确认存在**三种不同机制**，并非统一原因：

1. **GT 格式陷阱（标签噪声）——index 6390（Lyndy 调查题，step 63，2/8 答对）**。
   题目本身平凡（300 人中 30 人养猫 → 10%），GT 为 `"10\%"`。math_verify 判分极严格：
   `\boxed{10\%}` 判 1，而 `\boxed{10}`、`\boxed{10%}`（无反斜杠）、`\boxed{10.0\%}` 均判 0
   （本地复算验证）。step 63 全部 8 条 rollout 都算出了 10，仅 boxed 形式不同：
   5 条 `\boxed{10}` → 0 分，2 条 `\boxed{10\%}` → 1 分，1 条 `\boxed{10.0\%}` → 0 分。
   base 模型对"what percent"类问题的习惯是 box 裸数字 → 1,024 次全判 0 → 被误标 intractable。
   训练中 step 1–62 已训过 18 个 GT 含 `\%` 的样本（分布在 easy/frontier/hard 层），
   其奖励信号（带 % 的 rollout 得正 advantage，不带 % 得负 advantage）推动模型输出 `%` 形式，
   泛化到了这个从未见过的样本上——**RL 学到了评分器的格式偏好，属于格式泛化而非能力提升**。
   统计佐证：含 % GT 样本的 rollout 中 box 带 % 的比例从 step 1–39 的 41% 升至 step 80–117 的 52%。
2. **预训练答案记忆 + 虚构推理过程——index 2131（AIME 2006 立方体塔，GT=458，step 13，
   1/8 答对）**。答对的 rollout 写出一段 DP 代码并声称其输出 458，但实际执行该代码输出 21
   （本地复跑验证）；同组其余 7 条 rollout 给出 4/536/0/243/570/330/435 等无依据猜测。
   458 恰为该 AIME 真题的公开答案——这是预训练记忆在 RL 锐化后的偶发浮现，
   伴随虚构的执行轨迹，**不是可复现的解题能力**。
3. **打标-训练解码口径不一致导致的"假 intractable"——index 3777（递推数列 b₂₀=2⁴¹⁸¹，
   GT=`2^{4181}`，step 111，3/8 答对）**。答对的 3 条 rollout 均正确推出 b_n=2^{F_{n-1}}、
   F₁₉=4181 并以闭式作答（推导真实）；但 ckpt probe（n=64–256，T=1.0）表明
   **base 模型在训练温度下本就有 ~2.0% 的求解率（5/256，推导同样正确）**，
   "intractable@1024" 标签来自打标时的 T=0.7/top_p=0.8/top_k=20 采样——该配置下
   base 89% 的概率落入"十进制展开 2⁴¹⁸¹"的死路（probe 57/64），罕见的闭式路径被
   截断 → 0/1024。训练 rollout 用 T=1.0 全采样，该路径自然浮现；step 111 的 3/8
   是相对 p≈2% 的正涨落（step 110 ckpt probe 仅 1.6%），经 +1.2 advantage 强化后
   step 117 也仅 2.7%（不显著）。**即：此例不是 RL 涌现的能力，而是难度标签的
   解码口径与训练 rollout 不同源造成的伪 intractable 样本。**
   （2026-09-04 修正：早前版本曾将此例归因为"真实能力涌现"，probe 证据否定了该解读。）

**对 EXP-005 的影响**：
(a) intractable 桶（175 题）中存在 GT 格式陷阱型标签噪声——GT 含 `%` 的 7 题、
含 `\text{}`/单位的 8 题、逗号数字 4 题、`$` 1 题，共 20/175（11.4%）。
用这些"intractable"样本做难度隔离实验会污染结论（模型其实能学会其中一部分，
且奖励的是格式而非能力）。建议构建 EXP-005 子集前对 intractable 桶做 GT 归一化重打分
或剔除格式陷阱样本。
(b) 更系统的口径问题：mix@k 打标采样为 T=0.7/top_p=0.8/top_k=20，而训练 rollout 为
T=1.0/top_p=1/top_k=-1——低温截断会系统性低估模型的可达正确率，把"低温不可解"误判为
"不可解"。按评测对齐纪律（离线难度、在线训练、固定评测必须同源），EXP-005 打标应与
训练 rollout 解码参数对齐（T=1.0），否则难度分桶（尤其 intractable/hard 边界）存在
系统性偏差。

诊断 probe 产物：`scripts/probe_exp004_b3777.py`（单题多 ckpt 采样 + math_verify 打分 +
失败模式分类）；逐条输出与 summary 在本地 `/home/admin/probe_b3777/`
（base @ T=0.7/T=1.0，step 30/60/90/110/111/117 @ T=1.0；合并权重评完即删）。

## 历史：58 步 batch=128 首跑（已被 b64 复跑取代）

> 以下记录的是 2026-09-03 完成的首跑（`train_batch_size=128`，58 步）。因 batch 口径与
> gsm8k exp04（batch=64）不一致，2026-09-03 晚以 batch=64 重跑（即上文主结果），
> 该 run 的 rollouts / gradients / checkpoints 已被同路径覆盖，仅保留其
> `dense_validation/` 离线评测与 `reports/dense_eval/` 报告。**其跨解码栈校准结论仍然有效，
> 并被 b64 报告沿用为噪声底参考。**

- 首跑于 2026-09-03 完成 58/58 步；期间两次在存完 ckpt 后 `logger.log` 崩溃
  （Alluxio FUSE 上 TensorBoard 高频小追加写 EIO），改 `TENSORBOARD_DIR` 到本地块设备后续跑。
  该问题已在 runbook 固化，b64 run 未再出现。
- 首跑训练内 val（test_freq=10）：整体 0.402→0.463；MATH-500 0.650→0.734；AIME 持平 0.100；
  MinervaMath 0.177→0.265；AMC 0.422→0.482；OlympiadBench 0.320→0.356。
- 58-ckpt 密集离线评测（`scripts/eval_math_exp004_ckpt.py` + `dense_eval_exp004_driver.py`，
  vLLM TP1 greedy，58/58 步 × 1,557 题）：overall 0.4021→0.4650，增益集中在前 ~25 步；
  40+ 步后三个非 MATH-500 集轻微回落而 MATH-500 继续上行（疑似分布内过拟合信号）。
- **口径校准（2026-09-03，step 58 对照训练 dump）**：逐样本 score 一致率 94.2%
  （1,466/1,557）；91 个翻转样本 45 降 46 升，无方向性偏差；整体 pass@1 0.4650 vs 训练
  0.463（+0.002），各集最大 |Δ|≤0.033（AIME n=30，±1 题）。文本逐字一致率仅 24.9%：
  greedy 下 TP8（训练 rollout）与 TP1（离线）kernel 归约顺序不同，近平局 token 翻转在长
  生成中级联——**逐样本翻转噪声底 ~6%，聚合指标无系统偏差**。
- 首跑逐样本 onset（TP1 口径）：始终正确 502（32.2%）· 学会 184（11.8%，中位 onset 8）·
  遗忘 81（5.2%）· 波动 43（2.8%）· 未稳定掌握 747（48.0%）；AIME24 零新增。
- 产物：`analysis_artifacts/dense_validation/{1..58}.jsonl` + `{step}.summary.json`、
  `reports/dense_eval/exp004_dense_report.html`（含完整口径说明）、
  `reports/dense_eval/{dense_validation_summary.csv, sample_onset.csv, fig_*.png}`；
  脚本 `scripts/analyze_math_exp004_dense.py`、`scripts/report_math_exp004_dense.py`。
- 注：analyze 脚本 stdout 的 "always correct" 曾因运算符优先级
  （`a & b == 0` 解析为 `(a & b) == 0`）误报为 1513，已修复；互斥分类以显式括号且
  排除末步答错者为准。

## 待办

- seed43 / seed44 尚未启动（沿用当前脚本时 `save_freq=10`；b64 口径下为 117 步）。
- probe 集冻结后补测（117 个逐步 ckpt 支持任意步回放）。
