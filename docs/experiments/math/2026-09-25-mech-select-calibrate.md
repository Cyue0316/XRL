# EXP-006-mech select + calibrate：短名单与新组校准

2026-09-25 启动。类型：`ab`（机制归因链的正跑：以 [全量初筛](2026-09-22-mechanism-screening-full.md)
的 `influence-full.json` 为输入，出 select 短名单并对短名单题做新组 one-step 校准）。

## 目的

初筛证明每题对 feature 1614 方向的瞬时因果压力可区分、可排序（正/负/零 190/237/2）。
本实验回答两个问题：

1. **短名单**：各难度层（层内归一化、不跨层比较）top 正分题是哪些？能否为每题配上
   合格的三类对照（norm-matched / negative / random-matched，按梯度范数 / reward /
   mixed rate / 长度匹配）？缺哪些单元格？
2. **校准**：初筛用的线性预测 `∇Fᵀ(−lr·g)` 能否预测**真实 AdamW 一步更新**后的方向位移
   （predicted vs observed，含 task-conditional 配对差）？即筛选排序是否能作为
   one-prompt 干预的置信输入。

## 数据与配置

- 输入：`/tmp/sae_exec/formal/mech/full/influence-full.json`（1,716 组 / 429 题，
  sha256 `6054a840…`，与 /mnt 正式迁移副本一致）。
- anchor / KL reference：`/home/admin/models/Qwen2.5-Math-1.5B`；bank / 字典 / target：
  `/tmp/sae_exec/formal/{bank, dict_k64_seed42_fixed, target.json}`（feature 1614，
  target_id `f7f50b8b…`，discovery）。
- 配置：`config/analysis/mechanisms_restart.json`（G=8、temp 1.0、low-var KL 1e-3、
  AdamW lr 1e-6、token-mean、microbatch=1）。
- select：`--count 2 --seed 42 --norm-ratio 1.25`（每层 top-2 正分题 × 4 条件；
  count 先收 2，如单元格缺失过多再按规则补扫，不回改初筛）。
- calibration 采样：`--phase calibration --groups-per-prompt 4 --seed 4200`，
  **新 rollout seeds 必须与 screening 1716 个 rollout_seed disjoint**（CLI fail-fast 校验），
  样本必须 ∈ screening 池（CLI fail-fast 校验）。

## 命令与产物

- select：`python -m xrl_analysis.mechanisms select --report full/influence-full.json
  --count 2 --seed 42 --output select/select-count2-seed42.json`
- calibration 采样（短名单题逐题单文件，同 screening 的 worker 口径）：
  `python -m xrl_analysis.mechanisms sample … --prompts <短名单单题文件>
  --groups-per-prompt 4 --phase calibration --seed 4200 --device cuda
  --output …/cal_qN/calibration`
- calibrate：`python -m xrl_analysis.mechanisms calibrate --model base --reference base
  --dictionary dict --bank bank --target target.json --groups <合并后的 calibration artifacts>
  --screening-report full/influence-full.json --config mechanisms_restart.json
  --device cuda --output …/calibration-count2.json`
- 产物目录：`/tmp/sae_exec/formal/mech/select/`；完成后随既有 `migrate_mech.sh` 路径归档。

## 预期核心指标

- select：各层 top-2 正分题及 4 条件配对表；`missing_cells`（若 norm 匹配池为空按
  norm_ratio 1.25 如实记缺，不放宽匹配造对照）。
- calibrate：total / task_zero / task_conditional 三分支的 predicted vs observed
  相关系数与绝对误差分布；`screening_sha256` 回连。

## 边界

- 校准仍是 **one-step AdamW** 位移，不是多步训练外推；task-conditional 是配对有限差分。
- frontier-hard 侧 mixed_rate 0.688：短名单 hard 单元的新组仍可能退化，
  退化组零梯度如实记录（不补采、不剔除后重打分）。
- select 的 status 明确为 discovery shortlist：**校准通过前不得把短名单题当确认级干预对象**。

## 结果（执行中回填）

### select 短名单（2026-09-25 10:45 完成）

`select-controls count=2 seed=42 norm-ratio=1.25` → **12 题短名单**
（4 正分题 + 8 对照题；`select/select-count2-seed42.json`）：

| 单元 | 正分题（matched_to） | 已配对照 | 缺失单元格 |
|---|---|---|---|
| frontier-easy #1 | 8562bf8e…（+6.89） | negative −11.30、random −9.65 | norm-matched（池干） |
| frontier-easy #2 | 55b745e8…（+6.04） | norm +0.32、negative −6.62、random −2.78 | — |
| frontier-hard #1 | c2fcae29…（+3.88） | negative −7.07、random −3.50 | norm-matched（池干） |
| frontier-hard #2 | d685d027…（+3.26，mixed 0.50） | random +2.74 | norm-matched（池干）、negative（池空） |

- 分数单位 ×1e−7。norm-matched 要求 |score| ≤ 0.2×正分题、梯度范数 ±1.25×、
  reward ±0.15、mixed ±0.25、长度 ±1.5×且异 family——三题的匹配池在严格阈值下为空，
  **如实记缺，不放宽造对照**。
- frontier-hard #2 自身 mixed 0.50：入选正分题的组也有半数退化，calibration 新组按同规则如实记录。
- `status: discovery shortlist`——校准通过前不作为确认级干预对象。

> **更正（2026-09-26）**：mech 候选池只含 frontier-easy（365）/ frontier-hard（64）两层。
> 本文早期版本把 cell 8562/55b7 的层写作"easy"、c2fc/d685 写作"hard"，均为层标签笔误，
> 实为 **frontier-easy / frontier-hard**；全部数值、样本与结论不受影响。

### calibration 采样（2026-09-25 10:47 启动，12 lane）

- 12 题全部映射回 screening spool 单题文件（字节一致拷贝到 `select/cal-prompts/`），
  满足"样本 ∈ screening 池"fail-fast。
- `sample --phase calibration --groups-per-prompt 4 --seed 4200`：rollout_seed 为 60-bit
  指纹派生（screening 1716 个互异），seed 4200 与 screening(42) disjoint（CLI fail-fast 兜底）。
- 前 8 题各占 GPU0–7，后 4 题复用 GPU0–3（一卡双 lane，同 screening 观察吞吐不叠加）；
  产物 `select/cal_out_qNNN/calibration/`。

### calibration 执行（2026-09-25 20:15 完成）

- 采样 12/12 落盘后按题平衡分 8 片（`cal-shards/shard_0..7`，4 片 ×2 题 + 4 片 ×1 题）；
  **分片与串行等价**：calibrate 每组两条分支都从同一 fresh 模型+optimizer anchor 起步，
  组间无依赖（同 score 分片逻辑）。
- 曾误加 CLI 不存在的 `--reference` 启动失败一次（calibrate 从 groups 内 `reference_id`
  与 screening 对账），修正后 8 卡并行 ~4.5h 完成，约 33 min/组（较 score 侧更慢，单组含
  2 条分支的 fp32 AdamW 真实更新 + target 读出）。
- 合并 `merge_cal_reports.py`：8 片身份字段全等断言（target / actor / contract /
  optimizer init / `screening_sha256`）→ 48 组去重 → `calibration_summary` 原函数重算全集。
- 产物：`select/{select-count2-seed42.json, calibration-count2-full.json}`，已随 `migrate_mech.sh`
  同步 /mnt（8.1G 树，influence-full sha256 复核 MATCH）。

### 校准结果（2026-09-25 回填）

**组级——机制数学成立（强结果）：**

| 分支 | informative 组 | sign agreement | Pearson | Spearman | MAE |
|---|---:|---:|---:|---:|---:|
| total（48 组） | 44 | **97.7%** | **0.994** | **0.989** | 3.8e−4 |
| task_zero | 0 | —（全零） | — | — | 0 |
| task_conditional | 44 | 97.7% | 0.994 | 0.989 | 3.8e−4 |

- `predicted = ∇F·Δθ_actual`（AdamW 实际位移）与 `observed = ΔF` 在组级几乎完全一致；
  **screening 的 一步线性分 `∇Fᵀ(−lr·g)` 对 observed 的 Spearman 仅 0.611**——初筛分
  只能做粗筛排序，进入干预前必须经 calibration 的位移级校准。
- `task_zero` 48 组 observed 精确为 0：本配置下 KL(regularization)+entropy 分支对一步
  位移贡献是**结构性为零**（KL reference=anchor=base、KL 恒 0；entropy_coefficient=0），
  这是结构与配置事实，不是"KL 无害"的普适发现；task_conditional ≡ total。

**题级——比 screening 均值暗示的弱（清醒结果）：**

- 新组重采样显示题级效应方差大：多数题的 4 组 observed 范围跨越 ±1e-3，为数倍于题级均值；
  pos_share（正效应组占比）多数在 0.25–0.75，少数组正负翻转。
- frontier-easy 正分题 #2（55b7 起 +6.04）表现最好：新组 observed 均值 +8.3e-4、pos_share 0.75；
  frontier-easy #1（8562 起 +6.89）pos_share 0.50。
- **frontier-hard #2（d685 起 +3.26）符号整体翻转**：新组 observed 均值 −6.7e-4——其 screening
  mixed 0.50 的半退化信号在新组中不稳定，与"携带 std 与组数、不按均值单值排"的 select
  纪律一致。
- 对照题也不安分：最强负分题（23b9 起 −11.30）在新组均值 +1.0e-3 翻正。
  **题身份不是稳定效应单位；组才是**——new-group 的 rollout 组合成主导一步效应量级。

**逐题校准数据（可从 `calibration-count2-full.json` + `select-count2-seed42.json` 离线复算；**
scr 分单位 ×1e−7，cal 为 task_conditional 分支、新组 4 组）：

| 题目 | 层 | screening 分 | cal predicted 均值 | cal observed 均值 | observed 范围 | 正效应组占比 |
|---|---|---:|---:|---:|---:|---:|
| d19b2823…（rnd，cell 55b7） | frontier-easy | −2.78 | +7.87e−04 | +1.09e−03 | −1.03e−03 ~ +2.56e−03 | 0.75 |
| 23b9a77b…（neg，cell 8562） | frontier-easy | −11.30 | +6.60e−04 | +1.02e−03 | −1.69e−03 ~ +3.24e−03 | 0.50 |
| 55b745e8…（POS） | frontier-easy | +6.04 | +5.37e−04 | +8.25e−04 | −1.00e−03 ~ +2.66e−03 | 0.75 |
| 8562bf8e…（POS） | frontier-easy | +6.89 | +5.84e−04 | +6.73e−04 | −1.14e−03 ~ +3.83e−03 | 0.50 |
| c2fcae29…（POS） | frontier-hard | +3.88 | +4.14e−04 | +5.73e−04 | 0 ~ +1.50e−03 | 0.50 |
| 83617ee1…（neg，cell 55b7） | frontier-easy | −6.62 | +1.15e−04 | +2.00e−04 | −6.06e−04 ~ +1.30e−03 | 0.50 |
| 42b7d87c…（rnd，cell c2fc） | frontier-hard | −3.50 | −6.43e−05 | −9.45e−05 | −2.74e−03 ~ +1.96e−03 | 0.50 |
| e278b74b…（rnd，cell 8562） | frontier-easy | −9.65 | −1.97e−04 | −2.25e−04 | −1.03e−03 ~ +1.91e−03 | 0.25 |
| de515e7a…（rnd，cell d685） | frontier-hard | +2.74 | −1.79e−04 | −2.70e−04 | −6.01e−04 ~ 0 | 0.00 |
| 673eeb7b…（neg，cell c2fc） | frontier-hard | −7.07 | −3.24e−04 | −4.87e−04 | −1.81e−03 ~ +1.59e−03 | 0.25 |
| 42859653…（nrm，cell 55b7） | frontier-easy | +0.32 | −4.02e−04 | −5.86e−04 | −1.72e−03 ~ +9.14e−05 | 0.25 |
| d685d027…（POS） | frontier-hard | +3.26 | **−4.86e−04** | **−6.70e−04** | −2.26e−03 ~ +1.13e−03 | 0.50 |

按 matched 单元（题）聚合（n=每组 4）：cell 8562（POS +6.73e−04 / neg +1.02e−03 / rnd
−2.25e−04）；cell 55b7（POS +8.25e−04 / nrm −5.86e−04 / neg +2.00e−04 / rnd
+1.09e−03）；cell c2fc（POS +5.73e−04 含一个零梯度退化组 / neg −4.87e−04 / rnd
−9.45e−05）；cell d685（POS **−6.70e−04** / rnd −2.70e−04）。

**直接结论：**

1. 组级校准通过：same-anchor 同组预测可靠（0.994/0.989），one-prompt 干预可以使用
   "先采组 → 校准预测 → 再更新"的可信工作流。
2. screening 分是**粗筛**（对 observed Spearman 0.611），不能直接当效应序——短名单入选
   题必须经 like this 的位移级校准。
3. 因果单位应为**组**（one group = 一次更新事件），题级只作为组的分层来源；
   后续 one-prompt 对照设计（EXP-006 尾段）应按 select 的 matched 组配对，并以
   组级 predicted 为剂量参考。
4. frontier-hard 层正分题信号弱的结论再次被新组证据支持（1 题翻转、1 题含退化零组），
   frontier-hard 层若要进入干预须先解决 G=16 的有效组问题。

**边界声明：** 单 base-model 锚点单 seed 抽样；48 组仅覆盖 12 题；observed 全部是一步位移、
不是多步训练外推。短名单 status 仍是 discovery，**本校准不把任何题升级为确认级干预对象**；
对照组题在新组中出现的符号翻转是当前最重要的开放问题（指向组内奖励结构的耦合，非题难度本身）。

### frontier-hard 精排采样（2026-09-26 07:15 启动，G=16，GPU6/7）

按初筛边界的既定预案（"hard 层有效信号过少 → 精排阶段用 `--groups-per-prompt 16`，
不回改初筛"）：对两个 frontier-hard 正分题 c2fcae29（q335）与 d685d027（q367）各采
**16 组**（`--phase calibration --groups-per-prompt 16 --seed 4200`，与既有 rollout_seed
空间一致地 disjoint、样本 ∈ 池 fail-fast 不变）。产出把两题 pos_share/方向从 4 组初值
收紧到 16 组，判定 frontier-hard 层可否进 one-prompt 干预；完成后并入 calib 判据，
不新建实验组。产物 `mech/g16/out_qNNN/calibration/`。
