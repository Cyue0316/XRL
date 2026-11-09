# 实验索引

> 更新：2026-09-20，同步 Git `35c5644`。本页只记录真实实验、已提交结果与下一步。
> 本次整合未重新计算服务器原始产物。统一研究设计、开源依据与 ChatGPT RLVR 内容见
> [XRL × RLVR 方案](../rlvr/README.md)；运行命令与环境见 [runbook](../runbook.md)。

## 当前主线

研究**不同难度样本如何改变 RLVR 优化过程、模型内部表征，以及哪些样本通过这些变化影响跨题迁移**。
证据顺序为 full-natural RL → difficulty-isolated subset RL → mixed-distribution RL →
固定文本动态与共享 SAE → targeted one-prompt 与混合背景干预。

**当前唯一 GPU 主目标是 EXP-005b seed42 四臂。**
EXP-005a 已完成六臂 × seeds42/43/44，共18 run（记录完成日2026-09-12）。
EXP-005b 数据冻结、smoke通过，Git记录为fleet进行中；先跑seed42，43/44是后续扩展。
D0/D1工具实现与只读校准可以准备，正式机制实验仍逐项检查Gate M2。
RAGEN正式实验保持design-only，直到Math Gate M3通过。

- [Math 总方案及运行记录](math/2026-08-31-difficulty-dynamics-attribution-plan.md)
- [EXP-005b 当前实验](math/2026-09-20-exp005b-mixed-ratios.md)
- [第三章末尾最小单步迁移示例（2026-09-23 远程执行完成，四类 4×4，校准 16/16；2026-09-24 SAE 桥接校准 16/16）](math/2026-09-23-chapter3-minimal-transfer-example.md)
- [第四章特征统计与轨迹运行（2026-09-24 启动，步长3抽样 240 状态 + base）](math/2026-09-24-chapter4-feature-dynamics.md)
- [统一后的D0–D9方案](../rlvr/README.md)
- [原probe64工程校准runbook](math/2026-09-07-exp006-single-seed-remote-runbook.md)
- [RAGEN后续设计](agentic/2026-08-31-ragen-difficulty-dynamics-attribution-plan.md)

## 当前结论与证据边界

### EXP-005a：三 seed 已完成

来源：`35c5644`提交的跨seed记录与
`scripts/analyze_math_exp005a_3seeds.py` /
`scripts/report_math_exp005a_3seeds.py`。
完整报告在服务器
`/mnt/.../ckpt/XRL/EXP-005-math/reports/exp005a_math_3seeds_full.html`，
不代表该报告和原始数据已下载到本地。

| MATH-500，subset−对应matched | 三seed平均差 | 已记录的不确定性 |
|---|---:|---|
| easy-only | 约−0.015 | 三seed全负；配对t 95% CI跨0 |
| frontier-only | 约+0.004 | 未建立稳定正收益；配对t 95% CI跨0 |
| hard-only | 约−0.029 | 三seed全负；配对t 95% CI跨0 |

**当前配置下未检出难度隔离带来的稳定端到端正收益。**
n=3且区间较宽，不等于证明等效、零效应或普遍伤害。
此前把三seed的[min,max]标成95%CI的口径已更正；配对t使用df=2。

过程观察：frontier-only的frontier-hard probe acc约0.453；
hard-only的easy probe约0.897，matched约0.931；hard-only熵与长度保持较高，
未达到既定持续正确率onset；intractable改善有限。
这些用于选择机制分析目标。“卡探索态”“只学格式”等仍是待验证解释。

### EXP-006-mech-screen：429 题全量归因初筛完成（2026-09-25）

对每道候选题量化"一步 GRPO 更新对 feature 1614 机制方向的瞬时因果压力"
（`∇Fᵀ(−lr·g)`，4 组 × G=8，anchor=base），产出 `influence-full.json`
（1,716 组 / 429 题，已正式迁移 /mnt，sha256 MATCH；完整报告见
[HTML 报告](math/exp006-mech-screen-report.html)）。

- **初筛信号可用**：正/负/零分 190/237/2，尾部横跨一个量级
  （+6.89e−07 ~ −1.58e−06），题目对机制方向的瞬时压力可区分、可排序，
  `select` 有可用输入。
- **难度层分离清晰**：mixed_group_rate frontier-easy 0.934 vs frontier-hard 0.688——frontier-hard 侧
  三成组退化（组内全对/全错 → 零梯度）是采样能力限制而非题目无效应，
  精排按预案 hard 层 G=16，不回改初筛。
- **select 纪律**：分数由 lr=1e−6 线性内积定义（~1e−8–1e−6），只能题间
  相对比较；极值题组内 std 与均值同量级，短名单必须携带 std 与组数，
  2 零分题（reward 全零）按无效样本剔除。
- **方法边界沿用 smoke**：一步线性近似非 Adam 实际位移；KL 项接近 0。

### EXP-006-mech-oneprompt：one-prompt 多步干预（2026-09-26）——题身份不可作干预手段

来源：5 题（cell 55b7 的正分题 + 三类 matched 对照 + task-zero/no-update 结构臂）×
8 步真实 GRPO 更新，21 条 trace（产物 `mech/oneprompt/`）。详见
[实验组文档](math/2026-09-26-mech-oneprompt.md)。

- **一步校准在首步成立**：55b7 首步 +1.1e-3（calib +8.3e-4 同号）；8361/4285 整条
  轨迹与 calib 方向一致——**方向命中 calib 3/4 vs screening 1/4**，层级判别与
  mech-calib 的"粗筛只做排序"结论闭环。
- **多步净效应不作题身份可外推**：最优"治疗"题 55b7 山形转折净 −7.1e-3；norm-matched
  "等剂量无方向"对照反而跌最深（−1.7e-2）；负分题 8361 全程稳定 +2.5e-3。
  组内奖励结构主导累积方向（mech-calib 结论的多步 on-policy 版本）。
- **task-zero/no-update 结构零 4 次精确复核**——测量无漂移，效应确属 task 梯度。
- 干预设计的正确单位收紧为"组构成"：下一步走 task-weights 组构成控制与多 seed 复现。

### EXP-006-mech-calib：短名单校准完成（2026-09-25）——因果单位是组，不是题

来源：`select-count2-seed42.json` + 48 组新组（seed 4200，与 screening disjoint）
`calibration-count2-full.json`。部署纪律与边界见
[实验组文档](math/2026-09-25-mech-select-calibrate.md)。

- **组级机制数学成立**：same-anchor 同组 `∇F·Δθ_actual` vs observed
  Pearson 0.994、sign agreement 97.7%（44/48 informative）。one-prompt 干预可用
  "先采组 → 校准预测 → 再更新"工作流。
- **screening 分只是粗筛**：一步线性分对 observed Spearman 仅 0.611；
  短名单入选必须经位移级校准，不得直接当效应序使用。
- **题级符号不稳定**：frontier-hard #2 正分题新组翻转（−6.7e-4）、最强负分对照翻正——
  new-group 的 rollout 组合成主导一步效应，**因果单位应为组（一次更新事件）**，
  题身份只作分层来源；这直接约束后续 one-prompt 对照设计（按组配对、组级 predicted 为剂量参考）。
- `task_zero` 48 组全零是结构事实（KL reference=anchor、entropy=0），非普适结论。

### EXP-006-rep-diffmap：难度→特征映射 P0（2026-09-26）——弥散背景 + 1614 锚点

来源：base readout 三切片（discovery 514 / validation 258 / confirmation 507 题 ×
12,288 特征）逐级验证，产物 `rep_diffmap/p0a|p0b/`。详见
[实验组文档](math/2026-09-25-rep-diffmap.md)。

- **难度表征是弥散的**：族级 max-t 校正下零单特征显著；全特征 4 类判别在独立切片
  复现（macro-acc 0.43–0.47 vs chance 0.25）。
- **1614 是唯一稳定的难度锚点**：firing 随难度单调（easy→hard 0.30→0.69），4 层 ×
  3 切片方向全一致，easy/hard 层效应量全表 #1 且跨切片稳定——机制链 target 与难度
  分层在表征层面直接桥接（方向/排序级、非因果、非族级显著）。
- **层结论分级**：easy/hard 签名完全可重复；frontier-hard 可重复但贴近 hard；
  frontier-easy 签名不重复，作为独立表征类不成立。
- 逐题 top-64 特征集已导出（"每题激活哪些特征"的读数表）；P1（429 候选题池一致性
  核对）留作后续。

### EXP-004与判分/后端边界

- GSM8K EXP-004a flexible三个seed完成，128题评测上的final greedy pass@1为
  0.891/0.859/0.828，起点0.633；strict A/B亦完成，0.000→0.820/0.867/0.859。
  strict格式自举成立，但不能与不同grader结果混为同一难度轴。
- MATH EXP-004 batch64 seed42完成117个trainer steps：
  整体1,557题0.402→0.452（峰值0.463 @114），MATH-500 0.650→0.702。
  已有逐步validation与分桶梯度；不能替代EXP-005b natural三seed。
- TP8↔TP1约6%是**逐题结果不一致率**，不是准确率均值的标准误，也不能直接导出
  “Δ<0.03一律无效”。比较时固定backend，分别报告同题配对、重复推理与RL seed间不确定性。
- 当前EXP-005a脚本batch64/minibatch32/G8/ppo_epochs1通常每trainer step包含
  两次actor optimizer update；这是源码推断，历史resolved config仍须核验。
  相邻权重称checkpoint interval；正式逐次更新归因记录实际optimizer计数。

## 实验组索引

| 编号 | 主题 / 类型 | 文档 | 当前记录 |
|---|---|---|---|
| EXP-001 | GSM8K mix@k / smoke+baseline | [分桶记录](gsm8k/2026-08-20-mixk-selection-gsm8k.md) | 7,473题×1,024 rollout完成；22非空桶；easy侧约77% |
| EXP-002 | MATH mix@k / baseline | [分桶记录](math/2026-08-23-mixk-selection-math.md) | 09-04 EXP-005-math准备记录已核实mix_summary为7,500题×1,024；原文保留早期运行状态 |
| EXP-003 | RAGEN trajectory selection / integration | [集成记录](agentic/2026-08-24-ragen-selection.md) | bandit/frozenlake/sokoban各10,000状态×1,024 trajectory分桶完成；仅前置集成 |
| EXP-004 | GSM8K难度训练动态 / instrumentation+observational | [Math总记录](math/2026-08-31-difficulty-dynamics-attribution-plan.md) | flexible与strict A/B各三seed完成；M1已于09-01通过 |
| EXP-004-math | MATH natural / baseline | [自然基线记录](math/2026-09-02-math-exp004-natural-baseline.md) | batch64 seed42 117步完成；旧batch128 58步保留历史，backend差异校准仍作参考 |
| EXP-005a | MATH单难度子集 / causal training | [六臂记录](math/2026-08-31-difficulty-dynamics-attribution-plan.md) | **6臂×3seed=18run完成**；结果见本页 |
| EXP-005b | MATH难度混合配比 / ab | [混合配比记录](math/2026-09-20-exp005b-mixed-ratios.md) | 数据冻结、smoke通过；**当前seed42×4臂进行中** |
| EXP-006 | SAE/J-Lens/influence/one-prompt / mechanism+intervention | [统一实施方案](../rlvr/README.md) | D0/D1准备；正式M2待逐项确认；共享SAE与归因/干预闭环尚未完成 |
| EXP-006-sae-smoke | 共享SAE首次GPU pilot / smoke+engineering | [pilot smoke记录](math/2026-09-22-shared-sae-pilot-smoke.md) | 正式语料+8字典完成，**k64 seed42冻结**（EV 0.829、dead 0）；delta_nmse≈5 为已知边界 |
| EXP-006-mech-smoke | 机制链首轮GPU smoke / smoke+engineering | [机制链smoke记录](math/2026-09-22-mechanism-chain-smoke.md) | **链路跑通**：target-check（random rel_err 3.8%）、cards、8题×4组初筛→score 端到端完成；feature 1614 语义候选记录 |
| EXP-006-mech-screen | 全量429题归因初筛 / ab | [全量初筛记录](math/2026-09-22-mechanism-screening-full.md) · [HTML 报告](math/exp006-mech-screen-report.html) | **完成（09-25）**：429/429 采样→8片score→`influence-full.json`（1716组）并正式迁移/mnt（sha256 MATCH）；正/负/零 190/237/2，mixed_rate frontier-easy 0.934 / frontier-hard 0.688，frontier-hard 退化组率仍高（按预案精排G=16）；select 短名单待做 |
| EXP-006-ut | 难度条件化update transfer分解（S/K/I）/ mechanism analysis | [S/K/I分解记录](math/2026-09-22-update-transfer-decomposition.md) | 三臂d2probe 8步 + fp32单盘分析执行中；单seed discovery级 |
| EXP-006-mech-calib | select 短名单 + 新组 one-step 校准 / ab | [select+calibrate记录](math/2026-09-25-mech-select-calibrate.md) | **完成（09-25 20:15）**：12 题短名单（4 正分 + 8 对照，4 缺失单元格如实记录）+ 48 组新组校准；**组级 predicted-observed Pearson 0.994 / sign 97.7%，screening 粗筛分对 observed 仅 Spearman 0.611**；题级符号在新组中不稳定（frontier-hard #2 翻转、强负分对照翻正）→ 因果单位应为组不是题；产物已迁移 /mnt |
| EXP-006-rep-diffmap | 难度→特征集映射（表征档案 4a①）/ analysis | [映射记录](math/2026-09-25-rep-diffmap.md) | **P0 完成（09-26）**：族级校正下零单特征显著、判别信息弥散但跨切片复现（0.43–0.47 vs 0.25）；**1614 = 唯一稳定的难度锚点特征**（4 层×3 切片单调，easy/hard 效应 #1）；frontier-easy 层签名不重复；逐题 top-64 特征集已导出；**P0c 训练动态：六臂 116 步内 1614/两特征块 flat（Δ1614 <2%），难度签名是 prompt 驱动非 RL 塑形**（nsm_hard 臂截尾@37，正式判定待 chapter-4 续跑） |
| EXP-006-mech-jlens | J-Lens 特征读出 + output-link 干预 / ab | [jlens 记录](math/2026-09-26-mech-jlens.md) | **完成（09-26）**：base lens 拟合一次；11 特征 J-Lens 读出（**f1614=`system` 词族**，与 direct-unembedding Jaccard≈0）；output-link 干预校准通过（Pearson 0.71–0.997、9/11≥0.98，FD p99err≈3e-4 可作 atol 冻结依据）——h→Y 线性因果链与 mech 链 Δθ→F 校准（0.994）两段闭合 |
| EXP-006-mech-oneprompt | one-prompt 真实更新干预 / ab | [oneprompt 记录](math/2026-09-26-mech-oneprompt.md) | **完成（09-26 09:15）**：5 题 × 三条件 8 臂 + 三类对照完整配对；**首步方向与 calibrate 吻合且层级判别清晰（calib 方向 3/4 vs screening 1/4）**，但多步净效应无一题保持正、"等剂量"对照跌最深（−1.7e-2）→ 累积方向由组内奖励结构主导，题身份不可作干预手段；task-zero/no-update 结构零 4 次精确认证；下一步 = 组构成控制（task-weights）+ 多 seed |
| EXP-007 | RAGEN环境对齐 / integration+instrumentation | [RAGEN方案](agentic/2026-08-31-ragen-difficulty-dynamics-attribution-plan.md) | design-only，Math M3后启动 |
| EXP-008 | RAGEN难度子集与过滤 / causal training | [RAGEN方案](agentic/2026-08-31-ragen-difficulty-dynamics-attribution-plan.md) | 等待R1 |
| EXP-009 | RAGEN表征与one-state / mechanism+intervention | [RAGEN方案](agentic/2026-08-31-ragen-difficulty-dynamics-attribution-plan.md) | 等待R2 |

## 筛选与历史分支

静态难度沿用冻结的base-policy标签，在线mixed-group比例另外记账。
`main_selection3.py`固定n_samples在线采样，按少数派计数的log2阶梯与难/易方向生成
intractable/hard/mix/easy/trivial标签；旧`main_selection.py`的easy_N是前N次内答对，
阈值含义不同，不能混用。已有正确计数可经`add_mix_metadata`离线标注。

MATH EXP-005已决定沿用EXP-002标签，不重新标定。旧GSM8K flexible重打分待办不阻塞它。
MATH probe=1,455题，GSM8K probe=1,343题，两者分开。
dapo_math最近已提交分桶状态仍为进行中，见
[记录](dapo_math/2026-08-27-mixk-selection-dapo-math.md)，本次未核查服务器实时进度。
旧`run.sh`中的selection入口不等于当前EXP-005b运行入口。
详细规则见[数据筛选策略](../data-filtering-strategy.md)。

## 下一步

1. **EXP-005b seed42四臂先行。** 完成后回填真实曝光、unique题数、生成/训练tokens、
   过程与最终表现。easy_heavy=60/30/10接近natural≈62/27/11，不视为显著提高easy占比的处理。
2. **D0/D1工程准备。** 清点EXP-005a三seed、冻结loss/update-count合同，实现固定bank与scorer。
   seed42探索，43/44在冻结方法后确认；若没有逐步权重只比较实际共同时间点。
3. **Gate M2逐项验收。** EXP-005a满足六臂三seed完成条件；混合臂三seed、预算控制、
   稳定差异、主对比轨迹、checkpoint/probe完整性仍须确认。四臂单seed不自动关闭M2。
4. **机制路线。** 实际Δθ/输出校准 → 可回放更新贡献 → 共享Matryoshka BatchTopK及变化量重构 →
   feature功能干预 → influence一步校准 → one-prompt与混合背景联合干预。
   普通BatchTopK、base-only、Temporal作对照；新数据/字典以独立版本保存。
   当前执行位置：初筛+校准完成（EXP-006-mech-screen / -mech-calib，09-25）。组级校准
   Pearson 0.994、因果单位应为组不是题；one-prompt 对照设计按 select 的 matched 组配对推进，
   组级 predicted 为剂量参考；hard 层精排按预案用 G=16；
   1614 target 选型依据已固化（见 [mechanism-chain-smoke 记录](math/2026-09-22-mechanism-chain-smoke.md)）。
4a. **表征档案候选分析**（CPU 侧，不占 score 排产）：用既有 25 状态激活缓存 + 冻结字典做
   ① 难度判别特征表与验证（discovery 探索、validation 冻结门槛、confirmation 保留）；
   ② base→24 RL 状态逐对 compare 的难度×臂×步涌现/抑制矩阵（共享即通用 RL 效应、
   臂特有即难度条件化效应）。数据全部在手，边界同 delta_nmse≈5（方向/排序稳、精细分解受限）；
   属描述性证据，正式结论前登记独立实验组并过纪律。
   **①的执行方案已设计（[难度→特征集映射设计](../rlvr/difficulty-feature-map.md)，
   2026-09-25）**：bank 4 难度层 × discovery/validation/confirmation 交叉结构已核验，
   base readout 已产出，P0 纯 CPU 可立即执行；chapter-4 全量 run 211/241 中断待续。
5. adaptive curriculum、完整曲率IF、Crosscoder与test-time compute扩展留作候选；
   Math M3之后再进入RAGEN，随后依次验收R1/R2。
6. 每个run保存commit/工作树差异、resolved配置、数据/模型hash、环境、实际optimizer计数、
   结果和失败记录。文档整合、理论推导和代码准备不分配EXP编号。
