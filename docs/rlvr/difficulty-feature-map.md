# 设计：难度 → 特征集映射（表征档案 4a①）

> 设计文档，2026-09-25。登记的实验执行记录见实验组文档（正式跑前另立）。
> 口径与概念边界沿用 [difficulty-definition.md](difficulty-definition.md) 与
> [chapter4-feature-dynamics.md](chapter4-feature-dynamics.md)；SAE 边界见
> [sae-experiments.md](sae-experiments.md)。

## 1. 问题定义

回答两层问题，不混淆：

- **A（样本瞬时激活）**：不同静态难度层的题目，在冻结 base anchor 前向下分别系统性
  地上调/下调哪些 SAE 特征？逐题激活的特征集是什么？这些特征能否判别难度？
- **B（训练中介效应）**：难度条件化的 RL 训练如何改变这些特征的表达——这由
  chapter-4 feature dynamics（进行中）覆盖，本方案不重复。

本映射产出的难度→特征表是**描述性/判别性证据**，不是因果结论：因果路径仍走 mech 链
（screening→calibrate→组配对干预），且 mech-calib 已表明"题→更新压力"不稳定，
不得从本映射反推训练效应。

## 2. 数据基础（2026-09-25 已核验）

| 资产 | 内容 |
|---|---|
| bank（`619ceb62`） | 5,570 responses / 2,303 题 families，MATH-lighteval，128-token 响应窗，25 源状态均匀抽样 |
| bank 难度×split | 4 层 {frontier-easy 1306 · easy 1268 · frontier-hard 1550 · hard 1446}；split {fit 3012 · discovery 1028 · validation 516 · confirmation 1014}，交叉非零 |
| 字典（`8bace5658a`） | `dict_k64_seed42_fixed`：12,288 features，Matryoshka BatchTopK k=64，hook layer 13 |
| readout | chapter-4 `readouts/<state>/`：逐题 response 行 × 12,288 features（mean_activation / firing_rate），split 分片，manifest 含逐题 `difficulty_initial`/`family_id`；**base 状态 readout 已产出并通过 manifest 校验** |
| 扩展集 | 429 题 mech 候选（spool 提示记录带 `difficulty_initial`，frontier-easy 365 / frontier-hard 64），供 P1 池一致性核对 |

## 3. 口径与统计方案

- **难度口径**：静态冻结标签 `difficulty_initial`（训练前处理变量）。不与在线可学习性
  `4·p_t·(1−p_t)` 混用；全部 4 层（easy / frontier-easy / hard / frontier-hard），
  不只 mech 的 frontier 两层。
- **分析单位**：题目（`family_id` 聚合 responses → 题均值，题独立）。readout 是前向
  确定量（同一 state 下同题同 response 可复算），mech-calib 的"因果单位=组"教训不适用；
  但 bank 语料含多源状态响应，作为**读数语料证据边界**声明，不当作难度随机样本的
  精确估计。题目难度来自样本标签，同一层内题目也可能异质（层是标签桶，非同质机制类）。
- **主对比**：每层 vs 其余 pooled（4 组 one-vs-rest 标准化层差），辅以 6 组两两对比；
  双指标（mean_activation / firing_rate）。
- **阈值预注册（沿用 chapter-4 模板值，不因结果调整）**：effect_floor 1e−3、
  min_support 20（层内至少 20 题 above-floor）、selection seed 42。
- **多重比较**：12,288 features × 多组对比 → **题目层 family-cluster bootstrap max-t
  同时区间**（chapter-4 已实现的复用），bootstrap draws / alpha 沿模板值。
- **判别验证（逐级升）**：discovery 层选特征 → validation 层线性判别
  （4 类 logistic，题级交叉验证）报告 macro-accuracy / AUC → 确认后才在 confirmation
  层出最终性能。每阶段只升不加，validation 拒绝的特征不回捞。
- **1614 联动**：机制链 target feature 1614 在不在判别表内、方向如何，单列报告。

## 4. 产出物

1. **逐题特征集**：Question × feature readout 的整理导出（每题 top-64 firing 特征列表，
   k=64 字典的直接对应），带 `difficulty_initial`——"每道题激活了哪些特征"的字面答案。
2. **难度判别特征表**：`difficulty_<layer>_enriched.csv`——每层显著上调/下调特征
   （方向、效应量序、支持题数、bootstrap 同时区间、所属 split 阶段）。
3. **判别性能**：discovery/validation/confirmation 三段 4 类判别指标。
4. **1614 行**：target 特征与难度分层的关系。
5. 全部产物可离线复算（manifest 回连 bank_id / dictionary_id / readout_id）。

## 5. 执行阶段

- **P0（零 GPU，立即可做）**：bank base readout 层间对比 + 判别表三段验证。
  base readout 已存在，纯 CPU 聚合分析。
- **P1（轻 GPU）**：429 mech 候选题的 base readout（冻结 anchor、统一 attention
  后端口径——引 chapter-4 的 eager/sdpa 教训，显式 pin），覆盖 mech 链使用的确切题集；
  核对 P0 判别表在 frontier 子集上的保持率，供 mech 链解释使用。
- **P2（后续，不承诺）**：难度 × 臂 × 步交叉的涌现/抑制矩阵（4a②），依赖 chapter-4
  全量收口（当前 211/241 状态，中断待续）。

## 6. 边界

- **SAE 精度边界**：delta_nmse≈5——**方向、排序与大类划分可信；精细数值分解不可信**。
  本方案只报方向/排序与效应量级序，不报"某特征强度精确值"。
- bank 128-token 截断窗：readout 反映响应前窗，不是完整推理过程。
- 单 base anchor、单字典（k64 seed42 冻结）；换字典/换层需新版本保存，不覆盖。
- 判别成立 ≠ 因果："难度层可从激活判别"只说明表征携带难度信息，不说明哪个特征
  导致哪类行为。
- bank 语料构成（25 状态均匀采样的 responses）使层样本不独立于训练状态分布，
  层间对比是在该语料上的条件结论，P1 的 base-only 扩展集用于无条件性核对。

## 7. 纪律与登记

- P0/P1 正式执行各需**先登记实验组文档**（`docs/experiments/math/`，类型
  `analysis`，EXP-006-rep-diffmap 系），写清命令、产物、指标后开跑。
- 三段 split 逐级升，任何门槛调整需新 plan（沿用 chapter-4 的拒绝覆盖约定）。
- 结果只作为表征档案（4a①）与 mech 链的输入，不直接改主线 Gate。