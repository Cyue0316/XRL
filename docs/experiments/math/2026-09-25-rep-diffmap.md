# EXP-006-rep-diffmap：难度 → 特征集映射（P0a/P0b）

2026-09-25 启动。类型：`analysis`（描述性统计 + 判别验证；设计文档
[difficulty-feature-map](../../rlvr/difficulty-feature-map.md)，表征档案 4a①）。

## 目的

用冻结 base readout 回答：4 个静态难度层的题目分别系统性上调/下调哪些 SAE 特征；
逐题激活的特征集是什么；这些特征能否判别难度。**描述性/判别性证据，不做因果解释**
（因果路径走 mech 链）。

## 数据与配置（已核验）

- readout：chapter-4 `plan_discovery_stride3/readouts/state-33ef9692bb6fa4555a843d8c`
  （base，split=discovery，514 题 × 12,288 特征，mean_activation / firing_rate，
  manifest 逐题带 `difficulty_initial`；层分布 easy 164 / frontier-easy 123 /
  frontier-hard 115 / hard 112）。
- 字典 `dict_k64_seed42_fixed`（`8bace5658a`）；bank `619ceb62`（5,570 responses，
  discovery 1,028 = 514 题 × 2 responses）。
- P0b 输入（待生成）：validation / confirmation 切片的 base-only freeze+readout。

## 命令

- P0a：`python3 scripts/analyze_difficulty_feature_map.py --readout <base discovery readout 目录>
  --split discovery --output <产物目录>`（层间 one-vs-rest 题级效应 + family-cluster
  bootstrap max-t + discovery 内部判别初评 + 逐题 top-64 特征集导出 + 1614 联动）。
- P0b：base-only freeze plan × 2（split=validation / confirmation，checkpoint_roots 空，
  沿用 chapter-4 命令形态）→ 同一脚本出三段判别的 validation / confirmation 结果。

## 预期核心指标

- 每层 enriched/depleted 特征数与 top 名单（方向、效应量 d、支持题数、max-t 校正 p）；
- 判别：discovery 内部题级 CV 的 4 类 macro-accuracy / AUC（P0a），validation / confirmation
  独立性能（P0b）；
- feature 1614 与难度层的关系（单列）。

## 边界（沿设计文档）

- delta_nmse≈5：只报方向/排序与效应量级序，不报精细分解；
- discovery 切片内初评不是独立验证，validation/confirmation 独立结果出来前不引用为
  判别成立；
- bank 128-token 窗、25 状态采样语料构成作为读数语料证据边界；
- 判别成立 ≠ 因果；不据此修改任何 Gate。

## 结果（2026-09-26 收口）

### P0a：discovery 切片层间效应（base readout，514 题 × 12,288 特征）

- **族级 max-t 校正后零特征通过**（题级 bootstrap 2,000 draws、联合 12,288×4 检验、
  95% 临界 |d|=1.447）：没有任何单一 SAE 特征在题级单位上携带过校正的难度效应。
  此为**主结论之一**：难度信息不以"少数强特征"形式存在。
- **全特征判别成立**：4 类（easy/frontier-easy/frontier-hard/hard）logistic
  （C=0.1，题级 5-fold CV）macro-accuracy **0.44**（chance 0.25）；easy 类最可分
  （0.62），frontier 两类互相混淆且与 easy/hard 都有混——边界层签名居间。
  → 难度信息**存在但弥散**在大量弱特征里。
- **feature 1614 是全表最强难度结构特征**：easy 层效应 #1（d=−1.28）、hard 层效应
  #1（d=+1.17），firing 均值随难度单调 0.30→0.42→0.62→0.69；未过族级校正线但
  与"探索态"语义候选的机制目标形成直接桥接。

### P0b：独立切片验证（validation 258 题 / confirmation 507 题）

为两个切片各建 base-only freeze plan（`chapter4_feature_dynamics/plan_diffmap_*`；
两条单步 RL checkpoint 仅为满足 contrast 结构、不作为实验读数；base_model 指向
`/home/admin` 副本，fingerprint 同 `a85ee3c2…`；readout 由重 shim driver 生成——
`open_memmap(w+)` 本地暂存 + flush 字节拷回 NAS，语义同 chapter-4 记录）。

| 指标 | validation | confirmation |
|---|---:|---:|
| 全特征判别 macro-acc（discovery 训练→独立测试） | **0.469** | **0.426** |
| 1614 层 firing（easy→f-e→f-h→hard） | 0.30→0.48→0.62→0.72 | 0.33→0.49→0.61→0.70 |
| 1614 d（easy / hard） | −1.43 / +1.19 | −1.25 / +1.08 |
| 冻结 top-10 效应符号一致率（easy / f-e / f-h / hard） | 1.00 / 0.48 / 1.00 / 1.00 | 1.00 / 0.50 / 1.00 / 1.00 |
| Spearman（discovery vs 独立，easy / f-e / f-h / hard） | 0.85 / −0.16 / 0.80 / 0.83 | 0.88 / 0.38 / 0.73 / 0.94 |

### 直接结论

1. **难度→特征集映射是"弥散 + 少数稳定锚点"结构**：判别信息在独立切片上复现
   （0.43–0.47 vs chance 0.25），但族级校正下无单特征显著——难度表征是分布式的。
2. **1614 是唯一系统性的难度锚点特征**：firing 随难度单调递增，四个层、三个切片
   方向完全一致（12/12 单调格），easy/hard 效应量级跨切片稳定（|d| 1.08–1.43）。
   机制链 target（"探索态"候选）同时是难度结构最强的单一特征——为
   [mech 链](2026-09-22-mechanism-screening-full.md)的"难度条件化选择该方向"提供了
   表征层面的默认辩护（feature 层面，非因果）。
3. **层结论分级**：easy / hard 签名强且完全可重复（符号一致率 1.00、Spearman ≥0.83）；
   frontier-hard 可重复但位置贴近 hard（判别上大量归入 hard）；**frontier-easy 效应
   不重复**（Spearman −0.16/0.38，符号一致率 ~0.5）——该层作为独立表征类不成立，
   其判别输出在三个切片上都是最弱的类。
4. 逐题特征集（每题 top-64 firing + 层标签）已导出 `p0a/per_question_features_discovery.json`
   ——"每道题激活了哪些特征"的读数表（discovery 切片）。

### P0c：特征训练动态（2026-09-26，chapter-4 已完成 readout 的复用视图）

对两种口径 top-10 揭示的**难度正相关块**（1614/1719/1460/2235/1349/1482/1027/1424/775，
9 特征）与**难度负相关块**（603/266/985/278/1666/535/1208，7 特征），用 chapter-4 已产出的
211 个状态 readout（discovery split、逐臂逐 step）画训练轨迹（产物
`rep_diffmap/p0c/`，图件 `rep-diffmap-trajectories.html`）。

- **覆盖**：5 臂全轨迹（step 1→116，步长 3）；`natural_size_matched_hard` **截尾于 step 37**
  （chapter-4 run 中断，断线如实标注不外推）。正式轨迹判定仍待 chapter-4 续跑收口。
- **核心观察——六臂 116 步内这些特征基本不动**：1614 firing base 0.4835 → 各臂终点
  0.477–0.485（相对变化 <1%）；正极块 0.171→0.168–0.170；负极块 0.093→0.087–0.091；
  **Δ1614（hard 池 − easy 池）base 0.304 → 0.305–0.310**（<2%）。难度间层差是 0.30→0.70
  （+133%）：**训练不移动该方向，题目的难度签名本身移动了它两个量级**。
- readout 区分度核对通过（base vs hard_only@116 全局 ΔL2=2.3e-2、1614 mean_activation
  1.7485→1.7420），轨迹平是真实性质、不是产物混叠。
- 边界：SAE readout 精度内（delta_nmse≈5，chapter-4 数值噪声审计未做），上述"不动"
  的判定是 discovery split 上的描述性结论；正式配对对比与终点统计归 chapter-4 收口。

### P0c 直接结论

难度→特征映射（1614 锚点 + 两特征块）是 **prompt/题目驱动的结构性签名，不是 RL 训练
塑形的表达**——在本 readout 精度与 seed42/116 步预算内，六种难度条件的训练均未检测到
对它的系统改动。这与 EXP-005a"未检出端到端正收益"互为印证，并把机制链的因果重心压回
"**哪些题在一步更新中瞬时施压**"（mech 链已测）而非"训练重塑表达"（本 P0c 未见证据）。

**P0c 补充视图：逐特征 × 逐难度层的激活动态图**（`rep-diffmap-layer-dynamics.html`，
产物 `p0c/layer_feature_dynamics.json`）：四层字面 top-10 的并集共 **11 特征**（其中 10 个
进入全部四层 top-10）——小倍数面板，每个特征四条层曲线（y=该层题目 firing，x=训练步，
值为三 focal 臂均值）。图直接呈现两个事实：(a) 层间差（如 f603 easy 0.53 vs hard 0.36；
f1614 easy 0.30 vs hard 0.70）在 116 步全程保持恒定，训练既不放大也不压缩难度结构；
(b) "某层专属"特征几乎不存在（唯一单层入榜的 f419 只进 easy）——再次支持层级差异
是共同核心的重排、而非集合替换。

### 边界备注（在本 run 内新增）

- "1614 单调锚点"是**方向/排序级**结论（设计文档边界），不是族级显著；
  discovery n=514 下它距校正线 1.447 略近而未过，独立切片上量级略低。
- frontier-easy 的失效在本 run 内即完成评估（三个切片一致弱），不再外推解释。
- base readout 语料为 25 状态采样的 bank 响应（128-token 窗），层对比是该语料上的
  条件结论；P1（429 候选题 base-only 扩展集）尚未执行，留作池一致性核对。