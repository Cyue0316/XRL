# Math：EXP-005b 难度混合配比臂

> 状态：**seed42 四臂训练 completed**（2026-09-22）；跨臂分析/报告产出；seed43/44 扩展为候选。
> **范围（2026-09-20 用户指示）**：先跑 **seed42 单 seed × 4 臂 = 4 run**，seed43/44 的 3-seed 扩展作为后续候选
> （3-seed 是 Gate M2 条件①②的硬要求，单 seed 只提供先行观察，不能判断跨seed可复现性）。
> 实验编号：EXP-005b
> 类型：`ab`（当前4臂×seed42；三seed扩展待定）
> 上位方案：[`2026-08-31-difficulty-dynamics-attribution-plan.md`](2026-08-31-difficulty-dynamics-attribution-plan.md)
> 研究解释与后续实施见 [XRL × RLVR统一方案](../../rlvr/README.md)。

## 目标

承接 EXP-005a（当前配置下未检出稳定端到端正收益，已记录过程与跨难度迁移差异）的观察，
在**混合分布**上做难度配比实验（plan §5.2），验证"子集难度效应能否回到混合分布"；
并为 Gate M2 与 EXP-006 提供混合分布对照基线。Gate M2 条件②需要
natural / frontier-heavy / hard-heavy 三个混合臂各完成 3 seeds。

## 实验设计与数据冻结

4 静态混合臂（Easy / Frontier / Hard 三段配比；frontier 内部按行预算对半，f-easy 拿余数）：

| 臂 | Easy | Frontier | Hard | 目的 |
|---|---:|---:|---:|---|
| `natural` | 62.0% | 27.0% | 10.9% | 混合基线（原始分布，赛前冻结）|
| `easy_heavy` | 60% | 30% | 10% | 与natural接近的配比对照；名称沿用，easy占比并未增加 |
| `frontier_heavy` | 20% | 60% | 20% | 最大可学习性假设 |
| `hard_heavy` | 10% | 30% | 60% | 困难样本的探索与梯度冲突 |

**数据构造**（`scripts/prep_exp005b.py`，RNG=20250920）：
- 输入 EXP-005 冻结 natural pool（6,045 题 = 7,500 − 1,455 固定 probe），每臂剔 probe。
- mixed 臂文件行数 = `116 × 64 = 7,424`：verl `RandomSampler(+data.seed)` 恰好 1 个完整排列 =
  全 run 曝光（每行 1 次），单步构成为随机抽样、全run总量按冻结文件对齐；natural（6,045 行）wrap 到
  7,424 次 draw（avg_exposure 1.228×，与 EXP-005 一致）。所有臂总 draw = 7,424，满足 §5.3
  「生成 prompt 数」对齐。
- 各层预算由区域预算 `largest_remainder` 分配，层内**有放回**采样，拼接后整表洗牌。
  unique/dup/exposure 为实验值（非上限毛估）。

冻结 manifest：`/mnt/.../dataset/math/EXP-005b/_data_manifest.json`（`selection_seed=20250920`）。

| 臂 | region_row_counts | total_rows | unique | dup_rate | avg_exposure/prompt |
|---|---|---|---|---|---|
| natural | easy 3751 / frontier 1634 / hard 660 | 6,045 | 6,045 | 0 | 1.228 |
| easy_heavy | easy 4454 / frontier 2227 / hard 743 | 7,424 | 4,196 | 0.4348 | 1.769 |
| frontier_heavy | easy 1485 / frontier 4454 / hard 1485 | 7,424 | 3,313 | 0.5537 | 2.241 |
| hard_heavy | easy 743 / frontier 2227 / hard 4454 | 7,424 | 2,541 | 0.6577 | 2.922 |

- 层内 exposure 记账（manifest `avg_exposure_by_layer`）：frontier_heavy 的 frontier-hard 4.16×、
  hard_heavy 的 hard 6.75×——**这是配比治疗本身（exposure 随池容量放大），不是 size-matched，勿混读**。
- `filter_overlong_prompts=True` 会在加载时过滤超长题，实际曝光以 train dump 逐 trajectory 直方图为准。
- 校验：dry-run 区域行数==配比精确、probe 泄漏==0、natural 逐字节复制，全部通过（2026-09-20）。

## 训练与舰队

- 脚本：`train_scripts/qwen2.5_math_1.5b_math_exp005b.sh`（从 exp005a fork，instrumentation 逐字节一致；
  `TRAIN_STEPS`/`SAVE_FREQ` 可覆写）。
- 配置：GRPO / strict reward / Qwen2.5-Math-1.5B / batch 64 × 116 trainer steps / rollout.n=8 / lr 3e-6 cosine /
  KL 0.001 low_var / entropy 0 / test_freq=1（1,557 官方 test 逐步 dump）/ probe 1,455×n=32 every=16 /
  分桶梯度 difficulty_layer every=10 / save_freq=1 + model-only / resume_mode=auto。
- 命令：`ARM=<arm> SEED=<seed> bash train_scripts/qwen2.5_math_1.5b_math_exp005b.sh`
- 舰队：`nohup bash scripts/launch_exp005b_fleet.sh &`（当前默认seed42的4 run串行；`EXP005B_SEEDS="42 43 44"`才扩至12 run）。
  RUN_DONE只表示脚本退出成功；model-only保存不能保证恢复AdamW/RNG的精确训练续跑，正式续跑须核验保存状态与偏差。
  当前minibatch32/ppo_epochs1通常每trainer step有两次actor optimizer updates，历史实际计数以resolved配置为准。
- 产物根：
  - ckpt：`/mnt/.../ckpt/XRL/math/exp005b/<arm>/seeds/seed<n>/checkpoints/global_step_{1..116}/`
  - analysis：`/mnt/.../ckpt/XRL/EXP-005b-math/<arm>/seeds/seed<n>/analysis_artifacts/`
    `{rollouts/{train,validation,probe}/*.jsonl, gradients/step=*/bucket_metrics.jsonl}`
  - 日志：`/mnt/.../logs/XRL/grpo/exp005b_<arm>_math_Qwen2.5-Math-1.5B_seed<n>.log`

## 运行记录

- 2026-09-20 11:5x 数据冻结（上表）完成，manifest/arm_index 落盘，读回校验通过。
- 2026-09-20 启动 1-step smoke（easy_heavy seed42），链路通过（val 1557 / train 512 / gradient / ckpt / exit 0）。
- 2026-09-21~22 fleet（seed42 单 seed × 4 臂）串行完成：natural→easy_heavy→frontier_heavy→hard_heavy，各 116/116 步、产物完整（validation 0..116、train 1..116、probe、分桶梯度、逐步 ckpt）。
- 已知边界：四臂主进程收尾均 `rc=1`（verl 系统性现象，无完整 traceback、产物无损），记录于此不遮掩。

## 核心指标（seed42，单 seed，2026-09-22）

端到端 greedy pass@1（step-116，1,557 题官方 test）：

| 臂 | overall | MATH-500 | Δ MATH-500 vs natural | AMC | Minerva | Olymp |
|---|---|---|---|---|---|---|
| natural (62/27/11) | 0.4541 | 0.708 | — | 0.494 | 0.272 | 0.348 |
| easy_heavy (60/30/10) | 0.4579 | **0.718** | **+0.010** | 0.434 | 0.261 | 0.363 |
| frontier_heavy (20/60/20) | 0.4528 | 0.714 | +0.006 | 0.434 | 0.261 | 0.356 |
| hard_heavy (10/30/60) | 0.4605 | **0.700** | **−0.008** | 0.494 | 0.261 | 0.375 |

- **MATH-500 单调排列 easy_heavy > frontier_heavy > natural > hard_heavy**——与暴露硬（60% hard）负面方向假设一致（EXP-005a hard_only 同向）；整体分布内小幅转移（Olymp 补偿）。
- probe 前沿层（step-116）：frontier-hard 0.408(nat)/0.440(eh)/0.424(fh)/0.381(hh)——配比臂 ≥ natural，hard_heavy 最低；hard 层 0.091/0.099/0.097/0.099 均略升；intractable ≈0.001 全不动。
- 训练桶 onset：四臂均为 easy(1)→frontier-easy(6–8)，frontier-hard/hard 未持续达标（hard_heavy 尤甚，hard 桶训练 acc 难升）。
- 分桶梯度：easy 桶四臂随训练坍缩（塑形）；hard_heavy 的 hard 桶梯度低位保持（曝光 6.75× 但梯度不增）——高 exposure 不必然带来掌握。
- 跨 seed 报告：`/mnt/.../ckpt/XRL/EXP-005b-math/reports/exp005b_math_3seeds_full.html`（seed42 单 seed 版）；轻量 CSV 镜像在 `analysis_artifacts/exp005b_seed42/`（如已入 git）。

**当前判定（单 seed，方向性）**：配比加重（easy 或 frontier）相对 natural 在 MATH-500 不降反略升；唯一负面方向在 hard 超配额臂。硬结论待 seed 43/44 三 seed 方向一致性。

## 边界

- 当前只做seed42描述；补足三seed后再做配对聚合，n=3的t区间需连同逐seed效应展示。
- TP8↔TP1约6%逐题不一致率不等于准确率差的标准误；不以Δ<0.03作通用阈值。
  固定backend/解码，分别量化同题配对、重复推理和seed间不确定性。
- AIME24（n=30）报告计数与区间，单独的小样本波动不支撑广泛泛化结论。
- hard_heavy exposure 6.75× 属配比效应而非 size-matched。
