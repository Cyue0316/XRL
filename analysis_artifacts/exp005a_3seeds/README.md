# EXP-005a 3-seed（42/43/44 = 18 run）跨 seed 分析产物镜像

> 镜像自：`/mnt/.../ckpt/XRL/EXP-005-math/analysis_artifacts/3seeds/`（2026-09-18，analyze_math_exp005a_3seeds.py 产出）。
> 生成口径同 analyze/report_math_exp005a_3seeds.py；完整跨 seed 报告 html 在 `/mnt/.../EXP-005-math/reports/exp005a_math_3seeds_full.html`（不入 git）。

## 文件语义

- `summary.json`：聚合指标（6 臂 final/step0 pass@1、val 曲线、train 层 acc、probe 分层、grad 曲线、delta/CI、onset、样本分类）——报告脚本读取对象；
- `validation_summary.csv`：每 (arm, seed, step) × 5 官方 test pass@1；
- `train_layer_metrics.csv`：每 (arm, seed, step, layer) 训练侧 acc/nzadv/length/n；
- `probe_summary.csv`：每 (arm, seed, step, layer) probe acc/n；
- `gradient_buckets.csv`：每 (arm, seed, step, bucket) grad_norm；
- `sample_onset.csv`：逐样本（1,557 题 × 18 run）onset/mean/flips + 分类属性；
- `layer_onset.csv`：每 (arm, seed, layer) 学习前沿 onset。

## 口径要点

- 固定评测 1,557 题官方 test（MATH-500/AIME/AMC/Minerva/OlympiadBench），逐步 dump 复算；
- sample_id 跨 18 run 对齐校验通过；
- probe 1,455 题 × n=32（固定集）；
- 难度 layer = EXP-002 math_verify 1024-rollout 标签（难言论口径）。
- 完整逐 trajectory dumps（含 input/output）留在 /mnt，按 sample_id 回连（git 边界规约）。

## 结论（稳定结论锚点，详见 experiment-index.md）

- 难度隔离无端到端可复现正收益（easy/hard 子集−matched 3-seed 全负、frontier 不可区分，|Δ|≲0.03）；
- 真实效应在优化动态与跨难度迁移（frontier 训练对 frontier 层迁移最强、hard 卡探索态、intractable 不动）；
- 注：早期 pending doc 的 "95%CI" 实为 3-seed [min,max]；正确配对 t 区间三组均跨 0（口径已更正）。