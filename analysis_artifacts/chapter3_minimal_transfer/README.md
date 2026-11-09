# 第三章末尾最小单步迁移示例 —— 轻量数据产物（入 git 镜像）

> 实验组文档：`docs/experiments/math/2026-09-23-chapter3-minimal-transfer-example.md`（§8 远程执行记录）
> 运行：2026-09-23 22:07–22:15，8×H20-3e 分片，`run_eta1e-3_8gpu/`，墙钟 430.6 s

本目录只放**该次四类 4×4 运行**的轻量结论产物；完整梯度缓存与逐样本 dump 不入 git（见下）。

## 运行口径（指纹链）

- anchor / KL reference / tokenizer：`Qwen2.5-Math-1.5B`（base 初始化，PG-only，`M=I`）
- 来源：四类各一个真实 G8 组（`hard / frontier-hard / frontier-easy / easy`，**不含 intractable**）
- probe：四类各一条固定 held-out response
- `selection_id=12deb1af…`、`shard_run_id=84dd4688…`、`model_fingerprint=a85ee3c2…`
- η=1e-3，校准来源 = canonical 前两个非零来源（`hard`、`frontier-hard`）× {η, η/2} × 4 probe = 16 项

## 文件语义

- `selection.json`：冻结选择（4 来源组 + 4 probe + loss 合同 + 指纹）；`prepare` 的不可变产物，`run` 原样落盘。
- `shard_run.json`：分片运行上下文（设备、learning_rate、noise_floor、`selection_classes`、模型/code inventory、`run_id`）。
- `sources.csv`：4 个来源组的 `S=‖G‖₂`、`gradient_norm`、reward 成功数、tokens、ratio/clipping、零信号标记。
- `pairs.csv`：4×4=16 个 `(source, probe)` 的 `kappa`、`predicted_delta`、`actual_delta`（未校准为空白，非 0）。
- `matrix_kappa.csv` / `matrix_predicted_delta.csv` / `matrix_actual_delta.csv`：上述 16 项的 4×4 矩阵视图。
- `calibration.csv`：16 项校准（η、η/2 双步长）：实测变化、ideal/implemented 预测、
  `zeroed_update_fraction`（fp32 舍入）、残差、`resolved`、`sign_agree`。
- `report.json` / `report.md`：汇总报告（scope / interpretation / 各来源与校准项 / 锚点漂移）。
- `run_eta1e-3_8gpu.log`：本次运行的 stdout 日志。
- `figures/`：
  - `transfer_example.{png,svg}`：`plot_report` 内建四联图（run 时产物）；
  - `transfer_example_ggplot.{png,pdf,svg}`：`scripts/chapter3_figure_ggplot.py` 的 ggplot2 风格重绘图
    （只读 run 目录，不重算；论文用图）。

## 与完整产物的关系

- 47 GB 分片梯度缓存（`shards/{probe,source,result}-*.pt`）与逐样本记录留在服务器：
  `/mnt/amedelastic-et117-aidc/common/binzhou.cy/ckpt/XRL/EXP-006-math/chapter3_minimal_transfer/run_eta1e-3_8gpu/shards/`
  （git 边界规约：大产物移出版本控制；需要时按 `selection_id` / `shard_run_id` 回连）。
- 输入侧（probe bank / 四类来源 prompt / 分组）在 `…/chapter3_minimal_transfer/data/`，
  由 `scripts/chapter3_rebuild_inputs.py` 从真实持久化记录重建。

## 子目录

- `sae_bridge/`：2026-09-24 SAE readout 桥接校准的轻量产物镜像（§9），
  见 `sae_bridge/README.md`。

## 已记录的口径修正

- `report.md` 的图片 alt 文本仍为 `Five by five example`：该报告由**运行时刻（22:15）的脚本版本**生成，
  当时 `write_report` 的标题/alt 文案尚硬编码为五类；随后（22:49）已改为按实际类数生成
  （标题 "4-by-4"、alt "4 by 4 example"），但**未重跑该运行**。此处保留原始产物不改写；
  提交的脚本复跑会生成一致的 4×4 文案。§8 文档记录的同名修正即指此次代码改动。
