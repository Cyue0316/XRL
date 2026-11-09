# EXP-006-repr-4a②：难度×臂×步涌现/抑制矩阵与 P0c 正式收口

2026-09-26 登记。类型：`analysis`（描述性证据）。本组是表征档案 4a 的**剩余两腿**；
4a①（难度判别特征表）已由 [rep-diffmap](2026-09-25-rep-diffmap.md) 以
discovery→validation→confirmation 三分裂完成（P0a/P0b），本组不重复。

## 范围

1. **chapter4 summarize 收口**：241/241 readouts 已补齐（见
   [chapter4 记录](2026-09-24-chapter4-feature-dynamics.md)续跑回填）。
   summarize 的 comparisons NPZ **不能直写本 NAS**（seek-write 不支持，
   `np.savez` 全军覆没式坏文件，已用最小探针复现）——先写本地盘再 rsync 回 NAS。
2. **② 涌现/抑制矩阵**：从 summarize comparisons 提取每 (臂, step, difficulty cell)
   的 enhanced/suppressed 特征集合（预注册 effect_floor 1e-3、min_support 20），
   组织 6 臂 × 40 步 × 4 cell：共享分量（≥5/6 臂同向）= 通用 RL 效应候选；
   臂特有分量 = 难度条件化效应候选。与 rep-diffmap 的 1614 锚点/正负特征块交集单列。
3. **P0c 正式收口**：rep-diffmap 的"训练不动特征"判定当时因
   `natural_size_matched_hard` 截尾@37 标为待收口；241 状态齐全后重出
   六臂全轨迹判定（同口径，不改阈值）。

## 数据与口径

- chapter4 `plan_discovery_stride3`（plan_id `4043f1ae…`）241 状态 readouts +
  `summary_discovery_stride3/`（comparisons NPZ、comparison_summary.csv、
  feature_selection.json、trajectories.csv）。
- 描述性边界沿用 delta_nmse≈5；门槛全部沿用 chapter4 已预注册值，本组不新增可调参数。

## 执行记录（进行中回填）

- 2026-09-26：登记。补跑完成、summarize BadZipFile 根因（NAS 不支持 seek-write）
  探针复现，改为本地输出再迁移；summarize 重跑中。
