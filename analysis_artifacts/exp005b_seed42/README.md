# EXP-005b seed42 轻量数据产物（入 git 镜像）

> 生成：2026-09-21，脚本 `/tmp/gen_exp005b_csvs.py`（一次性离线工具，未入库）。

本目录只放**已完成 seed42 run** 的轻量分析产物；完整 rollout 不在 git（见下）。

## 当前臂（seed42，2026-09-22 四臂全齐）

- `natural`（62/27/11）✅ 116 步完成
- `easy_heavy`（60/30/10）✅ 116 步完成
- `frontier_heavy`（20/60/20）✅ 116 步完成
- `hard_heavy`（10/30/60）✅ 116 步完成
- 注：四臂主进程收尾均 `rc=1` 为 verl 系统性现象（产物完整、不影响分析），详见实验组文档。

## 文件语义

- `{arm}_validation_summary.csv`：逐步（step 0..116）官方 test pass@1（overall + 5 集），来自 `rollouts/validation/{step}.jsonl`；
- `{arm}_train_layer_metrics.csv`：训练侧 (step, difficulty_layer) 聚合：acc / nzadv（|advantage|>1e-9 占比）/ entropy / length / kl / n，来自 `rollouts/train/{step}.jsonl`；
- `{arm}_rollout_signal.csv`：**逐 trajectory 信号**（每行一个 rollout），含 `sample_id / trajectory_id / index / data_source / difficulty_layer / mix_label / mix_side / score / adv / entropy / tokens / kl`，用于精确计算 mixed-group signal。

## 与 full rollout 的关系

- 完整逐 trajectory dumps（含 input/output/reward，~166MB/臂）留在服务器：
  `/mnt/.../ckpt/XRL/EXP-005b-math/<arm>/seeds/seed42/analysis_artifacts/rollouts/train/{1..116}.jsonl`
  （git 边界规约：训练产物移出版本控制；需要完整文本推论时按 `sample_id` 回连）。
- `rollout_signal.csv` 与完整 dump 行一一对应（同步同様序），字段子集；mixed-group signal
  计算只需该文件即可，无需完整 output。

## 交叉验证

- `validate_math_exp005b.py`（离线）用 validation_summary 的 step-116 与训练日志 val-core 行逐项核对；
- 已确认 step-116 overall/MATH-500（seed42）：
  natural 0.4541/0.708 · easy_heavy 0.4579/0.718 · frontier_heavy 0.4528/0.714 · hard_heavy 0.4605/**0.700**。
- MATH-500 单调排列 easy_heavy > frontier_heavy > natural > hard_heavy——与"hard 超配额负面"假设方向一致（单 seed）。