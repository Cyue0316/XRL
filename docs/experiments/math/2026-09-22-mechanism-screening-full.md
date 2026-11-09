# EXP-006 全量 screening：429 题 × 4 组 GRPO 归因初筛

2026-09-22 启动。类型：`ab`（机制归因初筛的正跑；组内每题 4 组、逐组记分，产出 per-question
局部 SGD 内积分布，供 `select` 短名单与后续 `calibrate`/`run`）。

## 目的

在 [机制链 smoke](2026-09-22-mechanism-chain-smoke.md) 验证链路可执行后，执行完整初筛：
对 429 个训练候选题（frontier-easy 365 / frontier-hard 64，已排除 bank fit 样本、
tokenizer_id 已统一 bank 口径）以 anchor=base 采样完整 GRPO groups，
并用冻结 target（feature 1614，discovery，target_id `f7f50b8b…`）计算每题的
`∇Fᵀ(-lr·g)` 局部 SGD 内积分量（task/KL/entropy/total）。

## 数据与配置

- anchor / KL reference：`/home/admin/models/Qwen2.5-Math-1.5B`（同源 base）。
- bank / dictionary / target：`/tmp/sae_exec/formal/{bank, dict_k64_seed42_fixed, target.json}`。
- 配置：`config/analysis/mechanisms_restart.json`（G=8、temp 1.0、PPO dual clip、
  low-var KL 1e-3、AdamW lr 1e-6、token-mean、microbatch=1），`--groups-per-prompt 4`、
  `--phase screening`、`--seed 42`（与 smoke 子集同 seed；全量与 smoke 无重叠校验靠
  bank/token/prompt 排除规则）。
- parallel 方案：按题拆分（429 个单题 prompt 文件），GPU1–7 各两条顺序 lane，
  每题产物独立 worker artifact（同 seed 派生、anchor 相同，事后 `save_groups` 合并）。
  **GPU0 保留给 score 侧任务**（freeze-gradient、等价性验证、后续分片 score）。

## 命令与产物

- worker：`python -m xrl_analysis.mechanisms sample --model base --reference base
  --tokenizer base --prompts <单题文件> --bank formal/bank --config mechanisms_restart.json
  --groups-per-prompt 4 --phase screening --seed 42 --device cuda --output …/out_qN/screening`
- 合并：`save_groups` 重算 manifest（同 smoke 的 merge 模式）。
- score：使用 freeze-gradient 共享 target 梯度的分片 score（见 smoke 文档的成本结论）。产物
  （2026-09-24 实际落盘形态）：`/tmp/sae_exec/formal/mech/full/`（device artifacts）、
  `full/screening-full/`（429 题单目录合并：`groups.jsonl` 13,728 行 + manifest，16:16 生成；
  上一版记录误写"未生成 screening-full"，本条更正）与
  `full/score-shards/shard_0..7/groups.jsonl`（8 个 score 分片，直接作为各 shard 的
  `--groups` 输入）、`score-shards/influence_shard_0..7.json`（分片报告）与
  `influence-full.json`（总分报告）。

## 预期核心指标

- 每题 mean_score（total 分量）、score_std、mixed_group_rate、mean_reward；
- 难度层内分布（frontier-easy vs frontier-hard 的有效组率、退化组率）；
- 正/负 分数题量与量级，决定 `select` 短名单与 `calibrate` 是否有可用信号。

## 边界

- smoke 暴露的问题带入本 run：frontier-hard 侧 G=8 退化组可能过半（smoke 中 11/16），
  协议保持初筛 4 组不变，退化组按零梯度如实记录；如 hard 层有效信号过少，
  在精排阶段考虑 `--groups-per-prompt 16` 而不是事后修改初筛结果。
- local SGD 内积是一步线性预测，不是 Adam 实际位移；KL 项接近 0 的观察沿用 smoke 边界。
- fp32 + use_cache=False 的采样语义不变，成本外推 ~286 GPU·h，实际按 14 worker 排产。

## 结果（执行中回填）

（启动时间 2026-09-22 ~20:30；进度见 `/tmp/sae_exec/formal/mech/full/spool/`）

### 执行中调整（2026-09-23 上午，均为不改变语义的排产/等效优化）

0. **路径补零 bug（2026-09-24 中午发现并修复，影响排产不影响产物语义）**：
   正向 lane 保留 `q000` 的零填充写 `out_NNN`；GPU7 修正 lane 与 GPU0 tail lane 的脚本先做了
   `10#$n` 数值转换再拼路径，导致 n<100 的题落盘为非填充 `out_N`。后果：
   (a) belong-0 的 15 题实际已完成但在按 `out_{i:03d}` 的检查里"消失"；
   (b) tail lane 降到 n<100 区域时会因检查路径不匹配**重复生成 ~85 题**（已通过建立
   85 个 `out_N → out_0NN` symlink 令其跳过检查消除）；
   (c) merge 脚本 `merge_full.py` 改为 padded 优先、unpadded 兜底、symlink realpath 去重；
   (d) n=63 存在双份产物（smoke 拷贝 `out_063` + GPU7 重生成 `out_63`），两者同 seed
   派生内容同构，merge 取 padded。真正剩余 39 题均为 n≥297（3 位数路径无歧义）。

1. **lane 映射修复**：首轮 `n%7∈{1..6}→GPU1..6`、`n%7==0` 无人处理（GPU7 空转、61 题无归属）；
   补 GPU7 双 lane 处理 `n%7==0`。同卡双 worker 各自变慢一倍但吞吐不变，属预期。
2. **GPU0 投入**（score 侧任务完成后不再需要 GPU0）：加两条**反向** tail lane 从 q428 倒序处理，
   与正向 lane 会对最终完成的题自动跳过（manifest 检查；双跑撞车仅浪费算力，第一份产物生效）。
   实测吞吐 8.4 题/h（14 lane，7 卡）→ 16 lane 8 卡。**修正 ETA：screening 完成约 09-24 晚间**
   （初报 ~17h 系高估，忽视了一卡双 worker 的互相稀释）。
3. **复用 smoke 产物**：8 个 smoke 题中 4 题在 full-run 中尚待采样（q063/q217/q304/q406），
   其 smoke worker 产物与 full-run 命令同构（同 seed/anchor/单题字节一致文件），直接拷入
   `out_NNN/screening`，lane 自动跳过；另 4 题已被 lane 重复采样完成。省 ~3.3 GPU·h。
4. **score 尾段提速（等价优化，非语义改动）**：`score-groups` 在 `entropy_coefficient=0` 时
   跳过 entropy 分量 backward 并报告精确零（该分量 loss/梯度恒为零，`losses()` 内已归约为
   `logp*0` 图），单测 `test_zero_entropy_component_is_exact_zero_skipped_backward` 验证
   零路径与非零路径；配合 `--target-gradient` 复用，分片 score 只算 task/kl/total 三个分量。

### 到当前时刻的进度

- 2026-09-23 ~10:00：109/429（含复用 4 题），16 lane 健康，GPU0-7 满载，无未处理报错。
- 2026-09-24 ~15:30：**425/429（99%）**，最后 4 题（363/367/377/381）各占一卡在飞。
  尾段处理记录：静态队列的尾型不均（剩余题集中归属 GPU3/GPU6 lane）导致一度仅 3 卡工作；
  已按"一题一卡"原则手动补扫未接管的 3 题、并把一次补扫中的撞卡（367/377 同落 GPU3）
  修正为 GPU1/GPU2 独占。`pkill` 命中自身 shell 的事故用自规避正则重杀修正，无残留。
- **成本教训（排产经验写入 runbook 級）**：计划 ~17h，实际 ~40h。原因：(a) 一卡双 worker
  各自变慢一倍、吞吐不变，前期"16 lane"并未叠加吞吐于 7 卡之上；(b) 长题方差与静态队列
  尾部；(c) 路径补零 bug 曾让 tail 面临 ~85 题重生成风险。经验：大规模逐题采样应使用
  **中心队列/最长题优先**或至少轮转再平衡，且 lane 输出路径统一用零填充原型生成。
- 完成后自动链（已设每小时检查）：merge（双路径兼容版）→ 切 8 片 → 8 卡分片 score
  （frozen gradient + entropy 零跳过）→ merge_score_reports → `influence-full.json`
  → migrate_mech.sh 迁移 `/mnt/.../EXP-006-math/analysis_artifacts/`（hash 校验）→
  文档回填 + commit/push。
- 2026-09-24 16:09：**采样侧 429/429 全部完成**。尾段 4 题实际落盘 381@15:51、363@16:03、
  377@16:06、367@16:09。落盘形态核对：415 个 padded `out_NNN` + GPU7 修正 lane 的 15 个
  unpadded `out_N`（恰为 n%7==0 集合 0..98；其中 n=63 与 smoke 拷贝 `out_063` 双份，
  依据补零 bug 条目 (d) 由 merge 取 padded），429 题全量无损。
- 2026-09-24 16:16–16:17：`merge_full.py`（padded 优先、unpadded 兜底、symlink realpath
  去重）完成合并：单目录 `full/screening-full/`（13,728 行 = 429 题 × 4 组 × 8 rollout + manifest，
  零丢失）及 8 个 score 分片 `full/score-shards/shard_0..7/groups.jsonl`（行数合计同为 13,728）。
- 2026-09-24 16:26–16:34：**full 采样侧产物已同步到 /mnt**（attribution/mech-2026-09-24/full/，
  逐题核对 429/429 无缺失，`screening-full` 与 `score-shards` groups 一并在内；触发本次
  拷贝的命令不在自动链记录中，`migrate_mech.sh` 的 fail-fast gate 因 `influence-full.json`
  未生成并未触发，属正式迁移前的预拷贝）。**两个注意点**：(a) 分片报告
  `influence_shard_*.json` 与 `influence-full.json` 尚未迁移（score 仍在本地跑）；(b) /mnt
  侧混入 3 个杂项目录 `out/`、`out_pad/`、`out_unpad/`（16:33–16:34 产生，经
  `records_sha256` 反查均为 q0 产物 `out_0` 的完整副本，系拷贝命令空索引变量所致，
  待删除；`manifest` 核对时须排除，避免再次重演补零 bug 式的"消失/重复"误判）。
- 2026-09-24 16:32：**8 卡分片 score 起飞**（每卡一进程，输出
  `score-shards/influence_shard_0..7.json`）：`score --target-gradient frozen-gradient.pt`，
  entropy 零跳过等价优化生效；执行中，`influence-full.json` 尚未产出。观察：8 进程 CPU
  占用各 ~900%、GPU util 仅 0–6% 且显存 ~40GB/卡，score 侧呈 CPU/加载瓶颈形态，
  不影响正确性，但预计尾段比"纯 GPU"直觉偏慢。
- 2026-09-25 00:52–01:28：**8 片 score 全部完成**（分片报告各 216/212 条组记录，
  合计 1716=429×4）。进程清零后自动链未继续（merge 未触发），人工接手。
- **merge 脚本修复（`merge_score_reports.py`，元数据级，不影响数值）**：原断言要求所有
  分片 `groups_artifact_id` 全等，而本链路 `merge_full.py` 为每片生成独立合并工件、id 按构造
  各异；其余语义身份字段（frozen_gradient_sha256、actor_id、loss_contract、learning_rate、
  reference_id、target_id、parameter scope）全部断言全等、且实际通过。修复：将
  `groups_artifact_id` 移出全等断言，改为逐片记录 `groups_artifact_ids`（与 `shard_reports`
  顺序对齐）；group 去重与 sample_summary 变换路径不变。
- 2026-09-25：`influence-full.json` 产出（1716 组 / 429 题）后执行**正式迁移**
  `migrate_mech.sh`（gate 通过）：`influence-full.json` 源/副本 sha256 `6054a840…` MATCH，
  全树 8.1G 落 `/mnt/.../EXP-006-math/analysis_artifacts/attribution/mech-2026-09-24/`。

### 总分报告核心指标（2026-09-25 回填，可视化报告见 `exp006-mech-screen-report.html`）

| 指标 | frontier-easy (365) | frontier-hard (64) | 全量 (429) |
|---|---:|---:|---:|
| mean_score 均值 | −4.19e−08 | −2.93e−08 | −4.01e−08 |
| mean_score 中位 | −1.48e−08 | +2.7e−09 | −8.7e−09 |
| 正 / 负 / 零分题数 | 157 / 208 / 0 | 33 / 29 / 2 | 190 / 237 / 2 |
| mixed_group_rate | 0.934 | 0.688 | 0.897 |
| mean_reward | 0.389 | 0.155 | 0.354 |
| 极值 mean_score | +6.89e−07 / −1.58e−06 | +3.88e−07 / −7.07e−07 | — |

- 分数量级 ~1e−8–1e−6 由 lr=1e−6 的 `∇Fᵀ(−lr·g)` 定义决定，题间比较用相对排序。
- 正/负分数题分明（190/237/2），首尾题的 score_std 与 |mean_score| 同量级偏大
  （top 题组内方差显著），select 短名单应记录组数与 std，不按均值单值排序。
- 零梯度组 177/1716（10.3%），与 1−mixed_group_rate 对账一致；hard 侧 mixed rate 0.688
  明显低于 easy 的 0.934，退化组率仍高，与 smoke 边界一致——hard 层精排时按预案改用
  `--groups-per-prompt 16`，不回改本初筛。
- 两题 mean_score 恰为零（reward 全零的退化题），select 时按无效样本处理。
- 直接结论：**初筛信号可用**。层间 mixed rate / mean_reward 分离清晰，正负分数题量
  充足，`select` 有可用输入；下一步按难度层内归一化排序出短名单，再决定 `calibrate`。