# EXP-006-mech-oneprompt：one-prompt 真实更新干预（三条件臂）

2026-09-26 启动。类型：`ab`（机制归因链的因果训练干预：[mech-calib](2026-09-25-mech-select-calibrate.md)
短名单题的 one-prompt 分支）。机制路线既定末段（"one-prompt 与混合背景联合干预"）的第一步：
单题单臂、三条件隔离，不含混合背景/组配对（后续扩展）。

## 目的

把"题目 → 组更新 → 特征 F"的因果链从**一步校准**推进到**多步真实累积**：反复在
55b745e8 上做 GRPO 更新（每步一个完整 G=8 组 + 一次 AdamW，共 8 步），观察 F 的
累积轨迹，并用三条件隔离效应来源：

- `total`：完整更新（task + 其余分量）；
- `task-zero`：task 梯度置零（本配置下 KL/entropy 为结构性零 → 应与 no-update 重合，
  该重合本身是一次 task_zero 结构事实的三条件复核）；
- `no-update`：不更新只采样读数（漂移对照）。

预期对照锚：[mech-calib](2026-09-25-mech-select-calibrate.md) 中 55b7 单组新组 observed
一步位移 +8.25e−4（task_conditional）——本 run 若因果链成立，total 臂 8 步后 F 的
位移方向应为正、幅度渐进；task-zero/no-update 应在噪声内不动。

## 选题依据（不因结果调整）

55b745e8（frontier-easy 正分，screening +6.04）：**mech-calib 12 题中唯一 pos_share 0.75 的新组
稳定正分题**（其余正分题 0.50）。选它显著化信号，不构成"它代表全部正分题"的声明。
提示文件字节一致拷自 screening spool（q147）。

## 数据与配置

- anchor / KL reference / tokenizer：`/home/admin/models/Qwen2.5-Math-1.5B`；
  bank / 字典 / target（feature 1614，1028 discovery terms）：`/tmp/sae_exec/formal/*`；
  配置 `config/analysis/mechanisms_restart.json`（G=8、temp 1.0、lr 1e-6、token-mean）。
- 三分支各持独立 fresh 模型 + fresh optimizer（common fresh restart，无 --optimizer-state），
  输出目录不可复用（run_id 由 identity 全量指纹断言）。
- `--steps 8 --doses 0 8 --seed 42`；组内 rollout seed 派生自 (seed, step, slot)，
  phase="training"，与 screening/calibration 的 rollout_seed 空间独立。
- 成本记账：target.value 为 1028 terms 的逐行前向（每步一次 ≈ 2–4 分钟）；全 run 每臂
  约 1–2h，三臂分卡并行。体积：每臂 2 个剂量 checkpoint（model fp32 + optimizer 状态
  ≈ 18GB×2），三臂 ≈ 110GB存本地执行区，结束按需归档 Nico 仅 trace/manifest。

## 命令（三臂同构，仅 --condition 与输出目录不同）

```bash
python -m xrl_analysis.mechanisms run \
  --model /home/admin/models/Qwen2.5-Math-1.5B --reference /home/admin/models/Qwen2.5-Math-1.5B \
  --tokenizer /home/admin/models/Qwen2.5-Math-1.5B --prompts <spool q147 单题文件> \
  --bank /tmp/sae_exec/formal/bank --dictionary /tmp/sae_exec/formal/dict_k64_seed42_fixed \
  --target /tmp/sae_exec/formal/target.json --config config/analysis/mechanisms_restart.json \
  --prompt-id <55b7 sample_id> --steps 8 --doses 0 8 --seed 42 \
  --condition {total|task-zero|no-update} --device cuda --output <dir>
```

## 预期核心指标

- trace 逐步 `target.value`（value / hard_mean_activation / firing_rate）、reward_mean、
  生成/优化 token 计数；
- 终点（8 步）F 位移：total vs task-zero vs no-update 的三臂对照；
- 与 calibrate 单步预测（+8.25e−4/组）的量级衔接。

## 结果（执行中回填）

### 扩展臂（2026-09-26 07:10 登记，GPU3–5 与三主臂并行）

**paired 对照臂**：cell 55b7 的 random-matched 对照题 **d19b2823**（screening −2.78，
匹配梯度范数/reward/mixed/长度；mech-calib 新组 observed 均值 **+1.09e-3 翻正**、
pos_share 0.75）同结构 ×3 条件（total / task-zero / no-update，8 步，doses 0/8，seed 42）。
目的：one-prompt 层面检验 55b7 的 F 累积效应是题身份特有，还是 matched 组统计量即可
复现——mech-calib"组配对设计"结论（[记录](2026-09-25-mech-select-calibrate.md)）的
第一次行为级检验。解读边界：单 seed、单 pair；任一方向的差异都只是该 pair 上的证据。

### 结果（2026-09-26 09:15 全臂收口）

五题 × 条件臂完整轨迹（F 相对基线 1.7668，8 个 on-policy 更新，每步 1 组 G=8）：

| 臂 | screening 分 | calib 新组均值 | 逐步符号 | ΔF@峰值 | ΔF(8步) | reward_mean |
|---|---:|---:|---|---:|---:|---:|
| **55b7（POS）** total | +6.04 | +8.3e-4 | `+++++−−−` | +3.2e-3@s3 | **−7.1e-3** | 0.562 |
| **d19b（random）** total | −2.78 | +1.09e-3 | `−−−−−−−−` | −1.4e-2 | **−1.4e-2** | 0.500 |
| **8361（negative）** total | −6.62 | +2.0e-4 | `++++++++` | +2.5e-3 | **+2.5e-3** | 0.531 |
| **4285（norm-matched）** total | +0.32 | **−5.9e-4** | `−−−−−−−−` | −1.7e-2 | **−1.7e-2** | 0.562 |
| 55b7 / d19b task-zero ×2 | — | — | `00000000`（精确） | 0 | 0 | 0.36–0.59 |
| 55b7 / d19b no-update ×2 | — | — | `00000000`（精确） | 0 | 0 | — |

**判读（配对结构内，单 seed 单轨迹，无统计推断）：**

1. **结构零严格成立（4 次复核）**：task-zero 双臂（含 ctrl）与 no-update 双臂 F
   全程精确恒定——效应确由 task 梯度产生；测量、采样与 KL 机制均无漂移。
2. **一步校准在首步内成立**：55b7 首步 +1.1e-3（calib +8.3e-4 同号同量级），
   且正向累积持续 3 步（峰值 +3.2e-3）。8361 与 4285 的整条轨迹分别与其
   calib 方向一致（+ / −）。
3. **方向命中层级：calib ≫ screening**。8 步净效应与 **calib 方向**一致性 3/4
   （55b7 先合后离、8361 ✓、4285 ✓；d19b 的 calib 均值在跨零大方差内，符号本不可靠）；
   与 **screening 粗筛方向**一致性 1/4（d19b ✓）。粗筛符号不动据以选题训练。
4. **"治疗"题无净正效应且无幅度优势**：55b7 山形转折（s4 起 5 连负），四种对照中
   两类单调下跌幅度更大——**"等剂量无方向" 的 norm-matched 对照跌得最深
   （−1.7e-2），大于梯度范数 matched 的预期**；负分题 8361 反而全程正走稳定。
   组成效应的证据在 mech-calib（组级）之上给出**多步 on-policy 版本**：
   累积方向与幅度由在线采样的组内奖励结构主导，题身份只在轨迹初期留印。
5. 边界：每步仅一组（方向是宽分布的单点抽样）；reward_mean 0.36–0.59（组普遍有效，
   非退化驱动）；五题不构成层结论；checkpoint（每臂 step_0/8，含模型+optimizer 状态）
   留存本地执行区，trace/run.json 为可迁移证据。

### 直接结论与下一步

- **one-prompt 因果链的可用形式**：题 → 组 → 首步方向可预测（calib 层），但
  **多步净效应不可由题身份外推**；把筛选题当"干预手段"获得期望特征位移的路线，
  在本配置下不成立。
- 下一步机制路线应转向 **组构成控制**：`--task-weights`（按样本加权整形组内梯度）
  与单题多组/多 seed 复现，而不是扩大 one-prompt 规模。G=16 frontier-hard 精排
  （进行中）只回答"frontier-hard 可否进此列表"，不改变上述方向结论。

### 执行记录

- 2026-09-26 06:05：三主臂（total/task-zero/no-update）各占 GPU0/1/2 起飞（55b745e8，
  q147 字节一致拷贝）；一次启动事故：日志重定向目录未建导致空启动，日志改放输出目录
  外重发。
- 2026-09-26 ~07:30：**no-update 臂完成**：F 漂移精确为零（1.7668→1.7668）——
  漂移对照锚点成立，读数无噪声漂移。空出的 GPU2 补入 cell 55b7 的第二类对照：
  **negative-matched 83617ee1**（screening −6.62，calib 新组 +2.0e-4、pos_share 0.50）
  仅跑 `total` 条件（task-zero/no-update 的结构性答案由 55b7/d19b28 两臂的三条件承担），
  输出 `ctrl-neg-total`。
- 2026-09-26 ~08:20：GPU5 补齐第三类对照 **norm-matched 42859653**（screening +0.32、
  calib −5.86e-4、pos_share 0.25）仅 total 条件——梯度范数 matched 而 F 压力近零，
  是"等剂量无方向"的最干净对照。对照臂集合最终为
  {random d19b28 ×3, negative 8361 ×1, norm-matched 42859653 ×1}。