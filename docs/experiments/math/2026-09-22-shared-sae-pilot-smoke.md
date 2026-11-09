# EXP-006 共享 SAE 首次 GPU pilot smoke（真实尺寸、工程校准）

2026-09-22。类型：`smoke`（真实 GPU run，仅用于验证 shared SAE 链路与数值/质量起点，不作为正式字典或机制结论）。

## 目的

验证提交 `4b51f89` 引入的 [`xrl_analysis.sae`](../../../xrl_analysis/sae/__main__.py) 六条命令（freeze-bank / extract / train / evaluate / compare / intervene）
在真实 Qwen2.5-Math-1.5B + CUDA/bfloat16 上可以端到端执行，并得到可解释的 pilot 质量与变化量指标。
前置代码自检（pytest 38 passed + 5 subtests）后，跑通真实数据链路的首轮工程校准。

## 数据、模型与环境

- 底座模型：`/home/admin/models/Qwen2.5-Math-1.5B`（本地 HF safetensors，3.08GB；MED，28 层，hidden 1536）。
- RL 状态权重：`/mnt/.../ckpt/XRL/math/exp005a/frontier_only/seeds/seed42/checkpoints/global_step_4/actor`（FSDP v1，world_size 8）。
  用 `verl.model_merger.fsdp_model_merger.FSDPModelMerger` 直接 merge 为 HF safetensors 3.55GB。
- 固定语料：从 `frontier_only/seed42` 的 base probe rollout（`rollouts/probe/0.jsonl`，1451 题 × 32 条/题）中，
  按 `freeze-probe` 每难度 16 题抽 64 题（其中 1 个 hard 题在 base rollout 缺失，改用已在 rollout 覆盖的替补题），
  `build-bank` 每题最多 2 条（1 正确 + 1 错误，不足则不补造），共 128 条 tokenized response。
- split 分配：per-sample 分层，难度内 fit/validation/discovery ≈ 50/25/25%（每题独立 family）。
- 环境：torch 2.6.0+cu124 / transformers 4.51.3 / numpy 1.26.4 / python 3.10.13；H20 单卡，bfloat16，max-length 8192。

## 命令与产物（全部落 /tmp/sae_exec/，工程校准不写 /ossfs）

| 步骤 | 命令 | 产物 |
|---|---|---|
| probe64 | `output_dynamics freeze-probe --per-layer 16` | `probe64.sample_ids.txt`、`probe64.manifest.json`（probe_id `e426a1c2`） |
| 候选修正 | 1 hard 题缺失 → 用 rollout 覆盖集内同一选择规则重抽 | `probe64_covered.sample_ids.txt` |
| build-bank | `output_dynamics build-bank --max-per-sample 2` | `records.jsonl`（128 条）、`bank.manifest.json`（bank_id `bac5257f`） |
| freeze-bank | `sae freeze-bank --max-positions 128 --selection-seed 42` | `bank_v2/`（bank_id `92ad739e`；fit 32 / validation 16 / discovery 16 题） |
| extract ×2 | `sae extract --layer middle --device cuda --dtype bfloat16` | `activations_v2/base`、`activations_v2/frontier_only_seed42_step4`；同为 16168 retained positions、index_hash `80f05cd5` |
| train | `sae train --k 16 --config config/analysis/sae_pilot.json --seed 42` | `pilot_k16_seed42/`（2M exposures / 489 步，dictionary_id `5252276a`，npz 151MB） |
| evaluate | `sae evaluate --cache activations_v2/base --split validation` | `quality_base/`（report.json + features.npz） |
| compare | `sae compare --old base --new frontier_only_seed42_step4 --split discovery` | `change_base_to_frontier4/` |
| intervene | `sae intervene noop / feature-scale(1) / feature-scale(0)` | `intervene_noop.json`、`intervene_self_patch.json`、`intervene_ablate_f12_37.json` |

## 核心指标

训练：489 步，恰好 2,000,000 exposures；最终 loss 112.72；threshold 初始化且已更新至 2.97（pilot 的 threshold_start_step=24 生效，未停留上游默认 1000）。

evaluate（base/validation：每难度 4 题）：

| difficulty / segment | EV | NMSE | L0 | dead latent |
|---|---|---|---|---|
| easy / last_prompt | 0.204 | 0.051 | 9.75 | 0.999 |
| easy / response | 0.462 | 0.386 | 53.15 | 0.187 |
| frontier-easy / last_prompt | −0.420 | 0.031 | 9.00 | 0.999 |
| frontier-easy / response | 0.434 | 0.401 | 52.25 | 0.212 |
| frontier-hard / last_prompt | 0.094 | 0.069 | 10.75 | 0.999 |
| frontier-hard / response | 0.508 | 0.341 | 43.54 | 0.284 |
| hard / last_prompt | −0.002 | 0.054 | 9.00 | 0.999 |
| hard / response | 0.441 | 0.387 | 50.19 | 0.231 |

compare（base→frontier step4，discovery）：全部 cell `change_resolved=true`（变化大于噪声底 1e−6），
但 `delta_nmse` 均 >1（1.46 ~ 42.05），`crossing`=0 → **变化量重构覆盖不足**，Δh 不能被 DΔz 精细解释。

intervene：noop 与 self-patch（feature-scale=1）均严格 `delta_ce=0`（64 条 record 内 max_abs=0.0）；
消融 feature 12/37（scale=0）mean_delta_ce ≈ −2e−4，max_abs ≈ 2.0e−3（弱信号，与字典质量不足一致）。

## 关键现象与结论

- shared SAE 链路在真实模型上端到端可执行，冻结 threshold / batch 不变性 / NPZ-NPY 指纹校验 / no-op 等价均通过。
- FSDP→HF merge 需绕过 `verl.model_merger.__main__` 的 megatron import 依赖，直接调用 `FSDPModelMerger`。
- **pilot 质量未达正式门槛（response EV<0.8，last_prompt EV 部分为负，dead latent 高）；compare 变化量重构失败（delta_nmse>1）。**
  这些都是校准结果，不构成任何机制结论。
- 本次 2 状态（base + frontier step4）× 64 题 × 2M exposures 是工程校准规模，**不是正式 25 状态共享字典**。
  正式字典仍要求 seed42 六臂 × {4,16,64,116} 覆盖、pilot 在 k=16/32/64 间选型、EV/CE 门槛在 validation 冻结后才可解释 discovery。

## 25 状态共享字典准备（同日追加）

2026-09-22 下午在同一校准 bank（probe64，bank_id `92ad739e`，128 条 response / 16168 positions / `model.layers.13`）上推进正式字典准备：

- **merge 24 个 RL checkpoint**：EXP-005a 六臂 seed42 × {4,16,64,116} 的 FSDP v1 world_size-8 分片，全部合并为本地 HF safetensors（`/tmp/sae_exec/merged/*`，24/24 完整，可加载）。耗时约 21 分钟，每状态约 55s。
- **25 状态激活交叉提取**：base（使用底座模型）+ 24 RL 状态，同一 bank/hook，`extract --layer middle --dtype bfloat16`。`compatible()` 校验通过：同一 bank_id / hook / 1536 dim / index_hash `80f05cd5`（25/25 完全对齐）。
- **pilot k=16/32/64 三档互比**（各 2M exposures / 489 步，训练池 = 25 状态 fit split）：
  | k | response EV（validation/base） | last_prompt EV | base→frontier4 delta_nmse（response 最差） |
  |---|---:|---:|---:|
  | 16 | 0.463 | −0.209 | 43.31 |
  | 32 | 0.467 | −0.160 | 47.69 |
  | 64 | **0.533** | −0.096 | 39.08 |
- **结论边界**：三档 pilot 均在 64 题校准 bank + 2M exposures 下运行，**响应段 EV<0.6、delta_nmse>30，均未达正式 gate（EV≥0.8、delta_nmse 小）**，不能据此选型或进入 feature 筛选/GRPO 归因链。趋势显示 k 增大有利于 EV，但预算不足仍是主导因素。这不构成任何机制结论。

## 正式 v2 语料与 8 字典质量（同日追加）

2026-09-22 下午按用户确认方案建成正式固定语料，并完成 8 个正式字典。决策点：math/test 无 solution 且无难度标签 → 采用 **训练池抽 D_dict + probe 划 val/disc/conf**、**Qwen 自身轨迹充当参考解**（符合 §10.1 "主字典以 MATH 自身题 + Qwen 自身轨迹为主"）。

- **正式 bank**：`/tmp/sae_exec/formal/bank`（bank_id `619ceb62`）。fit 1024 题（D_dict 从六臂训练池 6042 题除重后按难度配比 easy128/frontier-easy256/frontier-hard384/hard256 抽），probe 1279 题按 20/40/40 划 validation 258 / discovery 514 / confirmation 507。5570 条 tokenized response / 712088 位置 / 128 pos × 条。
- **25 状态激活**：base + 六臂 × {4,16,64,116}，同一 bank/hook 交叉读取，`compatible()` 全对齐（8 卡并行，约 10 分钟）。
- **8 个正式字典**（k16/32/64 × seed42/43/44，20M exposures / 4883 步 / dict 12288，Matryoshka BatchTopK）。约 50 分钟/字典，8 卡并行整体约 1 小时。k64_seed42 因旧目录冲突改 `_fixed` 目录补跑。
- **validation 质量（258 题）**：
  | dict | response EV | last_prompt EV | L0 | dead | delta_nmse(base→f4) | CE 重构增量 |
  |---|---:|---:|---:|---:|---:|---:|
  | k16 | 0.770 | 0.53 | 17.3 | 0.11 | 5.49 | 0.0111 |
  | k32 | 0.803 | 0.61 | 34.0 | 0.02 | 5.11 | 0.0075 |
  | **k64** | **0.829** | **0.64** | 66.6 | **0.00** | 5.4 | **0.0050** |
- **选型结论：冻结 k64 seed42 为正式共享字典**（dict_id `8bace5658a`，fixed 目录）。依据：response EV 0.829 ≥0.8 gate、dead 0%、CE 重构代价 0.005 nat/token（远低于 0.1 容差）、三 seed EV 一致（0.828-0.829）。k64 各难度 response EV 0.817-0.839 全达标；last_prompt EV 0.62-0.67（该段每条仅 1 位置，统计受限）。
- **边界（2026-09-24 指标解释更正，未重跑实验）**：原记录将 delta_nmse≈5 解读为“DΔz 仅解释约 1/5 的 Δh”，该解释不成立。代码定义为 `E||Δh−scale·Δz·W_dec||² / E||Δh||²`，约5表示误差能量约为真实变化能量的5倍，并非解释了20%。上述状态级 EV/CE 测量保持不变；可继续研究冻结 SAE 的读数变化，但不能据此声称字典精细解释了整体隐藏状态变化。

## 下一步候选（更新）

1. ✅ 正式语料 + 8 字典训练 + 选型（k64）已完成。
2. **进入机制链**（`xrl_analysis.mechanisms`）：freeze-target → target-check → score → calibrate → run，使用冻结字典 k64 seed42。注意 delta_nmse 边界。
3. 变化量重构 gate（delta_nmse）改善可选：若需精细 Δh 归因，可扩预/对比调（更大 L0 或 pre-window dictionary）——不阻塞机制链首轮 smoke。
4. **注意**：正式产物目前在 `/tmp/sae_exec/formal/`（工程产物）；按 runbook 正式 run 应落 `/mnt/.../analysis_artifacts/EXP-006-math/`，后续迁移。
