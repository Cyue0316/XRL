# 第四章 4.2–4.3 特征统计与轨迹：全 checkpoint 发现运行

类型：analysis（描述性统计 + 终点 step116 预定推断）。设计与口径见
`docs/rlvr/chapter4-feature-dynamics.md`；代码模块 `xrl_analysis/feature_dynamics`
（提交 5e13284，不分配 EXP 编号）；本文件登记真实模型运行。

## 目标

用冻结的共享字典（k64 seed42）观察 EXP-005a 六臂 seed42 checkpoint 轨迹
（全网格 696 状态因墙钟预算改为步长 3 抽样：step 1,4,…,115 加终点 116，共 240 状态 + base = 241），
回答"不同训练难度是否改变同一批特征"：
逐题 readout（mean_activation / firing_rate）、base-relative 与 matched contrast 统计、
跨臂/跨 seed 相似度、终点+短暂候选特征名单与轨迹。

## 数据与资产基础（2026-09-24 盘点）

- **幸存**（NAS `EXP-006-math/analysis_artifacts/representations/sae-formal/`）：
  正式 bank（bank_id `619ceb62`，5570 条 / 712088 位置）、8 个正式字典
  （含冻结选型 `dict_k64_seed42_fixed`，dict_id `8bace5658a`）、25 状态元数据、
  质量/对比记录。
- **丢失**（执行机重装）：`/tmp/sae_exec/formal/activations` 全部 25 个激活缓存、
  `/tmp/sae_exec/merged` 24 个合并 HF 权重。所有状态须从 verl FSDP checkpoint 重新抽取。
- checkpoint：`/mnt/.../ckpt/XRL/math/exp005a/<arm>/seeds/seed42/checkpoints/global_step_*/actor`，
  六臂 × 116 步齐全，FSDP v1 world_size-8 分片。
- base anchor：`/.aistudio/aistudio-modelhub/.../Qwen__Qwen2.5-Math-1.5B`
  （fingerprint `a85ee3c2…`，与 chapter3 实验同源）。

## 环境验证（运行前）

- `tests/analysis/test_feature_dynamics_*.py`：94 通过、7 失败——失败全部为
  `Arial is required`（`scripts/paper_figure_style.py` 的 PDF 字体注册），
  即绘图导出缺 Arial 字体；**统计、发现、抽取路径不受影响**。pypdfium2/reportlab 已装。
  待办：提供 `PAPER_ARIAL_FONT_DIR` 后再跑 `plot` 阶段。
- 失败测试清单：`test_feature_dynamics_plotting.py` 6 项 + pipeline 的
  `test_dense_freeze_real_hf_workers_summary_plot_and_resume`（plot 段触发字体）。

## 运行配置

解析配置：`config/analysis/chapter4_feature_dynamics_discovery_stride3.json`
（模板 `chapter4_feature_dynamics.json` 的路径已替换为 NAS 幸存资产 + 本机 modelhub base；
全网格版 `chapter4_feature_dynamics_discovery.json` 保留在仓库作为完整选项）。

**网格口径（2026-09-24 用户决定）**：全网格 696 状态墙钟不可行，改为**步长 3 抽样 +
保留终点**：每臂 step `1,4,7,…,115` 外加 `116`（共 40 步/臂，240 状态 + base = 241 状态）。
实现方式为每步一条显式 checkpoint pattern（240 条 root 记录），不插值、不以前向填充冒充
未测时点；transient 候选只看实测的终点前时点，终点 step116 在网格内保证 selection/inference
锚点存在。轨迹 x 轴是真实 step，≥3 的缺口按模块既有规则断线展示。

关键口径：split=discovery、segment=response、dtype=bfloat16、max_length=8192、
encode_batch_size=512；statistics/trajectory/similarity 阈值沿用模板**预注册值**
（effect_floor 1e-3、min_support 20、inference_steps=[116]、endpoint+transient 各 top 6、
selection seed 42），未按任何结果调整；validation 数值噪声审计记为后续边界项。

产物根（NAS）：`/mnt/.../EXP-006-math/chapter4_feature_dynamics/`
（`plan_discovery_stride3/` 为 freeze 计划与 readouts；计划目录拒绝覆盖，协议改动需新 plan）。

## 命令

```bash
C4=/mnt/amedelastic-et117-aidc/common/binzhou.cy/ckpt/XRL/EXP-006-math/chapter4_feature_dynamics
python3 -m xrl_analysis.feature_dynamics freeze \
  --config config/analysis/chapter4_feature_dynamics_discovery_stride3.json \
  --output $C4/plan_discovery_stride3
python3 -m xrl_analysis.feature_dynamics status --plan $C4/plan_discovery_stride3
# smoke：先完成一个状态核对读数与成本
python3 -m xrl_analysis.feature_dynamics run --plan $C4/plan_discovery_stride3 --device cuda:0 --max-states 1
# 全量：8 卡 8 worker 分片（每卡一终端/进程）
python3 -m xrl_analysis.feature_dynamics run --plan $C4/plan_discovery_stride3 --workers 8 --worker-index N --device cuda:N
# 汇总与图（需 Arial 字体环境变量）
python3 -m xrl_analysis.feature_dynamics summarize --plan $C4/plan_discovery_stride3 --output $C4/summary_discovery_stride3
python3 -m xrl_analysis.feature_dynamics plot --report $C4/summary_discovery_stride3/summary.json --output $C4/figures_discovery_stride3
```

## 预期产物与核心指标

- `plan_discovery/inventory.json` / `coverage.json`：697 状态发现、配对缺口、排除项。
- `readouts/<state>/`：逐状态 Q×F mean_activation / firing_rate memmap + manifest。
- 汇总：`comparison_summary.csv`、`feature_similarity.csv`、`feature_overlap_topk.csv`、
  `feature_selection.json`（终点/短暂候选）、`trajectories.csv`、comparisons NPZ。
- 核心指标：各臂终点 (step116) 的描述性 Δactivation/Δfiring 与支持题数、
  cross_arm 相似度（cosine / top-K overlap / sign agreement）随 step 曲线、
  终点推断（family-cluster bootstrap，max-t 同时区间）。

## 风险与边界

- 冻结字典沿用旧正式选型；**delta_nmse≈5 的变化量重构边界不变**（方向/排序稳、精细分解受限）。
- 描述性发现不构成"特征消失/新能力"结论；transient 只表示观测均值回落。
- 全量 696 状态的成本（FSDP 合并 + bf16 抽取）在 smoke 后按实测吞吐回填本文件，
  再决定是否 8 卡全跑；预算未审计前不承诺完成时间。
- 旧 25 状态缓存与合并权重的丢失使本次全部重抽；不声称与旧缓存逐比特一致
  （同 bank/hook/dtype/模型来源，口径一致即可比）。

## 执行记录

- **freeze 完成**（2026-09-24 21:28 → 22:47:56，79 min）：plan_id `4043f1ae…`；
  241 状态（1 base HF + 240 FSDP，六臂 × {1,4,…,115,116}）；360 comparisons
  （240 base + 3 对照 × 40 matched）；inference 锚点 step116 共 9 条。`excluded` 10 条
  全部为 sae-formal 下 bank/字典目录的 `not_an_activation_cache` 噪音，无真实排除；
  `unmatched` 0；coverage 六臂各 40/40 discovered、0 cached（全部重抽，符合丢失盘点）。
  耗时主体为 240 × 6.7GB FSDP 分片的 fail-closed SHA-256 provenance（NAS 实测 ~400MB/s）。
- **smoke-1 失败与根因**（23:53:58 起，cuda:0，2 状态）：base 抽取完成
  （cache 11 shards ≈ 4.37GB fp32，~4 min），但 `reduce_cache` 用
  `np.lib.format.open_memmap(mode="w+")` 写 readout 时在 NAS（Alluxio FUSE）上抛
  `ValueError: mmap length is greater than file size`——FUSE 不支持 write-mmap/稀疏扩展，
  本地 ext4 对照正常；readouts/<base>/mean_activation.npy 只剩 129B 头部。
- **处置（工程等价，不改数值语义与 sealed 源码）**：运行时 driver
  `/tmp/fdyn_driver.py` 将 `open_memmap(mode="w+")` 暂存到本地 ext4、`flush()` 时
  字节拷贝回 FUSE 目标（manifest sha256 覆盖的就是拷贝后字节；单测内容与 digest 一致、
  暂存无残留）。sealed 源文件零改动，`load_plan` 输入 hash 校验不受影响；每次运行
  日志首行明示 shim 生效。半成品 readout（无 manifest）与失效锁已人工清除。
- **NAS 写体量预估**：fp32 激活 cache ~4.4GB × 241 + merged fp32 模型 ~6.2GB × 240
  + readouts ~33MB × 241，合计 ≈ 2.6TB（不可变产物设计，执行机重装教训后的有意取舍）。
- **smoke 中段发现并处置两个环境问题**（均不改变数值协议，driver 内运行时处置）：
  (a) `merge_fsdp` 在 `torch.device("meta")` 上下文内触发 transformers 惰性导入
  `modeling_qwen2`，torch._dynamo 初始化在 meta 上下文下创建张量而崩
  （`Tensor.item() cannot be called on meta tensors`）——driver 在进入 meta 前预导入该模块；
  (b) FSDP 源 `huggingface/config.json` 带 `_attn_implementation_autoset: true`
  （训练侧 transformers 4.51.1 保存），在 4.51.3 的 `from_pretrained` 下解析为 **eager**，
  而 base modelhub 配置解析为 **sdpa**——若不处置，240 个 RL 状态与 base 分处两种
  attention kernel，bf16 数值差（与本研究 effect_floor 同量级）将系统性混入所有
  base-vs-RL 对比。实测确认 merged eager / base sdpa 后，driver 统一
  `attn_implementation="sdpa"`（显式传入实测解析为 sdpa）；base 抽取本身即 sdpa，
  已产出的 base readout 有效。**首个 FSDP 状态（easy_only/step1）已用 eager 抽取过
  一遍，其 prepared+readout 已整体作废删除并以 sdpa 重抽**；旧 25 状态缓存的后端口径
  随执行机重装不可考，本 run 内部全部 sdpa 一致，不与旧缓存混比。
- **smoke 序列与实测成本**（cuda:0，单状态独占）：base（HF 路径）抽取 ~4 min
  （5570 条 / 712088 位置，bf16 sdpa）+ reduce ~2 min；FSDP 状态全程 ~10 min
  （2×6.7GB 源 provenance hash + 合并 + 6.2GB 写出 + 2×merged hash + 抽取 ~3–4 min
  + reduce ~2 min）。smoke-4 曾以 eager 全链路打通（~12 min）后按上文作废；
  smoke-5 sdpa 重抽 easy_only/step1，读数抽查：feature 1614 mean_activation
  base 1.7485 → step1 1.7522、firing 0.4835 → 0.4845，全局 ΔL2 均值 6.7e-2，
  量级与一步训练相符；两状态 readout manifest 校验通过。
- **全量起飞**（2026-09-25 ~01:15）：8 worker × 8 卡（driver 带 memmap shim /
  预导入 / sdpa pin 三件套，日志 `/tmp/c4_logs/worker_N.log`），剩余 239 状态，
  按 smoke 单卡速率外推 5h，NAS 并发争用未计价，实际以回填为准。
- **执行机丢失与续跑**（2026-09-25 夜 → 2026-09-26 06:2x）：执行机重建，`/tmp`
  全失（含 driver 与旧 25 状态缓存；本 run 产物在 NAS 未受损），中断时
  211/241 readouts 完成、30 个 `natural_size_matched_hard` 状态 pending、
  8 个残留锁、7 个 partial prepared 目录。处置：7 个 partial 移到
  `chapter4_feature_dynamics/partial-prepared-backup-2026-09-25/`（不删除）、
  清 8 锁；按文档记录的三件套行为重建 `scripts/fdyn_driver.py`（memmap shim
  先经 NAS 写字节一致性离线验证 MATCH），8 worker resume：211 个完成态 hash
  复核跳过 + 30 个 pending 全部执行，状态校验 241/241 完成。续跑全程沿用
  同一 plan（plan_id `4043f1ae…`）与 sdpa pin，无协议改动。
