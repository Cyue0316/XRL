# 第三章末尾：最小单步迁移示例

状态：本地实现与 CPU 校验；真实模型远程执行于 2026-09-23 完成（见 §8 回填结果），范围由五类调整为四类；
2026-09-24 补做 SAE readout 桥接校准（见 §9）。目标是用少量真实样本说明第三章的
`signal → transfer → prediction change`，并引出第四章的 SAE 特征分析。
本方案不替代已有三 seed 训练结果，也不要求完成 EXP-006 的三臂八步 S/K/I 扫描。

## 1. 对齐当前正文

当前 `sections/learning_dynamics.tex` 的命题为：

```text
Δlogπ(o) = −η T(o) K(o,U_x) G(x) + O(||Δθ||²)
K(o,U_x) = J_u(o) M J_u(U_x)^T
```

正文明确 G 只包含 policy-gradient loss，排除显式正则项。第四章开头的
`ΔF ≈ −η <∇F, ∇L_x>` 使用 M=I。因此本示例固定 M=I，测量 PG-only 的小步
SGD 更新；每个来源组都恢复同一 anchor。它检验局部公式，不重建历史 AdamW 更新。

建议在命题前补充一句条件说明：

> We consider the source-induced policy-gradient update
> $\Delta\theta_x^\tau=-\eta_\tau\mathbf M_\tau g_\tau(\boldsymbol x)$,
> with the local update map held fixed for the comparison; explicit
> regularization and optimizer carryover are outside this source term.

## 2. 最小预算与选择规则

| 项目 | 执行口径 |
|---|---|
| anchor | 同一个 Qwen2.5-Math-1.5B base；所有来源和观测使用相同参数 |
| 来源 | intractable、hard、frontier-hard、frontier-easy、easy 各 1 个完整 G=8 rollout 组，共 5 组、40 条 response |
| 数据复用 | 读取现有 mechanisms 的完整 groups artifact；核对 behavior 为同一 base、完整组身份及 old logp/advantage。旧三臂 snapshot 和 probe64 均不覆盖 intractable，必须补充真实记录 |
| 组边界 | 按真实 rollout group 身份保留 8 条响应；此处是独立组实验，不按历史 optimizer substep 拆组，也不合并同题的多次 rollout |
| 观测 | 从五类固定 held-out bank 每类取一条 response，共 5 条；优先已验证正确 response，某层没有正确 response 时明确标注实际正误/未知 |
| 选择 | 来源每层按完整 input token 总数从短到长选取，group ID 打破平局；probe 正确优先，再按完整上下文长度和 response ID 排序。计算影响前冻结清单，保留真实零信号组、不事后换题 |
| loss | 原冻结 advantage/old logp 的完整 clipped PG loss；统一使用每个组的有效 token 均值；KL、entropy、momentum、weight decay 均为零 |
| 数值 | 模型与固定文本 readout 使用 fp32；无需生成新回答，无需加载 reference model |
| 实测校准 | 从预先固定的五类顺序中取前两个非零参数梯度组，分别在 η 与 η/2 测实际输出变化；每次恢复 anchor；不足两个则如实报告 |

来源与 probe 须题目隔离，沿用既有 bank 的 family 隔离。保留完整 prompt/response
上下文，不截断长回答后继续沿用其终局 reward/advantage。优先选短样本即可减小开销。

只计算 5 个来源组梯度和 5 个观测梯度，得到 25 个内积；组梯度计算仍需处理各组
完整的 8 条 response。有限步校准最多为 2 个来源 × 2 个步长 × 5 条 probe 的前向读出。
采用逐 response 累积梯度、CPU 缓存观测梯度即可复用计算；不需要完整 Jacobian、
JVP、Frobenius sketch 或 SAE。具体耗时取决于卡型及文本长度，此处不预估分钟数。

## 3. 三个量及独立验证

以固定 response r 的平均目标 token log-probability 为观测：

```text
Y_r(θ) = (1/T_r) Σ_t log π_θ(y_rt | x_r, y_r,<t)
g_x = ∇_θ L_x = J_u(U_x)^T G_x
S_x = ||G_x||₂
κ_xr = −<∇_θ Y_r, g_x> / S_x             （S_x > 0）
I_lin(x,r) = −η <∇_θ Y_r, g_x> = η S_x κ_xr
I_actual(x,r) = Y_r(θ − η g_x) − Y_r(θ)
```

κ 是沿实际信号方向、包含 readout 的有符号有效迁移系数，相当于对
`−T K (G/||G||)` 取目标 token、再按位置平均。它不是 K 的 Frobenius 范数，
也不是旧脚本的 KT。S 的 reduction 权重必须与 L_x 完全相同；使用 clipped PG
的真实导数，不能在 clipping 激活时继续套用未裁剪的 `−A*r` 系数。

当 S=0 时，κ 记为 N/A，PG 参数更新和预测影响为零。若存在真实全同奖励组，
可用它作为零信号对照。正 I 只代表固定 response 的概率增加，不能写成准确率提高；
正确与错误 response 的概率增加具有不同解释。

`I_lin=ηSκ` 是定义和链式法则给出的等式；检验公式需要独立前向得到 I_actual。
报告两个步长的预测/实测值、绝对残差、非近零项的符号一致性及实际参数位移范数。
η 在显示影响模式之前固定，并对全部来源统一；若校准显示非线性过大，可以统一
减半后重算。若位移或输出差已落入 fp32 舍入噪声，则记录未分辨，不能继续缩小
并宣布验证通过。两个来源的小校准无需包装成大样本相关性检验。

## 4. 第三章只增加一个紧凑案例图

建议标题：**Illustrative Single-Step Transfer**。

- 左侧：5 个来源的 S；结果表保留参考难度、reward 成功数、有效 token 数。
- 中间：5×5 的有符号 κ 和 I_lin 热图，行是来源组，列是固定 probe response。
- 右侧：两个校准来源的 I_lin 与 I_actual，小图标明 η/η/2。

展示全部预先选定的来源。可以指出实测存在的现象：非零信号却近零影响；
相近 S 却不同影响；同一来源对不同观测的作用不同；或正负迁移并存。
不要求全部现象出现，不预设 frontier 最好，也不为制造符号翻转筛换样本。
本次固定为五类各一组；没有出现明显差异就如实报告。短样本及少量组的案例
不代表整个难度层的平均效应。intractable 表示校准阶段未观察到成功，
不等于真实成功概率为零；该组是否零信号由它实际的 reward/advantage 决定。

## 5. 可直接接入第三章的英文方法草稿

以下保留将来时，避免把待运行实验写成已经完成。完成后依据真实输出改为过去时，
增加一两句具体观察及图引用即可。

```latex
\subsection{Illustrative Single-Step Transfer}
\label{sec:illustrative_transfer}
We will illustrate Proposition~\ref{prop:per_step_influence} at a single
base-policy checkpoint using five frozen rollout groups and five fixed
held-out responses, with one source group and one observation from each
reference difficulty level: intractable, hard, frontier-hard, frontier-easy,
and easy.
Each source will induce a separate small policy-gradient update from the
same checkpoint, with $\mathbf M_\tau=\mathbf I$ and no explicit regularization.
For a fixed response $r$, let $Y_r(\theta)$ be its mean target-token
log-probability and $g_x=\nabla_\theta\mathcal L_{\boldsymbol x,\tau}$.
We will measure the signal magnitude $S_x=\|\mathcal G_\tau(\boldsymbol x)\|_2$
and, for $S_x>0$, the signed effective transfer
\begin{equation}
\kappa_{x,r}=-\frac{\langle\nabla_\theta Y_r,g_x\rangle}{S_x},
\qquad
I^{\mathrm{lin}}_{x,r}=\eta_\tau S_x\kappa_{x,r}.
\label{eq:illustrative_transfer}
\end{equation}
Here $\kappa_{x,r}$ measures transfer along the realized signal direction,
including the output readout, rather than the norm of the transfer kernel.
For two nonzero-signal sources, we will compare this prediction with
$Y_r(\theta^\tau-\eta_\tau g_x)-Y_r(\theta^\tau)$ at two step sizes.
This local comparison will examine how source-signal magnitude relates to
signed changes in fixed observations; it does not estimate difficulty-level
average effects or changes in generation accuracy.
% PENDING: Insert the measured case figure and its observed pattern.
```

结果之后的过渡句可写成（不预设实验结论）：

> The output-space analysis measures where a source-induced update transfers.
> It leaves open which internal representations change along with these
> predictions. We next apply the same local influence framework to features
> in a frozen SAE space.

第四章以 `Y_r` 替换为冻结 SAE 标量 `F_φ`，得到
`ΔF_φ ≈ −η <∇F_φ, g_x>`，与当前第四章开头完全一致。输出案例本身尚不能
证明 SAE 特征是迁移的中介；功能性路径检验属于后续特征干预。

## 6. 远程运行入口

从仓库根目录执行。依赖沿用实验环境的 Python >=3.10、torch、transformers、
safetensors；生成图另需 numpy、matplotlib、Pillow。不运行新采样时无需 math-verify。
不安装整个 verl/Ray/FSDP 栈也能执行本入口。

### 6.1 输入与冻结（不加载模型）

`--groups` 是 `python -m xrl_analysis.mechanisms sample` 或 `freeze-groups`
产生的目录，包含 `groups.jsonl` 和有 hash 的 `manifest.json`。可重复传入多个目录；
它们最终选中的五个组必须来自同一个 actor fingerprint。
`--probe-bank` 支持 SAE frozen bank 目录（`bank.jsonl` + `manifest.json`），
也支持 D1 的 response_bank JSONL，并可重复传入补充 bank。

```bash
python3 scripts/chapter3_transfer_example.py prepare \
  --groups /path/to/five_class_groups \
  --probe-bank /path/to/five_class_bank \
  --output /path/to/ch3_example/selection.json
```

如果 D1 bank 缺少 family_id，增加 `--probe-families /path/to/probe_families.parquet`
（或 JSONL），文件须包含真实审计得到的 `sample_id,family_id`，不凭空填同一值。
旧 probe64 只有四类，传入它时还必须用第二个 `--probe-bank` 提供 intractable
的固定 held-out response；来源 groups 也须覆盖第五类。

若已有的是完整安全 JSONL、而不是 groups artifact，可先用现有入口冻结：

```bash
python3 -m xrl_analysis.mechanisms freeze-groups \
  --records /path/to/complete_groups.jsonl \
  --provenance /path/to/real_provenance.json \
  --config config/analysis/mechanisms_restart.json \
  --output /path/to/five_class_groups
```

每个来源 response 的必要字段沿用 mechanisms 合同：sample_id、family_id、
group_id、trajectory_id、tokenizer_id、actor_id、reference_id、phase、rollout_seed、
difficulty_initial、input_ids、response_start、response_mask、old_log_probs、
ref_log_probs、advantages、reward。G8 组身份、奖励重算 advantage、token 数及
源/观测隔离都会校验。分析实际不使用 ref_log_probs，但导入完整既有 artifact
仍保留该原始合同字段。本脚本不直接反序列化旧分布式 snapshot pickle。

如果第五类没有现成 rollout，需先为真实的 intractable 训练题采一个 G8 组并保存完整字段；
可复用现有 `mechanisms sample --groups-per-prompt 1`，其 prompts 也需要真实 family、
tokenizer、冻结 difficulty 和 ground_truth。不能用 hard 改标签或手造全零 advantage 补位。

### 6.2 计算与实测校验

```bash
python3 scripts/chapter3_transfer_example.py run \
  --selection /path/to/ch3_example/selection.json \
  --model /home/admin/models/Qwen2.5-Math-1.5B \
  --device cuda:0 \
  --learning-rate 0.001 \
  --output /path/to/ch3_example/run_eta1e-3
```

默认 η=1e-3 是独立 SGD 示例的试探步长，不是原训练 Adam 的 lr。
读 `calibration.csv` 的非线性残差、参数舍入误差与 resolved 后再判断局部近似；
若非线性太大，用同一 selection 和全局更小 lr 另建结果目录，不能根据单个样本符号调 lr。
只有两个来源实测时，其余来源的 actual_delta 留空，不填零、不冒充完整实测矩阵。
`--calibration-sources 5` 可对全部非零来源校准；默认保持 2。

梯度缓存存 CPU：1.5B 模型的五条观测梯度约占 30 GB 主机内存，另有来源梯度、
参数备份等开销。GPU 内逐 response 计算，参数与前向 FP32；仍需足够显存，
不承诺适配小卡。用 `prepare --max-length N` 可以排除整个超长候选，但不会截断回答。

输出：`selection.json`（本次选择副本）、`report.json`、`sources.csv`、`pairs.csv`、
`calibration.csv`、`matrix_kappa.csv`、`matrix_predicted_delta.csv`、
`matrix_actual_delta.csv`、`transfer_example.png/svg` 和 `report.md`。
每次必须使用新的结果目录，拒绝覆盖。`--no-plot` 可在缺少绘图库时仅输出数据。

### 6.3 单机多卡分片（8×H20）

同一份 `selection.json` 不变，将单卡的 `--device cuda:0` 替换为 `--gpus`：

```bash
python3 scripts/chapter3_transfer_example.py run \
  --selection /path/to/ch3_example/selection.json \
  --model /home/admin/models/Qwen2.5-Math-1.5B \
  --gpus 0,1,2,3,4,5,6,7 \
  --learning-rate 0.001 \
  --calibration-sources 2 \
  --output /path/to/ch3_example/run_eta1e-3_8gpu
```

直接运行普通 Python，**不用 torchrun、DDP、NCCL**。这是单机独立任务分片，
不是模型并行；每张卡仍须容纳完整 FP32 模型及单条回答的计算。`--device` 与
`--gpus` 互斥，不传 `--gpus` 时保留原单卡流程。

GPU 编号是当前进程的**可见设备序号**，尊重调度器设置的 `CUDA_VISIBLE_DEVICES`。
例如已有 `CUDA_VISIBLE_DEVICES=4,5` 时，应传 `--gpus 0,1`，分别使用物理卡 4、5；
不会绕过继承的 GPU 掩码去占用其他卡。也可只传 `--gpus 0,1,2,3` 使用四卡。

执行分两阶段：

1. 5 个来源梯度任务、5 个 probe 梯度任务，在所选卡上动态调度，每卡同时最多一个。
   每个 G8 组完整计算，不拆 response、不改变 token-mean 分母；probe 梯度只计算一次。
2. 汇总所有来源的参数梯度范数，仍按固定五类顺序选择前两个非零来源。
   5 个来源分别计算各自的 5 项内积，选中来源再执行 η、η/2 实测。
   校准使用所在 GPU 重新测量的基线与无更新噪声；它们和相对于初始 probe 基线的
   差异保存在 `report.json` 的 `calibration_anchors` 中。最终按五类固定顺序合并，
   仍输出 25 个预测和默认 20 个校准项；零梯度来源不会占用校准名额。

额外资源与运行注意：

- `shards/` 保留 CPU FP32 梯度与带 hash 的分片元数据。1.5B 参数模型每条梯度约 6 GB，
  5 条 probe 加最多 5 条非零来源梯度约 **60 GB 磁盘**，另需余量。
  建议将结果目录放在本地高速 SSD，不用慢速网络盘。零参数梯度不写张量文件。
- 汇总用 `mmap` 共享缓存页，不为每个进程复制五条 probe 梯度；但并行模型加载、来源
  梯度计算和校准备份仍需要充足主机内存。内存/I/O 紧张时先用 2–4 卡。
- 每个任务独立加载模型，阶段之间有加载和缓存 I/O 开销；8 卡不是八倍加速，
  默认校准阶段只有两个 GPU 计算任务。实际耗时仍需 H20 远程实测。
- `--worker-threads 1` 为默认，限制各进程 CPU 线程、防止过度抢占。
  `--worker-timeout 7200` 是每个任务的秒数上限，可按上下文长度调整。
- `logs/source-*.log`、`logs/probe-*.log`、`logs/result-*.log` 保存逐任务日志。
  任一 worker 失败或超时会终止并回收其他在跑任务，不生成完整成功报告。
  中断时保留已有缓存和日志，不自动删除；当前不支持断点续跑，重试请用新目录。
- 每次运行绑定独立 run ID、selection ID、模型 fingerprint 和代码 hash，拒绝混用分片。
  模型只在父进程完整 hash 一次，worker 加载前后检查文件清单、大小和时间戳等状态。
  运行期间不要修改 checkpoint 或分析代码；文件状态检查是防误改措施，不替代内容 hash。

## 7. 实现和验证边界

- 入口：`scripts/chapter3_transfer_example.py`；数学核心：`xrl_analysis/minimal_transfer.py`；
  多卡调度与缓存：`xrl_analysis/transfer_shards.py`。
- CPU 测试使用明确的 tiny 模型 fixture，覆盖精确 clipped PG 导数、零信号、
  五类完整性、题目隔离、模型恢复、有限步校验、选择 hash 和结果导出；这些不是 MATH 实证结果。
- 本机绘图依赖 Pillow 缺失，绘图 smoke 跳过；数值计算、选择和 JSON/CSV 导出均已实测。
- 扩展执行既有 `tests/analysis/test_mechanisms.py` 时，11 项因本机缺少 transformers
  在模型导入阶段失败；该扩展回归须在依赖齐全的远程环境复核。
- 多卡测试额外覆盖逆序完成、同卡校准基线、GPU mask、分片完整性、缓存损坏和失败清理；
  CPU tiny 模型的真实子进程测试走完 15 个任务的启动、缓存与合并，结果与单卡一致。
- `python3 -m pytest -q tests/analysis/test_minimal_transfer.py tests/analysis/test_chapter3_transfer_example.py tests/analysis/test_transfer_shards.py tests/analysis/test_transfer_shards_subprocess.py`
  可在远程运行前复核逻辑；真实模型数值、运行耗时和显存尚待远程测试。

- `scripts/update_transfer_decomposition.py`：可以参考读取 bank、信号范数的分块归约；
  不直接调用其完整 run。该路径的主 I 使用单组 AdamW，S 含 KL，不能不改口径
  就当作本实验；`--group-limit` 也不会将它变为本方案。
- `xrl_analysis/mechanisms/objective.py` 的 clipped PG 表达式已被新核心复用；
  S 来自同一 loss 的真实 logit 梯度，与参数梯度的归约严格一致。
- 完整组的有效 token advantage 全为零时，PG-only 信号和梯度解析为零；
  跳过该组全部前向/反向并记录 `forward_skipped_zero_advantages=true`，
  ratio 指标留空。这是精确零路径，未用该规则预设 intractable 的实际奖励。
- 本机 torch 可用、CUDA 不可用、transformers 未安装，且没有所需模型、
  rollout snapshot 或 response bank。用户明确选择本地交付代码、远程自行测试；尚无模型实测结果。
- 历史 D2 有校准和迁移结果记录，但原始 `/home/admin/analysis/EXP-006/` 产物曾因
  执行机重装丢失；不能把旧记录改写成本方案的新结果。

## 8. 远程执行记录（2026-09-23，四类 4×4）

**范围调整**：执行机重装后 `/tmp/sae_exec` 的正式 bank/dict/target/mech 产物与
`/home/admin` 分析产物全部丢失；本机 intractable 没有任何真实 rollout 记录
（旧三臂 snapshot 与 probe64 均不覆盖该层）。经用户决定（2026-09-23），
本次执行**不补采 intractable**，改为四类 `hard、frontier-hard、frontier-easy、easy`
的 4×4 案例。选择规则、loss 合同、第三节三个量与校准协议不变；
`I_lin/κ/校准` 的解释范围相应限定为四类。代码侧改动：
`prepare` 新增 `--classes`（默认仍为完整五类，本节命令显式传四类），
`load_selection`/分片任务数/热图与矩阵产物按冻结类数泛化；
单测扩展到 59 项（含四类 prepare/run/分片/越界拒绝）全部通过。

**数据基础（全部本机真实记录）**：

- anchor / KL reference / tokenizer：`/mnt/amedelastic-et117-aidc/common/ckpt/Qwen2.5-Math-1.5B`
  （runbook 旧默认路径 `/mnt/.../binzhou.cy/models/...` 在重装后是失效软链，2026-09-23 已在 runbook 记账；
  旧训练实际同权重的该挂载迁移至 `common/ckpt`）。
- 环境备注：该 NAS 输出盘不支持硬链接（`os.link` ENOSYS），
  `_atomic_write_text_new/_write_parquet_new` 已加同等"拒绝覆盖"语义的 rename fallback，
  分析测试 59 项复跑通过。
- probe bank 重建来源：`/mnt/.../ckpt/XRL/EXP-006-math/exp006_d2probe/natural/seeds/seed42/analysis_artifacts/rollouts/train/1.jsonl`
  ——GRPO 第 1 步 rollout（actor 初始化即 base，ref-KL 均值 −6.7e-05、最大 7.2e-03，
  视为 base anchor 行为），64 题 × G8、四类覆盖（easy 42 / frontier-easy 11 / hard 6 / frontier-hard 5 题）。
  经 `output_dynamics build-bank` 冻结为 D1 response bank（max_per_sample=2，正确+错误各一条优先）。
- family 审计：沿用既有约定 `xrl:family:` + prompt canonical fingerprint（exact-prompt 等价为唯一自动合并；
  近重复人工审计仍未做，与旧 D1/bank 边界一致）。
- 来源 prompt：`/mnt/.../dataset/math/EXP-005/natural/train.parquet` 四类训练池（同一 tokenizer 冻结模板
  chat-template 预分词），排除 probe 64 题的 sample_id/family；每类选最短 3 个候选，
  `--groups-per-prompt 1`（每候选一完整 G8 组）→ prepare 在完整组上按 token 总数取每类最短一组。
- 来源与 probe 隔离：sample/family/prompt-tuple 三重排除（mechanisms `validate_prompts`
  与本章 `select_cases` 两级）。

**命令**（产物根 `$BASE=/mnt/.../ckpt/XRL/EXP-006-math/chapter3_minimal_transfer`）：

```bash
# 1) probe family/分配 + 四类来源 prompt 冻结（不加载模型）
python3 scripts/chapter3_rebuild_inputs.py \
  --natural /mnt/.../dataset/math/EXP-005/natural/train.parquet \
  --dump /mnt/.../exp006_d2probe/natural/seeds/seed42/analysis_artifacts/rollouts/train/1.jsonl \
  --model /mnt/amedelastic-et117-aidc/common/ckpt/Qwen2.5-Math-1.5B \
  --classes hard,frontier-hard,frontier-easy,easy --candidates-per-class 3 \
  --output $BASE/data

# 2) D1 response bank（tokenizer 同源）
python3 -m xrl_analysis.output_dynamics build-bank \
  --rollouts <step-1 dump> --tokenizer /mnt/amedelastic-et117-aidc/common/ckpt/Qwen2.5-Math-1.5B \
  --max-per-sample 2 \
  --output $BASE/data/response_bank.jsonl --manifest $BASE/data/response_bank_manifest.json

# 3) SAE 目录式 bank（mechanisms sample 的 --bank 与隔离校验）
python3 -m xrl_analysis.sae freeze-bank \
  --records $BASE/data/response_bank.jsonl --assignments $BASE/data/probe_assignments.jsonl \
  --output $BASE/data/bank

# 4) 来源 G8 组（anchor=base，四卡并行）
python3 -m xrl_analysis.mechanisms sample \
  --model /mnt/amedelastic-et117-aidc/common/ckpt/Qwen2.5-Math-1.5B --reference /mnt/amedelastic-et117-aidc/common/ckpt/Qwen2.5-Math-1.5B \
  --tokenizer /mnt/amedelastic-et117-aidc/common/ckpt/Qwen2.5-Math-1.5B \
  --prompts $BASE/data/prompts_hard.jsonl --bank $BASE/data/bank \
  --config config/analysis/mechanisms_restart.json \
  --groups-per-prompt 1 --phase screening --seed 42 --device cuda:0 \
  --output $BASE/data/groups/hard
# （frontier-hard / frontier-easy / easy 同构，cuda:1/2/3）

# 5) 冻结选择
python3 scripts/chapter3_transfer_example.py prepare \
  --groups $BASE/data/groups/hard --groups $BASE/data/groups/frontier-hard \
  --groups $BASE/data/groups/frontier-easy --groups $BASE/data/groups/easy \
  --probe-bank $BASE/data/response_bank.jsonl \
  --probe-families $BASE/data/probe_assignments.jsonl \
  --classes hard,frontier-hard,frontier-easy,easy \
  --output $BASE/selection.json

# 6) 8 卡分片计算
python3 scripts/chapter3_transfer_example.py run \
  --selection $BASE/selection.json \
  --model /mnt/amedelastic-et117-aidc/common/ckpt/Qwen2.5-Math-1.5B \
  --gpus 0,1,2,3,4,5,6,7 \
  --learning-rate 0.001 \
  --output $BASE/run_eta1e-3_8gpu
```

**预期核心指标**：4 个来源的 S 与 reward 成功数；4×4=16 个 κ/I_lin；
默认 2 个校准来源 × {η,η/2} × 4 probe = 16 项 calibration；
`resolved` 判定、符号一致数与 fp32 舍入/位移指标按 §3 口径逐项落盘。
四类中没有预设零信号组；若某组 advantages 全零仍按真实零路径处理并记录。
η=1e-3 起步；若校准显示非线性过大，按 §6.2 规则全局减半重算，不按单样本调参。

### 执行结果（回填）

**运行**：2026-09-23 22:07–22:15，8×H20-3e 分片，`run_eta1e-3_8gpu/`，墙钟 430.6 s，
12 个分片任务（4 来源梯度 + 4 probe 梯度 + 4 结果任务）全部成功，无失败/超时。
指纹链：selection_id=`12deb1af…`、shard_run_id=`84dd4688…`、model_fingerprint=`a85ee3c2…`。

**来源信号（sources.csv）**：四类各一个真实 G8 组，全部非零信号，无 clipping
（ratio_min=ratio_max=1.0，clipped_token_fraction=0，token-mean 分母 2435–3882）：

| 来源 | S=‖G‖₂ | reward 成功 | tokens |
|---|---|---|---|
| hard | 0.00666 | 2/8 | 2435 |
| frontier-hard | 0.00901 | 6/8 | 3882 |
| frontier-easy | 0.00860 | 5/8 | 2664 |
| easy | 0.00914 | 5/8 | 3142 |

**κ / I_lin（16 项全部落盘）**：κ 矩阵符号混合、非对角主导——

- hard 来源对全部 4 条 probe 为正迁移（κ=1.1/4.2/5.1/6.8）；
- easy probe 列从 3/4 来源收到最大幅度正迁移（κ 最高 9.2，来自 frontier-hard）；
- frontier-hard 与 easy 的 S 几乎相同（0.00901 vs 0.00914）但 κ 模式完全不同；
- frontier-hard 来源对 hard/frontier-hard 为负、对 frontier-easy/easy 为正——同一来源符号跨观测翻转。

**校准（calibration.csv，canonical 前两个非零来源 hard、frontier-hard × {η,η/2} × 4 probe = 16 项）**：

- resolved 16/16，符号一致 16/16；无更新前向漂移与基线漂移均为精确 0.0。
- 非线性残差最大 9.1e-07，贴噪声阈值 1e-07；‖Δθ‖≈1.2e-3 时残差占实测变化约 1–4%，
  与 `O(||Δθ||²)` 预期一致。
- fp32 舍入效应被显式分离：η 步 20–27%、η/2 步 26–37% 的参数坐标更新被舍入为零
  （`zeroed_update_fraction`），因此 η/2 实测不严格等于 η 的一半（如 hard→hard：
  7.27e-6 → 3.92e-6，比值 0.539）；按实际存储步长重算的 `implemented_delta_prediction`
  与实测重新对齐（最大相对偏差 10.1%，出现在最小量级项上，绝对偏差 ≤9.1e-7）。

**直接结论**：在固定 anchor、PG-only、M=I 口径下，`I_lin=ηSκ` 对实测输出变化给出
定量闭合的预测（噪声量级残差、双步长符号全对），且输出空间迁移模式非平凡
（符号混合、非 S 单调、非对角主导）。按 §5 既定解释边界，该结果支撑第三章向第四章
过渡：局部一阶框架在输出 readout 上经受了独立前向检验，"哪些内部表征随之改变"
成为有动机的下一步；但不构成难度层统计结论，也不证明 SAE 特征是迁移中介。

**产物修正与图**：`plot_report` 原标题硬编码 "five…five"（`chapter3_transfer_example.py`），
已改为按实际类数生成并复跑 30 项单测通过；新增 `scripts/chapter3_figure_ggplot.py`
（ggplot2 风格重绘图，只读 run 目录不重算），产物在 `$BASE/figure_ggplot/transfer_example_ggplot.{png,pdf,svg}`。

**入仓镜像**：本次运行的轻量结论数据（`sources.csv` / `pairs.csv` / `matrix_*.csv` /
`calibration.csv` / `report.{json,md}` / `selection.json` / `shard_run.json` / 运行日志）
与两张图（内建四联图 + ggplot 重绘）已镜像到
`analysis_artifacts/chapter3_minimal_transfer/`（见该目录 README）；47 GB 分片梯度缓存与
逐样本 dump 仍留在 `$BASE/run_eta1e-3_8gpu/shards/`，不入 git。

## 9. SAE readout 桥接校准（2026-09-24 补做，eval/diagnostic）

**目的**：把 §5 的 3→4 过渡从"数学同构 + 输出侧实证"升级为双侧实证——用同一
selection、同一 anchor、**同一份缓存来源梯度**（`run_eta1e-3_8gpu/shards/`，按 digest
校验加载，不重算），把 readout 从 `Y_r` 换成冻结 SAE 标量 `F_φ`，对同一批校准来源
（hard、frontier-hard）做同款 η/η/2 校准。若残差同样落在噪声量级，第四章开头的
`ΔF_φ ≈ −η⟨∇F_φ, g_x⟩` 替换就有了直接实测依据。

**冻结 SAE 的来源**（原 EXP-006 字典已随执行机重装丢失，本次为重建）：

- bank：`data/response_bank.jsonl` 同一批 128 条记录，重冻为 fit/validation 划分——
  4 条 probe 所在 family 全部划入 validation（fit 60 题 / validation 4 题），
  与输出 run 的全 validation bank 只相差 split 标签，response 逐条同源；
- 抽取：anchor fp32、`middle` 层（`model.layers.13`）post-residual，128 条 × ≤128 位，
  共 16229 个保留位置（`sae extract`）；
- 训练：`config/analysis/sae_pilot.json`（matryoshka，expansion 8 → 12288 特征，k=32，
  2M exposures，seed 42），489 步完成；**字典只用于本桥接，不继承旧 EXP-006 字典结论**；
- 重建质量（validation、response 段）：NMSE 0.24–0.33、EV 0.52–0.63、L0 63–85、
  dead latent 0.40–0.61——小数据演示字典，质量中等；链式闭合检验只要求其"冻结且可微"，
  但特征语义解读需受此质量约束。

**协议**：readout `F_r` = 冻结特征在该 probe `response_content_target_indices` 上的
平均激活；特征规则 = 每条 probe 在 anchor 处平均目标激活的 argmax（计算梯度前冻结）：
hard→特征 725（0.713）、frontier-hard→156（0.832）、frontier-easy→112（0.729）、
easy→1681（0.739）。内积、理想/存储步长预测、restore、噪声阈值 1e-7 与 §3 同款；
脚本 `scripts/chapter3_sae_bridge.py`，产物 `$BASE/sae_bridge/`（`run_bridge/report.json`、
`bridge.csv`、`bridge_figure.{png,pdf,svg}`）。

**结果（2 来源 × {η,η/2} × 4 probe = 16 项，墙钟 1333 s）**：

- resolved 16/16、符号一致 16/16；无更新噪声与 restore 漂移均为精确 0.0。
- 非线性残差（实测 − 存储步长预测）最大 1.1e-6；13/16 项相对偏差 ≤6%。
- 相对偏差最大的三项（9.5–70%）全是 |ΔF|≤1.6e-6 的最小量级项（η/2 的近零预测），
  绝对残差 ≤1.1e-6、相对 F 基线（≈0.74）约 1e-6 量级——与输出侧同一模式：
  一阶项趋零时二阶项占主导，符号仍全部正确。
- fp32 存储步长诊断与输出侧一致（zeroed_update_fraction、位移范数逐列落盘）。

**直接结论**：在同一 anchor、同一更新下，`ΔF_φ ≈ −η⟨∇F_φ, g_x⟩` 对冻结 SAE readout
也定量闭合（双步长、16/16 符号、残差贴近噪声），第四章开头的 readout 替换由此获得
直接实测依据，3→4 过渡所需的局部一阶框架在输出侧与特征侧均成立。
边界不变：这仍不证明 SAE 特征是迁移中介（功能性路径检验属于后续特征干预），
不扩展为难度层统计结论；特征语义解读受该演示字典质量约束。
