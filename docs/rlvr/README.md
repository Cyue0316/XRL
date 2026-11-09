# XRL：研究方案与实施路线

> 本文是设计与调研交付，不是新实验记录。未在本次工作中运行 GPU 实验，也未重新计算服务器上的三 seed 原始数据。
> 实验事实以 [实验索引](../experiments/experiment-index.md) 和原始产物为准；本轮统一后的研究决策以本文为准。9 月 7 日方案的细节在不与本文冲突时继续适用。

## 1. 项目要回答什么

**不同难度的训练样本，在 RL 的不同阶段提供什么信号；这些信号如何通过参数更新改变其他题的输出与内部表征；哪些变化确实参与了泛化改善或退化？**

XRL 提供 verl/GRPO 训练、静态难度标签、matched 对照和逐步产物；ChatGPT RLVR 项目提供论文的 learning-dynamics 表述、固定语料与共享 SAE 方案。二者合成同一条证据链：

```text
固定初始难度 d₀ + 实际曝光 qτ
  → 当前 group 的有效信号 Γτ
  → 对固定目标的有向更新 λτ
  → 输出变化 Δlogp / 表征变化 Δh / 特征变化 Δz
  → 一步校准与 one-prompt 剂量实验
  → 混合分布的数据干预 × feature 干预
```

论文工作标题：**Beyond Reward Sparsity: How Sample Difficulty Shapes Learning Dynamics in RLVR**。
核心命题是“信号可用性不等于更新有效性”。不预设 frontier 最优、easy 只学格式或 hard 必然创造新能力。

按已有项目文档，[Mechanistically Interpreting the Role of Sample Difficulty in RLVR for LLMs](https://arxiv.org/abs/2605.28388)
是本项目已有工作；这里是在其难度、one-sample和T-SAE分析基础上补强测量与因果证据。
本次已核对公开稿的存在与内容，但未复算其原始实验；旧稿数据与当前EXP-005 matched实验的协议不同，分开记账。

## 2. 已有结论与尚未成立的结论

### 2.1 最新实验状态

| 实验 | Git 中的最新记录 | 可用结论 |
|---|---|---|
| EXP-004-math | seed42，batch64，117 个 trainer steps；整体 greedy pass@1 0.402→0.452，MATH-500 0.650→0.702 | full-natural 的学习动态与 instrumentation 基线；不能当三 seed natural 对照 |
| EXP-005a-math | 6 臂 × seeds 42/43/44 = **18 run 完成**，记录完成日 09-12 | 难度子集与各自 size-matched 对照的跨 seed 比较已经具备 |
| EXP-005b-math | 09-22 远程记录：**seed42 × 4 臂**已到116步、跨臂分析产出；收尾 rc=1 的边界已记录 | 单 seed 描述性结果已具备，43/44 为后续扩展；不能据此通过跨 seed gate |
| EXP-006 | 固定文本、共享 SAE、局部归因、真实更新及干预入口已实现，离线测试已接入 | 正式数据接入、GPU运行、一步预测和机制 gate 尚待验收；工程实现不代表实验完成 |
| RAGEN 正式实验 | Math Gate M3 尚未通过 | 保持后续阶段；已有数据和源码集成不等于正式机制验证 |

EXP-005a 的 MATH-500 结果（`subset − 对应 matched`，从已提交索引读取，非本次复算）：

| 难度臂 | 三 seed 平均差 | seed 方向 / 统计边界 |
|---|---:|---|
| easy-only | 约 −0.015（−1.5 个百分点） | 三 seed 全负；配对 t 95% CI 跨 0 |
| frontier-only | 约 +0.004（+0.4 个百分点） | 未建立稳定正收益；配对 t 95% CI 跨 0 |
| hard-only | 约 −0.029（−2.9 个百分点） | 三 seed 全负；配对 t 95% CI 跨 0 |

准确表述是：**在这组配置和三 seed 预算下，未检出难度隔离带来的稳定端到端正收益**。
这不等于证明所有难度方案等效、hard 必然有害或提高训练预算也无效。

已记录的过程观察：frontier-only 的 frontier-hard probe acc 约 0.453；hard-only 的 easy probe
约 0.897，matched 约 0.931；hard-only 的熵与长度保持较高，未达到既定持续正确率 onset。
这些支持选择机制分析目标；“卡探索态”“格式塑形”仍是解释候选，需要固定文本与干预验证。

### 2.2 必须纠正的口径

1. **约 6% 是 TP8 与 TP1 的逐题结果不一致率，不是准确率均值的标准误。** 不能据此推出
   `|Δaccuracy| < 0.03` 一律无效。比较时固定 backend/TP/解码，分别报告重复推理差异、同题配对差异、
   RL seed 间差异；n=3 的 t 区间精度有限，不把 `[min,max]` 写成 CI。
2. **trainer step 与 optimizer update 分开。** 当前脚本 batch=64、PPO minibatch=32、G=8、
   ppo_epochs=1；FSDP 按 G 和 DP 归一 minibatch，每个 minibatch 调一次 optimizer.step。
   因此按这些配置，1 个 trainer step 通常包含 **2 次 actor optimizer updates**，116 steps 通常对应 232 次。
   这是代码推断，历史 run 仍须用 resolved config/计数核验。相邻保存权重先称 checkpoint interval；
   不把旧文件名直接当论文的单次更新 τ。scheduler 当前每次 update_actor 调一次。
3. **理论 loss 与实际 loss 对齐。** 本地默认 `token-mean`、样本标准差 `torch.std`、
   log-ratio clamp、dual clip、microbatch accumulation；不能直接用 `Â/(G T_j)` 代表历史梯度。
   本地优化器是 AdamW，默认 weight decay=0.01；零 task 梯度不保证零参数位移。
4. **EXP-005b 的 easy_heavy 并不比 natural 更偏 easy。** natural≈62/27/11，
   easy_heavy=60/30/10。它接近 natural，可作近似配比重复对照；不能用于强声称“提高 easy 占比”的效果。
   已启动的臂名和数据保持可追溯，未来若设计真正 easy-heavy 应另建数据版本。
5. **等 draw 不等于等算力。** 7,424 个 prompt draws 对齐不消除 response 长度、有效 group、
   unique 题数与重复曝光差异。三种横轴分别报告：trainer/optimizer updates、训练/生成 tokens、实际耗时。

代码证据：[`core_algos.py`](../../verl/trainer/ppo/core_algos.py)、
[`dp_actor.py`](../../verl/workers/actor/dp_actor.py)、[`fsdp_workers.py`](../../verl/workers/fsdp_workers.py)、
[`EXP-005a 脚本`](../../train_scripts/qwen2.5_math_1.5b_math_exp005a.sh)。

## 3. 两个项目的方案冲突如何合并

| 议题 | 原 XRL / 论文草稿 | 统一决策 | 验证与代价 |
|---|---|---|---|
| 主 SAE | 09-07 普通 BatchTopK；旧稿 final-only T-SAE | **跨臂、跨 checkpoint 共享 Matryoshka BatchTopK，无 temporal loss** | 普通 BatchTopK 作架构对照；共享字典不是已验证的最优架构 |
| base 字典 | 原方案仅有可选 pre-window | 显式增加同架构 **base-only** 对照；pre-window 仅用于前瞻性问题 | 两者不能混称；额外字典单独计预算 |
| temporal | 曾混同 token 序列与 RL 时间 | T-SAE 是 token/history 序列对照 | 同结构 λ=0/λ>0 比较；不以 temporal loss 做 checkpoint 对齐 |
| 文本 | 原 train-pool 字典语料、70/30 激活曝光；旧稿外部 R1 文本 | 正式方案采用独立 MATH 分析题，参考解+自身模型输出组成**固定交叉读取库** | 原 probe64 仅作 v1 工程校准；v2 与旧结果不拼接 |
| seed | 旧单 seed 计划基于资产未知 | seed42 发现/方法校准；冻结方法后用43/44确认 | 既有总体结果已被观察，不能称从未触碰的 run；新增独立题提升确认力度 |
| per-step | A K G 理论 + 历史梯度 norm | 先测真实 Δθ 对目标的线性化，再做可回放的实际 loss 分解 | norm 不含方向；model-only 无法恢复历史 AdamW 状态 |
| influence | 上游 MDA CE/head objective | 从完整 prompt-rollout group 的 GRPO 局部贡献起步 | 曲率 IF 后置，必须适配 loss、target、参数集合并通过一步预测校准 |
| 论文结果 | 旧稿存在 one-sample、T-SAE 数值与趋势 | 作为**待核实的历史稿件材料**保存 | 不把 32.61、特征因果机制等自动并入当前 XRL 实验证据 |

共享字典路线与 [Fixed-SAE Track](https://arxiv.org/html/2609.15064v1) 的 pooling/freeze 一致；
该文主分析取 final non-pad prompt token。XRL 要进一步覆盖固定推理前缀、难度处理与训练样本归因，
不能直接继承该文结论。Matryoshka 的依据是多尺度重构的公开方法与实现，选择仍需本任务上的对照。
[Matryoshka 论文](https://arxiv.org/abs/2503.17547)、[官方实现](https://github.com/saprmarks/dictionary_learning/blob/main/dictionary_learning/trainers/matryoshka_batch_top_k.py)。

## 4. 统一数学对象

保留 `τ=actor optimizer update`、`t=token position`、`n=离线难度标定 rollout 数`、`G=训练 group size`。
基座策略、行为策略、KL reference 和当前策略分别命名，不因首步可能相同而混写。
固定 `d₀(x)` 定义 treatment；当前 `pτ(x)`、mixed-group 比例是随训练变化的机制变量。
论文的静态难度统一采用[代码核对后的五层 difficulty_layer](difficulty-definition.md)，由原始成功率直接生成；0.5 归 frontier-hard，全答对端点包含在 easy 中。当前新采样入口为 n=512，已有 MATH 实验沿用冻结的 n=1024 产物，二者分开记录。

对固定观察量 F（固定前缀 logp、数学 span 的平均 logp 或冻结 SAE feature）：

```text
实际变化       ΔFτ = F(θτ+1) − F(θτ)
一阶校准       ΔFτ ≈ ∇F(θτ)ᵀ Δθτ
训练梯度       gτ(x) = Jtrainᵀ Gτ(x)
固定更新映射   CτF(x) = −ητ wτ(x) ∇F(θτ)ᵀ Mτ gτ(x)
输出特例       Δlogπ(o) ≈ −η Σx wx A(o) K(o,Ux) G(x) + regularization + remainder
```

这是 [Learning Dynamics of LLM Finetuning](https://arxiv.org/html/2407.10490v3) 的逐步观点在
GRPO/feature target 上的项目扩展；原论文不自动证明在线 RL 核稳定，也不提供本项目的因果结论。

二值、同题独立采样时 `Γτ(x)=1−pτ(x)^G−(1−pτ(x))^G`。
条件期望 `λτF(x)=E[−∇FᵀMτgτ(x) | mixed group]` 刻画有信号时的有向作用。
在 uniform-reward task 梯度为零等条件下，`E[CτF]` 可按 `qτ × Γτ × λτF` 记账；
保留样本间抵消与 reg 项，不把三个 norm 的乘积当有向贡献。

实际 AdamW 的动量、当前二阶矩、全局 gradient clipping 与 weight decay 使逐题效应不能简单相加。
历史 checkpoint 先做 actual-Δθ 预测；后续受控实验分别报告 frozen-map surrogate 和真实更新结果。
同一状态下的 task-zero 对照保留 KL/熵、AdamW 历史与 decay，并与全不更新的 no-op 区分。

## 5. 每一步怎么做

### D0：冻结资产与数据口径

复用 `python -m xrl_analysis.audit_assets` 清点六臂 × 三 seed，记录 model/tokenizer/template/数据 hash、
checkpoint 间隔、backend、TP、精度、grader 和缺失状态；该工具不证明模型可加载或 run 完成。
原始 rollout 与 checkpoint 的服务器路径继续沿用 runbook。本轮只从 Git 同步，不宣称已搬回这些大产物。

下一次分析要同时保存：`trainer_step`、`optimizer_step`、`minibatch_index`、`ppo_epoch`、
实际 sampled group occurrence ID；同题重复曝光不能仅按 sample_id 合并成一个 group。
现有 ID 合同复用 [`identity.py`](../../xrl_analysis/identity.py)。

**产物/验收：** assets + loss-contract + source manifest；18 run 状态与实际可读权重分开标记；
训练/分析/最终评测按题 ID、保守文本哈希及经核验近重复家族去重，缺失不补零。

### D1：固定文本输出动态，先让测量正确

先按 [probe64 runbook](../experiments/math/2026-09-07-exp006-single-seed-remote-runbook.md)
做 v1：四难度各16题，最多两条固定 base response/题；8题 smoke → frontier/matched 两臂早期区间
→ 全程 → 六臂。43/44 若不保存每一步，只比较实际共同 checkpoint，不插值成单次 optimizer update。

正式 v2 从 MATH test 排除 MATH-500、其他最终评测与训练/原 probe 的重复题后，按家族冻结：
SAE fit/validation/discovery/confirmation 目标 **2000/250/500/500 题**；不足时在看结果前登记实际数，
不从 final test 或 confirmation 借题。它是本 RL 实验的 held-out 分析/开发集，不保证预训练未见过。
相对远程建议的 2000/500/500，增加独立 validation，避免用 discovery 或 confirmation 调字典。

每题固定参考解1条、base2条、六臂各至多2条输出（早/中/晚来源均衡分配），上限15条；去重后真实数入表。
优先复用可追溯输出，补采设固定预算；保留错误/截断/无正例，不采到答对为止。
**所有模型交叉读取完全相同的 token bank**；每题先平均，再跨题平均。自由生成是另一轨行为评测。

用 HF causal forward、固定完整上下文与 masks；`logits[j−1]` 预测 `input_ids[j]`。
保存 target logit、logsumexp、logp、token count；区分过程/答案/格式/EOS。
统计 fp32；模型 eval；padding、单条/批量、重复运行在校准容差内等价。不能为 SAE 切块而截断 LM 历史。

用梯度点积或 [PyTorch JVP](https://github.com/pytorch/pytorch/blob/main/torch/_functorch/eager_transforms.py)
计算 `∇FᵀΔθ`，先核对全参数/参数子集与 tied weights，报告实际差、预测、误差、符号、噪声底与有效点数。
JVP 不支持某 attention kernel 时用常规 backward 点积参考路径，不为省算力换数学目标。

**产物/验收：** split/bank/target hashes、逐题逐区间变化、线性化报告；必须能区分真实输出变化和数值抖动。
正文的单步 Taylor 展开只用于经验证的尺度；多次更新之间明确写 checkpoint-interval approximation。

### D2：测难度对目标的 signed transfer

选 D1 中冻结的早/中/晚窗口，先一个共同 anchor、4 个**真实 optimizer updates**。
保存完整8-rollout group 的 token、mask、reward、detached advantage、old/ref logp、顺序、温度、
microbatch 权重、clipping、optimizer/scheduler/RNG 状态。复用实际 `compute_policy_loss` 与 actor 路径，
不要重新手写一个“近似 GRPO”当真实训练梯度。

先分 task/KL/entropy/decay，再按 group occurrence、初始难度聚合。同时报告 mixed/all-success/all-fail 比例、
每有效 group 的 norm、与目标梯度的有向点积、组内/组间抵消。桶均值梯度须乘回实际权重才能核对 batch 总量。
不要把现有 `bucket_metrics.jsonl` 的 norm 当完整梯度向量。

**产物/验收：** 原更新回放与真实 Δθ 一致；冻结映射下贡献相加能闭合；自适应优化器的不可加部分单列。
历史 model-only 缺 optimizer 时只做明确标记的 fresh-state 实验，不声称精确复现历史 AdamW 更新。

### D3：建立公平的共享 SAE

代码准备入口已实现为 [`python -m xrl_analysis.sae`](../../xrl_analysis/sae/__main__.py)：固定 bank 接入、完整上下文激活缓存、均衡训练、冻结阈值推理、重构/变化量评测和固定文本 feature 干预。配置与命令见[SAE 实验运行说明](sae-experiments.md)。这是工程实现，不表示真实 GPU 字典质量或机制实验已通过。

主模型 Qwen2.5-Math-1.5B；先一层约50%深度 post-residual，记录精确 hook 与零基 layer index。
seed42 初始覆盖 `base + 6 arms × {4,16,64,116}` 共25个去重状态；43/44 用同一字典验证。
额外 EXP-005b 状态纳入字典时升级 dictionary ID 并重算，不能沿用旧 feature ID 的跨版本语义。

主架构复用 vendored `MatryoshkaBatchTopKTrainer`；初始宽度 `8×d_model`、平均 L0 pilot=16/32/64、
batch4096、同一全局仿射预处理。分组比例先 `[0.2,0.8]`、重构权重 `[0.5,0.5]`，使 T-SAE 对照结构可匹配；
这些是预算起点，不是开源结果证明的最优参数。训练采用分层均衡的状态→难度→题→文本→位置流；base只计一次。

每 L0 2M activation exposures pilot，按 validation 选；正式20M × 两个 SAE 初始化 seed。
**本地上游默认 threshold_start_step=1000；2M/4096 只有约489步，照抄默认会完全没有阈值更新。**
runner 必须显式调整 warmup/threshold schedule（例如5%训练步后开始），或用训练/validation
校准阈值并冻结。验收 threshold 已初始化、有限，且 `encode(use_threshold=True)` 的 batch/顺序不变性成立。
`.eval()` 本身不替代明确的阈值推理规则。

主方案激活来自统一固定语料的交叉读取；旧70/30自由生成混合改为可选数据构成对照。
一层主字典基础预算46M exposures；base-only、plain BatchTopK、Temporal 的训练预算额外登记。
相同20M曝光不等于20M distinct tokens，也不等于LM forward成本；三者各自记账。

**验收：** 每 arm/checkpoint/segment 的 EV、NMSE、L0、dead latents、CE变化；
起始 EV≥0.8 与 CE阈值须在 validation 冻结，失败格不用于强机制断言。
还必须检查变化量：`Δh = DΔz + Δr`，报告 `E||Δh−DΔz||²/(E||Δh||²+ε)` 与绝对误差。
状态重构良好不保证变化重构良好；变化太小则报告无法分辨。

### D4–D5：特征解释与功能验证

实现入口见[机制实验运行说明](mechanism-experiments.md)：`freeze-target`、`target-check`、`cards`、`lens`、`output-link`，
以及固定文本/可见前缀自由生成干预。它们共享冻结 SAE 字典；J-Lens 仅作语义读出。

固定字典后在 discovery 上筛选≤20个候选，冻结1个主 feature/小簇和匹配控制。
看均值、firing rate、激活上下文和难度×时间效应；ReasonScore 仅辅助，不把连接词当推理能力。
构造“相同计算、不同表述”和“相近措辞、错误计算”的反例，并独立标记格式/答案提取。
J-Lens 只辅助解码候选方向，不把其名称当因果证据。

在原 residual 上做 `h' = h + D_F(z'_F−z_F)`，保留 reconstruction residual；
no-op、自身 patch、随机/等范数/等频特征、低剂量消融与恢复都要配套。
固定文本与自由生成分别报告；自由生成干预只能用当前可见上下文，不能用未来正确性决定 mask。
SAE hard threshold 附近可能不光滑：记录 crossing rate，并用有限差分核对 feature target 梯度；
局部 Jacobian 失效时报告误差或定义连续 pre-threshold target，不能偷偷更换目标。

**验收：** 独立题上的具体行为改变、剂量响应及副作用；仅 feature 漂移最多支持测量坐标内的表征现象。
使用 [SAEBench](https://github.com/adamkarvonen/SAEBench) 的重构/功能评测接口思路，Qwen/数学步骤标签另行适配。

### D6：RL-aware influence，一步预测先过关

`xrl_analysis.mechanisms` 已提供 `sample`、`freeze-groups`、`score`、`select`、`calibrate` 和 `marginal`。
主评分先保留局部 SGD 内积，再用真实 AdamW Δθ 校准；可选完整冻结 loss 的阻尼 Hessian-CG 对照。
当前是单设备 HF controlled restart，不声称精确复现历史 FSDP/Adam 轨迹，MDA/EKFAC 并未替换为默认主方法。

固定 anchor、F、loss 与参数集合，按难度从非 probe 训练池抽256题，每题完整G=8 group。
先测 `−η∇FᵀMg`（使 F 增大为正），同时报告 norm 匹配、random、negative、uniform-reward 对照。
筛选 rollout 与验证 rollout seed 隔离；相同题在新采样组上重新测实际一步 ΔF。

TracIn 的 checkpoint gradient 路线可借鉴，但须区别输出 loss、feature scalar 与符号。
MDA 的 CE/head curvature 只作为可选 backend，先改成完整 GRPO objective 与 feature target；
不把上游 NPY 排名当本项目因果结果。[TracIn](https://arxiv.org/abs/2002.08484)、
[Captum API](https://captum.ai/api/influence.html)、[MDA](https://github.com/chenjianhuii/Mechanistic-Data-Attribution)。

**验收：** 新 group 上的预测/实际方向与排序、误差、随机基线比较；门槛在 calibration 冻结。
只有 curve-fit 或历史相关性不能进入正式样本因果结论；曲率 IF 是否提高预测能力需单独比较。

### D7–D9：one-prompt 放大，回到真实分布确认

`run` 已支持单题/混合日程、fresh groups、task-zero/no-update、实际步数、剂量快照与本入口状态续跑；
`generate-eval` 和 `pathway` 分别提供生成评测与固定文本2×2报告。正式开跑前仍需独立校准及 gate 验收。

先三难度×(positive、norm-matched)=6分支，各4次实际 optimizer updates；每次换题/条件重载共同模型与
共同 optimizer 初态，每步fresh8-rollout、G内重算 advantage。零 task 更新、完全 no-op 分别配对。
4步通过后扩展累计16/64步；剂量累计，不把4+16+64重复计费。主endpoint预先冻结为16步。

正式加入负向/random条件、多独立训练题与 rollout seeds，冻结字典和特征后在43/44对应 anchor 上复核；
明确 original RL seed、one-prompt rollout seed、SAE seed 的不同统计角色。观察独立题上的F与行为，
不要以训练题答对或持续训练后 reward=1 替代泛化。

最后在 natural/mixed 背景做 top-ranked 组的 remove/upweight/replay，并做“数据处理×feature干预”的2×2。
减掉样本时补上matched exposure，记录实际 token预算。功能消融只能证明推理期作用，
训练数据通过feature作用的路径需要此联合干预。Math Gate M3 完成后再转 RAGEN：单位改为完整
initial-state/trajectory，显式切分 observation/think/action/feedback，重校 verifier 与成本。

## 6. 现有代码与下一批工程交付

| 顺序 | 已有可复用 | 剩余接入/验收 | 必需验收 |
|---|---|---|---|
| 1 | `audit_assets.py`、stable IDs、EXP-005a/b分析脚本 | 数据/完成状态审计、resolved loss与update-count manifest | 真实末步116、ID集合、重复/缺失、三seed逐个读回 |
| 2 | 原 probe prep、HF merger、`output_dynamics.py`、SAE bank/scorer | 真实模型固定 bank 与逐时点测量 | family隔离、固定tokens、shift/masks、batch等价、Δθ校准 |
| 3 | GRPO actor、gradient reporter、`mechanisms` loss/实际更新校准 | 历史分布式 substep/optimizer 状态的独立回放适配 | total/分项闭合、AdamW零task对照；不把restart当历史回放 |
| 4 | `xrl_analysis.sae` 共享训练/缓存/评测、`mechanisms.targets` | 实际25状态数据接入、GPU质量与target梯度验收 | 均衡流、冻结阈值、变化量重构、有限差分 |
| 5 | feature cards、J-Lens→decoder读出、局部输出Jacobian、固定/生成干预 | 正式语义反例、配对与高吞吐运行 | self-patch/no-op、语义反例、剂量与副作用 |
| 6 | GRPO group influence、Hessian-CG对照、one/mixed runner、安全续跑、pathway报告 | 正式校准、候选冻结、实验矩阵执行与统计 | 一步校准、独立分支、实际update计数、预算；MDA/EKFAC仍为可选适配 |

本地 `python3 -m xrl_analysis doctor --json` 已确认五个项目源码入口存在；当前Python环境均缺部分运行依赖，
例如transformers、nnsight、sae_lens、ray。该检查不加载模型、不代表GPU验证。沿用隔离环境，不把多个 TransformerLens fork
装进训练主环境；上游更新逐项 pin 版本、验证接口，不整体替换当前 verl fork。

远程09-22记录显示 **EXP-005b seed42 四臂**已产出；本轮只准备与验证机制代码，不启动新的 GPU 主任务。
后续 GPU 实验仍按实验索引与统一 gate 选择和登记；
正式 Gate M2 仍要求原方案的混合臂三 seed等条件。18个 EXP-005a run 完成只满足其中一项，
不自动意味着 M2/M3通过。adaptive curriculum、完整IF、Crosscoder和test-time compute扩展先后置。

## 7. 开源调研结论与边界

| 一手来源（核对日2026-09-20） | 用在本项目哪一步 | 不应直接套用的内容 |
|---|---|---|
| [verl GRPO](https://verl.readthedocs.io/en/latest/algo/grpo.html) / [Math-Verify](https://github.com/huggingface/Math-Verify) | 固定训练/判分合同 | 最新上游默认不代表历史fork配置；grader升级会改变难度 |
| [Learning Dynamics 官方代码](https://github.com/Joshua-Ren/Learning_dynamics_LLM) | A/K/G、局部更新语言 | SFT/DPO结论不等于GRPO/AdamW历史归因 |
| [Fixed-SAE Track](https://arxiv.org/html/2609.15064v1) | pooled frozen字典、格式/推理区分 | 文中方法不是本项目完成记录；本次未确认其官方可运行仓库 |
| [dictionary_learning](https://github.com/saprmarks/dictionary_learning) / [BatchTopK](https://arxiv.org/abs/2412.06410) | D3共享字典、阈值推理 | 仍须实现跨checkpoint流；推理batch TopK不可直接作跨模型观测 |
| [Matryoshka](https://arxiv.org/abs/2503.17547) / [Temporal SAE](https://github.com/AI4LIFE-GROUP/temporal-saes) | 多尺度结构与temporal受控对照 | 在别的模型有效不代表本任务优于plain BatchTopK |
| [SAEBench](https://github.com/adamkarvonen/SAEBench) | D3/D5质量和功能评估 | 通用评测不能替代Qwen数学步骤及数据干预 |
| [Jacobian Lens](https://github.com/anthropics/jacobian-lens) | 候选方向语义辅助 | lens输出不证明feature形成原因或唯一含义 |
| [TracIn/Captum](https://captum.ai/api/influence.html) / [MDA](https://github.com/chenjianhuii/Mechanistic-Data-Attribution) | D6局部/曲率归因参考 | CE、head probe、SGD近似须改为当前RL合同 |
| [ScaleRL](https://arxiv.org/abs/2510.13786) / [Test-Time Compute](https://arxiv.org/abs/2408.03314) | 后续同算力/同表现比较与行为测量 | 不以同step或pass@k上升证明新策略；mean@16与pass@16分开 |

本方案的题数、预算、分组比例、窗口、质量阈值是项目设计选择；公开论文提供方法依据，不提供这些参数的最优性证明。
后续论文必须区分：Git中已有观察、理论恒等式/近似、本轮设计、真正运行并通过验收的干预结果。
