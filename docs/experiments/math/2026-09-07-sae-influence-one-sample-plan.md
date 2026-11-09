
# EXP-006：SAE → influence → one-sample 顺序实验设计（2026-09-07 v1）

> **2026-09-20版本说明：** 本文保留v1技术合同；最新决策见 [XRL × RLVR统一方案](../../rlvr/README.md)。
> EXP-005a六臂三seed已完成。主SAE修订为共享Matryoshka BatchTopK（无temporal loss），
> 加入base-only；普通BatchTopK与Temporal作对照。正式语料采用独立MATH固定交叉读取库，
> 原probe64用于工程校准，原train-pool/70:30数据构成仅作旧版/可选对照，不能混报。
> trainer step与optimizer update、阈值warmup、变化量重构的更正以统一方案为准；下面的“本轮”指v1设计时点。

> 状态：design-only；本文是待执行方案，没有执行 SAE/GPU、influence 或 one-sample 实验。
> 工作归属：**《Mechanistically Interpreting the Role of Sample Difficulty in RLVR for LLMs》（arXiv:2605.28388）是我们自己的现有工作，尚未正式发表；EXP-006 是对该工作的演进与证据增强，不是为规避外部 idea 冲突而另起研究。**
> 资产依据：原稿中关于仓库截至 `1c707a6` 的实验记录和实现描述；本次修订未重新读取仓库、服务器最新状态或上游脚本，不把这些描述当作本次已实测验收。
> 主线：MATH / Qwen2.5-Math-1.5B / GRPO，承接 [Math 总方案](2026-08-31-difficulty-dynamics-attribution-plan.md) §6。
> Gate：正式 EXP-006 仍遵守 Gate M2；资产审计、离线方法开发和单 seed 方法 smoke 可以先准备，不记为通过 M2。M2/M3 的既有定义不由本文擅自替换。

研究叙事以 [不同难度的样本如何改变 RL 学习动态](2026-09-07-difficulty-conditioned-learning-dynamics.md) 为主：先测难度条件下的 per-step 输出贡献，再进入本文的 SAE / influence / 干预操作。

本轮继续闭合：**难度构成 → RL 更新 → 内部特征变化 → 未训练题上的行为变化**。已有论文提供研究基础，本方案补充可校准的局部归因、独立样本干预及混合训练验证；不因已有论文采用 T-SAE，就把原定首轮 BatchTopK 自动改回 T-SAE。

## 执行决策与实验总表（2026-09-07 ）

本轮确定：**先分析难度条件下的 per-step 输出变化；主 SAE 用跨臂/跨 checkpoint 共享的 BatchTopK；ReasonScore 在 SAE 冻结后作辅助统计；局部 influence 先行，完整曲率 influence function 后置；一步校准通过后再开始正式 one-sample。** Temporal SAE 作第二轮序列机制对照。

| 执行编号 | 实验与最小规模                                                                                                | 输入                                               | 交付及启动后续的条件                                                                     |
| -------- | ------------------------------------------------------------------------------------------------------------- | -------------------------------------------------- | ---------------------------------------------------------------------------------------- |
| D0       | 核对 EXP-004/005 结果、3 个原 RL seeds、数据排除与预算                                                        | 已有六臂记录、manifest、模型权重                   | asset/split manifest、checkpoint→optimizer-step 映射；不将未完成的 Gate M2 标为完成     |
| D1       | 六臂固定题 per-step 输出分析；首轮 64 个 discovery 题，全部可用相邻 checkpoint；主窗口补单层表征/下游读出分解 | 同一 response bank、固定 token target、真实权重差  | 实际 Δlogp、logit/normalizer、线性化误差与读出对照，确定早/中/晚窗口                    |
| D2       | 难度→probe 贡献；先在一个窗口采 4 个 instrumented optimizer steps                                            | 完整 GRPO batch、old logp、optimizer state         | signed transfer、group 信号/抵消、实际更新回放；可扩展到三个窗口                         |
| D3       | BatchTopK：中层 L0=16/32/64 各 2M token pilot；选型后 20M token ×2 SAE seeds                                 | 本项目同模型的跨状态激活流                         | 分格重构/CE、冻结阈值的 batch 不变性、训练 batch 组成诊断；正式字典冻结                  |
| D4       | 六臂 feature 动态 + ReasonScore + 数学步骤选择性；首轮精读 ≤20 features                                      | 固定 discovery 文本和 token masks                  | 1 个主 feature/预冻结小簇 + 控制；能联系 D1/D2 的输出差异                                |
| D5       | feature ablation/steering；零干预和同层匹配控制                                                               | D4 的 feature、discovery 内独立功能验证题          | 功能效应与输出动态可核对；target、层位、干预范围与幅度冻结；最终 confirmation 不参与选型 |
| D6       | feature influence：首批 256 个训练 prompt 分层抽样；4组/题，精排统一增至16组                                  | 同一 θ*、8条/group、冻结 target                   | 排序、组间方差、SGD/Adam 一步校准；新 group 验证，不以单次幸运 rollout 定 top            |
| D7       | one-sample：3难度×(positive、norm-matched)，6分支先各4步                                                     | D6 冻结候选、新 rollout seeds、共同 optimizer 初态 | fresh GRPO 更新、Δfeature/Δoutput/行为方向；通过后到16/64步；零 task 对照单列          |
| D8       | 正式单题复现：加入 random-matched/negative，每格3题×3 rollout seeds                                          | 独立候选、共同起点、冻结协议                       | 满矩阵108分支/feature/anchor；主 endpoint=16步，64步为持续性；prompt 数按 pilot 方差审查 |
| D9       | natural 背景同难度替换 + feature ablation 2×2；3 seeds                                                       | D7/D8 稳定候选、明确的背景日程和 optimizer 状态    | 验证真实混合训练影响及 feature pathway involvement；跨原 RL seed 复现后按总方案审核 M3   |
| T1       | 序列对照：BatchTopK、同结构无 temporal loss、Temporal SAE                                                     | D3 同一文本/层/预算                                | 如要声称序列机制或 T-SAE 优势必须做；不阻塞 D6/D7 首轮                                   |
| IF1      | 阻尼曲率/EKFAC influence function 小范围对照                                                                  | D6 完整 loss、target、曲率 buffer                  | 在局部方法有信号后比较能否提升真实干预预测；不阻塞 D7                                    |

D1/D2 是输出 target 的局部 attribution，无需先有 SAE；D6 是 SAE feature target 的 attribution。D3 激活准备可与 D1/D2 离线分析独立推进，feature 的最终选择必须回到难度动态证据。

**执行口径统一：D7 是六分支首轮 smoke，不再另列“四分支首个交付”。D8 的36分支是每个难度层的数量，三个难度合计108分支。** 无更新基线可在同一 anchor/eval seed 下共享；零 task 更新分支、额外原 RL seeds、IF1/T1 和扩展确认评测均另计。

本表为待执行计划；规模是起始预算。运行时长只在测量本机/服务器吞吐后估计，不将 token 预算当作墙钟时间。

### 当前第一项执行任务：D0文件清点 → 冻结response bank → D1小规模检查

**当前只有一个原RL seed时，按[单seed远程执行文档](2026-09-07-exp006-single-seed-remote-runbook.md)进行。**
首批64题从既有EXP-005 probe的discovery split中按easy/frontier-easy/frontier-hard/hard各16题抽取；
先两臂D1校准，再扩六臂和SAE。单seed可开展探索，正式M2/M3和跨seed结论仍待后续复现。

已新增无GPU依赖的 `python -m xrl_analysis.audit_assets`。在能访问记录中产物的服务器repo根目录执行：

```bash
python -m xrl_analysis.audit_assets \
  --storage-root /mnt/amedelastic-et117-aidc/common/binzhou.cy \
  --seeds 42 \
  --steps 4,16,64,116 \
  --output /tmp/exp006-assets-20260907.json
```

工具检查六臂路径、probe/训练数据清单、逐步rollout文件、FSDP分片和HF权重索引；
不覆盖已有报告，不读取/改变模型张量，不根据文件存在宣称run已完成或Gate已通过。
不把只有HF config/tokenizer的目录认作权重，也不静默跳过缺失的seed/arm。
其余seed若保存频率不同，报告缺失的请求时点并列出实际目录，后续显式登记统一窗口映射。

首轮应交付三个实际产物：

1. `assets.json`及其后续模型可读性/训练完成核验结果。
2. 已冻结的split清单 + 64题discovery response bank：固定sample ID、解答、token IDs、mask和来源。
3. `frontier_only`与其matched对照在同一response bank上的逐区间输出差及数值校准。

固定文本评测器先验证同一checkpoint重复计算一致、预测token位置映射正确，
以及Δlogp=Δlogit−Δlogsumexp恒等式；然后检查base→step1、step1→2、step2→3、step3→4的早期区间。
因此上述字典网格清点后，还需显式清点 `--steps 1,2,3,4`，报告另存新文件。
早期窗口用于工程校准；没有稳定科学效应时继续预登记的中/晚窗口，不直接据此挑SAE特征。
固定文本打分稳定后加入真实权重差线性化与§3.3的表征/读出对照，再扩展全程和六臂。

当前状态：资产检查入口的5项CPU测试通过；服务器`/mnt/...`未挂载于本地，
尚未生成真实资产报告、冻结题目或执行D1。固定文本评测器和shared activation stream仍待实现。

## 1. 要回答的问题与现有证据

目标是闭合：**难度构成 → RL 更新 → 内部特征变化 → 未训练题上的行为变化**。SAE 给出可测量的候选特征，influence 预测哪些训练题推动它，one-sample 检查预测能否经真实更新实现，最后在混合训练中干预样本并消融特征，验证两端是否连通。

### 1.1 现有证据及主比较

按原稿，[EXP-005a 记录](2026-08-31-difficulty-dynamics-attribution-plan.md#exp-005a-math--6-臂-seed42--完成2026-09-05)中的 seed42 六臂已完成。最终 MATH-500 的 subset−matched 差值为 easy −0.012、frontier −0.010、hard −0.050，不能预设 frontier-only 提升最终泛化。frontier-only 在三个 subset 中的 frontier probe 表现较高；easy-only 熵/长度下降快；hard-only 熵较高、长度不收敛。

这些是待复核的历史记录及待检验机制假设，不能直接等同于“easy 只学格式”“frontier 学到新能力”“hard 在有效探索”。其余 seeds 的完成情况由 D0 的运行清单确认。

首轮主比较选择 `frontier_only` 对 `natural_size_matched_frontier`；`hard_only` 对 `natural_size_matched_hard` 为复现方向；easy 对 matched_easy 用作格式/长度解释的对照。只比较 frontier 与 easy 会同时混入 unique prompt 数、重复曝光次数等差异。

| 候选机制              | 可检查的现象                                 | 必需排除的替代解释                            |
| --------------------- | -------------------------------------------- | --------------------------------------------- |
| 可迁移的数学操作/表示 | 未训练题上同类步骤特征改变，任务结果同向变化 | 答案字符串、题目主题、长短差异及下游读出变化  |
| 答案格式/输出收敛     | boxed、单位、终止方式等特征改变              | 将评分格式适配解释为数学能力增长              |
| 无效延长/路径选择     | 反复展开、重复尝试等特征改变                 | 仅由 token 位置、长度、残差范数或解码差异引起 |

EXP-004 的 6390（百分数格式）、2131（不可信的答对推理）、3777（解码口径差异）只作诊断案例，不预定为能力涌现或 one-sample 正例。按原记录，MATH 的175道 intractable 已全部进入 EXP-005 probe，不能再作为当前 held-out 设计下的训练干预对象。

### 1.2 固定难度与当前可学性分开

主分层沿用预先冻结的 `difficulty_initial`，不根据训练后成功率重新分桶。另记录 `p_success_at_anchor`、各 dose 的成功率及 nonzero-advantage group 比例，称为当前可学性，不能回写初始难度。

保留原难度估计所用模型、rollout 数、seed、成功数及置信区间。对分桶边界附近样本做预登记的敏感性检查。跨难度比较同时呈现未匹配的总体差异和匹配当前可学性后的条件差异；二者是不同问题，不能用后者取代前者。

### 1.3 三种样本作用及一个观测量

固定 target `T`、模型 `θ*`、optimizer/scheduler 状态 `s*`，`U_θ` 表示更新函数返回的模型参数。

```text
历史观测变化：
ΔT_obs(t) = T(θ_{t+1}) − T(θ_t)

单题一次更新效应：
τ_iso(i; T) = E_R[T(U_θ(θ*, s*, G_i(R))) − T(θ*)]

固定背景 batch 的局部权重边际效应：
τ_marg(i | B; T) = ∂ T(U_θ(θ*, s*, B, w)) / ∂w_i

历史逐题重建归因：
A_hist_surrogate(i; t, T)
= 在历史文本/组信息可恢复范围内，重算梯度得到的局部代理量
```

`ΔT_obs` 可从真实权重直接测量；不因缺少 optimizer 而变成“虚构的变化”。但旧记录不足时，逐题解释只能称 surrogate。D6→D7 主要预测 `τ_iso`；D9 的固定 batch 权重实验测 `τ_marg`，fresh-rollout 替换实验测在线总效应。它们不互相冒充，也不把 Adam 下的逐题独立更新直接相加成历史来源。

## 2. 顺序与每步交付

| 顺序 | 操作                                                   | 交付 / 进入下一步的条件                                         |
| ---- | ------------------------------------------------------ | --------------------------------------------------------------- |
| S0   | 审计 checkpoint、数据隔离和更新记录；补 D1/D2 测量合同 | asset manifest；区分真实权重差、历史 surrogate、前瞻可回放更新  |
| S1   | 冻结语料与 checkpoint，提取激活                        | 带 token 位置和来源的均衡激活流                                 |
| S2   | 每层训练共享 SAE，固定推理阈值                         | 各臂/各时点重构质量合格，字典及预处理冻结                       |
| S3   | 特征动态筛选和功能干预                                 | 首轮1个主特征/小簇 + 控制特征，冻结 target 和干预协议           |
| S4   | 同一出发点计算 prompt influence                        | 带不确定性的候选排序与 matched controls                         |
| S5   | 固定 rollout 的一步预测校准                            | influence 预测与真实更新方向/排序一致，并在新 group 上复核      |
| S6   | fresh-rollout one-sample 剂量实验                      | 六分支 smoke 后扩展；独立题目、seed 上可迁移的 feature response |
| S7   | 混合训练中的替换/加权 + 特征消融                       | 样本作用在背景 batch 中的外部效度与 feature 参与路径的联合证据  |
| S8   | 跨原 RL seed/第二主比较复现                            | 冻结协议后验证，按总方案审核 Gate M3                            |

J-Lens 是 S3 的语义辅助；完整 Hessian/EKFAC 是 S5 后的可选精修，均不阻塞首轮最小闭环。历史论文已有的 T-SAE、one-sample 等结果可提供 discovery 线索，但不自动算作本方案的共享字典、一步校准或独立确认已经通过。

## 3. S0：先建立能支持归因的资产契约

### 3.1 历史重建与前瞻实验

原稿列出的现有能力包括：稳定 sample/trajectory ID、训练/probe 文本与指标、分桶 gradient norm、逐步模型权重。原稿指出 `_rollout_dump_metadata` 只输出 advantage 等聚合指标，分桶 norm 没有逐题梯度方向；MATH EXP-004 b64 和 EXP-005a 为 `save_contents=['model']`，没有原 Adam 状态。以上均进入 D0 复核清单。

因此分开报告：

- **历史局部归因**：对已有轨迹和更新前权重重算 actor 梯度。核对 tokenization、mask、reward、advantage、old log-prob、截断、分组和 minibatch 顺序；关键字段缺失时标为 `reconstructed_surrogate`。JSONL 文本不保证无损恢复 token IDs，不能声称精确复现原 Adam 更新或最终参数的因果来源。
- **前瞻 restart 归因（首轮主线）**：从选定权重创建所有分支共同的 fresh optimizer/scheduler 状态，当场保存完整 batch，预测并验证接下来的更新。结论是该共同 restart 起点下的局部样本作用。
- **前瞻 continuation 归因（正式外部效度验证）**：利用后续真实训练中保存的 optimizer/scheduler 状态 fork 分支，按已冻结的窗口规则选 anchor。需要声称原训练动力学可延续时，应在此类 anchor 上复核；不强制为首轮 smoke 从头重跑全部六臂。

三类 anchor 在 manifest 中显式区分。没有原 optimizer 的历史权重不能通过“共同 reset”改名成原轨迹精确续跑。后续有可用的 instrumented training 时优先复用，避免无必要的整套重训。

### 3.2 新实验必须保存并数值回放

每个 optimizer step 保存：更新前/后模型 hash、optimizer/scheduler/RNG state、token IDs、attention/response masks、position IDs、group/exposure/trajectory IDs、reward、实际 advantages、old/ref log-prob、generation 配置、minibatch 顺序、loss reduction、clip/grad-clip 状态。

额外记录 tokenizer/chat template hash、代码版本、精度、梯度累积、DP/FSDP 参数映射、实际学习率、Adam/AdamW 的准确类型与 epsilon/betas/weight decay，以及 rollout policy 与更新时 actor 的版本。不是仅保存“Adam”这个名字。

用数值回放核对 loss、梯度和参数增量。阈值依照重复计算的数值噪声底冻结；不能仅靠字段齐全判定可重放。混合精度或分布式导致非 bitwise 等价时，报告绝对/相对误差与 target 误差，而不是隐藏差异。

另记 `trainer_global_step`、`optimizer_step`、prompt exposure、生成 token、有效优化 token 五种计数。按原稿，batch=64、mini=32、ppo_epochs=1 会在一个 trainer step 中执行多个 minibatch optimizer steps；原记录中的116/117 step 不直接当成相同数量的 `optimizer.step()`。梯度累积的 micro-step 也不算额外 optimizer step。

### 3.3 D1：固定文本输出变化与表征/读出分解

首轮使用同一64道 discovery 题及冻结 response bank。在固定 token IDs、完整前缀与 target masks 上 teacher-force；优先测目标数学步骤的平均 log-prob，正确/错误解答分组在比较前冻结。预测 `x_{p+1}` 使用位置 `p` 的 logits；manifest 保存输入位置与预测 token 位置的映射，避免 off-by-one。

```text
Y_q(θ) = mean_{p∈P_q} log π_θ(x_{p+1} | x_{≤p})
ΔY = Y(θ_{t+1}) − Y(θ_t)

逐位置：
Δlogp_y = Δlogit_y − Δlogsumexp(logits)
```

同时报告正确目标 logp、预冻结错误替代的 contrast、EOS/格式 target 和 teacher-forced CE。单独 logit/normalizer 会随所有 logits 的共同偏移而变化；实际概率变化由它们之差决定。logit 分解是诊断，不把共同 logit 平移解释为能力变化。

对真实 `Δθ=θ_{t+1}−θ_t` 计算 `⟨∇Y(θ_t), Δθ⟩` 及与实际 `ΔY` 的误差。checkpoint 间若含多个 optimizer steps，明确是区间线性化，不能当成单步归因；有逐步资产后再分解。离散采样路径不进入这项反向传播。

主窗口增加单层表征/下游读出对照，不要求在所有层和时点铺开。设 `H_a` 为模型状态 a 在层 L 的完整序列 residual，`V_b` 为状态 b 的下游网络，a,b∈{0,1} 对应更新前后：

```text
Z_ab = Y(V_b(H_a))
representation_old_readout = Z_10 − Z_00
readout_old_representation = Z_01 − Z_00
interaction = Z_11 − Z_10 − Z_01 + Z_00

Z_11 − Z_00
= representation_old_readout + readout_old_representation + interaction
```

用 hook patch 完整有效序列的 `H_a`，保持相同 mask/position IDs，关闭不兼容 KV cache；不要只替换一个 token 后把其余前缀的变化遗漏。先做同模型 self-patch 验收。混合状态是诊断干预，不等同于模型训练时经过该状态。

D3 冻结字典后，在模型原坐标中写 `H=b+D a+r`，得到 `ΔH=DΔa+Δr`。固定 old downstream 时：

```text
representation_old_readout
≈ ⟨∇_H Y, DΔa⟩ + ⟨∇_H Y, Δr⟩
feature_f_output_contribution = Σ_p B_{p,f} Δa_{p,f}
B_{p,f} = ⟨∂Y/∂H_p, d_f⟩
```

分别报告目标 feature、其他 SAE features、SAE 残差和非线性误差；整个 checkpoint 输出差还包括下游读出及 interaction。不能只拿一个 `B·Δa` 宣称解释了全部输出变化。

### 3.4 D2：难度条件下的有效信号、抵消与实际更新

从完整 batch 分解 task 梯度，并保留原 minibatch 分母、token 权重、梯度累积与 DDP reduction。定义 `u_{ij}` 为 prompt i 第 j 条 trajectory 对**同一实际 task loss**的梯度分量，已含实际 advantage、PPO 分支、mask 和分母权重；`g_i=Σ_j u_{ij}`。

```text
C_group(i) = ||Σ_j u_{ij}|| / Σ_j ||u_{ij}||
C_difficulty(d) = ||Σ_{i∈d} g_i|| / Σ_{i∈d} ||g_i||
transfer_raw(i→Y) = −⟨∇Y, g_i⟩
transfer_cos(i→Y) = −⟨∇Y, g_i⟩ / (||∇Y|| ||g_i||)
```

分母为零时记 NA；不通过添加大 epsilon 制造“零抵消”结论。首轮精确计算所选短窗口，明确区分 group 内与 prompt 间抵消。若只做参数子集，所有 norm 与 inner product 使用同一集合并标为受限估计。

每题另记8条中成功数 k、实际 nonzero task-advantage 状态、KL/entropy 梯度与 clip fraction，按初始难度和当前成功率分层。二元 reward 下可用混合 group 概率作参照，但真实信号以实际 advantage 为准。

`Σ_i g_i` 应在数值容差内重建同一 minibatch task 梯度；加上 KL/entropy 后核对 total gradient。共同 global grad clip 的分解先报告 clip 前，再记录共同缩放因子。**Adam 更新、逐题独立 clipping 和更新后 target 不具有同样的加和性**；实际更新用完整 optimizer replay 验证，边际效应用§6.4的固定背景差分。

首轮交付是难度→信号可用性→方向/抵消→probe signed transfer→真实更新的对应关系，而不是仅用梯度 norm 大小替代学习贡献。

## 4. S1–S2：共享 SAE 的具体设计

### 4.1 冻结数据，避免一份 probe 兼任所有角色

按唯一题目 ID 去重，并尽可能按近重复/题目家族隔离；同题全部 completion 只能进入同一个 split。保留 EXP-005 原1,455题的 RL 排除约束。在剩余可用题目中分配字典训练语料；把 probe 确定性分层划为 `sae_validation` / `discovery` / `internal_confirmation`，建议比例20% / 40% / 40%，实际题数以去重后 manifest 为准。小层保留计数，不能复制少数题制造样本量。

- 字典训练语料允许来自 RL 训练池，只训练 SAE、不更新 LM；与确认题及其近重复家族隔离。
- validation 只调 SAE 重构/稀疏超参；discovery 选特征、时点、target、剂量和停止规则。
- `internal_confirmation` 不训练字典、不选特征、不选训练题、不调参；协议冻结后运行。文中简称 `D_conf` 时均指这一内部确认集。
- 原 probe 已用于总体趋势分析，拆分不会使它成为完全未见测试集。为支撑“未参与研究选型的新题上的前瞻确认”，另建 `D_pristine`：与 RL 训练、字典文本和现有 probe 做唯一题/近重复家族去重，记录来源、纳入规则和冻结时点；只在协议锁定后解封。
- 如暂未准备好 `D_pristine`，可完成方法 smoke 和内部确认，但结论明确限定于内部验证，不能宣称获得 pristine confirmation。新增确认集不意味着可以保证 LM 预训练从未见过这些题；这里只定义本项目内的暴露历史。
- EXP-004 使用全量 MATH 训练，因此 EXP-005 probe 对 EXP-004 不是训练 held-out。用 EXP-004 分析时另选独立题，不移植 EXP-005 的 held-out 声明。

seed42 用于 discovery 和首轮字典；seed43/44按冻结协议复现。若它们的对应机制结果已经被用于选型，应标注暴露，不能仅因 seed 编号不同就宣称完全独立确认。原 RL seed、SAE 初始化 seed、训练 rollout seed、评测 seed 分开登记。

### 4.2 两条激活测量轨道

**固定文本轨道（主归因 target）**：冻结 prompt、正确/错误解答、token IDs 和操作步骤位置；每个 checkpoint 对同一文本 teacher-force。正确/错误和步骤标签一经标注不随当前模型重分组。它测量同一输入上的内部响应，避免“回答内容变了”被误认为同一表征增强。

**自由生成轨道（行为验证）**：相同题目、同一解码栈、固定 per-request seed，每题采样32条；测成功率、格式、长度及自然生成时的 feature 触发。相同 seed 不保证不同策略生成同一轨迹；这里不对离散采样路径直接反向传播。缓存必须包含模型、tokenizer、generation 配置与 eval seed 的 hash。

固定文本与自由生成的 feature 曲线分开呈现。teacher-forced 解答包含模型自然生成时未必能到达的前缀，因此其变化不能单独证明自然推理中会调用该 feature。

### 4.3 首轮规模

首轮保留原预算和覆盖网格：

- 主比较两臂的 seed42，读取 checkpoint `0 / 4 / 16 / 64 / 116`（0为base），只抽取中层。该网格按原记录固定，D0 核对真实可用 hash/计数；不按单 seed 最佳 accuracy 选点，缺失 checkpoint 不静默用“最近最好点”替代。
- 粗扫后，只在 discovery 特征变化区间补密集 checkpoint；如4–16之间变化，补读5–15。功能确认和跨 seed 验证不再重新寻找最佳时点。
- 按实际 config 选约25%、50%、75%深度的 block 后 residual；首轮只做50%。保存完整 hook 名和零基 layer index，避免 HF `hidden_states` 偏移。
- 首轮2–5M activation token 做工程 smoke；正式先预算20M个/层，再按 validation 曲线决定是否扩充。三层仅在重构或功能证据需要时扩展。
- dictionary size=`8 × d_model`；BatchTopK 平均 L0=32起步，validation 比较16/32/64。它们是预算起点，不是已证实最优参数。

两臂字典仅用于快速 pilot；正式六臂机制图使用覆盖 easy/frontier/hard-only 及三个 matched controls 的**一个共享字典/层**。共享状态为 seed42 的 `base + 6 arms × {4,16,64,116}`，共25个去重模型状态。pilot 字典扩充/重训后更换 dictionary ID 并重算全部 feature 统计，不跨版本直接比较 feature ID。

seed43/44先作为字典泛化检查；通过后在同一冻结字典下复现。泛化检查使用允许的 validation 数据，不能以 confirmation 表现调字典。

按 arm → checkpoint → 难度 → 题目均衡抽样，再在题内限制 token 数。覆盖正确/错误解答和 prompt/推理/答案段；没有成功轨迹的格子标缺失，不人为补成均衡。字典均衡训练分布与 natural 测量分布分别保存权重。base 对多个 arm 相同，只计一次；缓存按 model hash 去重。

**训练 batch 也执行近似分层混合，而不只是整个数据集总数均衡。** BatchTopK 在 batch 层分配非零名额，记录每个主要格子的实际 L0、activation scale 与重构表现；对混合顺序/batch 组成做小范围稳健性检查。不同格子 L0 不必相等，不能为强行拉平 L0 而分别重新归一化各 checkpoint。[R2][R2]

一个 layer 使用同一个冻结 SAE 和全局固定预处理/缩放，不逐 checkpoint 标准化。预处理优先为可逆的固定仿射变换，并保留 decoder 回到模型原坐标的映射。若采用按 token norm 的非线性归一化，需要单独保存逆变换信息与验证干预约定，不能沿用线性 decoder 增量公式。

BatchTopK 推理使用在训练/validation 激活上估计并冻结的全局阈值，避免同一 token 的 feature 随推理 batch 的其他内容改变。这是原文给出的解除推理 batch 依赖的处理；本方案不要求推理时每个格子都严格保持训练目标 L0。[R2][R2]

### 4.4 质量门槛

逐 arm/checkpoint/token segment 报告 NMSE、explained variance、L0、dead feature、残差范数、SAE 重构替换引入的 next-token CE 增量；另保存 natural 权重下汇总。NMSE/EV 的分母、中心化方式和聚合单位写入 manifest，不能混用“全局中心化”“分格中心化”而不说明。

建议起始门槛：每个主要格子 explained variance ≥0.8；否则改进覆盖或字典，不把低质量区间的变化作机制结论。CE 容差在 validation 上冻结；不同 checkpoint 的 CE 基线不同，不能只看全局均值。若质量 gate 在某些格子失败，报告失败及覆盖限制，不能把失败格静默删掉后只展示成功格。

同一输入在不同推理 batch 中激活必须在冻结数值容差内一致；验证输入顺序、batch size、padding 和同批其他文本变化。重构通过只代表测量可用，不代表语义或因果功能。

第二个 SAE 初始化 seed 用来检查激活/功能模式稳定性，不按独立字典 feature ID 对应。在 `D_val/D_disc` 上预先冻结匹配规则：共同原坐标中的 decoder 方向、固定文本 activation 相关和上下文/步骤选择性；必要时允许一对多小簇。先做尺度归一和阈值定义，不能临时人工选择最有利对应。确认集不参与匹配。

### 4.5 pooled 字典的解释边界

25-state pooled SAE 用于回顾性机制发现是允许的；它看过晚期 checkpoint，不应被包装成“仅依据早期表示事先发现未知未来特征”。**字典在新干预分支开始前冻结后，仍可用于前瞻预测新分支的变化**，但应清楚披露特征发现阶段使用过哪些历史状态。

若要进一步声称目标可在变化发生前发现，增加 `pre_window_dictionary` 小范围稳健性实验：只用 base/anchor及之前状态、同层同文本语料训练独立字典，在 discovery 上匹配 feature/小簇并重复局部校准。它是加强早期发现论证的条件，不作为所有 D7 smoke 的硬前置。不同字典质量不足时，应报告覆盖差异，不把“不匹配”直接解释成 feature 不存在。

## 5. S3：从 feature 变化到可检验的功能

### 5.1 动态筛选与语义检查

先按题汇总固定步骤 token 的 activation，再跨题平均，同时报告 firing rate、连续 activation、decoder-norm-aware contribution 和题目计数。没有目标步骤的题预先排除或记 NA，不能按当前 checkpoint 的激活决定是否纳入。

比较同一特征的 difference-in-differences：

```text
D_f(t) = [F_f(frontier_only, t) − F_f(frontier_only, 0)]
       − [F_f(matched_frontier, t) − F_f(matched_frontier, 0)]
```

该量是跨臂动态对比；共同 base 下可简化，不因采用该名称就自动消除重复曝光、预算或样本组成的全部混杂。必须配合 matched controls、真实计数与跨原 RL seed 复现。

先排除重构不稳、低于检测量或仅由范数/位置/长度解释的特征；再检查时间稳定性、固定正确/错误解答选择性和相同数学步骤的跨题一致性。不把 selectivity × stability × success × reproducibility 简单相乘成唯一总分；使用逐项门槛，保留符号、分项结果和失败项。探索筛选控制多重比较，并在进入确认前锁定主检验族。

首轮最多人工查看20个候选，各看高激活、低激活、语义近似反例和答案格式匹配反例，最终保留1个主特征或一个预先冻结的小特征簇，另选同层/相近 firing/norm 的控制特征。候选可解释为“既有特征增强/调用改变”，不强行写成新能力诞生。

若跨 SAE seed 存在一对多对应，先在 discovery 中确定 cluster、成员、方向和聚合权重。cluster target 不按确认结果增删成员；第二字典只支持同一功能模式时，也不声称发现了同一个唯一 latent。

### 5.2 功能干预与干预范围

在模型原 residual 上作：

```text
h' = h + (a'_f − a_f) d_f
```

保留 SAE 重构残差；有固定预处理缩放时先把 decoder 增量换回模型原坐标。消融取 `a'_f=0`；低幅 steering 使用预冻结的加法/钳位规则，不混用不同操作。cluster 的增量为成员 decoder 增量之和，并控制总扰动范数。

分别测试 ablation、低幅 steering、零干预、随机/匹配 feature 干预；幅度取 `D_dict/D_disc` 的自然 activation 分位数，所有分支使用统一剂量规则。零增量必须与原 forward 等价，另做相同范数控制以排除普遍扰动效应。

**这是 decoder-direction 干预，不保证重新 encode 后只有一个 feature 改变。** 记录目标 feature 与控制 features 的实际变化、输出扰动、残差/范数及全局退化；不把“只修改一个系数”直接当作单一生物式机制被完全隔离。

固定文本测目标步骤预测分数；自由生成测同类未训练题正确率、格式和无关题退化。固定文本可使用预标步骤 masks；自由生成必须使用只依赖已生成前缀的干预规则，不能借助参考答案、最终是否答对或未来步骤标签决定何时施加干预。

只有 activation 增强而行为不变时，保留为表征现象，不将其列为已证实功能机制。D5 用 discovery 内预留的功能验证题，最终 `D_conf/D_pristine` 留给冻结协议的复现，不在 D5 反复试完再称独立确认。

### 5.3 与输出归因对接

通过§3.3的 `B·Δa` 检查 feature 是否联系目标输出变化，同时报告其他 features、SAE residual、下游读出和非线性项。低幅干预的作用方向应与该局部输出预测可核对；方向不符时查阈值穿越、位置 masks、off-manifold 扰动和下游改变，不删去不符结果。

J-Lens 可对最终 decoder direction 做辅助语义读出，使用固定 anchor 和 lens quality gate；数字/词语排名只辅助解释。具体 lens 版本和校准质量需另审计，influence 主 target 不依赖重新拟合的 lens。

## 6. S4–S5：RL-aware feature influence

### 6.1 固定 target 与符号

对冻结的 discovery 文本 Q 及每题固定位置集合 P_q 定义：

```text
F_f^hard(θ) = mean_q [mean_{p∈P_q} SAE_f(h_θ(q,p))]
v_f = ∇_θ F_f(θ*)
g_i = ∇_θ L_i^GRPO(θ*; frozen rollout group, old log-prob, advantage)
I_SGD(i→f) = −η · ⟨v_f, g_i⟩
```

正数表示一次梯度下降预计提高 F，负数表示降低；**提高 feature 不自动等于提高正确率**。选择性 target 可用固定正负文本组均值差，分组不能随 checkpoint 答对状态变化。firing rate、greedy accuracy 为验证指标，不直接冒充光滑微分 target。

正式区分 `target_definition` 和 `target_gradient_mode`。首选真实冻结阈值 activation 作为 F，但必须在 D6 排序前用 discovery 校验有限差分、阈值附近质量及真实更新穿越阈值的比例。固定阈值推理可能有不连续跳变，自动微分不会自动描述跨阈值激活出现/消失的有限效应。[R2][R2]

若真实 target 的局部梯度无法稳定预测有限更新，在 discovery 中启用并冻结另名代理，例如 `F_f^preactivation` 或固定温度的平滑 gate target；保存公式、阈值、温度和尺度。**代理预测的是代理，不能默认等价于真实 feature。** D6/D7 必须并行报告代理、真实 activation、firing 和真实 target 的有限变化；只有代理升高而真实 target 无响应时，不算 feature 干预预测成功。不在确认失败后临时换 target。

可并行保存 `a_f ||d_f||` 或原坐标 decoder contribution，避免字典重参数化造成纯尺度误读。主 target 的缩放只由 `D_val/D_disc` 冻结；不逐 checkpoint 标准化。局部梯度为零时，不能据此断言该题长期无作用。

方法参考以语义方向为目标的 [Concept Influence](https://arxiv.org/abs/2602.14869)，以及近期经验上的局部 RL 归因 [A Snapshot of Influence](https://arxiv.org/abs/2505.19281)。本文的 GRPO、optimizer 和干预合同是本项目设计；这些方法资料不作为本项目已获结果。[R5][R6]

### 6.2 归因单位、loss 与参数集合

基本单位是一道 prompt 的一次 exposure 产生的完整8-rollout GRPO group。逐 trajectory 项可记录，但选训练数据时必须回到完整 group；不能只保留答对 completion，也不能删一条后沿用原 group 归一化解释为相同处理。

复用 actor 实际 PPO clip objective、response mask、temperature、advantage epsilon、loss reduction、KL/entropy 系数；advantage、old/ref log-prob 对归因求导冻结。当前 token-mean 口径按原记录复核，组内按实际 token 权重聚合。历史 full-batch 分解还须保留原 minibatch 分母和梯度累积权重；独立归一化 per-prompt loss 可用于新 one-prompt 更新，但不是原 batch 的加和分量。

分别报告 task、KL、entropy、total 的 gradient score，避免把 reference 拉回效应解释为奖励学习。各 loss 梯度可在同一 reduction 下加和；**其各自 Adam 更新不能直接相加**。[R7][R7]

首次用完整上游可训练参数定义 v/g。target 层之后、且只供下游使用的独立参数对该 feature target 梯度为零；共享或 tied 参数按实际计算图判断，不能因它另被称为“output head”就错误排除其在输入端的作用。loss 的可训练参数和 target 的非零梯度参数分别登记。

若资源受限只选某些模块，显式记录参数集合，并在小样本上与全参数结果校准。对首轮仅1个 target，优先分块精确内积，不为一个点积强制建立随机投影库。多 target/重复检索时可用固定随机投影，初始维度8,192，再检查16,384与不同投影 seed 的排序稳定性；使用可复现的隐式/分块实现，不构造不可行的“全参数数目×投影维度”稠密矩阵。精排仍用分块精确内积，投影不消除 per-group backward。

### 6.3 起点与候选池

discovery 中确定特征开始稳定变化的区间，从 **matched_frontier 轨迹上变化前的 checkpoint θ*** 开启首个受控实验。若最早网格间已经变化，选 base；记录选点规则、共同 optimizer 状态类型与 model hash。frontier 轨迹用于发现动态，所有候选在同一个 θ* 重算，不跨不同 checkpoint 的分数直接排序。

历史分析只排序变化前该轨迹实际使用过的 prompt，单独报告 exposure 加权总和与每次 exposure 均值。前瞻候选从 EXP-005 非 probe 训练池中固定分层抽首批256题，可来自多个难度层；它们未必在历史窗口出现，称“可推动 feature 的候选”，不称“历史来源”。

每题首轮4个独立 group×8条 rollout，估计 mean score 与组间方差。精排固定数量候选时统一追加12组，总计16组；短名单数量、positive/near-zero/negative/随机覆盖规则在追加采样前冻结，不只对偶然最大的一个 group 重采样。

**四组/十六组用于估计单 group 作用的分布。** 每个 group 的 candidate update 都从同一 `(θ*,s*)` 计算，不能把它们拼成一个32/128-rollout 大 group 后仍称同一 estimand；`E[Adam(g)]` 也不能被 `Adam(E[g])` 替代。筛选、S5校准、S6训练、行为评测的 sampling seeds 隔离。

匹配同难度之外，尽量匹配 θ* 成功率、nonzero-advantage group 比例、长度、task/total grad norm 和数学主题；残余不平衡写入表。当前可学性以有限 rollout 估计，保留其不确定性，不能把估计为0当作真实成功率严格为0。

保留 raw score、norm/cosine 对照，以及 calibration 后的实际更新 norm。按 SGD norm 匹配不保证 Adam 更新 norm 也匹配；记录二者。positive 与 norm-matched 必须有匹配重叠支持；找不到接近零且 norm 可比的题时报告空格或扩大预登记候选池，不拿无信号/零梯度题冒充有效 norm control。

256题是首批预算，不保证每难度都能找到3道稳定 positive 和3道稳定 negative。候选池扩容按预登记批次与上限进行，保留全部筛选记录，不不断换 seed/候选直到构造出期望结论。

### 6.4 Adam、零 task 对照与一步校准

`−η⟨v,g⟩` 是 SGD 一阶量，不能直接冒充 Adam 参数增量；fresh Adam 第一步尤其受到逐坐标二阶归一化影响。使用实际库的准确 optimizer 类型、参数组、epsilon、bias correction、weight decay 与 clipping，而非手写近似更新。[R7][R7]

对短名单克隆相同 optimizer state，用冻结 batch 做真实一步：

```text
Δθ_i = U_θ(θ*, s*, batch_i) − θ*
I_update(i→f) = ⟨v_f, Δθ_i⟩
ΔF_observed(i) = F_f(θ* + Δθ_i) − F_f(θ*)
```

同时加入同一 frozen batch、同一初态下的 `task_zero` 对照：将 task advantage 置零，保留协议中的 KL/entropy、scheduler、weight decay 和 optimizer transition。

```text
Δθ_i,null = U_θ(θ*, s*, batch_i; task advantage=0) − θ*
I_task_conditional = ⟨v_f, Δθ_i − Δθ_i,null⟩
ΔF_task_conditional
  = F_f(θ* + Δθ_i) − F_f(θ* + Δθ_i,null)
```

这个差值是给定状态、batch 和其余更新项下“移除 task 项”的条件效应，不声称把非线性 Adam 更新拆成可加的各项因果贡献。准确记录 zero tensor gradient 与 `grad=None` 的实现差别；二者可能产生不同的 optimizer transition，不能用跳过 `optimizer.step()` 代替零 task 更新。[R7][R7]

S5 同时比较 SGD score、update score 与实际 ΔF；在 discovery 上检验方向、Spearman 排序、预测误差、top-vs-matched 差异，再在预留题/新 rollout groups 上验证。保留 SGD 不一致的结果，不能先筛掉不一致者再报整体相关。加入0.5×学习率检查局部近似；如阈值穿越主导误差，分别报告无穿越与有穿越情形。

当纯 feature 变化与 null-update 同向且幅度相近时，不能把全部变化归因于 task reward。主表同时报告相对 no-update 的 total change 和相对 task-zero 的 conditional change。若条件选择依据的是 total score，结果也应按 total effect 解释；涉及“奖励推动”的主张需看 conditional score。

实际 ΔF 测量用到的校准权重分支随即丢弃，不作为 S6 起点。没有预测力时先修 target、loss 或更新模型；不进入大规模 one-sample 试运气。门槛与数值噪声底在 pilot 上统一冻结，§13给出验收项。

混合 batch 内边际作用采用同一背景 batch 的 `w_i±ε` 中心差分，保持分母和 optimizer 初态固定，记录 clipping active-set 变化并检查多个 ε 的稳定性：

```text
τ_marg_fd(i | B; T)
= [T(U_θ(θ*,s*,B,w+εe_i)) − T(U_θ(θ*,s*,B,w−εe_i))] / (2ε)
```

它与独立 one-prompt 更新是不同 estimand。传统 `−vᵀ(H+λI)⁻¹g` 的 stationary upweighting 解释不直接等于在线 GRPO 的有限更新；EKFAC/Fisher 仅作明确曲率代理下的对照，经真实干预校准再使用。不需要先做完全部 MDA 才进 one-sample。

## 7. S6：one-sample 依次怎么运行

### 7.1 独立分支和样本选择

固定1个 feature/小簇、1个 θ* 和同一 optimizer 初态。四种训练条件如下；no-update 与 task-zero 为另外的对照口径。

| 条件             | 用途                                                                                             |
| ---------------- | ------------------------------------------------------------------------------------------------ |
| positive         | influence 稳定为正，检验目标 feature 是否上升；预先明确按 total 还是 task-conditional score 定义 |
| negative         | 稳定为负，检验是否下降；没有稳定负例时如实报告，不拿低正分冒充                                   |
| random-matched   | 同难度/当前可学性/长度等匹配的随机题，不按极端目标 influence 选取                                |
| norm-matched     | 相近 gradient norm、实际更新 norm 尽量可比，但目标 influence 接近零                              |
| no-update        | 固定 θ* 的评测采样/数值噪声基线，不执行 optimizer step                                          |
| task-zero update | 同一 prompt、同一起点，将 task advantage 置零，保留其余更新项；区分总变化与奖励相关增量          |

**唯一执行口径：**D7先做3难度×(positive、norm-matched)×1题×1个 rollout seed，共6条主分支，各到4步；D8再扩成3难度×4种训练条件×3题×3个 rollout seeds，共108条主分支。原“四个条件各做一题”的设计只保留为条件说明，不再作为与D7并存的另一套首个交付。

每换一道题、一个训练条件或一个 rollout seed 都重新加载同一 θ* 和对应共同 optimizer 初态。执行可串行，但不能在 positive 训练完的模型上继续训练 negative。分支内连续训练，在 `0/1/4/16/64` 留快照；剂量之间不重置 optimizer。0点是共同 baseline，不另算训练分支。

为使 smoke 能排除短程非 task 漂移，D7默认另配6条 task-zero 诊断分支到4步。**6条主分支的24次更新之外，再加24次零 task 更新；合计48次 optimizer updates、384条新训练 rollout。** 这不把主矩阵改称12个样本处理条件。主实验扩到16步时，拟用于奖励效应解释的分支应有到16步的配对 task-zero 对照；64步对照是否扩展在协议中预先冻结。

D8主矩阵中，每难度36分支，三个难度共108分支；到64步共6,912次 optimizer updates，每分支512条新训练 rollout，合计55,296条。到16步为1,728次更新、13,824条 rollout。这些是**不含 task-zero、筛选和评测**的主矩阵预算，完整记账见§13。

3个 prompt 与3个 rollout seeds 是不同层级，不能把同题多个 seed 当作多个独立训练样本。108分支是最小复现矩阵，不保证足够支持“该类 prompt 一般有效”。pilot 后利用 prompt-level 方差做预算/区间宽度模拟；若主要变异来自 prompt，优先增加独立 prompt，而不是只增加同题 seed。增加数量及是否只对预冻结子集延长至64步，必须在确认前冻结并重算预算，不按16步赢家选择持续性子集。

### 7.2 每次 update 做什么

1. 输入本分支唯一 prompt，在当前策略下重新生成8条 completion（T=1、top_p=1、top_k=−1；其余沿用已审计的 MATH 配置）。
2. 用相同 math verifier 计算 reward，在8条内部计算 GRPO advantage；独立标记格式陷阱/推导可信度，不把该标记悄悄加入原 reward。
3. 保存完整 batch；一次 PPO epoch，一个包含整个 group 的 optimizer update。microbatch 只做梯度累积，不提前多次 `optimizer.step()`。
4. 下一 update 从更新后策略重新采样，不能循环复用缓存文本。
5. 按规定 dose 测固定 target、自然生成行为、控制 feature、训练题 reward/entropy、KL、非零 task 信号与实际更新计数。

one-sample=**一个 unique prompt**，不是一条固定正确回答，也不是把同题复制成64个“不同题”。重复曝光时 sample_id 相同，每次 group/exposure/trajectory ID 不同。

当8条奖励相同且无额外改变组内 reward 的项时，GRPO task advantage 为零；仍记录采样与更新尝试。KL、非零 Adam momentum、weight decay 等可能继续改变参数，task 零信号不等于参数绝对不动。[R7][R9]

不反复采样到出现正负混合才计一步。二元、条件独立且成功概率相同的参照模型下，混合 group 概率为 `1−p^8−(1−p)^8`；p=0.02时约0.149。实际 rollout 的分布及 verifier 不完全符合该模型时，以实测比例为准。主实验保留n=8；另做n=32敏感性实验时所有条件一起改变并另记预算。

task-zero 分支在自身当前策略下 fresh rollout，仍记录真实 reward/advantage，但训练 task 项使用零 advantage。它与主分支从共同起点、配对 seed 开始，不保证后续文本相同。这是两条在线轨迹的对照；§6.4的同 frozen batch 单步对照则隔离相同采样条件下的更新差，两者分开报告。

### 7.3 优化器、reference 与 batch 实现

因旧 checkpoint 没有 optimizer，首轮使用所有条件共同 fresh Adam 初态，明确记为 restart 干预。新分支保存 optimizer/scheduler/RNG，确保 dose 是连续真实轨迹；随后在有真实 optimizer state 的 continuation anchor 上复核，不将首轮 restart 伪装成原训练精确续跑。

初始建议 lr=1e−6 constant、KL coefficient=0.001、entropy coefficient=0、grad clip=1.0；PPO clip、Adam/AdamW的准确类型和其余参数按原配置审计。先在 discovery 控制分支校准，再统一冻结，不按候选分别调 lr。

actor 初始化为 θ*，KL reference 主条件明确保持 original base；检查加载 actor checkpoint 时没有同时覆盖 reference。另测对 θ* 的 KL 作为干预幅度指标。reference=θ* 可作为独立敏感性条件，不替换原主条件，也不因其结果更好而改主协议。

语义配置为 `train_batch_size=1`、prompt口径 `ppo_mini_batch_size=1`、`rollout.n=8`、`ppo_epochs=1`。原稿描述的 FSDP worker 会把 mini 乘n再除DP world size：例如DP=8时每卡 normalized mini=1，旧micro=4可能触发断言，需适配为1；DP=1时 normalized mini=8，可用micro=1累积。具体行为在当前代码中重新验收，不能把旧batch=64脚本的数据文件改成一行就宣称可运行。

新增明确的一题重复采样 sampler/循环，按 optimizer step 终止。验收 dataloader 非空、无 drop_last 丢题、各GPU group ID/advantage/reduction正确、一个dose对应预期 `optimizer.step()` 次数。GRPO advantage 必须基于完整8-rollout group计算，不能错误地在每张GPU的局部单条样本上归一化。

在理想同策略、同 log-prob 计算口径且无更新前 actor 漂移时，单 group 的唯一一次梯度计算满足 ratio≈1，PPO clip 的信赖域裁剪通常不会在该次起始梯度中发挥原多 minibatch 那样的作用。实际可能有 rollout/backend 数值差异，必须测 ratio 分布与 clip fraction，而不是直接断言恒为1。[R8][R8]

因此S6的性质是**单 prompt、on-policy group 的局部放大干预**，不是原batch=64、多minibatch更新几何的完全复刻。S7/D9负责检验这种单题作用能否转移到原混合训练结构。

### 7.4 测量、统计与停止规则

每个dose在固定文本上测全部内部确认题的主 feature target、firing、固定选择性、控制特征、输出target和重构质量；pristine确认按已锁定协议解封，不据其结果换target。固定文本主target先按题汇总，不能由长题提供更多token就获得更大权重。

自由生成建议使用冻结64题小集，每题32条；在0/1/4/16/64测同一小集，0/16/64可额外扩展完整确认集和标准测试。若资源不足，优先完整保留16步主endpoint，把1/4步生成缩减为更小预冻结诊断集，而不是训练完成后按结果删评测。共同baseline只在相同anchor/eval seed/解码配置下复用。

若108条主分支在4个非零dose都测64题×32条，需 `108×4×64×32=884,736` 条评测 rollout；每难度为294,912条。若只在16/64测相同64题，主矩阵为442,368条，不含共同baseline、额外完整测试、task-zero或其他控制。**32条/题估计的是采样成功率；不得把“至少一条答对”的pass@32与平均成功率混报。**

主要比较是同一难度内 `ΔF_positive(16)−ΔF_norm-matched(16)`，另报与random-matched差异、negative方向、输出变化与控制feature。feature和行为是不同endpoint；确定性feature效应不能代替任务成功率效应。dose曲线可饱和或反转，不要求单调；64步用于持续性/过拟合检验。

统计以独立训练prompt/匹配组为主要推广单位，rollout seeds嵌套在prompt下，确认题与训练prompt是交叉测量因素。使用预登记的分层/配对或多层模型，同时保留每个训练prompt的曲线与失败情况；评测题和rollout很多不代表训练prompt样本量增大。n=3的prompt级区间可能很宽，应如实报告，不依赖大量token制造极小p值。

主要特征、difficulty内比较、16步endpoint在discovery后冻结。多个feature、dose或行为子任务的探索检验独立列出并控制多重比较；不把确认集中最好的一格重新定义为主结论。

停止规则在独立monitor集上校准并冻结，例如连续两次检查的 held-out-context `KL(π_current || π_anchor)>0.1 nat`，或重复输出比例比baseline增加20个百分点。这里KL指固定上下文上的词表分布KL；若用采样估计，记录采样分布和估计式，不把冻结目标token的log-ratio直接当成该KL。

所有条件使用同一规则，不静默剔除提前停止分支。预先规定：在计划16/64步时对停训后的冻结状态仍评测，并记录实际更新数；这是“带停止规则的处理效应”，与完成相同实际步数的剂量效应区分。不能根据确认结果临时加训或用成功分支补位。

解释边界：仅训练题提高记为局部拟合；未训练题F变而任务不变记为表征迁移；F、任务结果和低幅feature干预方向一致支持局部样本—特征—行为联系。每个dose可重测当前score作诊断，但不更换预选prompt。单题反复放大不能证明其在原混合训练中不可替代。

## 8. S7–S8：回到真实训练分布并检验特征是否参与作用路径

### 8.1 natural背景替换与权重边际作用

S6通过后，在共同θ*下恢复固定natural背景prompt日程，保留原batch=64/group=8，短程16个trainer steps；另记实际optimizer steps。仍使用共同fresh optimizer时称为mixed-training restart；有真实保存状态时称continuation，分别报告。

比较baseline、positive、negative、random-matched和norm-matched。第一轮优先做同难度槽位替换：不同条件保留相同槽位数、替换频率、被移除prompt的难度层及背景日程。positive与norm-matched各自替换同一类槽位，避免改变整体难度配比；跨难度比较另定义，不把它混入within-difficulty样本选择效应。

natural中可能已包含候选prompt；其背景曝光次数也须固定，记录额外替换造成的总曝光变化。匹配题应与目标题近重复隔离，不用同一题改写充当独立样本控制。生成token和优化token单独核算，保持prompt槽位不保证token预算完全相同。

固定buffer权重试验保持loss分母、optimizer初态和组结构不变，明确对task项还是total组loss施加权重；主奖励边际分析默认只改变task组权重，其他项保持原协议。权重调整不重算组内advantage。采用§6.4中心差分，报告ε、数值噪声和梯度裁剪状态。

fresh-rollout训练分支允许后续策略与采样自然变化，报告为在线样本替换的总效应，不当作相同buffer局部导数。单题`τ_iso`与背景`τ_marg`/在线效应方向不一致时，结果本身可表明更新交互或背景依赖；不因此删掉某个条件或更换候选。

### 8.2 样本处理×feature干预2×2

采用 `样本treatment（positive vs norm-matched） × feature干预（intact vs ablated）`：在两种训练分支的最终模型上执行相同评测期feature干预。

```text
interaction_pathway
= [Y_positive,intact − Y_matched,intact]
− [Y_positive,ablated − Y_matched,ablated]
```

若positive带来的未训练题收益在目标feature消融后减弱，而匹配feature消融不产生相同效应，支持该feature参与表现路径。保留anchor/base消融、零干预和同层匹配控制，检查普遍破坏、任务地板效应与扰动幅度。两个模型使用同一消融定义，不按各自最有利幅度设置。

**这里主要是评测期的feature依赖/路径参与证据，不等于识别了训练过程的唯一中介或自然间接效应。** 报告目录使用`pathway_test`，不以`mediation`命名就提升识别强度。训练时消融是不同干预，会改变学习过程，需独立方案和预算。

进一步可在固定相同文本/位置上，把positive模型的目标feature系数patch为matched模型对应值，并做反向rescue；采用残差保真操作，报告其他features变化。自然生成模型的前缀会不同，不能把不同轨迹上的token位置直接当作可比patch位置。patching/rescue是可选加强证据，不阻塞首轮闭环，也不自动证明完整中介。

### 8.3 复现与原论文衔接

冻结SAE、target、候选选择规则和endpoint，在额外原RL seeds、独立positive prompts及hard-vs-matched方向上复现。新seed公共t*按冻结规则映射到实际checkpoint，不看最终成绩再优化选点。遇到字典quality gate失败，记录方法覆盖不足；修订后须重新独立确认，不能偷偷重训字典继续宣称同一次确认。

既有论文的相关现象、T-SAE结果或应用实验用于衔接，不替代本次跨seed、实际更新和背景干预证据。Gate M2/M3所需3个原RL seeds、混合配比、预算对齐等仍依总方案逐项完成。本节不因六分支smoke成功就提前标为M3通过。

## 9. 代码实施依赖与产物

以下是待实现/待审计模块，不是当前CLI已支持的命令；原稿提到的适配器能力也需本次工程验收确认。

| 实施顺序 | 建议模块/接入点                                   | 必需实测验收                                                                 |
| -------- | ------------------------------------------------- | ---------------------------------------------------------------------------- |
| 1        | 资产/split/token manifest与`output_dynamics.py` | 真实checkpoint计数、固定target位置、Δlogp分解、self-patch、区间线性化可复算 |
| 2        | `xrl_analysis/activation_stream.py`             | 多checkpoint均衡流；层位/文本/ID可追溯，同文本同checkpoint重跑一致           |
| 3        | `shared_sae.py`、`feature_targets.py`         | 冻结阈值、batch不变性、分格重构、target有限差分、预处理逆变换                |
| 4        | actor更新前完整snapshot；`rl_influence.py`      | group/loss同源、reduction加和、真实optimizer回放、null对照、一步预测校准     |
| 5        | `one_sample_runner.py`或trainer专用sampler      | 单题fresh rollout、完整组advantage、独立分支、准确step数、save/resume一致    |
| 6        | `feature_intervention.py`与报告聚合             | residual保真、no-op等价、自由生成非预知mask、匹配控制、配对结果可复算        |
| 7        | `protocol`预算与结果清单校验                    | 从同一配置生成分支/rollout预算；缺失、停止、失败和额外控制不漏报             |

按原稿，已有SAE adapter只隔离启动上游runner，不能据此认定已有shared activation stream；MDA adapter只提供入口/manifest校验，原CE/head目标不能直接替代GRPO/SAE目标。本文不声称已修改这些代码。

```text
analysis_artifacts/EXP-006-math/
  manifest/{assets,splits,checkpoints,targets,protocol,exposure_audit,budget}.json
  output_dynamics/{fixed_text,logit_normalizer,representation_readout,linearization}/
  representations/sae/{activation_manifest,dictionary,quality,feature_dynamics}/
  attribution/{historical_surrogate,prospective,one_step_calibration,null_update}/
  one_sample/feature=<id>/anchor=<hash>/condition=<arm>/prompt=<id>/seed=<seed>/
  interventions/{mixed_training,feature_ablation,feature_patching}/
  reports/{feature_card,influence_calibration,dose_response,pathway_test}/
```

manifest至少包含`protocol_version`、`dictionary_id`、`target_id`、`anchor_model_hash`、`optimizer_state_type/hash`、`parameter_subset`、`loss_contract_hash`和各类seed。建议字段不是当前schema已经存在的声明。预算、条件表和结果汇总从同一protocol派生，避免手工维护多个不一致数字。

首个阶段交付依次为：D0/D1资产与固定文本输出报告；D3共享中层SAE及quality报告；D4/D5一个通过检查的feature/小簇；D6同一θ*候选排序和一步校准；最后D7六条主one-prompt分支到4步及配对零task诊断。**D7是末端方法smoke，不把其全部产物写成D0当天已完成。**

## 10. SAE 究竟用什么训练集，怎样抽取激活

### 10.1 数据角色：RL训练、SAE训练、ReasonScore统计各不相同

| 数据角色                            | 本轮明确选择                                                                 | 可以做什么 / 隔离约束                                             |
| ----------------------------------- | ---------------------------------------------------------------------------- | ----------------------------------------------------------------- |
| RL训练池                            | EXP-005 MATH非probe池，原记录6,045题；沿用原难度标签                         | 提供历史曝光、候选训练题与字典语料，不把probe题放回RL             |
| SAE字典语料`D_dict`               | 从训练池固定抽1,024题；easy/frontier/hard尽量各约1/3，保留frontier子层与题型 | pilot先256题；默认每题全局最多4条不同固定解答，来源及曝光分别登记 |
| SAE validation`D_val`             | 原1,455题probe的20%，按唯一题/近重复家族分层划分                             | 选L0/lr/重构预算和阈值，不进行RL                                  |
| discovery/score`D_disc`           | 原probe的40%；ReasonScore和步骤语义统计首轮取其中256题                       | 定窗口、feature、词表适配诊断、target和停止阈值                   |
| internal confirmation`D_conf`     | 原probe剩余40%，分割后冻结                                                   | 协议冻结后的内部机制/干预复现，不调字典/排名/超参                 |
| pristine confirmation`D_pristine` | 新增、未参与本项目选型的独立去重题集，来源与规模另冻结                       | 支撑前瞻新题确认；不用来修词表、补feature或选候选                 |
| 标准任务评测                        | 原MATH-500/AIME/AMC/Minerva/Olympiad测试                                     | 固定行为指标；既有反复评测不冒充完全未接触的新测试                |

若去重后仍为1,455题，原probe划分目标总数291/582/582；家族隔离可略偏离比例，以manifest为准。intractable175题在probe内，用于覆盖/测量，不挪入D_dict或one-sample训练池。新增D_pristine的题数不算入这1,455题，也不从中改名产生。

**SAE学的是当前模型的activation，不是直接拿文字训练一个推理模型。** D_dict题目与完整解答通过各θ_t teacher-force，再用抽出的h训练SAE；LM参数全程冻结。

保留原稿70%共同固定response bank、30%对应状态实际生成/已保存rollout的初始**激活曝光比例**，pilot检查可行后冻结。70/30不是正确/错误比例，也不是要求每道题在每个状态都有同样来源数量。

为消除“每题最多4条”与“各状态各采4条”的歧义，默认固定每题全局最多4条不同解答组成response catalog，登记各自生成状态和正确性。共同bank中的文本可在所有状态teacher-force；只有确实来自某状态的文本才计为该状态的actual-rollout来源。覆盖不足时保留缺失并报告实际70/30偏差，不把其他状态文本改标签来凑数。

现有解答优先复用，缺少来源时在D_dict上补采，跨base/early/late来源覆盖对错，不丢弃全错题、不只保留正确轨迹。若pilot发现全局4条上限无法兼顾状态覆盖，允许在正式字典训练前统一扩充catalog并升级manifest/预算；不得默默将上限改成“每状态4条”后仍使用原distinct-text预算。

每个状态内按难度/题目尽量均衡，对错覆盖无法满足的格子记缺失，不无限复制稀有成功。字典实际训练曝光、distinct文本、distinct激活位置和权重分别保存；反复teacher-force同一题不增加独立题数。

提取时保留完整prompt、历史前缀和因果mask（长度上限沿用审计后的1024+3072），再抽最多512个有效位置/解答。不是把中间512-token窗口单独输入模型；丢掉前缀会改变激活。prompt/推理/答案段分别登记，padding、题间拼接边界、EOS后填充不当作推理token。

打乱的是提取后的activation行，完整文本forward仍保持正确顺序。packing必须有正确的序列隔离mask；截断状态、缺失最终答案和不完整步骤span单独标记，不能误记成完整错误推导。

### 10.2 外部数据的定位

主字典与主ReasonScore统计均以 **MATH自身题目 + Qwen2.5-Math-1.5B自身轨迹** 为主。不复用DeepSeek-R1/Llama-8B的SAE、预tokenized数据、feature ID或特殊token ID。共享字典要求明确的同模型激活坐标；同一个文字解答也要由当前Qwen权重重新产生activation。

[SAE-Reasoning](https://arxiv.org/html/2503.18878v1)提供ReasonScore等方法背景，使用的外部语料与模型设置不直接替代本项目数据合同。[R3][R3] 去重后的OpenThoughts数学题可作外部分布稳健性附加实验，LMSYS可作一般语言/连接词对照；不把外部蒸馏模型的文风当作Qwen能力指标。

若字典覆盖差，优先增加本模型激活覆盖或容量。增加外部语料须独立记录来源、比例、去重与新增成本，不能暗中改变主字典训练分布。外部语料也不能与D_pristine重复后仍称隔离。

### 10.3 BatchTopK训练参数与质量检查

以下为新shared-SAE runner的实验规范，不是已能直接运行的上游YAML参数集合；它们是本项目起点，不宣称逐项复刻BatchTopK论文超参数。

| 参数          | 起始设置                                                                 |
| ------------- | ------------------------------------------------------------------------ |
| LM / hook     | 当前Qwen权重；约50%深度block输出residual，config核对实际index            |
| 正式覆盖      | seed42六臂×4个非零checkpoint + base；同层1个共享字典                    |
| SAE宽度       | `8×d_model`；不足时单独比较16×                                       |
| 非线性        | 训练BatchTopK；推理使用全局冻结阈值                                      |
| L0            | pilot=16/32/64；按validation选，不按confirmation ReasonScore最大值选     |
| 目标          | MSE重构 + dead-latent auxiliary；稀疏性由BatchTopK施加                   |
| LM / SAE精度  | LM bf16；SAE参数、重构loss和统计优先fp32                                 |
| SAE batch     | 4,096个activation token，与RL的prompt batch无关                          |
| SAE optimizer | Adam，lr=1e−4，betas=(0.9,0.999)，weight decay=0；pilot不稳定时统一调整 |
| schedule      | 5%warmup，最后20%线性衰减；按SAE optimizer steps计算                     |
| token预算     | pilot每L0=2M；正式20M/字典；validation未平台期可按预登记规则扩至50M      |
| 预处理        | 每层固定全局变换；decoder归一化、bias和原坐标scale约定写入元数据         |
| 复现          | 第二个SAE初始化seed；按冻结激活/功能匹配规则，而非feature ID对应         |

`20M/4096≈4,883`个SAE optimizer steps，最后不满batch的处理明确记录。token预算指实际训练曝光；另记distinct activation位置、distinct题数、重复次数与LM forward token。抽20M位置可能需要远多于20M的完整上下文forward。

首轮一层预算 `3×2M + 2×20M=46M` SAE训练token，不含激活提取、评测、扩容、pre-window字典或Temporal对照。若两个SAE seeds分别扩到50M，预算必须相应更新，不能仍写46M。

除§4重构门槛外，对固定validation文本记录CE增量和行为退化；建议起始CE容差0.1 nat/有效token，pilot验证可达性后统一冻结。不合格checkpoint不做feature结论；确认前选定字典与规模，ReasonScore不能替代重构、语义及功能gate。

## 11. ReasonScore：建议计算，但它是辅助统计，不是训练目标

### 11.1 计算时点与定义

**D3字典完成并冻结后，在D4计算；不需要再训练一个ReasonScore模型或PRM。** 若讨论整条推理链质量，不用ReasonScore替代它：原verifier评最终答案，固定步骤标注/抽检评推导有效性，两者分别报告。[R3][R3]

按原稿对`extraction/compute_score.py`的描述，ReasonScore是每个feature对词表位置的选择性：

```text
R_f = [μ_f(reason) / Σ_j μ_j(reason)] × H_f^α
    − μ_f(other) / Σ_j μ_j(other)
```

H_f为feature在不同推理词组上的归一化激活熵。基线α=0.7，保留词表、词组归并规则与版本；包含wait、maybe、therefore、alternatively等，space/case变体按当前Qwen tokenizer归组。实际脚本是否与该公式完全一致，要由工程审计验证，不依据本修订文本宣称已经核对。

主统计只看assistant response，去除特殊token/padding，默认匹配词本身span；另做原稿所述左1右2邻域敏感性版本，边界不跨题/response。定义other时明确是否排除邻域，保证两类位置不重复计数。多token词的加权方式冻结，防止拼写更长的词天然获得更多权重。

checkpoint间ReasonScore变化同时受该feature和全体feature分母影响。并行报告原始μ_reason、μ_other、firing、各词组命中数，以及不依赖全feature分母的题级activation差/标准化差。可附AUROC作为区分指标，但类别构造与tie处理必须固定；它不替代功能验证。

总分母为0、熵支持不足或词命中不足时记NA，不靠任意epsilon制造有效分数。建议至少20个独立题、3类词和100个有效位置才作初步解释；稀有词不足时不堆叠同题达到阈值。

词所在token的hidden state已经读到该词，默认ReasonScore描述词汇相关响应，不能直接声称它“导致该词被生成”。需要预测该词时，另定义词前位置target，并与§3.3的next-token位置合同一致。

### 11.2 为MATH增加的必需语义验证

原始ReasonScore作为词汇基线保留；以下指标单独命名，不冒称同一原始score：

| 指标                      | 定义与用途                                                                                                                        |
| ------------------------- | --------------------------------------------------------------------------------------------------------------------------------- |
| `operation_selectivity` | 在人工抽检过的列式、代入、分情况、递推、验算等步骤span上，对同题/相近长度位置的非该步骤span作配对activation差，按题汇总并报告区间 |
| `content_vs_format`     | 数学内容不变但改变连接词/boxed/单位形式；以及连接词相同但推理无效的反例，区分语言标记与数学操作                                   |
| `output_contribution`   | 用§3.3的`B·Δa`及误差/残差/下游对照，检查feature能解释哪些目标步骤输出变化                                                    |
| `functional_effect`     | 冻结低幅steering/ablation对新题影响，配合同层匹配feature控制                                                                      |

首轮D_disc的256题中人工校验至少200个步骤span，覆盖多个难度与正确/错误推导。规则可辅助初标，不以最终答对与否代替每步正确性。保存标注指南、歧义类别、标注者盲法与抽检一致性；外部标注服务另明确工具与数据流。

低ReasonScore但步骤选择性/功能证据强的feature也可入选，避免只研究英文连接词。固定文本、固定词/span masks用于跨checkpoint比较；自由生成ReasonScore另图展示，表示当前策略实际表达而非同文本参数变化。

词表可在D_dict上适配一次后冻结，D_conf/D_pristine不用于发现新词。ReasonScore不加入本轮RL reward或样本筛选主策略，否则改变正在解释的原始RL机制；既有论文中的其他feature-guided训练实验另行定位，不与本轮归因处理混合。

### 11.3 现有实现需处理的事项

原稿列出的实现风险进入待验收项，而非视为本次已经复现的bug：

- 跨feature分块先累计完整sum/count，最后对**所有feature**用共同分母归一化。若`num_chunks>1`在各块内归一化再拼接，结果不能全局比较；用1块基准与多块结果一致性测试验收。
- SAE全量encode后再选feature，保持TopK/阈值语义；不删掉其他feature后重新竞争非零名额。
- `fold_W_dec_norm()`等重参数化在字典定稿时统一处理并锁定hash；评分过程不得修改共享字典。H_f、activation尺度和decoder单位保持同一约定。
- 使用token manifest，不把全部文本拼接后跨题匹配词组，不复制Llama硬编码token/mask值；Qwen tokenizer和chat template逐项验证。

## 12. BatchTopK 还是 Temporal：先基线，后受控序列对照

两者不完全互斥：BatchTopK规定稀疏编码方式；Temporal SAE方法引入序列相邻关系，原稿所述仓库实现结合BatchTopK/Matryoshka结构。Temporal论文关注文本序列的语义持续性，而跨RL训练时点的对齐仍由本项目冻结共享字典承担。[R2][R4]

**首轮主分析继续使用BatchTopK。** 既有论文采用T-SAE是本工作的基础，不自动改变这次已选的实验顺序；T1用于检验加入序列先验是否真正改善该任务的测量与干预预测。

若D4出现跨多个token的数学步骤，但feature碎片化或主要捕获词形，启动T1。即使首轮未触发，最终要声称Temporal更适合该任务或序列正则具有额外机制价值时，必须补受控对照。

| 模型                                 | 目的                     |
| ------------------------------------ | ------------------------ |
| 普通BatchTopK                        | D3基线，衡量总体方法差异 |
| 同样分层结构、temporal coefficient=0 | 隔离Matryoshka结构贡献   |
| 同样分层结构 + temporal loss         | 隔离序列正则增益         |

同层、同一文本、相同总宽度、有效L0与训练曝光预算比较。先沿用原稿high/low split=[0.2,0.8]起点，两个结构匹配条件完全相同；temporal coefficient在2M-token pilot比较0/0.01/0.1，记录重构项与temporal项实际尺度。

正式按原协议选定λ后，将λ=0与选定λ各训20M、各2个SAE seeds；匹配预算的普通BatchTopK结果可复用。新增正式预算80M SAE activation-token曝光，不计pilot。若λ改变，不用confirmation选赢家。

Temporal正pair来自同一checkpoint、同一完整文本中的相邻有效token；不跨prompt/packing边界，更不把同题step4/16激活当作正pair来压平正在研究的RL变化。以数学步骤内相邻pair替代原相邻定义，属于附加消融。

Temporal原方法含contrastive结构，不把它随意改成“相邻activation做MSE”后仍使用同一方法名。实现审计记录正/负pair规则、batch内负例、温度/尺度、high-level位置及loss reduction；使用原论文/代码的确切版本并注明任何修改。[R4][R4]

**预算按实际编码的activation端点计，不按pair数与普通token数直接混比。** 20M pairs通常涉及更多端点编码，不能当成20M单位置曝光。另记distinct位置数、重复端点、重构有效位置、temporal有效pair数与forward量，确保架构对照与序列对照可解释。

推理仍使用冻结全局阈值和正常单位置encoder；训练pair不意味着推理可偷看未来文本。比较重构/CE、实际L0、步骤选择性、改写稳定性、步骤边界定位、B·Δa解释程度和功能干预。

**更平滑或ReasonScore更高不构成优胜。** 过度平滑抹掉计算转换/错误纠正也是失败。任何方法未通过quality/functional gate，都不把其feature送入正式样本归因结论。

## 13. Influence function 和 one-sample 的启动条件

### 13.1 四个启动时间点

1. **D1/D2先开始输出局部归因。** D1有真实权重、固定观察target即可测输出变化；D2需要完整记录/可回放的受控更新。两者无需SAE，历史缺项不以推测填补。
2. **D4/D5之后正式开始feature influence。** 共享字典quality gate通过、1个feature/小簇与控制冻结、target梯度/有限差分可核验，再进D6。探索评分可与D5准备并行，正式功能机制候选必须过功能检查；纯表征候选另作明确标记。
3. **D6有局部信号后再做完整IF/EKFAC（IF1）。** 仅对最终1–3个targets、1个窗口与短名单计算。在固定buffer中用阻尼正定曲率代理定义`−vᵀ(C+λI)⁻¹g`，注明C为Fisher/GGN等代理，不称原GRPO精确Hessian。检查λ、参数子集和相对简单score的有限干预预测提升；它不是D7硬前置。
4. **D6一步校准通过后开始D7。** 候选在新group上的方向/排序有可重复预测力，positive与matched可区分，数据隔离与optimizer/batch回放正确。先6条主分支×4步，另配§7.1的零task诊断，再决定扩到16/64。

### 13.2 校准验收合同

校准分开检验两个问题：同一frozen group的梯度/更新预测是否数值正确；筛选阶段得到的**prompt级期望排序**能否预测新rollout groups的平均作用。前者通过不代表后者通过，不能在新group看到真实ΔF后重新排名再称预测成功。

每个calibration/validation集合报告符号一致率、Spearman、预测误差、positive-vs-norm-matched差值及prompt/group层区间。符号一致率与多数符号基线比较，近零效应按预冻结噪声阈值记为不可判定，不能让全部预测为正获得虚高准确率。

门槛在pilot冻结，至少包含：

| 检查           | 通过要求                                                              |
| -------------- | --------------------------------------------------------------------- |
| loss与更新回放 | 同batch同初态的loss、gradient、Δθ及ΔF误差处于预冻结数值容差        |
| target可用性   | 真实activation/代理定义固定；阈值穿越、有限差分和真实ΔF对应关系明确  |
| 新group预测力  | 不只同一幸运rollout有效；prompt级排序与方向相对预登记基线有可辨别信息 |
| matched控制    | positive与matched具有匹配重叠，报告剩余norm/成功率/长度差异           |
| 非task对照     | 报告total与task-zero差；关于奖励的结论不能只由KL/optimizer漂移支持    |
| 数据与选择隔离 | confirmation不参与feature、训练题、learning rate、阈值和停止规则选择  |
| 失败报告       | 空negative格、零信号题、早停、重构失败及全部候选筛选规模保留          |

不以“至少一个top题成功”判通过。验证无信号时按预登记规则增加group数或检查target/optimizer；达到预算上限仍无信号，报告无预测证据，不换seed直到成功。强推理机制结论仍需后续行为、背景训练、路径干预和跨原RL seed复现。

### 13.3 统一预算

下表均为每个feature/cluster、每个anchor、单套优化器/reference条件；不含筛选、字典、行为评测和额外原RL seed。

| 项目                                    | 分支数 | 每分支更新 | 总optimizer updates | 新训练rollout（8条/update） |
| --------------------------------------- | -----: | ---------: | ------------------: | --------------------------: |
| D7主smoke                               |      6 |          4 |                  24 |                         192 |
| D7配对task-zero smoke                   |      6 |          4 |                  24 |                         192 |
| D7完整smoke（主+零task）                |     12 |          4 |                  48 |                         384 |
| D7主分支扩展至16步                      |      6 |         16 |                  96 |                         768 |
| D7主分支扩展至64步                      |      6 |         64 |                 384 |                       3,072 |
| D8主矩阵，每个难度至64步                |     36 |         64 |               2,304 |                      18,432 |
| D8主矩阵，三个难度至16步                |    108 |         16 |               1,728 |                      13,824 |
| D8主矩阵，三个难度至64步                |    108 |         64 |               6,912 |                      55,296 |
| D8全部主分支配对task-zero至16步（额外） |    108 |         16 |               1,728 |                      13,824 |
| D8主分支至64步+全部配对零task至16步     |    216 |       不同 |               8,640 |                      69,120 |

主矩阵公式为 `N_main = N_difficulty × N_condition × N_prompt × N_rollout_seed`。原定满矩阵`3×4×3×3=108`；没有稳定negative时按实际分支数报告，不补造负例。no-update不产生训练rollout，也不算optimizer更新。

4→16→64是同一分支累计剂量，**不能把4+16+64相加**；D7诊断分支是否计入后续D8，须根据候选/seed是否原先预留、是否已用于调参决定。用于调参的D7分支不能再冒充独立D8确认，但重复使用的计算资产也不能在消耗预算中重复记账。

筛选首批256题×4组×8条=8,192条rollout；若短名单为K题，每题从4组增至16组，再增加`K×12×8=96K`条。独立校准/验证采样另算，不以筛选数据代替。SAE首轮46M曝光与T1正式额外80M曝光按§10/12计，pair端点和LM forward另记。

主矩阵64题×32条评测的口径：

| 非零dose评测安排 | 每难度36主分支 | 三难度108主分支 |
| ---------------- | -------------: | --------------: |
| 1/4/16/64均评测  |        294,912 |         884,736 |
| 仅16/64评测      |        147,456 |         442,368 |

共同0点baseline在64题小集上为2,048条/anchor/eval-seed配置，不乘分支数；完整确认、标准测试、task-zero和feature干预评测另加。启用不同解码配置时不能复用旧baseline。固定文本forward成本也要统计，不能因不生成rollout就视为免费。

正式prompt数、训练rollout seeds、评测seeds与原RL训练seeds分别记账，任何一种重复不能替代另一种。原RL seed复现所需分支按实际anchor与协议展开，不把已有三种随机数配置当作完成三次独立RL训练。

### 13.4 结论与证据等级

| 已获得证据                        | 允许的结论                                  | 尚不能推出                       |
| --------------------------------- | ------------------------------------------- | -------------------------------- |
| D1/D2难度条件输出/更新差异        | 不同难度对应不同有效信号与局部输出作用      | 某个SAE feature是唯一原因        |
| D3/D4共享feature动态              | 同一冻结测量坐标下表征响应改变              | 必然产生新能力或自然调用         |
| D5低幅功能干预                    | 该decoder方向对指定输出/任务有功能影响      | 完全隔离单一潜在机制             |
| D6新group一步校准                 | 局部score能预测所定义更新效应               | 历史全程因果来源或64步方向保证   |
| D7/D8单题迁移                     | 预选prompt在共同起点下产生可重复局部迁移    | 它在natural训练中不可替代        |
| D9背景干预与2×2                  | 样本作用可进入混合训练，feature参与表现路径 | 唯一/完整中介或无条件普适规律    |
| 冻结协议、独立题、跨原RL seed复现 | 对预定义范围的确认性机制证据增强            | 超出模型/数据/训练协议的任意泛化 |

结果不支持某一链条时保留断点。方案的目的不是保证每个环节得到正结果，而是定位难度效应发生在哪里、局部预测在哪种条件下可靠或失效。

## 14. 与我们现有论文的关系及本次演进范围

[Mechanistically Interpreting the Role of Sample Difficulty in RLVR for LLMs](https://arxiv.org/abs/2605.28388)是**我们自己的现有论文工作**。公开预印本包含difficulty-wise、one-sample和Temporal SAE等分析；当前尚未正式发表的状态由项目作者说明。本方案直接为该工作的进一步修改服务，不将其当作外部竞争工作，也不因为组件重叠而要求转题。[R1][R1]

| 现有工作/原EXP-006基础         | 本次在原方案上的演进                                                      |
| ------------------------------ | ------------------------------------------------------------------------- |
| 不同难度训练下的行为与学习动态 | D1/D2补固定文本输出、有效信号、梯度抵消和实际更新验证                     |
| SAE/T-SAE观察内部特征          | 首轮保持共享BatchTopK，T1作受控序列对照；加强分格质量和独立确认           |
| one-sample放大样本作用         | 先冻结feature target并做prompt influence，再用独立fresh rollout检验预选题 |
| feature语义与ReasonScore       | 补数学步骤反例、输出贡献、低幅功能干预，避免词汇统计代替推理机制          |
| 难度与训练收益的联系           | 用natural背景替换/权重实验检验单题作用的外部效度，再做feature路径依赖测试 |

本次不强制把EXP-006改写为以T-SAE为主的新方案，不新增原稿之外的应用优化主线，也不将整篇论文重构作为开始D0/D1的前置。论文中已有其他实验是否需要联动调整，按总方案另行决定；它们不替代本方案的独立校准与干预证据。

正式写作关注现有结论获得了哪些更可靠的证据：哪些历史现象被更新分解解释，哪些feature/样本预测经受了有限干预，哪些效应在混合训练或新seed中未能复现。外部方法文献仅用于说明技术来源与适用边界，不在本文进行与自身工作的idea冲突分析。

**下一项工程交付仍是D0/D1的固定文本与asset清单、D3的shared activation stream。** 没有真实产物前，不创建看似可直接运行但字段未实现的SAE/IF/one-sample命令，不将design-only文档表述为已经完成训练或通过任何Gate。

---

## 方法资料与引用

以下公开资料用于核对方法定义，不证明本仓库已实现或本项目已复现；仓库历史结果以D0资产审计为准。本文提出的预算、quality gate、匹配规则和干预合同是待验证的项目设计，不是这些资料已经证明的最优方案。

- **R1 — 本团队现有工作。** [Mechanistically Interpreting the Role of Sample Difficulty in RLVR for LLMs](https://arxiv.org/abs/2605.28388)。作为本次演进基础，不列作外部idea冲突。
- **R2 — BatchTopK。** [BatchTopK Sparse Autoencoders](https://arxiv.org/html/2412.06410v1)。batch层稀疏分配与冻结阈值推理的技术依据。
- **R3 — ReasonScore方法背景。** [I Have Covered All the Bases Here: Interpreting Reasoning Features in Large Language Models via Sparse Autoencoders](https://arxiv.org/html/2503.18878v1)。本地脚本的精确公式、词表和分块逻辑仍需代码验收。
- **R4 — Temporal SAE。** [Temporal Sparse Autoencoders: Leveraging the Sequential Nature of Language for Interpretability](https://arxiv.org/html/2511.05541v2)。文本相邻关系与contrastive序列目标，不等同于跨RL checkpoint平滑。
- **R5 — 语义方向归因。** [Concept Influence: Leveraging Interpretability to Improve Performance and Efficiency in Training Data Attribution](https://arxiv.org/abs/2602.14869)。
- **R6 — 在线RL局部归因。** [A Snapshot of Influence: A Local Data Attribution Framework for Online Reinforcement Learning](https://arxiv.org/abs/2505.19281)。
- **R7 — Optimizer语义。** [PyTorch AdamW官方文档](https://docs.pytorch.org/docs/2.14/generated/torch.optim.AdamW.html)。用于核对状态、更新及zero/None gradient语义；本项目运行库版本与实际Adam/AdamW类型必须独立固定，不因该引用自动升级依赖。
- **R8 — PPO。** [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347)。clipped surrogate与多次更新的背景。
- **R9 — GRPO。** [DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models](https://arxiv.org/abs/2402.03300)。group-relative policy optimization的背景；本项目以实际actor loss为执行合同。

[R1]: https://arxiv.org/abs/2605.28388
[R2]: https://arxiv.org/html/2412.06410v1
[R3]: https://arxiv.org/html/2503.18878v1
[R4]: https://arxiv.org/html/2511.05541v2
[R5]: https://arxiv.org/abs/2602.14869
[R6]: https://arxiv.org/abs/2505.19281
[R7]: https://docs.pytorch.org/docs/2.14/generated/torch.optim.AdamW.html
[R8]: https://arxiv.org/abs/1707.06347
[R9]: https://arxiv.org/abs/2402.03300
