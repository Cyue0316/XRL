# 主线：不同难度的样本如何改变 RL 学习动态

> **2026-09-20：** 最新统一路线见 [XRL × RLVR](../../rlvr/README.md)。
> 本文保留9月7日科学问题与v1分析合同；其中单seed进度、普通BatchTopK主架构已由新方案更新。
> EXP-005a已完成18 run；实际训练采用AdamW；历史相邻权重先按checkpoint interval解释。

> 状态：研究设计，2026-09-07；尚未执行新的 decomposition、SAE 或干预实验。
> 研究对象：MATH / Qwen2.5-Math-1.5B / GRPO，承接 EXP-004/005 的难度实验。
> 本文组织科学问题、分析顺序和证据；[SAE / influence / one-sample 实施细则](2026-09-07-sae-influence-one-sample-plan.md)
> 提供数据、模型、优化器与实验操作协议。正式实验仍按 Math 总方案审核 Gate M2/M3。

具体实验清单D0–D9、SAE语料与参数、ReasonScore统计、BatchTopK/Temporal对照及IF/one-sample启动条件，
见[实施细则](2026-09-07-sae-influence-one-sample-plan.md)的“执行决策与实验总表”及§10–14。

## 1. 故事的中心与待验证命题

**不同难度的训练样本，在 RL 的不同阶段产生怎样的更新信号，这些更新如何促进或干扰模型对其他题的学习？**

从这个问题出发，依次回答：

1. **现象**：改变训练样本的难度构成，训练速度、熵、长度、学习前沿和跨难度迁移怎样改变？
2. **更新来源**：差异来自有信号的 group 数量、每个有效 group 的更新强度，还是不同样本之间的抵消？
3. **迁移方向**：这些更新促进了哪些难度/解题类型的题，又干扰了哪些题？
4. **内部机制**：迁移方向是否与可解释数学步骤或格式特征的变化有关？
5. **验证**：在每个难度层内干预贡献不同的题，能否重现或改变这些动态？

分析工具各自服务于一层：per-step decomposition 解释更新，SAE 解释候选表征路径，
influence 排列这些更新对目标的贡献，one-sample 和混合训练干预检验预测。
最终不能只交付“发现一个特征，再找到几个激活它的样本”，必须返回**难度 × 训练阶段 × 迁移方向**。

拟检验的总假设是：

> 难度通过当前策略下的奖励区分度、梯度传播方向及其随训练的变化，影响跨题的促进/干扰；
> 这种作用可能涉及不同内部特征，并使有效学习信号的来源随训练阶段迁移。

这是待验证假设。允许发现“主要是信号数量效应”“主要是格式适配”，或“SAE 无法解释主要更新”；
不预设 frontier 必然最优、easy 只学格式、hard 产生新能力。

## 2. 已有实验如何成为故事的第一部分

[EXP-005a 记录](2026-08-31-difficulty-dynamics-attribution-plan.md)显示 seed42 六臂完成；
MATH-500 的 subset−matched 最终差值分别为 easy −0.012、frontier −0.010、hard −0.050。
因此第一部分强调**难度构成改变过程及迁移模式**，而不是把 frontier-only 写成已获胜的数据策略。

| 已有观察（seed42，仍待正式复现） | 下一层必须解释的问题 |
|---|---|
| easy-only 熵、长度、梯度范数下降较快 | 正 reward 饱和导致 group 无信号，还是仍有强信号但迁移方向变化？ |
| frontier-only 在三个 subset 中的 frontier probe 表现较高 | 它提供更多有效 group，还是每单位更新对相关题的促进更强？ |
| hard-only 长度不收敛、熵较高，部分易/前沿 probe 表现较差 | 是奖励稀疏、有效更新抵消，还是对已掌握行为产生了负迁移？ |
| 最终 accuracy 接近但路径不同 | 哪些阶段的正负贡献互相抵消，哪些变化局限于输出格式/置信度？ |

每个 subset 的主比较仍是自己的 natural-size-matched control；三类 subset 之间的直接比较作描述。
unique prompt 数、exposure、更新次数和 token 预算分别报告；只对齐 trainer step 不足以控制它们。
当前旧难度标签沿用已冻结的 EXP-002，不自动重采样/重新分桶。
同时测与实际训练解码配置一致的当前成功率和 group 信号，解释历史标签的局限。

总效应与机制诊断分别处理：subset-vs-matched 测难度构成的总影响；
匹配当前成功率/grad norm 的比较用于诊断“超出这些中间变量还剩多少差异”。
后者可能控制掉难度作用的一部分，不能替代总效应，也不能据此声称难度完全无效。

## 3. 将 per-step decomposition 用于解释难度效应

### 3.1 参考方法与项目扩展的边界

[Learning Dynamics of LLM Finetuning](https://arxiv.org/html/2407.10490v3) 将一步输出 log-probability
变化分解为输出分布项 A、梯度核 K 和 loss 对训练 logits 的梯度 G，研究其逐步累积。
本文借用这一局部分解，重新定义 GRPO 下的 G，并逐阶段测 K；不假定在线 RL 的核始终稳定，
也不直接套用论文的 DPO squeezing 结论。固定已采样轨迹的 teacher-forced actor backward 是局部分析对象。

下面是面向 XRL 的具体记号。固定观察题 q 的某个前缀和下一 token y，训练 prompt i 的 rollout r 的位置 l：

```text
A(q,y) = e_yᵀ − π_qᵀ
K(q; i,r,l) = J_θ z_q · (J_θ z_i,r,l)ᵀ
G(i,r,l) = ∂L_actor / ∂z_i,r,l

Δ log π(y|q-prefix)
  ≈ −η Σ_{i,r,l} A(q,y) K(q; i,r,l) G(i,r,l)   [SGD 一阶基准]
```

训练位置 l 与观察位置不是同一个位置；不能只算 token 对角对应项。
z 为与实际 loss 同温度的 logits，所有轨迹、prefix、mask 和 old log-prob 固定。
系数包含实际 token reduction、microbatch accumulation 与 mask，因而按题/桶聚合能核对总体。

| 分解项 | 在难度主线中的问题 | 需要测量的量 |
|---|---|---|
| G：训练信号 | 这个难度层在当前阶段提供多少、什么方向的更新？ | 混合 reward group 比例、正负 advantage、clip 活跃度、task/KL 梯度 |
| K：跨题传播 | 相同强度的更新会作用于哪些观察题？ | 难度桶→观察题的 signed transfer、归一化对齐、跨阶段稳定性 |
| A：观察题当前分布 | 相同 logit 改变为何在不同题/阶段带来不同概率变化？ | 目标 token logit 改变、normalizer 改变、分布集中度 |

三项的 Frobenius norm 乘积只能作为规模诊断，不能代替带符号的实际乘积：
“G 很大 / K 很大”并不推出有效学习，方向和抵消决定净效果。

### 3.2 GRPO 下什么是有效信号

对未进入 clip 饱和区的 task 项，单个训练位置有：

```text
ρ = π_θ(y_i,r,l | prefix) / π_old(y_i,r,l | prefix)
G_task(i,r,l) = w_i,r,l · Â_i,r · ρ · (π_i,r,l − e_y)
```

w 为训练实现的归一化权重。clip 饱和段相应 task 导数可为零；
实际 XRL 还含 dual-clip 和 ratio 数值截断，因此完整 G 以 `core_algos.compute_policy_loss` 自动微分为准。
KL 和 entropy 的导数单独记账，不能把其信号混进 reward 驱动的结论。

GRPO 的组内标准化使“reward 方差越大，更新越大”不能直接成立。
应将难度信号拆成：**本次曝光有没有信号 × 有信号时的强度 × 对其他题的方向**。
对二元独立成功事件、group size=8，有信号组的理论概率为 `1−p_t^8−(1−p_t)^8`；
实际直接从 group reward 测量，并把理论式只作独立同分布近似。

同时保留两条难度坐标：固定 d₀（原实验 treatment 标签）和当前 p_t/nonzero-group rate（机制变量）。
二者用于说明同一题何时进入/离开有效学习区，不用后者悄悄替换原标签。

### 3.3 对现有 Adam 轨迹先做哪一层

旧 MATH checkpoint 只有 model，且相邻 trainer checkpoint 之间可能有多个 optimizer steps。
因此先从真实权重差做：

```text
Δθ_t = θ_{t+1} − θ_t
Δs_actual(q,t) = s_q(θ_{t+1}) − s_q(θ_t)
Δs_linear(q,t) = ∇s_q(θ_t)ᵀ Δθ_t
ε(q,t) = Δs_actual − Δs_linear
```

这个 checkpoint-interval 分解不需要 Adam state，但也不能恢复区间内各题的精确贡献。
新短程 instrumented 分支再保存每次 optimizer.step 的完整状态，进行逐题/桶归因。
将历史区间粒度与新 optimizer-step 粒度明确分开；一阶误差大时缩短观测步长。

若需要把 Adam 更新作加和账本，在**固定实际本步预条件器、grad clipping 系数、loss 分母**下，
分开当前各桶梯度、历史 momentum 和 weight decay，再检查其和是否重建实际 Δθ。
这个账本把预条件器对其他样本的依赖冻结，属于条件分解，不是删除某题后的真实 Adam 反事实。
删题/加权的真实边际作用用相同初态的有限差分和重训练验证。

## 4. 难度 × 时间 × 迁移：贯穿全文的核心结果

### 4.1 固定观察对象

在独立 discovery/confirmation 题中建立冻结的 response/prefix bank，包含正确解法、典型错误解法、
数学内容相同但答案格式不同的解答、同数学操作但表面题材不同的题。
每题提前固定，不能每个 checkpoint 改用其当时生成的“正确回答”作为可微 target。

同时报告：固定答案的 sequence log-prob（含 EOS）、每 token 平均 log-prob、关键步骤 token 分数、
固定正误解答分数差，以及独立自由生成的成功率/熵/长度。
有限 response bank 的 log-prob 变化不等于所有正确解法的总概率变化；自由生成检验实际泛化。

对同一前缀的目标 token，额外使用精确恒等式：

```text
Δ log π_y = Δ z_y − Δ logsumexp(z)
```

它区分目标 logit 被推动和其他 token 竞争的作用。
同前缀的正误 token margin 会消掉 normalizer，因此不能只测 margin 后宣称检验了 A。

### 4.2 核心矩阵

令 i 表示一题的一次完整 GRPO group，s_q 为固定观察分数，定义局部贡献：

```text
I_t(i→q) = ∇s_q(θ_t)ᵀ Δθ_i,t
T_t(b→c) = mean_{q∈probe_c} Σ_{i∈batch_t, d₀(i)=b} I_t(i→q)
```

Δθ_i,t 必须注明是 SGD surrogate、固定预条件器账本还是单题真实更新，三种估计不混加。
主图横轴时间，行是训练难度桶 b，列是 probe 难度或数学操作 c，颜色表示净促进/干扰。

每格保留：实际 exposure 加权总贡献、每 exposure 平均、每有效 group 平均、token 预算标准化值。
再报告正贡献总量、负贡献总量和 `|ΣI|/(Σ|I|+ε)` 的抵消指标。
这些量可以区分“hard 少有信号”和“hard 有强信号但方向抵消”，而单个 grad norm 不能。
norm 匹配的对照解释方向效应，不替代未归一化的总贡献。

关键检验是：正向跨题贡献是否随训练从 easy 向 frontier/hard 迁移，在哪些目标题上迁移，
以及这一变化是否先于/伴随 probe 学习前沿。若只看到部分迁移或完全没有迁移，同样记录。
累计贡献 `Σ_t T_t` 对比实际累计 Δs，保留线性化误差、momentum 和未分配项；
沿实际轨迹的加和账本不是“删掉某题，最终模型就会改变相同数值”的长期因果效应。

### 4.3 成本可控的实现

先在六臂已有 checkpoint 上测 64 个固定观察题的逐区间 Δs，按题/难度分层抽样并冻结；
不是先训练 SAE。阶段比较用预先固定的早/中/晚窗口，再在 discovery 有变化的区间补密集测量。
跨 seed 使用同一窗口规则，不能按每个 seed 的最佳结果重新选点。

新短程分支在早/中/晚共同可比权重处采集完整更新，先做 5 个难度桶与少数 s_q 的 contraction。
利用 VJP/JVP 或梯度内积计算 A K G 所需的乘积，不显式存储 V×V×token² 的完整核。
桶贡献只有在梯度归一化权重一致时才应加和；验证总和对实际更新/输出差的解释程度。
逐题精排只在出现稳定促进/干扰的窗口执行。方法校准用相同 buffer，泛化验证另用 fresh groups。

## 5. SAE 接在“哪种更新产生哪种迁移”之后

从 T_t 中选稳定差异，例如 frontier 对相关数学操作的促进、hard 对易题的干扰，
再使用同一批观察文本、同一 checkpoint 窗口训练共享 SAE 和查找特征。
这样 feature 解释的是已经测到的输出动态，而不是与主结果无关的高激活列表。

对某一层冻结 SAE：`h = D a + r`，r 是逐输入的重构残差。
对固定观察文本在相邻 checkpoint 的真实差值，有 `Δh = DΔa + Δr`。
在**固定旧下游网络**的条件下：

```text
Δs_via_hidden ≈ Σ_{position,f} (∂s/∂h_position · d_f) Δa_position,f
               + Σ_position (∂s/∂h_position)ᵀ Δr_position
```

本式中的 readout sensitivity B=`∂s/∂h · d_f` 由目标输出的真实梯度定义，J-Lens 仅辅助命名。
不能用 mean feature activation 的变化替代逐位置加权和；也不能把整个输出变化都归到 SAE 上。

为显式测下游权重变化，记 U_t 为边界层之前的计算、D_t 为之后的计算（与 decoder 矩阵 D 区分）：

```text
h_t = U_t(fixed_text)
hidden_effect = s(D_t, h_{t+1}) − s(D_t, h_t)
downstream_effect = s(D_{t+1}, h_{t+1}) − s(D_t, h_{t+1})
Δs_actual = hidden_effect + downstream_effect
```

这是指定顺序的 hybrid-forward 分解；完整边界序列、mask/position 配置一致，不混用 KV cache。
可反转新旧顺序作敏感性检查；分量不是唯一的因果路径。只对 hidden_effect 再做 SAE 一阶分解，
明确报告选中 features、其余 features、重构残差、下游权重变化和线性化误差。
不同层的分解分别展示，不能把三层贡献简单相加而重复计数。

最后把同一个更新源连接过来：

```text
I_t(i→feature f on q) = ∇_θ a_f(q)ᵀ Δθ_i,t
estimated feature contribution to output
  = Σ_{position,f∈selected} B_q,position,f · I_t(i→a_q,position,f)
```

因此 influence 是 per-step 分解换成 feature target 后的读数：
同一个更新可以同时计算对输出的 I 和对特征的 I，再检查哪些 feature 路径与输出动态相符。
SAE 重构、阈值、独立确认与功能干预遵守实施细则；无法覆盖的贡献保留为残差。

## 6. one-sample 围绕难度设计，而非只跑一个全局 top prompt

### 6.1 先校准，再验证难度故事

先用一个窗口、一个 feature 做实施细则中的一步预测校准。
随后主实验按 **训练题原始难度 × 层内 influence × 剂量** 组织：

| 难度层 | 层内正向候选 | 层内负向候选 | 同难度随机 | grad-norm 匹配、低 influence |
|---|---|---|---|---|
| easy | P_easy | N_easy（若存在） | R_easy | C_easy |
| frontier | P_frontier | N_frontier（若存在） | R_frontier | C_frontier |
| hard | P_hard | N_hard（若存在） | R_hard | C_hard |

所有条件固定同一观察 target、feature 和起始 θ*；frontier-easy/frontier-hard 子标签保留。
评分以训练池内题目为单位，排除 probe。没有可信的负例就记录缺失，不换目标制造负例。
层内匹配当前成功率、长度、主题/norm 用于分离方向效应，另保留未条件化的难度层总贡献。
跨难度没有共同支持的当前成功率区间时，不作强行匹配后的因果比较。

最小主线 smoke：3 难度 ×（positive、norm-matched）×1 题×1 seed，共 6 条独立分支，先到 4 步。
它只核对机制可测；不能用各层挑出的极端 top 题估计整个难度层的平均作用。
正式加入随机/负向对照，每格至少 3 道独立题×3 rollout seeds；满矩阵共 108 分支/feature/anchor。
算力先集中在一个最有解释力的窗口，跨阶段复现再选择第二个共同起点。

### 6.2 依次执行的准确含义

```text
共同 θ* → easy 正向题：     0 → 1 → 4 → 16 → 64
重载 θ* → easy 控制题：     0 → 1 → 4 → 16 → 64
重载 θ* → frontier 正向题： 0 → 1 → 4 → 16 → 64
重载 θ* → frontier 控制题： 0 → 1 → 4 → 16 → 64
重载 θ* → hard 正向题：     0 → 1 → 4 → 16 → 64
重载 θ* → hard 控制题：     0 → 1 → 4 → 16 → 64
```

这是串行执行的独立分支。只有同一道题的不同 dose 连续训练。
每次更新只输入这一道 prompt，重新生成 8 条 completion，按完整 group 算 GRPO。
全对/全错组照实计为曝光，记录 task 无信号；不反复抽到成功才计步。
optimizer/reference、真实 step 计数、学习率和早停的操作见实施细则。

每条分支测量同一组 `Δs → Δa → 自由生成行为`，比较预测与观测方向和剂量曲线。
首要检验是**在相同难度内，influence 能否区分有效推动/干扰的样本**；
再比较不同难度的信号稀疏度、作用方向和随起点的变化，解释难度平均差异中的异质性。

### 6.3 回到混合训练，闭合因果证据

在保持 natural 背景和难度槽位构成的条件下，把某难度桶的候选替换为该桶匹配控制，
检验移除正向/负向题能否改变 T_t、feature 和行为；这是“同难度内样本机制”的验证。
另用既有 subset-vs-matched/混合配比实验检验难度构成总效应，两者回答不同问题。
对产生稳定收益的样本干预增加 target feature ablation 的 2×2 对照；
若消融降低该收益而匹配 feature 消融没有同等作用，支持 feature 参与机制。

## 7. 最终报告/论文的六张主图

| 图 | 讲述内容 | 与前一图的逻辑关系 |
|---|---|---|
| 1 | 各难度臂的 reward、熵、长度、学习前沿和迁移 | 确立需要解释的动态差异，复用 EXP-004/005 |
| 2 | 难度×时间的有信号 group 比例、有效更新强度与抵消 | 区分“没有学到信号”和“有信号但无净收益” |
| 3 | T_t 难度→目标题的 signed transfer，加和预测对实际 Δs | 说明这些信号把模型往哪里推动，并校准分解可信度 |
| 4 | 差异窗口的 SAE feature 路径及未解释部分 | 将迁移差异连接到内部表征，保留误差/残差 |
| 5 | 难度×层内 influence 的 one-sample 剂量曲线 | 用独立更新检验样本级预测 |
| 6 | 混合训练中的层内替换×feature 消融，跨 seed 复现 | 将放大实验返回真实训练并检验机制关联 |

## 8. 当前先做什么

1. 冻结观察题/response bank 和难度对照，不修改原标签；核对可用 seeds 与 checkpoint。
2. 利用已有权重做相邻区间的真实 Δs、目标 logit/normalizer 分解及线性化校准。
3. 对有解释力的早/中/晚窗口补完整状态的短程更新，建立难度→probe 的贡献矩阵。
4. 从矩阵里选一个稳定促进/干扰现象，再做共享中层 SAE 与 feature 路径核对。
5. 分难度精排样本，先六分支 one-sample smoke，后剂量/随机对照/多题/多 seed 和混合训练。

每一步若没有支持下一层的稳定证据，就先修正这一层的解释。
最终贡献应是对**难度如何影响 RL 动态**的可验证解释；数据筛选或 curriculum 改善可作为最后的应用，
由观察到的动态决定，不能在分析开始前预设某一固定难度配比最好。
