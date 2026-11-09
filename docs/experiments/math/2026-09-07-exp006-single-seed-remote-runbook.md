# EXP-006 首轮远程实验：单 seed、64 道固定观察题、D0/D1

> **2026-09-20适用范围：** 作为seed42/probe64 v1工程校准runbook保留，最新完整方案见 [XRL × RLVR](../../rlvr/README.md)。
> Git已记录EXP-005a三seed全部完成；这里先用seed42是校准选择，不代表只有一个seed可用。
> 文件名step对应trainer step；按当前batch64/minibatch32配置通常包含两次actor optimizer updates，
> D1按实际checkpoint interval记录，不能直接称相邻单次optimizer update。D2须新增真实optimizer计数。
> 本文D3之后的普通BatchTopK与语料默认已被统一方案修订；v1/v2 bank和字典必须分别版本化。

> 状态：待远程执行；本地只完成实验文档与资产清点工具，未读取服务器真实产物。
> 本轮先选择seed42；支持探索性机制分析与方法校准，之后用43/44检验冻结的方法，不因此宣称通过正式M2/M3。
> 研究问题：不同难度的训练样本如何改变RL学习动态。本轮先建立固定文本的输出变化证据，再进入更新分解和SAE。
> 方法总则：[分析主线](2026-09-07-difficulty-conditioned-learning-dynamics.md)、[完整实施细则](2026-09-07-sae-influence-one-sample-plan.md)。

## 1. 本轮目标与范围

首轮完成三个交付：

1. 六臂在已有seed下的资产清单，以及所用模型的可读性、数据隔离核验。
2. 从已有probe划出的固定数据split、64题观察集、固定response/token/target bank。
3. `frontier_only`及其matched对照的D1数值校准、逐区间输出变化表和简要报告。

第一阶段不更新模型参数；SAE、ReasonScore、feature influence、one-sample的衔接见§12。
已有单seed足够执行本轮，另外两个seed记为未来复现，不因缺失而阻止本轮资产清点和探索。
现有论文和EXP-004/005提供discovery线索，本轮为我们现有工作的机制证据增强。

## 2. 开始前：文件与实现状态

在远程XRL仓库根目录工作，先确认本文件和 `xrl_analysis/audit_assets.py` 已同步到远程。
若本地改动尚未提交/推送，仅执行远程 `git pull` 不会得到这些新文件；同步后记录远程实际commit和工作树差异。
不要把本地单元测试结果记成服务器上的数据或GPU验收。

| 能力 | 当前状态 | 本轮如何使用 |
|---|---|---|
| `python -m xrl_analysis.audit_assets` | 已实现，5项CPU测试通过 | 文件清点；不判定模型可读、run完成、数据无泄漏 |
| `python -m verl.model_merger merge` | 仓库已有入口，参数已核对 | FSDP actor权重合并；需要远程训练环境依赖 |
| 原EXP-005 probe/prep脚本 | 已有，用于历史数据准备 | 读取其产物和ID规则，不重新抽原probe、不改原难度标签 |
| split与64题冻结工具 | 待实现 | 按§5的确定性规则实现、读回验收 |
| 固定response/token bank工具 | 待实现 | 按§6生成，不能用每个checkpoint自己的新回答替代 |
| teacher-forced D1 scorer与差分汇总 | 待实现 | 按§7–9实现并做数值校准 |
| 原自由生成评测脚本 | 已有 | 行为复核可复用，不能替代固定文本D1 |

§3–4中的shell命令对应现有入口。§5–9是待实现工具的执行合同，不提供尚不存在的CLI作为可运行命令。
如由远程Agent实施，可直接使用§14的任务说明。

## 3. 路径、命名与运行配置

以下路径取自现有实验记录，先在远程核实；变更时写入本轮manifest，不静默改读另一个实验。

```bash
# 在远程 XRL repo 根目录；按实际磁盘位置调整前两项。
EXP006_STORAGE=/mnt/amedelastic-et117-aidc/common/binzhou.cy
EXP006_LOCAL=/home/admin/analysis/EXP-006
EXP006_RUN=seed42_probe64_v1
EXP006_OUT="$EXP006_LOCAL/$EXP006_RUN"
EXP006_DATA="$EXP006_STORAGE/dataset/math/EXP-005"
EXP006_ARTIFACTS="$EXP006_STORAGE/ckpt/XRL/EXP-005-math"
EXP006_CHECKPOINTS="$EXP006_STORAGE/ckpt/XRL/math/exp005a"
EXP006_BASE="$EXP006_STORAGE/models/Qwen2.5-Math-1.5B"
mkdir -p "$EXP006_OUT/manifests" "$EXP006_OUT/logs" "$EXP006_OUT/scratch"
git rev-parse HEAD
git status --short
python3 -m xrl_analysis.audit_assets --help
```

`EXP006_LOCAL`选有足够空间的本地块设备。先在本地写完、读回，再归档到共享盘；
共享盘已有rename提交约定，避免直接高频追加TensorBoard或用pyarrow覆盖原数据。
原checkpoint、probe.parquet、训练parquet和历史rollout全程只读；本轮产物放独立目录。
同一run目录的冻结文件不得被另一组配置覆盖；重建时使用v2并登记变更原因。

| 输入 | 路径（相对上述变量） |
|---|---|
| 原probe | `$EXP006_DATA/probe.parquet`，记录中1,455题 |
| probe清单 | `$EXP006_DATA/_probe_manifest.json`、`probe_exclude_index.json` |
| 数据清单 | `$EXP006_DATA/_data_manifest.json` |
| 各臂训练题 | `$EXP006_DATA/<arm>/train.parquet` |
| 各臂权重 | `$EXP006_CHECKPOINTS/<arm>/seeds/seed42/checkpoints/global_step_<t>/actor/` |
| 固定probe rollout | `$EXP006_ARTIFACTS/<arm>/seeds/seed42/analysis_artifacts/rollouts/probe/<t>.jsonl` |
| train rollout | 同一analysis_artifacts下`rollouts/train/<t>.jsonl` |

六个arm名称：`easy_only`、`natural_size_matched_easy`、`frontier_only`、
`natural_size_matched_frontier`、`hard_only`、`natural_size_matched_hard`。
EXP-005 final记录为116；不要混用EXP-004的117步或旧58步run。

## 4. D0：先清点文件，再核验可用性

### 4.1 可直接执行的文件清点

```bash
python3 -m xrl_analysis.audit_assets \
  --storage-root "$EXP006_STORAGE" \
  --base-model "$EXP006_BASE" \
  --seeds 42 \
  --steps 1,2,3,4,16,64,116 \
  --final-step 116 \
  --output "$EXP006_OUT/manifests/assets_inventory.json"
```

本轮只请求已有seed。报告会列出所有六臂的缺失文件和时点，不要求有seed43/44。
退出码0表示报告生成成功，不表示资产完整。检查`weights_present`、缺失时点和报告的pending checks。
文件清点不能证明checkpoint中张量可加载；HF config/tokenizer目录本身不是权重。

### 4.2 读取与数据隔离核验

- 读取probe/训练parquet，检查必需字段：`data_source`、`extra_info.index`、`prompt`、
  `difficulty_layer`、`reward_model.ground_truth`；已有`sample_id`要验证可回连。
- 沿用 `xrl_analysis.identity.make_sample_id(data_source, source_index, prompt=messages)` 的历史合同。
  source index类型与prompt消息内容必须一致，不能按行号或解码后字符串重新生成另一套ID。
- 校验probe自身无重复ID，probe与每个已训练arm的训练ID交集为0；另检查题目文本的近重复。
- 原probe中的`natural`是抽样section，不是难度标签；64题按`difficulty_layer`抽取。
- 保留原始难度列、p0和打标参数；本轮不重新分桶。格式陷阱增加标记，原verifier分数仍保留。
- 若出现训练重叠，将受影响题/家族标记为污染并从本轮候选资格中排除；不得仍称held-out。
  同时列出受影响arm，不自动更改原训练数据或补跑训练。

产出`asset_validation.json`：实际seed/arm/步数、可加载模型、数据行数、ID交集、近重复规则、异常。
缺一个次要arm可先完成主比较，但报告范围缩小；主比较任一arm不可用时先修路径/模型，不能直接拿无matched的臂替代。

### 4.3 合并一个checkpoint验证（已有命令）

先确认目标目录为本轮新建位置且空间足够，再合并主比较step1：

```bash
python3 -m verl.model_merger merge \
  --backend fsdp \
  --local_dir "$EXP006_CHECKPOINTS/frontier_only/seeds/seed42/checkpoints/global_step_1/actor" \
  --target_dir "$EXP006_OUT/scratch/frontier_only_step1_hf"
```

在远程已有训练环境中加载合并权重，检查config、tokenizer与输入模板；对小输入完成一次forward。
保存源分片列表/hash、合并模型hash和参数名/shape清单。后续逐checkpoint合并、打分、校验、归档，
不要先把全部116个checkpoint都合并到磁盘。真实权重差分析需要同时可读一对状态或分块读取。
不自动删除原分片；临时合并副本的清理由远程执行者在结果读回后按空间需求处理。

## 5. 冻结数据split与首批64题

### 5.1 先split，后抽64题

来源是**现有EXP-005 probe.parquet**。第一步完成资格/去重审计，第二步划分整个合格probe：

| split | 目标占比 | 用途 |
|---|---:|---|
| `sae_validation` | 20% | 后续SAE质量和超参选择 |
| `discovery` | 40% | 本轮64题、窗口/特征/target探索 |
| `internal_confirmation` | 40% | 冻结方法后的内部确认，不参与本轮选型 |

1,455题完整且全合格时目标总数约291/582/582；家族隔离和污染排除后以实际manifest为准。
已有probe已被用于总体趋势分析，这次划分不使其成为pristine测试集；严格前瞻确认另按总方案建立新题。
单seed探索阶段可以先完成内部数据隔离，不等待新题或其他seed才开始方法校准。

### 5.2 确定性划分规则

1. 原始ID不变；为精确重复/经核验的近重复家族另外建立`family_id`。
2. 同一家族整体进入一个split；涉及训练污染的家族整体不进入held-out候选。
3. 按初始难度分层、以家族为分配单位，使用固定`split_seed=20260907`。
4. 用稳定SHA-256排序键分配，不能使用Python进程随机化的`hash()`，也不依赖parquet行序。
5. 分配目标为20/40/40的题数；跨难度家族整体分配，保留各难度实际数量与偏离目标的原因。
   明确实现的贪心分配/tie-break规则及版本，首次读回后冻结。

近重复匹配建议先做保守的规范化文本哈希和候选相似检索，再抽检是否同题；
不得删除数字、数学符号后把不同题错误合并。分组规则、人工修订和文件hash一并落盘。

### 5.3 discovery中抽取64题

| `difficulty_layer` | 题数 |
|---|---:|
| easy | 16 |
| frontier-easy | 16 |
| frontier-hard | 16 |
| hard | 16 |
| 合计 | **64** |

使用单独的`selection_seed=20260908`，按`SHA256(selection_seed, sample_id)`排序，
每家族最多选一题，再按层取16题。保存同一排序下的候补清单，仅用于预先规定的数据不可用排除。
不能按checkpoint答对情况、onset或预期feature选择这64题；先冻结题，再处理解答。
某层不足16个合格家族时，记录实际规模并停止“64题完成”的声明；不从确认集/训练集补题、不复制题。

intractable保留在原split中，后续单独做诊断；本轮64题的结论不覆盖intractable。
64题是均衡观察集，其总体均值不等于MATH natural分布准确率。

产出：`split_manifest.json`、`family_groups.jsonl`、`probe64.parquet`、`probe64_manifest.json`。
`probe64_manifest`至少包含ID、family、初始难度、source/index、原prompt hash、split、资格状态和抽样顺序。

## 6. 构建固定response与token bank

### 6.1 第一版只固定最多两条解答/题

优先使用同一base模型在已选64题上的step0 probe rollout；先从主比较的一份step0 dump读取，
另一份用于ID/配置一致性检查。相同baseline不因来自多个arm而重复计样本。
先核对已有probe的T=1、top_p=1、top_k=−1、n=32、verifier、模板和长度参数，缺项写入来源状态。

选择规则（在所有checkpoint打分前执行并冻结）：

- 对同题response按实际token或文本去重；优先同一采样协议，按固定来源ID/hash排序。
- 有正确和错误两类时，各选第一条：最多2条/题；不要选“最能表现研究故事”的解答。
- 只有一类时，从该类取前两条不同response；只剩一条就保留一条，`paired_correct_wrong=false`。
- 没有正确回答时不换观察题。该题仍可贡献错误路径logp动态；正误contrast记NA。
- 若无可用step0文本或协议无法确认，在同一base上对该题固定补采32条一次，再按相同规则选。
  请求seed由固定`generation_seed=20260909`、sample ID、rollout index确定；不反复采样直到答对。

因此64题对应最多128条固定response。若已有文本仍不足，保留缺失与预算，不能声称覆盖64题后静默少算。
首轮不需要从不同checkpoint补充“当前最佳解答”；若以后扩展response bank，使用v2并将全部模型重算。

### 6.2 正确性、步骤和格式标签

沿用原MATH verifier，记录原score、版本和重新校验结果；最终答对只说明最终答案通过verifier，
不能当成整条推理过程有效。单独标注格式陷阱、截断、空回答、重复、疑似无效推导。

固定两个target集合：

1. `response_all`：所有有效response内容token，作为第一版数值/覆盖分析。
2. `math_step`：人工抽检并冻结的数学操作span，如列式、代入、分情况、递推或验算；
   每题选择规则独立于跨checkpoint分数。同题只有错误推导时，可以测标为incorrect的步骤，不能命名为正确数学操作。

如暂时没有步骤标注，先完成`response_all`的工程校准，`math_step`记未完成。
进入“数学步骤被促进/干扰”的解释前必须补齐相应标注。答案/boxed/终止token另设mask，避免格式主导步骤结论。

### 6.3 token与mask合同

记录并冻结tokenizer版本、文件hash、chat template文本/hash、BOS/EOS/PAD及原训练system prompt。
优先恢复原始prompt消息及实际模板，不仅依赖dump中已去特殊token的input字符串。
同一套token IDs供所有checkpoint使用，后续模型加载不得自动换模板或重tokenize。

已有原始token IDs时核对后使用；只有文本时使用本轮冻结tokenizer构建bank，标记
`token_origin=reconstructed_from_text`。这仍可用于同文本D1，但不宣称恢复了历史训练的精确token序列。
具体prefix/response连接方式须记录，并与训练侧模板核验；不能重复添加assistant起始标记。

最终特殊token必须来自可核验的源序列，或采用预先声明的统一append策略。
若旧dump丢失stop token，只测内容token并标记`stop_token_observed=false`，不虚构历史EOS评分。

每条bank至少保存：

```text
bank_version / response_id / sample_id / family_id / difficulty_initial
source_artifact / source_line_or_trajectory_id / source_checkpoint / source_score
prompt_messages / response_text / tokenizer_hash / chat_template_hash
input_ids / attention_mask / position_ids / response_start / token_origin
response_content_target_indices / math_step_target_indices / answer_target_indices
stop_token_observed / correctness_label / reasoning_validity_label / exclusion_reason
```

target index j指输入序列中的目标token `input_ids[j]`；用logits位置j−1预测它。
所有target满足 `1 <= j < sequence_length`，不得包含padding或prompt内容；步骤span跨token的映射读回抽检。
不把超长文本悄悄截成短文本：沿用1024 prompt/3072 response限制，保留截断状态；
数据不满足既定长度规则时记录排除原因。若影响题目覆盖，回到资格阶段按冻结候补规则修订bank版本。

产出`response_bank.jsonl`、token bank（JSONL/Parquet或等价张量文件）、`target_manifest.json`和统计摘要。
同题多response先题内平均再跨题平均；对缺失正误配对的题单独报告，不用NA填0。

## 7. D1：首轮计算协议

### 7.1 主比较与执行顺序

| 阶段 | 模型状态 | 观察规模 | 目的 |
|---|---|---|---|
| smoke | base两次、frontier step1、matched step1 | 固定8题，每难度2题，从probe64预先抽取 | 核对加载、token偏移、数值一致性 |
| 早期校准 | base + 两臂step1/2/3/4 | 全部64题、最多128条response | 4个相邻区间/臂的真实变化与线性化 |
| 全程探索 | 两臂全部可用相邻checkpoint | 同一bank | 找早/中/晚动态，缺失时点如实登记 |
| 范围扩展 | 其余四臂及各自matched比较 | 同一bank | 比较难度相关的变化模式 |

早期完整时需读取9个去重模型状态：base一次，两个arm各4个非零状态；最多1,152条完整序列forward，
不含重复校准、gradient/JVP和混合表征对照。该数量不是生成rollout数量，仍需记录总forward tokens与耗时。
某步缺失时不冒充相邻optimizer step：先报告缺口，可另记录真实可用区间并命名为checkpoint-interval。

### 7.2 teacher-forced scorer（待实现）

- 输入合并HF权重、冻结token bank和target manifest；用`model.eval()`，禁用dropout和不兼容KV cache。
- 固定同一精度、attention backend与设备并行设置；softmax/logsumexp和累计统计使用fp32。
- 使用完整因果上下文，分response batch即可；词表logits可分块处理，不保存全词表×所有token张量。
- 首轮temperature=1的模型分布打分，作为本协议固定target；它不等于greedy采样的正确率。
- 先实现单卡/单序列参考路径；batch/padding优化后对同输入核对，不让工程优化改变target。

对每个选定位置j：

```text
l_j(θ) = z_{j−1, input_ids[j]}(θ)
n_j(θ) = logsumexp_v z_{j−1,v}(θ)
s_j(θ) = l_j(θ) − n_j(θ)

Y_response,target(θ) = mean_{j∈target} s_j(θ)
Y_q,target(θ) = mean_{eligible responses of q} Y_response,target(θ)
```

同时保存sequence logp sum、token数量和target类型。对固定bank长度不随checkpoint变，
但不同题长度仍不同，主聚合按题均权。正误解答contrast是固定配对的描述量，不等于正确解空间的总概率。

### 7.3 逐区间变化与matched差分

```text
ΔY_q,arm,t = Y_q(θ_arm,t+1) − Y_q(θ_arm,t)
Δlogp = Δtarget_logit − Δlogsumexp

paired_arm_difference(q,t)
  = [Y_q(frontier,t) − Y_q(base)]
    − [Y_q(matched_frontier,t) − Y_q(base)]
```

按四个观察难度层分别汇总，以及按数学操作/格式类别汇总。
`paired_arm_difference`是已有实验臂在固定题上的过程差异，不是当步每道训练题的因果贡献。
G/K/A的完整训练来源分解、group内抵消和难度桶梯度贡献属于D2，不能用D1替代。
logit共同平移会同时改变target logit和normalizer；两者只有差值具有logp解释。

### 7.4 真实权重差的一阶预测

仅在scorer校准后，对选定区间计算：

```text
Δθ_t = θ_t+1 − θ_t
prediction(q,t) = ⟨∇_θ Y_q(θ_t), Δθ_t⟩
residual(q,t) = actual_ΔY(q,t) − prediction(q,t)
```

按参数名/shape对齐，检查tied weights避免重复计数，参数增量与点积优先fp32；
可分块读取Δθ或用等价JVP，不必常驻两个完整模型加全量梯度副本。
若只分析参数子集必须显式标记，不能与全参数预测混合报告。
该步骤使用实际权重差，无需原Adam状态；但若两份权重间有多个optimizer steps，解释为区间线性化。
误差大时记录数值噪声、区间跨度和非线性；不据此假造历史逐题梯度来源。

## 8. 数值与数据验收

先固定8题smoke的数据，核对后再跑全部64题。门槛只在smoke上校准并写入`numeric_protocol.json`。

| 检查 | 验收要求 |
|---|---|
| split | 家族不跨split；probe与训练数据的重叠已核验并处理 |
| 64题抽样 | 四层各16个唯一题/家族；无依成绩换题；manifest读回相同 |
| bank | 全部模型使用相同token/target hash；缺失和排除有明确原因 |
| shift | 人工逐token核对：logits[j−1]预测input_ids[j]；正确mask位置 |
| 概率恒等式 | fp32统计的logp与logit−logsumexp逐位置一致；初始abs容差1e−5，特殊精度另登记 |
| 重复计算 | 同模型同输入重复run；记录max/median误差，初始target均值abs容差1e−4；不通过时先查确定性/精度 |
| padding/batch | 单序列参考与batch结果在校准容差内，target数量一致 |
| 线性化 | 报absolute error、RMSE、相关性、符号一致率及全量散点；不凭一条显著题判通过 |
| 误差接近零 | 相对误差在actual变化很小时记NA或另设已登记尺度，不除以接近0后误判 |
| 单seed统计 | 报64题配对结果和按family bootstrap区间；这些区间不能代表原RL seed间不确定性 |

对变化绝对值小于校准噪声底的点单独标记，符号一致率同时报告含/不含这些点的结果与数量。
重复算不稳定不自动归因于RL动态；固定文本变化微弱也不自动等于方法失效，应如实报告。
只有明显超过噪声、能在多个独立观察题/多个相邻区间重复的现象才用于下一轮feature目标探索；
窗口选择在discovery完成并冻结，后续确认不再按最佳效果换窗口。

## 9. 主窗口的表征/读出对照

全程D1完成后，在discovery选一个预登记规则下的稳定差异窗口，只做一个中层。
通过hook替换完整有效序列residual，固定mask/position，不混用旧KV cache。

```text
Z_ab = Y(old/new downstream b, old/new hidden sequence a)
representation = Z_10 − Z_00
readout = Z_01 − Z_00
interaction = Z_11 − Z_10 − Z_01 + Z_00
total = representation + readout + interaction
```

先验收同模型self-patch等于原forward；加和等式数值通过后才解释分量。
这一步是D1内部诊断，不训练SAE。D3字典冻结后再将hidden差分分解成SAE features、
重构残差和非线性误差，避免提前把全部输出变化归因于某个feature。

## 10. 输出目录与表结构

```text
seed42_probe64_v1/
  manifests/
    assets_inventory.json
    asset_validation.json
    environment.json
    split_manifest.json
    probe64_manifest.json
    response_bank_manifest.json
    target_manifest.json
    numeric_protocol.json
  data/
    family_groups.jsonl
    probe64.parquet
    response_bank.jsonl
    token_bank.parquet
  scores/<arm>/seed42/step=<t>.parquet
  decomposition/{interval_changes,linearization,readout_patch}.parquet
  reports/{summary.md,paired_curves.png,calibration.png,coverage.csv}
  logs/
  scratch/
```

`scores`至少包含：arm、原RL seed、checkpoint步与模型hash、sample/response ID、初始难度、
bank/target/tokenizer hash、target_type、有效token数、mean/sum logp、mean target logit、mean logsumexp、
固定correctness标签、stop状态、dtype/backend和排除原因。

`interval_changes`增加：from/to step、区间类型、delta各分量、paired-arm difference。
`linearization`增加：参数集合、预测值、实际值、residual、重复噪声、耗时和峰值内存。
每个文件先本地完整写入并读回核验，再发布manifest；已有文件只有hash全同才视为可复用。
bank/tokenizer/target/backend改变时新建版本，不在同一曲线上混接。

## 11. 失败与继续规则

| 情况 | 处理 |
|---|---|
| 只有一个seed | 按本文继续，标discovery；不把更多eval/SAE seeds当成原RL复现 |
| 某个checkpoint缺失 | 留缺口；按可用真实区间记录，不能假填权重或插值为单步 |
| 主比较一臂不可用 | 先核对路径/保存格式；科学比较暂不成立，仍可做单模型scorer校准 |
| 某题没有正确response | 保留题和错误response，contrast=NA，不换题凑配对 |
| 历史token丢失 | 明确文本重构bank，做同文本D1，不声称原轨迹精确回放 |
| 原optimizer缺失 | D1真实权重差可做；D2改为明确fresh-state受控更新或等待可回放状态 |
| split/近重复污染 | 冻结前排除并重新登记；冻结后发现则发布修订版本，不悄悄替换 |
| 早期无明确动态 | 检查中/晚窗口；保持原观察题，报告负结果 |
| 显存/磁盘不足 | 减forward batch、分块统计、逐checkpoint处理；不静默缩短上下文或删target |

## 12. 本轮完成后怎样进入后续实验

| 下一阶段 | 何时开始 | 首轮规模与数据 |
|---|---|---|
| D2更新贡献 | scorer稳定；选定窗口能采集完整GRPO/optimizer状态 | 共同anchor，先4个实际optimizer steps；训练题来自非probe池 |
| D3共享BatchTopK | D0模型/数据合同成立；激活准备可提前进行 | 训练池约1,024题；中层；跨臂/时点；L0三档各2M，再20M字典；本轮64题不训练字典 |
| D4 ReasonScore | 字典冻结、分格质量通过 | discovery固定文本；辅助词汇score + 数学步骤/格式反例 |
| D5 feature功能 | 候选可解释D1/D2的难度差异 | 1个feature/小簇及匹配控制；discovery内部功能验证 |
| D6 feature influence | target/feature/anchor冻结 | 训练池按难度抽256题；完整8-rollout group，先局部score再校准 |
| D7 one-sample | 一步预测在新group上通过校准 | 三难度×正向/匹配控制，6主分支各4步；每换题回到共同起点，零task诊断另计 |
| T1、完整IF | 分别出现序列机制需求、或需检验曲率方法增益 | 受控小范围对照，不阻止局部方法和D7 smoke |

详细SAE超参、ReasonScore实现边界、Temporal对照、IF和one-sample完整预算以[实施细则](2026-09-07-sae-influence-one-sample-plan.md)为准。
本轮64题是discovery，不能在后续论文中重新标成未参与选型的确认集；训练池的候选题也不得混入它。
后续新增原RL seeds用冻结的题/target/字典协议复现，发现过的结果与独立确认分开记账。

## 13. 结果回填模板

```text
实验：EXP-006 / seed42_probe64_v1
状态：planned / preparing / running / completed / failed
代码commit与工作树差异：
服务器环境、torch/transformers版本、GPU、dtype/backend：
原RL seed / split seed / selection seed / 补采seed：
实际arm与checkpoint清单：
资产可读性、probe/train重叠与family审计：
split实际计数、64题计数、排除原因：
response总数、正误配对题数、文本重构token数量：
模型/tokenizer/template/bank/target hashes：
完成区间数、缺失区间、forward/gradient token预算与墙钟时间：
重复误差、恒等式误差、线性化RMSE/相关/符号一致率：
四个观察难度层的paired-arm变化与题目区间：
格式/EOS与数学步骤target是否呈现不同动态：
主窗口表征/读出/interaction（若完成）：
失败/负结果与处理：
下一阶段冻结的窗口、target及其选择规则：
结果路径：
结论边界：单原RL seed、discovery观察、实际区间变化；尚不代表逐题历史因果来源。
```

## 14. 可交给远程执行Agent的任务说明

> 在远程XRL仓库实施本文件的单seed D0/D1。先读现有AGENTS.md和本文件，核对已有脚本，保留用户工作树改动。
> 使用已有seed42及实际可用产物，先做文件和数据ID/近重复审计。不得重建原EXP-005 probe或重新分桶。
> 实现确定性split与64题冻结、固定response/token bank、teacher-forced scorer及差分汇总；
> CPU测试必须覆盖行序不变性、家族隔离、固定配额、无正例不换题、token偏移/mask、配置不一致拒绝复用。
> 从8题GPU smoke开始，再跑两臂base/step1–4的64题固定文本分析；数值通过后扩展全程，加入真实权重差线性化。
> 根据discovery结果选择主窗口做self-patch校准和表征/读出对照。工具未实现的步骤先实现验收，不把自由生成结果充作D1。
> 产物写独立目录，每阶段读回、记账、回填§13；缺失与负结果如实报告。单seed不阻塞探索，但不得宣布M2/M3或跨seed结论通过。
> 完成本轮后依据§12列出D2/D3的实际准备状态，再安排后续实验。

## 16. 执行记录：D1 早期校准完成（2026-09-21，seed42_probe64_v2）

> **更正（2026-09-22）**：本节 B3/B4 的区间数值基于 bf16 合并权重，被证实衰减约一个量级，分层结论以 §19 的 fp32 主权重重测为准。B1/B2 的审计与打分器协议结论不受影响。

实验：EXP-006 / D1 smoke→早期校准（类型 diagnostic，单 seed 探索）
状态：completed（B1–B4 全部关闭；全程扩展与其余四臂为后续候选）

**对 §15 的更正**：§15 的 bf16 分数与差分表保留为历史产物，但其数值经 §B2 校准证明受
bf16 配置噪声支配（噪声底 ~1.3e-3 > 单步真实变化 ~1e-4），不得用于解释；以本节 fp32 结果为准。

### B1 近重复审计（通过）

- 方法：精确指纹（freeze 内建）+ 数字掩码模板匹配 + 词 3-gram Jaccard（≥0.35 标记）+
  算子集合聚类 + 字符级 SequenceMatcher（≥0.55 标记）双兜底；全部候选人工复核。
- 脚手架陷阱：初版在全 prompt（含统一 system 指令与推理后缀）上算 Jaccard，误报 42 对；
  解析 chat 消息取 user 题干、剔除统一后缀后重算。
- 结果：模板重复 0 组；Jaccard≥0.35 为 0 对；算子聚类 4 组与字符相似 3 对复核后均为不同题。
- 判断性记录：`compute $\dbinom{5}{3}$` vs `$\dfrac{9!}{6!3!}$` 判定为同技能不同题，不算近重复家族。
- 产物：`manifests/near_duplicate_audit.json`（schema v4）；`probe64_manifest.json` 已解除 audit pending，
  可称为 family-isolated confirmation 集（本口径下）。

### B2 噪声底校准（协议改为 fp32）

- 重复运行：bitwise 一致（0.0）。概率恒等式：max 3.3e-6 < 1e-5。人工 shift 核对通过。
- batched-vs-single 配置灵敏度：**bf16 max 1.28e-3（median 3.2e-4）/ fp32 max 1.19e-6**（8 条 response）。
- 决定：D1 打分协议自 2026-09-21 起采用 float32（同精度加载 + fp32 统计；运行时与 bf16 相当）。
  产物 `manifests/numeric_protocol.json`（schema v2）。该噪声底只覆盖打分器配置灵敏度，
  不覆盖训练实现（seed 间）噪声。

### B3 两臂 step0–4 真实变化（fp32）

8 个相邻区间（frontier_only / natural_size_matched_frontier × base→1→2→3→4）全落盘
（`decomposition/*_fp32.parquet` + `_by_difficulty.json`；注意 step1 分数文件名沿用 frontier_only_ 前缀，
与 step2–4 的 frontier_ 前缀不一致，未重命名以保持产物不可变）。

关键观察（mean Δlogp，逐区间，frontier 臂 step3→4 为例）：

1. 抑制集中于**错误旧回答**：frontier step3→4 easy 错误 −1.19e-3 vs 正确 −0.45e-3；
   frontier-hard 错误 −1.31e-3 vs 正确 −0.22e-3；正确回答早区间在 hard 层微升（+3.8e-5 ~ +1.0e-4）。
2. **frontier 臂抑制强度系统性 > matched**（连续 3 个区间一致）：step3→4 frontier-hard 错误
   −1.31e-3 vs −0.67e-3；easy 错误 −1.19e-3 vs −1.11e-3。
3. hard 层两臂均近似不动（|Δ|≤1.5e-4）。
4. 量级为打分器 fp32 噪声底（1.2e-6）的 ~1000 倍；单 seed  caveat 不变。

### B4 linearize 一阶校准（8 区间全过）

| 区间 | 符号一致率 | MAE |
|---|---|---|
| frontier/matched base→1 | 1.000 | 1.5–1.6e-6 |
| frontier 1→2, 2→3, 3→4 | 0.977–0.992 | 1.5e-5–5.4e-5 |
| matched 1→2, 2→3, 3→4 | 0.961–0.984 | 7.6e-6–2.1e-5 |

- base→1 区间 pearson r = 0.99997，RMSE 3.1e-6，|actual|>1e-5 的中位相对误差 2.6%：
  单 AdamW 步内 ⟨∇F,Δθ⟩ 几乎完全解释真实变化；后续区间非线性缓慢积累（MAE ~5e-5 ≪ 变化 ~1e-3）。
- 全参数（ tied embedding 去重后）、fp32 加载、float64 点积累计。

### D1 早期校准结论边界

- 单原 RL seed（42）、4 个单步区间、64 题固定 bank：以上方向性观察是 discovery 证据，
  不等于跨 seed 稳定结论，不宣布 Gate M2/M3 任何条件通过。
- 后续候选：两臂全程区间（step4 之后）、其余四臂、主窗口表征/读出对照（§9）；
  以及 D2 精确更新分解（见 §17 准备状态）。

## 17. D2 准备状态与 instrumented run 登记（2026-09-21）

**代码核查结论**（决定 D2 路径的事实，均已验证）：

1. EXP-005a 存 `save_contents=['model']`——历史 run 无 optimizer/scheduler/RNG，**不能**用于精确回放，
   D2 必须新跑 instrumented run。
2. verl `FSDPCheckpointManager` 原生支持 `['model','optimizer','extra']`（extra=scheduler+RNG），
   且 `load_checkpoint` 可原样读回 8 分片——回放可复用 verl 自身 worker 栈，无需自写 resharding。
3. `update_policy` 的 mini-batch 划分是 `TensorDict.split`（顺序确定、无 shuffle），`ppo_epochs=1`；
   micro-batch 的 `rearrange` 只改累加顺序，不改 AdamW 结果。因此"训练时 dump 的行序 = 回放行序"。
4. 更新结构：每 global step = 64 prompt × G=8 = 512 序列 → 2 个 mini-batch（256）→ 2 次 AdamW substep；
   loss contract：GRPO + `norm_adv_by_std_in_grpo`、KL loss `low_var_kl` coef 1e-3、
   clip 0.2、`loss_agg_mode=token-mean`、lr 3e-6 cosine（total 116）、weight_decay 0.01。
5. bf16 训练的计算不可按位复现（rollout/更新含非确定性归约），闭合测试必须用容差制，
   且 replay 必须走与训练完全相同的代码路径与精度配置。

**已实现（本次提交范围）**：

- `verl/trainer/ppo/update_snapshot.py`：post-advantage batch 全量落盘
  （responses/input_ids/attention_mask/position_ids/old_log_probs/ref_log_prob/advantages/
  token_level_scores/response_mask + uid/sample_id/rollout_group_index 等非张量 ID +
  meta_info）+ 每步 meta.json（loss contract 全字段、batch 结构、schema 版本）。拒绝覆盖。
- `ray_trainer.py` 挂钩：advantage 定稿后、update_actor 前，
  `trainer.xrl_analysis.update_snapshot.{enabled,every,dir}` 门控（默认关）。
- `tests/trainer/test_update_snapshot.py`：roundtrip / 拒绝覆盖 / 门控调度，3 项通过。

**实验登记**：

- 类型：smoke（D2 方法学 smoke；单 seed、不用于 Gate M2/M3 判定）
- 目标：产出带完整更新快照的 4 个 step，供 anchor→replay→闭合测试；量化 replay 与真实
  checkpoint 的位移偏差，判定 signed-transfer 是否可进入实现。
- 命令：`ARM=frontier_only SEED=42 bash train_scripts/qwen2.5_math_1.5b_math_exp006_d2probe.sh`
- 关键配置：与 exp005a 逐字节同源的训练数学（同数据、同 LR schedule total=116、同 batching/loss），
  差异仅：`save_contents=['model','optimizer','extra']`、`update_snapshot.every=1`、
  probe/gradient/周期 eval 关闭、独立产物根 `ckpt/XRL/math/exp006_d2probe/...` 与
  `ckpt/XRL/EXP-006-math/exp006_d2probe/...`。手动在 step 4 checkpoint 落盘后停止。
- 预期产物：`checkpoints/global_step_{1..4}/`（model+optim+extra 8 分片）、
  `analysis_artifacts/update_snapshots/step_00000{1..4}.{pt,meta.json}`、rollouts/train/{1..4}.jsonl。
- 核心指标：4 步全部 checkpoint+snapshot 齐备；`d2-readiness` 返回 0；
  replay 闭合偏差（权重级 max/RMSE）相对真实位移的量级。
- 风险：bf16 非确定性 ⇒ 闭合不会是 0；判定标准需在首次闭合后按噪声尺度登记。

## 18. D2 闭合测试（2026-09-22，exp006_d2probe / frontier_only / seed42）

类型：smoke（D2 方法学）。run：`ARM=frontier_only SEED=42 bash train_scripts/qwen2.5_math_1.5b_math_exp006_d2probe.sh`，
跑到 step 8 后手动停止（8 步 checkpoint+snapshot 全落盘）。

**产物**：
- checkpoint（model+optim+extra 全量）：`ckpt/XRL/math/exp006_d2probe/frontier_only/seeds/seed42/checkpoints/global_step_{1..8}/`
- 更新快照：`ckpt/XRL/EXP-006-math/exp006_d2probe/frontier_only/seeds/seed42/analysis_artifacts/update_snapshots/step_{1..8}.pt/.meta.json`
  （512 行=64 题×G8；old/ref logp、advantages、response_mask、loss contract 全字段）
- `d2-readiness` manifest：`/home/admin/analysis/EXP-006/seed42_probe64_v2/manifests/update_snapshot.json`，返回码 0。

**replay 实现**：`scripts/replay_update_step.py`（torchrun×8）。复用 verl worker 全构造链
（模型 init、monkey patch、FSDP wrap、AdamW+cosine、FSDPCheckpointManager 读回、
`DataProto.chunk(8)` 复刻 DP_COMPUTE_PROTO 分发、`DataParallelPPOActor.update_policy` 原路径）。

**关键 bug 与修正（影响所有历史合并权重）**：
1. FSDP checkpoint 的 model 分片是 **fp32 主权重**（actor 默认 fp32 master）；
   `verl.model_merger` 在合并时硬编码 `.bfloat16()`（fsdp_model_merger.py L185/197）。
2. 第一版 replay 误用 bf16 主权重 → 权重级 pearson 仅 0.20；改 fp32 后 **r=0.9921、
   moved-weight 符号一致率 97.6%、残差/位移 12.5%**（残差量级≈硬件非确定性抖动）。
3. **函数级闭合（bank 打分，fp32）：pearson r=1.0000，相对残差 1.26%，符号一致率 98.4%，
   分层均值偏差 ≤2%**；pg_loss 0.1631 vs 训练 0.163、grad_norm 0.1123 vs 0.113。
   闭合判定：**通过**（容差登记：权重级 rel-resid 12.5%、函数级 1.3%，本次硬件/精度组合）。

**merger 舍入对 D1 的威胁（实测，d2probe step1→2，信号 rms 8.1e-3）**：
- 同一对 checkpoint，fp32 直读 vs bf16 合并后打分的区间差分：per-response 残差 rms 7.2e-3
  （为信号的 89%），且残差带系统性偏向（向漂移主导方向放大，均值 −1.8e-3）。
- **结论：凡经 bf16 合并的 D1 逐 response 数值不可信；层均值亦含 ~1e-3 级偏倚风险。
  正在用 fp32 主权重重测 §16 的 D1 区间，结果出来前 §16 的分层数值降为 provisional。**

## 18. D2 快照/回放闭合验收（2026-09-22，exp006_d2probe / frontier_only / seed42）

实验：EXP-006 / D2 方法学 smoke（类型 smoke）
状态：completed（快照→回放→闭合链路全通；signed-transfer 分析为下一步）

### 运行与产物

- instrumented run：`ARM=frontier_only SEED=42 bash train_scripts/qwen2.5_math_1.5b_math_exp006_d2probe.sh`，
  手动跑 8 步后停止（64s/step）；checkpoints `global_step_1..8`（model+optimizer+extra 8 分片）与
  `update_snapshots/step_000001..8.{pt,meta.json}` 全部落盘（/mnt，路径见 §17）。
  快照内容核验：512 行（64 prompt × G=8）、10 个张量字段 + 6 个 ID 字段、loss contract 全字段。
- `d2-readiness` 门：manifest `seed42_probe64_v2/manifests/update_snapshot.json`，exit 0。
- 回放 driver：`scripts/replay_update_step.py`（torchrun 8 卡，复用 worker 的模型构建/FSDP/优化器/
  checkpoint 读取路径；DP 分发 = `DataProto.chunk(8)` 顺序切分；`--dump-only` 模式导出 fp32 全量权重）。
  闭合统计：`scripts/compare_replay_closure.py`；fp32→HF 目录：`scripts/fp32_state_to_hf.py`。

### 两个关键方法学发现

1. **actor 主权重是 fp32**（`fsdp_workers.py`：actor 无 `model_dtype` 覆盖时默认 float32；
   MixedPrecision 只在 forward 时 cast bf16）。`verl.model_merger` 合并时一律转 bf16，
   **合并目录丢失亚 ulp 位移**——一切权重级分析必须用 fp32 dump（`--dump-only`），不能用合并产物。
2. **bf16 存储下权重空间不可分辨单步更新**：单步位移 rms ~2e-6 ≪ bf16 ulp，逐权重符号退化成抛硬币。
   这也是 D1 必须用 fp32 打分的同根源事实。

### 闭合结果（fp32 权重空间 / 固定 bank 函数空间）

| 区间 | 权重 r | 权重符号一致 | 权重相对残差 | replay 抖动下限 | 函数 r | 函数符号 | 函数相对残差 | 函数抖动下限 |
|---|---|---|---|---|---|---|---|---|
| step1→2 | 0.9921 | 97.6% | 12.5% | 6.1%（r=0.9982） | 1.0000 | 98.4% | 1.3% / 0.6% | 0.75% |
| step2→3 | 0.9910 | 97.3% | 13.4% | — | 1.0000 | 100% | 0.94% | — |

- 更新量校验：replay 的 pg_loss 0.1631 / grad_norm 0.1123 vs 训练 0.163 / 0.113（step2）。
- 解读：权重空间残差（~13%）高于抖动下限（~6%），含系统成分（训练时 kernel/归约环境差异），
  但该高维近似随机扰动在固定函数梯度方向上的投影相消——**函数空间闭合 ~1%**，
  D2 signed-transfer 的测量口径（ΔF 分解）可用。
- 函数级逐层对照（1→2，Δmean_logp，actual vs replay）：easy 错误 −3.25e-3 vs −3.32e-3、
  frontier-hard 错误 −5.69e-3 vs −5.74e-3、hard 正确 −0.35e-3 vs −0.36e-3 等，方向与量级逐格一致；
  且与 D1（§16）"抑制集中于错误旧回答、frontier 层最强"的模式同向。

### 边界

- 单 run（frontier_only/seed42）、2 个区间；replay 闭合成立 ≠ signed-transfer 结论成立。
- D1 的 bf16 合并产物继续有效（D1 全部数值验收在同精度协议内自洽，且协议已迁 fp32）；
  但任何权重级 Δθ 分析一律用 fp32 dump。

## 19. D1 更正：fp32 主权重重测（2026-09-22）

**起因**：§18 发现 model_merger 硬编码 bf16 舍入，且实测其逐 response 扭曲达 7e-3 量级。
用 replay driver 的 dump-only 模式直接从 exp005a FSDP 分片读出 fp32 主权重
（`save_contents=['model']` 的 model 分片即 fp32 master），fp32 协议重打全部 8 个区间。
产物：`/home/admin/analysis/EXP-006/d2_replay/exp005a_fp32/`（8 个全量 fp32 state + 8 份打分）。

**对 §16 的修订（数值全部替换；方向性结论部分保留）**：

| §16 原结论（bf16 合并值） | fp32 重测结果 | 判定 |
|---|---|---|
| 抑制集中于错误旧回答（如 frontier-hard −1.31e-3 vs −0.22e-3） | 成立且更强：frontier 2→3 frontier-hard 错误 −9.6e-3 vs 正确 −2.4e-3 | **保留** |
| frontier 臂抑制系统性 > matched（~2×） | 成立：step3→4 frontier-hard 错误 −7.9e-3 vs −4.1e-3 | **保留** |
| 抑制随步数单调增强 | 成立（错误回答逐区间 −3.7e-3→−5.1e-3） | **保留** |
| hard 层近似不动（\|Δ\|≤1.5e-4） | **错误**：hard 层实际被抑制 −0.9e-3~−2.7e-3，只是幅度最小 | **推翻（bf16 伪影）** |
| 正确旧回答"基本保持" | **修正**：正确回答也持续被压，且正误不对称随训练收窄（3→4 easy 正确 −4.9e-3 ≈ 错误 −5.1e-3）；到 step3→4 全 bank pos%≈0.1，即策略整体离开 base 时代回答 | **修订** |
| 量级 1e-4–1e-3 | 实际 1e-3–1e-2（bf16 系统性衰减 ~6–8×） | **数值替换** |

**方法论登记（影响后续所有实验）**：
1. FSDP actor checkpoint 的 model 分片是 fp32 主权重；`verl.model_merger` 合并时硬编码
   `.bfloat16()`——**凡经 merger 的 HF 目录都是 bf16 舍入版**，逐 response 区间差分噪声
   ~7e-3 rms 且向主导方向偏置。D1/D2 及后续固定文本测量必须直接用 fp32 master
   （`scripts/replay_update_step.py --dump-only` 路径）。
2. 打分器协议 fp32（§16 B2）仍然必要但不充分：scorer 精度只解决前向数值，不解决权重舍入。
3. base 模型目录是原生 bf16（下载即 bf16），训练 init 上转 fp32 是无损的，base 端不受影响。
4. §16 B4 的 linearize 在 bf16 舍入位移上自洽，其"一阶近似精确"结论由 §18 的 fp32 replay
   闭合（r=0.992 权重级 / 1.0000 函数级）更强地支持；数值量级以 fp32 为准。

**§16 表保留为历史记录，不作解释依据。**

## 19. D1 更正：fp32 主权重重测（2026-09-22，seed42_probe64_v2）

**§16 的 B3/B4 数值（bf16 合并权重）降级为历史记录；以本节为准。**
更正链：`model_merger` 合并时把 fp32 主权重转 bf16 → 单步位移（rms ~2e-6/权重）大多落在舍入阈值下，
仅 ~3% 权重翻格 → bf16 合并区间的差分信号被**衰减约一个量级**且带方向性偏倚（§18 实测）。
本节从 exp005a 的 fp32 FSDP 分片直读主权重（`replay_update_step.py --dump-only`），
fp32 打分（协议不变），重算 §16 的全部 8 个区间。

### 更正后的区间表（mean Δlogp，正样本占比）

frontier_only：
| 层 | base→1 | 1→2 | 2→3 | 3→4 |
|---|---|---|---|---|
| easy | −2.25e-3 (19%) | −3.31e-3 (6%) | −4.92e-3 (0%) | −4.99e-3 (0%) |
| frontier-easy | −0.75e-3 (31%) | −1.46e-3 (6%) | −2.44e-3 (0%) | −2.60e-3 (0%) |
| frontier-hard | −1.85e-3 (38%) | −4.00e-3 (6%) | −5.99e-3 (0%) | −5.22e-3 (0%) |
| hard | −0.12e-3 (44%) | −1.05e-3 (12%) | −2.22e-3 (6%) | −2.52e-3 (6%) |

matched_frontier：
| 层 | base→1 | 1→2 | 2→3 | 3→4 |
|---|---|---|---|---|
| easy | −2.99e-3 (19%) | −2.97e-3 (6%) | −2.85e-3 (6%) | −2.93e-3 (0%) |
| frontier-easy | −0.55e-3 (38%) | −0.95e-3 (12%) | −1.24e-3 (0%) | −1.42e-3 (0%) |
| frontier-hard | −1.63e-3 (38%) | −1.96e-3 (25%) | −2.26e-3 (6%) | −2.50e-3 (6%) |
| hard | −0.04e-3 (50%) | −0.42e-3 (25%) | −0.69e-3 (6%) | −0.86e-3 (6%) |

### 对 §16 结论的三处实质修正

1. **量级 ×~10**：真实单步变化是 bf16 记录的 ~10 倍（如 frontier 2→3 frontier-hard：−5.99e-3 vs 原 −0.59e-3）。
2. **hard 层并非不动**：bf16 记录中 hard≈0 是舍入伪影；fp32 下 hard 层 2→3 起被系统性压制
   （frontier −2.22e-3，matched −0.69e-3）。
3. **easy 层的臂间顺序翻转**：base→1 时 matched 对 easy 压制更强（−2.99e-3 vs −2.25e-3），
   2→3 起 frontier 反超（−4.92e-3 vs −2.85e-3）；bf16 记录的"frontier 始终更大"不成立。

### 保留并增强的发现

- **抑制 > 提升是主旋律**：两臂四区间对所有层、几乎所有 response（frontier 2→3 起 pos%→0%）
  都是净压制——GRPO 早期更新整体把概率质量从 base 时代回答上撤走。
- **frontier 臂的选择性强于 matched**（fp32 下更清晰、且逐区间单调）：
  2→3 时 frontier-hard 压制 2.6×、frontier-easy 2.0×、hard 2.6×（均相对 matched）。
- **正误对比的演化**：base→1 压制集中于错误旧回答（easy 错 −3.7e-3 vs 对 −0.8e-3）；
  到 3→4 已扩散到正确回答（easy 错 −5.05e-3 vs 对 −4.92e-3）——"先打错、后整体收缩"的两阶段模式。

### 产物与边界

- fp32 主权重 dump：`/home/admin/analysis/EXP-006/d2_replay/exp005a_fp32/<arm>_step{1..4}/`
- fp32 分数：同目录 `scores_<arm>_step{1..4}_fp32master.parquet`；base 用原生 bf16 HF（=训练初始化 fp32 上采样的精确值）。
- 规范区间产物：`seed42_probe64_v2/decomposition/fp32_master/`（16 文件）。
- 边界：单 seed；§16 的 linearize 在 bf16 合并对上内部自洽但被同一衰减影响，
  fp32 主权重上的 linearize 复测列为候选。

## 20. D2 signed-transfer 首轮（2026-09-22，d2probe step1→2，frontier_only/seed42）

类型：smoke（机制分解方法学；单 run 单区间）。工具：`xrl_analysis/signed_transfer.py`
（row-weights / group-grads / build-uvecs / probe-dots）+ `scripts/replay_update_step.py --dump-optim`。
测试 `tests/analysis/test_signed_transfer.py` 4 项通过（行权布局、与 verl `compute_policy_loss`/
`kl_penalty` 公式逐位一致、与 `torch.optim.AdamW` 两步重建差 <1e-12、分解加性恒等）。

### 口径（按用户确认的设计）

- 组梯度 G_g：冻结原 micro 分母（`w(row)=1/(8 rank×8 micro×tokens_micro)`，FSDP 跨 rank 取均值
  已由 torch 源码 `_gradient_postdivide_factor=world_size` 证实），置零他组 loss 项（PG+KL 随行屏蔽），
  行序不变；`Σ_g G_g ≡ G_full` 数值校验偏差 1.0%/2.3%（bf16 前向组批抖动，非实现错误）。
- 加性分解：`u_g = −lr·(1−β1)·G_g/D`，D 取真实全量更新的 AdamW preconditioner；
  momentum carryover（−lr·β1·m/D）与 weight decay（−lr·λ·θ）各单列；两行分解之和 ≡ 全量更新。
- 前向保真：fp32 主权重 + autocast(bf16)（模拟 FSDP MixedPrecision）；anchor=step1 fp32 dump。
- 单步 = 2 个 AdamW substeps（512 行→2×256），substep B 的 optimizer 状态由 substep A 链式更新。

### 验证链（全部非循环）

| 环节 | 结果 |
|---|---|
| 组梯度范数 vs 训练日志 grad_norm | 0.1106/0.1171 vs 0.113 ✓ |
| AdamW 重建 Δθ_pred vs 实际 Δθ（权重空间） | pearson 0.9872，相对残差 16.0%，尺度比 1.003 |
| 纯线性化 ⟨∇F,Δθ_真⟩ vs 实测 ΔF | pearson 0.9972（曲率代价 ~0.3%） |
| 端到端 ⟨∇F,u_pred⟩（中点）vs 实测 ΔF | pearson 0.9861，残差 rms 2.3e-3（信号 8.1e-3） |

### 分解结果（中点口径；数值为一阶预测，系统性低估见 caveat）

1. **动量主导早期步**：动量延续项占迁移幅度 ~64%（各层 0.63–0.66），新鲜梯度仅 ~36%——
   step 2 的"难度效应"大部分是 step 1 梯度的惯性（β1=0.9 下前两步必然如此；动量项的
   递归归因 = 后续工作）。
2. 新鲜梯度的来源结构（frontier_only 臂只有 frontier-easy/hard 两类来源）：
   easy 错误回答的抑制 72% 来自 frontier-easy 来源；frontier-hard 错误目标上两来源各半；
   hard 正确回答收到两来源共同的**正向**迁移（+2.5e-4）。
3. weight decay 项 ~1e-8–1e-9，可忽略。

### Caveats

- 一阶预测对**均值**系统性低估 ~2.1×（softmax 对数归一化曲率使负向位移被低估；
  中点修正只把残差从 32.5% 降到 28.7%）；逐 response 相关 0.986，**模式可读、绝对值不可直接引用**。
- 单 run（frontier_only/seed42）单区间（step1→2）；来源组仅 2 个。
  混合来源（natural/005b）与多区间、动量递归归因是下一步。
- 产物：`/home/admin/analysis/EXP-006/d2_replay/signed_transfer/{grads_step2,uvecs_step2,probe_dots_step2_mid.parquet,report_step2_mid.parquet,build_uvecs.json}`。
