# 第四章 4.2–4.3：全部 checkpoint 的特征统计与轨迹

入口：`python -m xrl_analysis.feature_dynamics`。这是代码准备，不是实验结果，不分配 EXP 编号。真实模型的提取/分析运行依照 `AGENT.md` 登记。

## 范围与资产发现

共享 SAE 的 **训练状态** 与特征分析的 **观察状态** 是两个不同清单。本流程固定已经训练好的字典，但分析配置根目录中发现的所有完整 seed42 checkpoint；没有 `{4,16,64,116}` 白名单，也不会按字典训练清单截取。只要资产完整，step 1/2/3/…/116 都进入自己的轨迹。

配置模板：[`chapter4_feature_dynamics.json`](../../config/analysis/chapter4_feature_dynamics.json)。checkpoint 根目录沿用 [`exp006-d1-start.md`](exp006-d1-start.md) 记录的共享存储前缀，本次本地代码验证未访问服务器挂载盘；运行前核对挂载点、正式 bank/dictionary/cache 路径和 arm 名称。可以使用任意数量的 `checkpoint_roots`、`cache_roots`，例如把额外已缓存激活所在目录全部加入；不必移动或重命名旧产物。

- `cache_roots` 递归发现现有 SAE `manifest.json`；身份取自 manifest 的 arm/seed/trainer_step，不从文件夹名猜测。别的 bank/hook、非选中 seed、未完成产物列入 `inventory.json.excluded`。
- `checkpoint_roots` 每项显式提供 root/arm/seed。默认扫描 `global_step_*/actor`，支持显式相对 glob `pattern`；数字 step 排序，不按字符串排序。完整 HF safetensors 和 FSDP 权重都可发现。缺少 rank/shard 的 checkpoint 被列入缺口，不补造。
- 已有同 bank/hook 的激活直接复用。仅有 HF 模型时补激活；仅有 FSDP 模型时先安全合并为 HF safetensors，再提取。这里不会继续训练模型，也不会训练/扩充 SAE。
- FSDP 仅加载模型权重：`weights_only=True` 加固定 PyTorch DTensor 类型白名单，不反序列化 optimizer/RNG 状态，不回退到不安全 pickle。支持 plain dim-0、DTensor `fsdp` 和 `ddp×fsdp`；TP、Partial placement、未知序列化明确失败。plain shard 必须精确重建模型形状，不猜测 padding。
- cache 与 FSDP 只有坐标相同、没有可验证来源 hash 时，复用 cache 自身已验证的测量身份，并在 `unmatched` 中记录未验证关联，不声称证明二者是同一份权重。同坐标冲突 cache/HF 身份会拒绝。
- 同一轨迹不能混用已知不同抽取 dtype；补抽取须与旧缓存 dtype 相同。正式旧缓存通常是 bfloat16，所以模板保持 bfloat16。模型执行时的 dtype 与缓存保存的 float32 不是一回事。缺少 dtype 的旧 manifest 会保留未知状态，应在真实运行前审计其提取协议。

`coverage.json` 列出每个状态；`inventory.json.coverage` 列出每个 arm/seed 的发现时点、已有激活时点、待提取时点。matched 比较只使用同 seed、同真实 step；双方独有时点在 `pairing_gaps` 中逐项列出，并继续保留在各自 base-relative 统计和轨迹中。无插值、无前向填充，也不把最近时点冒充同时点。

## 冻结、执行与多卡分工

依赖入口为 `requirements-analysis-feature-dynamics.txt`（Python ≥3.10，沿用 SAE 依赖并包含绘图依赖）。在独立分析环境中运行 `python -m pip install -r requirements-analysis-feature-dynamics.txt`，按服务器 CUDA 环境选择 torch 构建；完整验证使用 torch 2.6。图形导出使用项目已有的 ReportLab、pypdfium2 和 Arial，`PAPER_ARIAL_FONT_DIR` 可指定 Arial 字体目录。缺少绘图依赖不影响统计。

```bash
python -m xrl_analysis.feature_dynamics freeze \
  --config /path/to/resolved-chapter4.json --output /path/to/new-chapter4-run
python -m xrl_analysis.feature_dynamics status --plan /path/to/new-chapter4-run

# 先完成一个状态，核对读数与成本；已有激活时仅做 SAE 编码。
python -m xrl_analysis.feature_dynamics run \
  --plan /path/to/new-chapter4-run --device cuda:0 --max-states 1

# 完成该计划全部状态。
python -m xrl_analysis.feature_dynamics run \
  --plan /path/to/new-chapter4-run --device cuda:0
```

`freeze` 是只读输入预检，会哈希完整模型/缓存以核验来源；大量 checkpoint 的 I/O 可能显著。它不会调用语言模型或 GPU，不需要重新训练 RL。`run` 才可能进行 FSDP 合并和模型前向，已有激活的状态只需要 SAE 编码。

多卡在不同终端启动相同计划，各一条 worker。例如两卡：

```bash
python -m xrl_analysis.feature_dynamics run --plan /path/to/new-chapter4-run \
  --workers 2 --worker-index 0 --device cuda:0
python -m xrl_analysis.feature_dynamics run --plan /path/to/new-chapter4-run \
  --workers 2 --worker-index 1 --device cuda:1
```

按冻结状态排序分片，每个状态只属于一个 worker；独立状态锁也防止误启重叠 worker。静态分片不能保证不同长度任务完全均衡，先用少量真实状态测量吞吐。一卡一个提取 worker；不要把 lane 数当成实际 GPU 吞吐。

完成状态复跑时核验来源及读数 hash 后跳过编码；不会覆盖已有结果。部分完成目录会报错并保留。检查失败原因后，将报错中指出的 partial 子目录移到独立备份位置，再重跑；不要删除完整状态。若强制终止留下锁，确认旧进程退出后才移除对应 `locks/<state-key>.lock`。

发现清单在 freeze 时固定。之后新增 checkpoint 需要新的 plan；旧缓存可继续作为输入资产复用。修改字典、bank、源代码或筛选协议也需要新 plan。

## 逐题读数与全时点统计

`readouts/<state-key>/` 包含两个 `Q×F` 的 float32 NPY memmap：

1. `mean_activation.npy`：位置平均 → 同题回答平均。
2. `firing_rate.npy`：同样的两级平均，非零编码比例。

manifest 固定 question/family/difficulty、state、bank/dictionary/cache hash、split 和 exact segment。所有模型读取相同的完整文本与冻结位置；主分析默认 response，不按连接词推测 reasoning。不同回答数或回答长度不能改变题目权重。编码按 token batch 流式处理，不把全部 checkpoint 的 token×feature 张量一起装入内存。

每个状态对 base 做比较；每组 subset/matched 在所有真实共有时点比较。输出包含原始 Δactivation、decoder 范数加权的均值变化 `Δz × ||scale*decoder||`、逐题绝对变化、Δfiring、支持题数、增强/抑制候选，以及集中度与题间抵消。集中度主口径为逐题绝对变化的平均，避免正负抵消；同时报告均值变化的绝对量。总变化接近零时集中度为 null，图中留空，不能画成零。

增强/抑制候选要求超过预先冻结的 `effect_floor` 和 `min_support`。模板阈值仅是示例，需用 validation 的数值噪声与样本支持审计后冻结；不能按结果调整至出现预想趋势。

**所有发现时点都有描述统计和轨迹。** `statistics.inference_steps` 只控制哪些时点额外做昂贵的同时置信区间，绝不筛掉其他 checkpoint。可以设为 `[]` 先得到完整描述报告，也可以显式列出要检验的实际时点。不要为了更密的图误把几百个时点全部当作预先指定主检验。

推断时以 family 为 cluster 配对 bootstrap，题目依然等权；所有特征使用共同重采样和 max-t 同时区间。对预定状态/contrast×观察难度 cells 再作 Bonferroni 分配。题级区间仅反映固定训练 run 的观察题不确定性，不代表 RL seed 方差。bootstrap 的 `expected_tail_draws` 与 `resolution_limited` 显式报告；尾部次数不足时需在执行前增大 draws 或缩小预注册检验族。常量读数会产生退化经验区间，不能据此声称总体无不确定性。

描述性数量与同时区间通过数量分开保存，时间曲线始终使用 `descriptive_*`，避免只有推断终点突然换成更严格计数而产生假性下降。推断数量看 CSV/NPZ 对应的 `infer` 标识和 `classification_kind`。

## 特征轨迹与独立确认

`trajectory.features` 可显式冻结 feature IDs；也可在 discovery 上自动选择。`selection_mode="endpoint"` 保持只选终点的口径；模板现用 `endpoint_and_transient`，将以下两类名单去重合并：

- 终点候选：只用 `selection_seed`（模板42）、`selection_step`（模板116）的 matched 变化，在满足 `effect_floor` 和 `min_support` 的特征中，按绝对均值变化取 `top_k`。
- 短暂变化候选：只看同一 selection seed、终点之前的真实 matched 时点；峰值须满足上述幅度与支持要求，且**同一 contrast 的明确终点**绝对均值变化不超过 effect_floor。按峰值取单独的 `transient_top_k` 配额，避免被终点强效应挤掉。缺少终点的 contrast 不参与选择，并列入 `missing_endpoint_contrasts`。

其他 seed、终点之后的 checkpoint 不参与选择，但仍进入完整统计和轨迹。分数相同时按 feature ID 稳定排序。若所有效应低于最小幅度或缺少支持，选择列表为空。`feature_selection.json` 保存每个候选的 reason、contrast、peak_step、score、endpoint_effect；模板最多选6个终点候选加6个短暂候选。短暂候选只表示观测均值回落，不能把“终点不显著”解释为特征消失，也不代表通过总体等价性检验。

`feature_selection.json` 保存选择身份。confirmation 配置必须提供 `trajectory.feature_selection_file` 或显式已有 IDs；不能在 confirmation 自动挑新的特征。复用文件会校验 bank、dictionary、segment 和文件指纹；旧版没有 segment 的选择文件需在 discovery 重新生成，或经核对后显式指定已有 IDs。复用时仍须写清 `selection_note`。跨 seed 使用同一字典，不直接沿用另一 SAE 字典的 feature 编号。

逐 arm/seed 事件分四类：

- recruitment：base firing 在 off 以下，训练后到 on 以上，且幅度增加超过 floor；
- reinforcement：base 已活跃，幅度进一步增加；
- suppression：base 已活跃，幅度降低；
- extinction：suppression 且 firing 降到 off 以下。

这些是冻结阈值下的描述性候选，首次出现只报告前后两个实测 checkpoint 区间。末尾至少 `min_late_points` 个实测点均满足条件，且相邻间隔不超过 `max_step_gap`，才标记观察时点上的持续性。它不保证两个 checkpoint 之间始终如此，也不等于模型产生了新能力。轨迹同时导出每个点的 active_questions，稀有题驱动的候选需结合支持量检查。

事件数组额外提供 `transient_<event>`（曾出现而末次实测不满足该事件条件）和 `direction_reversal`（相对 base 的均值变化曾分别超过正、负幅度阈值）。这些是描述性标签，不要求连续 checkpoint，也不宣称发生了持续的功能消失。候选选择的“短暂变化”另要求观测终点均值回到 effect_floor 内，二者定义不可混用。

`trajectories.csv` 同时给出 `conditional_mean_activation = mean_activation / firing_rate`，零 firing 时留空。它是位置→回答→题目等权采样分布下的非零激活条件均值，用于区分使用频率和激活时强度；不是把每题条件均值再等权平均。

seed43/44 可加入更多 checkpoint_roots，并将 `seeds` 加入43/44，与 seed42 同样扫描其所有实际存在的时点。缺少 step4/16/64 时不会补齐；确认终点或共有网格需要事先指定。不同 RL seed 分开报告，不将它们与 SAE 初始化 seed、bootstrap seed 混淆。

## 不同训练难度是否改变同一批特征

可选配置 `similarity` 控制相似度分析，模板为：

```json
{"arms": ["easy_only", "frontier_only", "hard_only"], "top_ks": [20, 50, 100], "cross_seed": true}
```

`arms=[]`（省略字段时的默认值）分析所有观察臂。`summarize` 自动输出两种口径：`basis=base` 比较各臂相对 base 的特征变化向量；`basis=matched` 比较已有 subset-minus-matched contrast 的变化向量。二者分开，不混合原始激活和变化量。同 seed 不同臂构成 `cross_arm`，同臂不同 RL seed 构成 `cross_seed`；只配对真实相同 step，不比较同时改变臂和 seed 的组合。逐观察难度和 all 分层，缺口及没有共有时点的组合保存在 `similarity_pairing_gaps`。

主要指标：

- `cosine`：全特征 decoder 范数加权、有符号均值变化向量的 cosine；`left_l2/right_l2` 和比值同时报告变化幅度。
- `reinforced/suppressed/changed`：增强、抑制、任意变化候选集合的大小、交并集、Jaccard。所有时点一致使用幅度+支持数定义的 descriptive 候选，不把终点的推断分类混入曲线。
- `sign_agreement`：两臂都属于变化候选的特征中，变化符号相同的比例；同时给出共同候选数和反向个数。
- 多个 top-K：在支持充分的变化候选中按绝对均值变化排序，**第K名并列全部保留**，实际集合可能大于K，避免依赖 feature ID 强制造成高重叠；保存实际集合大小、Jaccard 和 intersection/min(size)。随机交集期望为 `size_left * size_right / dictionary_width`，`adjusted_overlap=(intersection-expected)/(min(size)-expected)`；这是均匀随机集合参考，不是 p 值。

空交并集合的 Jaccard、零范数 cosine、无共同候选的符号一致率、零分母的比值均为 null（CSV 留空），不写成完美匹配。单边集合为空而另一边非空时 Jaccard 为0。以上相似度不做显著性或等价性宣告，也不能用“一侧显著、另一侧不显著”证明独有特征。

图形自动增加 all 观察题的相似度时间曲线与终点矩阵，base/matched 和 seed 分开。矩阵使用该组相似度记录的最后一个真实 step，缺失配对及不可定义值留灰，不借用其他时点；对角线留空。其他观察难度保留在 CSV/JSON 中。

改动代码或分析协议后应建立新的 freeze plan；旧计划会因源文件 hash 改变而拒绝续跑。原始激活缓存仍可复用，无需重新训练 SAE。

## 汇总、图形与输出

```bash
python -m xrl_analysis.feature_dynamics summarize \
  --plan /path/to/new-chapter4-run --output /path/to/new-chapter4-summary
python -m xrl_analysis.feature_dynamics plot \
  --report /path/to/new-chapter4-summary/summary.json \
  --output /path/to/new-chapter4-figures
```

汇总要求全部冻结状态已完成且来源和文件 hash 匹配。主要输出：

| 文件 | 用途 |
|---|---|
| `summary.json` / `completion.json` | 完整结果索引、身份与完成校验 |
| `comparison_summary.csv` | 全时点、观察难度分层的统计摘要 |
| `feature_similarity.csv` | 同 step 跨臂/跨 RL seed 的方向、幅度、候选集合重叠；含 base/matched 两种口径 |
| `feature_overlap_topk.csv` | 多个K下的交并集、重叠率及均匀随机集合参考 |
| `comparisons/cmp-*.npz` | 每个实际状态比较的全特征数组；JSON cells 的 array_prefix 对应 NPZ 键 |
| `comparisons/trajectory-*.npz` | 每条 arm/seed 轨迹的全特征事件与首次出现区间 |
| `feature_selection.json` | discovery 终点/短暂候选、选择依据与指纹；后续确认直接复用 |
| `trajectories.csv` | 选中特征在所有真实 checkpoint 的 activation/amplitude/firing/conditional activation/support |
| 图目录 PDF/SVG/PNG、`layout.json` | 参考论文风格、多页统计和轨迹、文字重叠检查与完整 step 列表 |

图形沿用 `scripts/paper_figure_style.py` 和 `difficulty_signal_dynamics.pdf` 的 Arial、配色和轴风格；按 seed/特征分页，长标签换行或缩短为可追溯图例。真实 trainer step 做 x 轴，超过配置间隔的缺口断线。密集轨迹保留全部数据点，减少 marker 不等于删掉 checkpoint。不会自动覆盖论文图或把合成验证图当实验结果。

## 验证

```bash
python -m pytest -q tests/analysis/test_feature_dynamics_*.py
```

测试覆盖密集/不规则网格发现、重复/缺失资产、安全 FSDP/DTensor 合并、真实 tiny HF 前向、逐题加权、匹配缺口、聚类统计、持续性规则、确认集隔离、输入篡改、断点恢复和图形布局。新增已知正反向特征变化、top-K并列、空集合、跨seed配对、终点/短暂候选、排除其他seed和未来时点、确认集名单复用、相似度曲线与缺格矩阵测试。真实1.5B整库运行成本需服务器 smoke 实测。

## 后续特征解释

完成 discovery 汇总后，可运行[特征解释流程](feature-explanations.md)，将全 checkpoint 动态、
高低激活上下文、固定 base / checkpoint J-Lens 及 held-out 干预汇总到逐特征报告。
