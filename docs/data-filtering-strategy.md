# 数据筛选策略

本文梳理当前 RL 训练（math 场景，gsm8k / math / dapo_math）的数据筛选策略。筛选逻辑分三层：

1. **离线难度筛选**（核心）——用底座模型对 prompt 多次采样，按正确率打难度标签、切桶；
2. **离线组合与课程化**——在难度分桶之上做差集、混合、课程排序；
3. **在线训练时过滤**——训练循环内对超长 prompt、低区分度 group 等做过滤。

另有一维与筛选正交但常一起出现的 **Prompt 变体**，及评测侧的难度拆分，一并记录，避免混淆。

---

## 一、离线难度筛选（核心）

用某个底座模型对原始 prompt 采样多次，按「答对次数 / 第几次答对」打难度标签并产出分桶 parquet。
仓库包含三代生成式实现（`main_selection.py` / `main_selection2.py` / `main_selection3.py`）；
各代阈值语义不能混用。

### 两代对比

| | 旧版 `main_selection.py` | 新版 `main_selection2.py` |
|---|---|---|
| 入口脚本 | `train_scripts/select_samples.sh`（历史上；现已改为 `main_selection3.py` 入口） | `train_scripts/select_samples_qwen3_4b_instruct.sh` |
| 采样协议 | 逐条、`n_samples` 次**串行**采样（一次出一条，答对即停） | `repeat(n_samples, interleave=True)` 一次性**并行**采样 |
| 正确判定 | `default_compute_score(...)`（不带 `method`） | `default_compute_score(..., method="flexible")` |
| 产出命名 | `easy_N` / `hard_N` | `correct_N` / `wrong_N` |
| 产出目录 | `${MODEL}` | `${MODEL}_2` |

旧版的 `threshold_list = [2**i for i in range(k)]`，`n_samples=8` 时为 `[1, 2, 4, 8]`；
`main_selection2.py` 目前仅为兼容已有训练脚本继续生成同名的二分产物。

### 阈值语义

- **旧版 `easy_N` / `hard_N`**（`main_selection.py:180-191`）：
  - `easy_N` = **前 N 次尝试内就答对**（易题，嵌套：easy_1 ⊂ easy_2 ⊂ easy_4 ⊂ easy_8）
  - `hard_N` = **第 N 次尝试仍答错**（难题）

- **新版 `correct_N` / `wrong_N`**（`main_selection2.py:178-182`）：
  - `correct_N` = **8 次采样里答对次数 ≥ N**（至少对 N 个）
  - `wrong_N` = **答对次数 < N**（与 correct_N 严格互补，两者相加 = 全量）

> 关键区别：`easy_N` 是「顺序第 N 次内」作答对，`correct_N` 是「全部并行采样里至少 N 个」答对。
> 命名上 easy↔correct、hard↔wrong 大致对应，但这些都是兼容产物，不应当作新的三档难度标签。

### 三档标签（`main_selection2.py` 兼容产物之上）

`main_selection2.py` 除兼容产物外还按原始成功率把数据切成互斥的 `easy` / `medium` / `hard` 三档
（默认 hard ≤ 0.20、easy ≥ 0.80，Beta(1, 1) 平滑成功率仅作连续估计保留、不参与分桶边界），
并附带 `difficulty_rollout_variance_score = 4p(1-p)`（归一化 Bernoulli 方差，GRPO 组信号代理）。
中档保留成功率不饱和、rollout 之间有差异的样本，适合做主要 RL 训练集；难、易两档适合课程学习、
配比实验和分层评测。划分不强制三档样本数相等，避免把相同成功率的题因分位数硬切到不同难度。

### mix@k 难度轴分桶（`main_selection3.py`）

`main_selection3.py` 的 rollout 流程与 `main_selection2.py` 完全一致（`repeat(n_samples)` 并行采样、
逐条 `default_compute_score(..., method="flexible")` 计数），区别在后处理：分桶**无参数**，只用每题的
答对次数 c 与总采样数 n，不读取 `data.difficulty` 阈值。分桶逻辑实现于 `verl/trainer/difficulty.py` 的
`add_mix_metadata` / `mix_label_order` / `mix_label_to_filename`。

记少数派计数 `m = min(c, n − c)`，标签定义：

| 标签 | 条件 | 含义 |
|---|---|---|
| `intractable@n` | c = 0 | n 次全错（模型相对语义：本次 n 次采样内未解出，非复杂度理论含义） |
| `hard@k` | 0 < c < n/2，k = n/m 向上取 2 的幂 | 偏难侧；约需 k 次 rollout 才首次见到「对」 |
| `mix@2` | c = n/2 | 精确中心，对错各半，无方向 |
| `easy@k` | n/2 < c < n，k = n/m 向上取 2 的幂 | 偏易侧；约需 k 次 rollout 才首次见到「错」 |
| `trivial@n` | c = n | n 次全对 |

n = 1,024 时的完整难度轴：

```
intractable@1024 → hard@1024 → hard@512 → … → hard@4 → mix@2 → easy@4 → … → easy@1024 → trivial@1024
```

性质：

- **互斥且穷尽**，沿难度轴全序。旧版 `easy_N` / `hard_N` 的嵌套关系在此转化为相邻桶的累积并集
  （前缀混合集合 mix@k = {m ≥ n/k}）；每条 prompt 的归属唯一确定。
- **`hard@2` / `easy@2` 结构上恒为空**：m ≤ n/2 恒成立，k=2 的区间 [n/2, n) 只剩 m = n/2 一个点，
  而该点是无方向的中心 `mix@2`。最细的带方向桶是 k=4。`mix_label_order` 为保持完整 2 的幂阶梯
  仍列出这两个标签，summary 中恒为 count=0，不写 parquet。
- n_samples 取 2 的幂时阶梯精确；非 2 的幂时 level 钳到不超过 n 的最大 2 的幂（最细若干带合并）。
- 端点命名刻意避开裸 `pass@n` / `fail@n`：pass@k 文献中 pass@n 指 c ≥ 1，与 c = n 的定义冲突。

附加列：

- `mix_label` / `mix_level`（k 的数值，纯桶为 0）/ `mix_side`（hard / easy / center / intractable / trivial）/
  `mix_minority_count`（m）；
- `mix_onset`：带符号标量，hard@k 为 −log2k，easy@k 为 +log2k，中心 0，两端点为 ±(log2 n + 1)；
  可直接用于排序、画分布和课程学习；
- 沿用 `difficulty_num_correct` / `difficulty_raw_success_rate` / `difficulty_success_rate`（Beta(1, 1) 平滑）/
  `difficulty_rollout_variance_score`（4p(1−p)，GRPO 组信号代理），下游读这些列的代码不用改。

产出（`data.output_path` 下）：

- `mix_difficulty.parquet`：全量标注数据；
- 每个**非空**桶一个 parquet：`intractable_1024.parquet`、`hard_64.parquet`、`mix_2.parquet`、
  `easy_64.parquet`、`trivial_1024.parquet` 等（`@` 在文件名中转为 `_`）；
- `mix_summary.json`：每桶（含空桶）的 count / fraction / 平均原始成功率。

与三档方案的关系：三档按成功率阈值（≤0.20 / ≥0.80）切 hard / medium / easy，medium 内部不再区分；
mix@k 正是对 medium 内部的 log2 细分，同时把两端换成频率极端定义（全错 / 全对）。
对任何带答对次数列的离线结果，直接对其调用 `add_mix_metadata` 即可复现本标签，无需重新采样。

---

## 二、离线组合与课程化

脚本 `verl/trainer/main_mix.py`（目前硬编码路径，偏实验用）：

- **难度分桶差集**（`main_mix.py:18-24`）：`easy_1`、`easy_2∖easy_1`、`easy_4∖easy_2`、`easy_8∖easy_4`，
  把「易度」切成互斥的四档。
- **`mix{P}_8.parquet`**（`main_mix.py:26-38`）：从四个难度档各按比例 `P%` 抽样后拼起来，
  产出 `mix50_8` / `mix60_8` / … / `mix90_8`。
- **`curriculum.parquet`**（`main_mix.py:40-41`，当前被注释）：
  `easy_1 ∪ (easy_2∖easy_1) ∪ (easy_4∖easy_2) ∪ (easy_8∖easy_4) ∪ hard_8`，
  按 index 排序 → **由易到难的课程式数据**。
- 另有 `medium_8`（中等难度）与 `mix_easy_medium_hard_1_1_1`（难/中/易 1:1:1）等产物，
  主要存在于 `datasets/gsm8k/Qwen2.5-Math-1.5B/`。

课程训练脚本（`curriculum.sh` / `curriculum1.sh`）都设 `data.shuffle=False`，保持由易到难顺序喂给模型。

---

## 三、在线训练时过滤

1. **超长 prompt 过滤**：训练脚本普遍开 `data.filter_overlong_prompts=True` + `data.truncation='error'`，
   配合 `data.max_prompt_length`。实现见 `verl/utils/dataset/rl_dataset.py:155-179`：
   tokenize 后超长的 prompt 直接过滤掉（不做 truncate，超长则报错）。
2. **课程顺序**：`data.shuffle=False`（见上）。
3. **DAPO `filter_groups`**（`recipe/dapo/dapo_ray_trainer.py:179-223`，配置在 `recipe/dapo/config/dapo_trainer.yaml:21-24`）：
   在线丢掉「同一 prompt 的所有 rollout 奖励方差为 0」的 group（样本全对/全错 → 无区分度），
   保证梯度信号；由 `enable` / `metric` / `max_num_gen_batches` 控制，默认 `enable=False`。
4. **PRIME `data.filter_accuracy=True`**（`recipe/prime/prime_ray_trainer.py:503`、`recipe/prime/config/prime_trainer.yaml:12`）：
   根据正确性过滤，答对的样本不参与 PRIME 的隐式奖励更新。

---

## 四、Prompt 变体（正交，不属于筛选）

`verl/trainer/main_prompt.py` 定义 `prompt_1 … prompt_6` 等 few-shot 提示模板，
产出 `train_prompt{idx}.parquet` / `test_prompt{idx}.parquet`；训练脚本里的 `prompt7`/`prompt8`
及 `*_prompt` / `*_test_prompt` 系列是在此之上做 train/test 提示组合的实验。

它改的是**输入模板**而非**筛选策略**，但数据产物目录 `datasets/${DATASET}_prompt/` 与筛选产物混在一起，注意区分。

---

## 五、评测侧拆分

`datasets/gsm8k/Qwen2.5-Math-1.5B/test/` 下有 `easy.parquet` / `medium.parquet` / `hard.parquet`
（含 `easy_1/2/4/8`、`hard_1/2/4/8`），配合：

- `verl/trainer/main_subset_acc.py`：分难度看准确率；
- `verl/trainer/main_overlap.py`：对比基线分难度看 overlap / Jaccard。

两者都通过 `extra_info.index` 回连原始数据。这是**评测分析用拆分**，不是训练数据筛选。

---

## 关键文件索引

| 文件 | 作用 |
|---|---|
| `verl/trainer/main_selection.py` | 旧版难度筛选 → `easy_N` / `hard_N` |
| `verl/trainer/main_selection2.py` | 少量 rollout 生成入口，输出三档并兼容 `correct_N` / `wrong_N` |
| `verl/trainer/main_selection3.py` | mix@k 难度轴分桶入口（无参数）：`intractable@n` / `hard@k` / `mix@2` / `easy@k` / `trivial@n` |
| `verl/trainer/difficulty.py` | Beta 平滑难度估计、三档标签与 mix@k 分桶（`add_mix_metadata` 等） |
| `verl/trainer/main_mix.py` | 难度差集 / `mix{P}_8` / `curriculum` |
| `verl/trainer/main_prompt.py` | prompt 模板变体 |
| `verl/trainer/main_subset_acc.py` | 评测侧分难度准确率 |
| `verl/trainer/main_overlap.py` | 评测侧分难度 overlap 分析 |
| `train_scripts/select_samples.sh` | mix@k 分桶生成入口（`main_selection3.py`，`n_samples=1024`，gsm8k / Qwen2.5-Math-1.5B） |
| `train_scripts/select_samples_qwen3_4b_instruct.sh` | 旧的并行生成与兼容筛选入口 |
| `verl/utils/dataset/rl_dataset.py` | 在线超长 prompt 过滤 |
| `recipe/dapo/*` / `recipe/prime/*` | DAPO `filter_groups` / PRIME `filter_accuracy` |

---

## 疑点 / 待办

- 当前 `run.sh` 结尾激活的是：
  - `qwen2.5_math_7b_math_prompt7.sh`、`deepseek_math_7b_instruct_math_prompt7.sh`
  - `qwen2.5_math_7b_math_prompt8.sh`、`deepseek_math_7b_instruct_math_prompt8.sh`
  - `select_samples_qwen3_4b_instruct.sh`

  当前实际激活的仍是旧生成入口；1,024 次 rollout 的 mix@k 分桶应使用
  `main_selection3.py`（`n_samples=1024`）在线生成，或在已有答对次数列的离线结果上调用
  `add_mix_metadata`。

- `curriculum.sh` 所需的 `curriculum_1.parquet` 仍需基于 mix@k 分桶显式生成（可用 `mix_onset`
  直接排序），并在实际运行前确认脚本路径与筛选输出目录一致。
