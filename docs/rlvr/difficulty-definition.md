# 论文难度定义与当前代码的对应关系

2026-09-20 核对本地实现及已有 MATH 实验记录。本文件是论文定义的依据，不是新实验记录；未重新读取服务器上的冻结 parquet/manifest，也未运行新的采样或训练。

## 1. 实际处理链

1. [`main_selection3.py`](../../verl/trainer/main_selection3.py) 用固定基座模型对每题生成 `data.n_samples` 条 response，逐条判分；只有返回值等于 `1.0` 才增加答对计数。不会答对即停。
2. [`difficulty.py`](../../verl/trainer/difficulty.py) 保存答对计数、原始成功率、平滑成功率和其他元数据；后续实验划分读取其中的原始成功率。
3. [`prep_math_exp004.py`](../../scripts/prep_math_exp004.py) 从 `difficulty_raw_success_rate` 生成五层 `difficulty_layer`。
4. [`prep_exp005.py`](../../scripts/prep_exp005.py) 保留输入中已有的 `difficulty_layer`；缺失时使用同一映射生成。剔除固定 probe 后，按该字段选择 easy/frontier/hard 子集及各自的 size-matched 对照。
5. [`MATH EXP-005a 训练脚本`](../../train_scripts/qwen2.5_math_1.5b_math_exp005a.sh) 读取已冻结的子集，分桶梯度分析使用 `difficulty_layer`，没有按在线 reward 重新划分初始难度。

论文统一以五层 `difficulty_layer` 作为难度划分，由原始成功率直接计算。正文按“答对计数 → 经验成功率 → 五层标签 → 在线学习信号”的顺序展开。

## 2. 采样预算与评分口径

| 对象 | 核对到的口径 | 依据 |
|---|---|---|
| 当前新采样入口 | `n_samples=512` | [`select_samples.sh`](../../train_scripts/select_samples.sh) |
| 已有 MATH EXP-004/005 使用的难度产物 | 7,500 题，每题 1,024 次；沿用 EXP-002 标签，没有重新采样或重打分 | [09-04 数据准备记录](../experiments/math/2026-08-31-difficulty-dynamics-attribution-plan.md#exp-005-math-分支2026-09-04定向改动记录)、MATH EXP-005a 脚本注释 |
| 基座模型与解码 | Qwen2.5-Math-1.5B；temperature 0.7，top_k 20，top_p 0.8；prompt/response 上限 1,024/3,072 tokens | 当前采样脚本及 [EXP-002 记录](../experiments/math/2026-08-23-mixk-selection-math.md) |
| MATH 判分 | `default_compute_score` 的 MATH 分支调用 `math_verify.compute_score` | [`reward_score/__init__.py`](../../verl/utils/reward_score/__init__.py)、[`math_verify.py`](../../verl/utils/reward_score/math_verify.py) |

`selection.yaml` 的 `n_samples=8` 是配置默认值，实际入口覆盖为 512；不能据此将校准预算写成 8。MATH 的评分分支不传递 `method` 参数，不能把 GSM8K 的 strict/flexible/flexible_norm 字符串规则当作 MATH 分桶规则。

论文描述已有 MATH 实验时使用其冻结产物的 `n=1024`。当前入口的 512 是新采样配置，不能据此改写历史数据的预算。正式提交前仍应将原始产物中的 `difficulty_num_samples` 和 `mix_summary.json` 纳入最终复现清单。

## 3. 五层 difficulty_layer 的精确定义

记离线每题总采样数为 `n`，答对计数为 `c₀(x)`，经验成功率为 `p̂₀,ₙ(x)=c₀(x)/n`。论文保留 `G` 表示在线训练 group size，将其与离线校准预算区分。

下表按 `make_difficulty_layer` 的实际条件 `(p0 > lo) & (p0 <= hi)` 写出；计数区间是数学映射，不是数据集各层的题数。

| difficulty_layer | 原始成功率条件 | n=1,024 的答对次数 | n=512 的答对次数 |
|---|---|---|---|
| intractable | `p̂₀=0` | 0 | 0 |
| hard | `0<p̂₀≤0.2` | 1–204 | 1–102 |
| frontier-hard | `0.2<p̂₀≤0.5` | 205–512 | 103–256 |
| frontier-easy | `0.5<p̂₀≤0.8` | 513–819 | 257–409 |
| easy | `0.8<p̂₀≤1` | 820–1,024 | 410–512 |

- `p̂₀=0.5` 属于 frontier-hard。
- 若输入恰有 `p̂₀=0.8`，代码将其分到 frontier-easy。512/1,024 次的整数计数无法恰好得到 0.8，但论文仍采用精确代码边界。
- frontier-only 合并两层 frontier；hard-only 不包含 intractable；easy-only **包含** `c=n` 的全答对端点。
- Beta(1,1) 平滑值 `(c+1)/(n+2)` 保存在 `difficulty_success_rate`，但分桶使用 `difficulty_raw_success_rate=c/n`。也不使用 `4p(1−p)` 或在线 mixed-group 比例决定静态标签。
- 历史方案表格把 0.5 写入 frontier-easy、把 0.8 写入 easy，部分文字建议单独排除 trivial；这些不代表上述实际实现。本次修订论文定义，不改训练代码、冻结标签或历史实验记录。

## 4. 本次核对与论文改动

直接调用元数据生成函数及三个准备脚本的 `make_difficulty_layer`，遍历 `n=512/1024` 下所有可能的答对计数，共 1,538 种输入；五层结果与上述定义一致。另检查 `p0=0/0.2/0.5/0.8/1` 的边界归属。`prep_exp004a.py`、`prep_math_exp004.py` 与 `prep_exp005.py` 的映射一致。

[论文第三章](../../papers/beyond-reward-sparsity/sections/learning_dynamics.tex) §3.1 仅采用五层划分，以答对计数和经验成功率公式接五层区间的文字定义，并衔接受控实验及在线信号测量。第二章不变。
