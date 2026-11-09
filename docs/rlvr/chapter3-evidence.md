# 第三章：分析与实验结合后的证据清单

2026-09-21。按用户要求，将实验直接放入学习动态第三章，保留用户精简后的分析主线。此次核对了[本地 EXP-005a 分析产物镜像](../../analysis_artifacts/exp005a_3seeds/README.md)与绘图脚本，未运行训练、读取远程实时状态或重新处理服务器逐轨迹原始数据。

## 章节结构与完成范围

| 位置 | 当前写入内容 | 状态 |
|---|---|---|
| 3.1 Reference Difficulty and Online Learning Signals | 固定五层、Γ；六臂三 seed 设置；在线成功率、信号可用性与梯度范数曲线 | 图中引用数值及统计口径已与本地 CSV 核对 |
| 3.2 Cross-Sample Learning Dynamics | 精简 A/K/G；固定映射适用范围；真实位移的一阶校准和共同状态来源比较 | 理论与验证协议；不能写成已完成的一步验证 |
| 3.3 Difficulty-Conditioned Generalization | 同一 held-out probe 的分层评测；最终 paired 差值图；三 seed MATH-500 均值及 CI 表 | 数值已核对本地 CSV / JSON；行为比较不等同于局部 K 的测量 |

后续第四章接样本级异质性与共享表征，第五章接干预；不再单设重复的 Difficulty-Conditioned Learning Trajectories 章节。

## 已有事实的来源

- **五层边界**：[`prep_math_exp004.py`](../../scripts/prep_math_exp004.py) 与 [`prep_exp005.py`](../../scripts/prep_exp005.py)；详见[难度定义核对](difficulty-definition.md)。0.5 属于 frontier-hard，全答对样本包含在 easy。
- **冻结校准与数据划分**：[Math 09-04 数据准备记录](../experiments/math/2026-08-31-difficulty-dynamics-attribution-plan.md)记录 7,500 题 × 1,024 次基座采样、1,455 题 probe、6,045 题剩余训练池。训练子集与各自 control 具有相同 distinct sample 数；不是把五层各自训练成五个臂。
- **18 run 完成与三 seed 汇总**：[实验索引](../experiments/experiment-index.md)记录 EXP-005a 六臂 × seeds 42/43/44。历史实验组文档中的“其他 seeds 运行中”是早期状态，不用于判断当前完成情况。
- **训练与 probe 配置**：[`MATH EXP-005a 脚本`](../../train_scripts/qwen2.5_math_1.5b_math_exp005a.sh)包含 Qwen2.5-Math-1.5B、GRPO、G=8、64 samples/batch、116 trainer steps、probe 32 responses/sample、共同解码配置。116 指 trainer iterations，不能直接写成 116 次 actor optimizer updates；token 成本也未由这些设置自动匹配。
- **已有统计实现**：[`analyze_math_exp005a_3seeds.py`](../../scripts/analyze_math_exp005a_3seeds.py)按 difficulty_layer 统计 `abs(response_advantage_mean)>1e-9` 的 response 比例和 probe accuracy。完整、同 G、二值奖励的组中，混合组每条 response 都有非零相对优势；在相同曝光权重下，该比例对应 mixed-group 比例。脚本后续对层均值做未加权平均的整体 nzadv 曲线不能直接当实际组比例。
- **图的实际汇总口径**：[`generate_difficulty_signal_dynamics.py`](../../papers/beyond-reward-sparsity/figures/generate_difficulty_signal_dynamics.py)读取 `train_layer_metrics.csv`，按 `n` 加权合并来源层，再对每 seed 做五 iteration 中心平滑，端点缩窗，最后取三个 seed 的均值与最小/最大值。没有使用 `summary.json` 中对层均值未加权平均的整体 nzadv 曲线。阴影不是 95% CI；此次未回查逐组轨迹的完整性。
- **梯度与 probe 面板**：梯度来自 `gradient_buckets.csv` 的 `bucket=all` / `grad_norm_task`，12 checkpoints 为 1、11、…、111；probe 面板为 `probe_summary.csv` 的 step 116，每 seed 先做 subset−自身 matched，再取均值与最小/最大范围。

## 写入正文的数值

来源为本地分析产物 CSV / JSON，核对方法与上述绘图脚本一致。

| 数值 | 正文解释 |
|---|---|
| easy 信号可用性 0.899 → 0.264；hard 0.255 → 0.479 | 平滑曲线端点，分别使用 iterations 1–3 和 114–116，再取三 seed 均值 |
| hard-only 的平均 task-gradient norm 最小 | 在所有 12 个记录 checkpoint 上成立；不能由范数直接推断目标方向 |
| frontier-only 的 frontier-easy / frontier-hard probe 差值 +2.7 / +3.1 pp | 实际均值 +2.72331 / +3.08494 pp；相对各自 matched |
| hard-only 的 easy / frontier-easy / frontier-hard probe 差值 −3.4 / −4.4 / −4.4 pp | 实际均值 −3.37265 / −4.44921 / −4.44347 pp；描述性结果，无额外显著性断言 |

MATH-500 的本地 `validation_summary.csv`、`summary.json` final pass@1 与 delta 数值按 seed 对齐核对。下表所有数值单位均为百分点；配对 t 区间采用三 seed、自由度 2。

| 训练臂 | seed42 / 43 / 44 配对差 | 均值 | 95% CI（正文取一位小数） |
|---|---|---|---|
| easy-only | −1.2 / −0.4 / −3.0 | −1.533333 | [−4.8, 1.8] |
| frontier-only | −1.0 / 0.0 / +2.2 | +0.400000 | [−3.7, 4.5] |
| hard-only | −5.0 / −3.4 / −0.2 | −2.866667 | [−8.9, 3.2] |

三个区间均跨 0。不能将小样本下未检出显著提升写成分布等效，也不能将最终成绩未显著写成奖励稀疏解释已经被推翻。

## 待补位置

1. **完整组级三类曲线**：回连 train dump 的组标识与 G 条响应，按来源难度和共同时间窗口统计 all-correct / mixed / all-incorrect，保留实际曝光计数。缺失层不补零。当前图使用现有非零 advantage 汇总，并非此次重新审计逐组轨迹后的结果。
2. **3.2 一步预测校准**：固定文本、目标 token/位置、模型状态和实际参数位移，检查预测误差、符号与数值噪声。组归因还需补优化器、KL/decay 等作用的核对；多步训练后的 probe accuracy 不代替这一验证。
3. **3.3 完整行为矩阵**：补充各训练臂在五层 probe 上的早/中/晚共同 checkpoint 结果及 matched 差值和不确定性；保持自由生成评测与固定文本 logp 测量的区别。
4. **混合分布实验**：本地 EXP-005b 记录仍为 seed42 四臂进行中，尚未加入结果；完成情况需另行读取实际产物，不据运行日期推断。

正文中的 DRAFT 注释标明一步预测校准尚待完成。没有新增 EXP 编号、重写历史实验记录或改动实验代码。
