# Beyond Reward Sparsity：论文源文件

2026-09-20 从项目根目录的 `Beyond_Reward_Sparsity__How_Sample_Difficulty_Shapes_Learning_Dynamics_in_RLVR__ICLR_2027_.zip` 解压。

- 主文件：[iclr2027_conference.tex](iclr2027_conference.tex)
- 第二章正文：[sections/preliminary.tex](sections/preliminary.tex)
- 第三章正文：[sections/learning_dynamics.tex](sections/learning_dynamics.tex)
- 文献库：[iclr2027_conference.bib](iclr2027_conference.bib)
- 本轮叙述方案：[paper-narrative.md](../../docs/rlvr/paper-narrative.md)
- 难度定义与代码依据：[difficulty-definition.md](../../docs/rlvr/difficulty-definition.md)
- 研究实施方案：[docs/rlvr/README.md](../../docs/rlvr/README.md)

压缩包包含 7 个文件：主 tex、math_commands、bib、会议 sty/bst、fancyhdr 和 natbib。没有 PDF 或图文件。初次解压时已逐字节核对 7 个源文件；原始版本仍保存在项目根目录的压缩包中。

当前主文件的编号顺序是 Introduction → Preliminaries → **How Does Sample Difficulty Shape RLVR Learning Dynamics?**。Related Work 暂置于 Introduction 之后，不编号。第二、三章分别通过独立的 `\input` 接入。

第三章按“分析问题 → 测量与对照 → 已有观察”的顺序结合理论与实验，当前包含：

1. **3.1 Reference Difficulty and Online Learning Signals**：五层 difficulty_layer、在线信号可用性、六臂三 seed 的受控实验设置，以及已有在线成功率、信号可用性和梯度范数曲线。
2. **3.2 Cross-Sample Learning Dynamics**：保留精简的 A/K/G 分解，补齐必要符号与固定映射条件，并接入固定文本和实际参数位移的验证协议。
3. **3.3 Difficulty-Conditioned Generalization**：固定 probe 的跨难度评测、已有三 seed 的描述性观察和 MATH-500 相对 matched 对照的均值及置信区间表。

本轮结合用户精简后的章节继续撰写，保持 `sections/preliminary.tex` 逐字节不变，并沿用 sample 表述。修正第三章中 K/G 的下标及 A 的排版错误，清理 GRPO 附录因前次精简留下的悬空引用。实验与学习动态分析直接放在第三章，不再另设重复的学习轨迹章节。

目前写入的图表数值已与[本地 EXP-005a 分析产物镜像](../../analysis_artifacts/exp005a_3seeds/README.md)核对，未重新处理服务器逐轨迹原始数据。信号曲线按 response 数加权汇总，各阴影为三个 seed 的最小到最大范围；MATH-500 表使用配对 t 置信区间，二者含义不同。完整的组级三类曲线、各 checkpoint 行为矩阵及其不确定性、固定文本的一步预测校准仍待补齐，不将协议写成已完成的验证。具体来源与待补材料见[第三章证据清单](../../docs/rlvr/chapter3-evidence.md)。摘要、Introduction、Related Work 和后续表征/干预章节仍待撰写。

本地未发现 LaTeX 编译器，因此未生成 PDF；当前执行的是原文一致性、源文件结构及引用检查。

压缩包 SHA-256：

```text
c72a7fd847b668975e9883761286200e2b3518ddb1b88dcddc7bb8791d5fdad7
```
