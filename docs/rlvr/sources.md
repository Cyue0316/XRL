# 来源、合并范围与论文片段

## Git 与实验记录

- 同步分支：`rl_dev`，remote `git@code.alipay.com:binzhou.cy/XRL.git`。
- 本次快进：`c0a3ff4` → `35c5644b6ea305284e6522044c7cd4941d970c58`，2026-09-20。
- 新提交包含 EXP-005a 三 seed 分析/报告脚本、EXP-005b prep/训练/fleet/分析脚本与记录。
- 18 run 完成、三 seed 均值及 CI 是否跨0，来自该提交的 [实验索引](../experiments/experiment-index.md)。
  本次未下载服务器原始 JSONL、模型权重或 HTML 报告，未重新计算这些数值。
- [EXP-005a 详细记录](../experiments/math/2026-08-31-difficulty-dynamics-attribution-plan.md)
  的 seed42 结果保留为历史事实；其中早期“其余seed运行中”不再代表当前进度。
- [EXP-005b 最新记录](../experiments/math/2026-09-20-exp005b-mixed-ratios.md)
  与 `launch_exp005b_fleet.sh` 的默认 seeds=42 一致：当前四run，不是已经运行完12run。

## ChatGPT 项目

项目：**RLVR**，ID `g-p-6aa3a64ea11c8191b1aa3745215a2f54`。
本次读取并合并已发现的四个相关对话；不宣称已导出项目所有历史消息、附件或隐藏文件。

| 原始对话标题 | 来源链接 | 并入内容 |
|---|---|---|
| RL动态因果分析 | [原对话](https://chatgpt.com/c/6aaf4a43-19b0-83ee-98c4-f4ac3825a113) | A/K/G、固定观察量、Adam边界、标题及正文 formulation |
| Reinforcement Learning Notation | [原对话](https://chatgpt.com/c/6aaf6c44-c08c-83ee-a0e6-eaba31e5bd1c) | policy/base/behavior/reference、τ/t/k/G 的统一符号 |
| LaTeX Manuscript Draft | [原对话](https://chatgpt.com/c/6aaf45bc-6410-83e8-8149-7d809514b1ef) | shared Matryoshka BatchTopK、base-only/T-SAE 对照、固定 MATH 文本交叉读取、变化量重构 |
| 分析论文与我的关系 | [原对话](https://chatgpt.com/c/6aaf409e-2720-83e8-9f72-7bb6651a5809) | 同算力/同表现比较、signal availability、test-time compute 的后续定位 |

另核对本地任务 **查看当前SAE策略**（`01a0b3e2-fb41-7633-9677-f83ba059b513`）：
它准确指出9月7日原方案是普通BatchTopK，尚未明确base-only。本次采用Matryoshka并增加base-only是
结合远程方案作出的**设计修订**，不是宣称旧代码已经如此实现。

侧边栏已创建 **XRL · RLVR** 分组，将本地 XRL 与 ChatGPT RLVR 两个项目移入。
这是统一入口与内容整合；两个项目的底层ID、对话历史与存储仍独立，不存在自动双向同步。

## 已纳入仓库的论文材料

已有项目文档将 [arXiv:2605.28388](https://arxiv.org/abs/2605.28388) 归为本项目既有工作。
本次核对到公开v1（2026-05-27），包含difficulty-wise、one-sample和T-SAE分析；
其存在已验证，其原始实验未在本次复算。它与下列后续草稿以及EXP-005三seed结果不是同一份实验记录。

目录：[imported/2026-09-20](imported/2026-09-20/)。保留原稿，避免丢失旧假设与来源。

| 文件 | 来源 | 使用边界 |
|---|---|---|
| [revised_sections.tex](imported/2026-09-20/revised_sections.tex) | `/Users/binzhou/Downloads/revised_sections.tex` | 原两节替换稿，含旧T-SAE/one-sample表述和未核实数值，不是统一后的最终正文 |
| [learning_dynamics_appendix.tex](imported/2026-09-20/learning_dynamics_appendix.tex) | 同名 Downloads 文件 | 理论推导片段；response-length/population-std等例子与本地loss须区分 |
| [additional_references.bib](imported/2026-09-20/additional_references.bib) | 同名 Downloads 文件 | Ren/Sutherland、Adam、TracIn三个键；并入总bib时去重 |
| [notation_latest.tex](imported/2026-09-20/notation_latest.tex) | Reinforcement Learning Notation 最新完整助手代码块 | 可作为统一符号段落；具体τ须映射真实optimizer update |
| [per_step_latest.tex](imported/2026-09-20/per_step_latest.tex) | RL动态因果分析 最新完整per-step代码块 | 通用推导，含 `1/(G T_j)` 特例，不能当本地token-mean实现的精确公式 |
| [sae_decisions.md](imported/2026-09-20/sae_decisions.md) | LaTeX Manuscript Draft 的SAE短结论与语料选择答复 | 原始设计摘录；重新核验的公开引用在统一方案中 |

三个 Downloads 文件逐字节复制，本次没有修改原文件。SHA-256：

```text
additional_references.bib       c9ec9105284eba320389be4b219612e6252f01570aa5427cb613e352c8236088
learning_dynamics_appendix.tex  34db205ab86f57ab2602ed35ad1f17879aa42c6d5cf459c996d68b10b026f405
revised_sections.tex           0eace6f4895f6968fb6e6e9e8e2047f0939f6ec7a4f0c9e624c4d2fa006c6f69
```

这不是可独立编译的完整论文：主tex、ICLR样式、math_commands、原bib及图文件未一并提供。
不要同时直接include两个重复的小节/符号段落。最终合稿应先按 [统一方案](README.md) 对照每项实验声明，
保留一个bibliographystyle，并让总bibliography包含新增三个键。

## 后续同步约定

Git保存代码、可验证实验记录和当前研究决策；ChatGPT对话保存讨论。
新实验回填原EXP文档；新理论或架构决策更新统一方案与来源表，不分配EXP编号。
未来发现更晚的对话或实验提交时记录时间与冲突处理，不把讨论中的建议自动改写成实验事实。
