# SAE 子模块文档索引

本目录汇总与本仓库 `sae` 包相关的**路径约定、命令入口、产物结构与环境注意点**，便于复现「抽激活 → 训 SAE → 出报告 / TensorBoard」流程。

| 文档 | 内容 |
|------|------|
| [pipeline.md](pipeline.md) | 端到端流程、推荐命令顺序 |
| [artifacts.md](artifacts.md) | 目录布局、`.pt` 里存了什么 |
| [cli.md](cli.md) | `extract_activations` / `train` / `sae` 可视化 的参数要点 |
| [environment.md](environment.md) | Conda、`HF_ENDPOINT` 镜像、TensorBoard 常见问题 |
| [serious_math.md](serious_math.md) | 多数学数据集串联抽激活 + 更大 SAE + shell 脚本 |
| [tensorboard-metrics.md](tensorboard-metrics.md) | `sae.train` 写入 TensorBoard 的各标量/直方图含义 |
| [feature_heatmap.md](feature_heatmap.md) | 按 token 可视化某一 SAE 特征维的激活（HTML） |

仓库根目录的 [../README.md](../README.md) 仍为英文总览与 Quick start；细节以本目录为准。
