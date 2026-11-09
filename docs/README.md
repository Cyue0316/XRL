# XRL 文档入口

- [XRL × RLVR 统一方案](rlvr/README.md)：研究目的、最新结论、开源依据与分步实施。
- [实验索引](experiments/experiment-index.md)：真实实验与下一步。
- [来源与论文片段](rlvr/sources.md)：ChatGPT RLVR 内容整合记录。
- [SAE 与机制实验代码](rlvr/mechanism-experiments.md)：共享特征、J-Lens、GRPO 归因、真实更新及干预的命令与边界。
- [运行手册](runbook.md) · [分析接线](analysis-integration.md)。

## verl documentations

## Build the docs

```bash
# Install dependencies.
pip install -r requirements-docs.txt

# Build the docs.
make clean
make html
```

## Open the docs with your browser

```bash
python -m http.server -d _build/html/
```
Launch your browser and navigate to http://localhost:8000 to view the documentation.
