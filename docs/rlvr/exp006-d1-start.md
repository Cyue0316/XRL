# EXP-006 D1：固定文本输出动态启动说明

状态：代码可用于 D1 的 `freeze-probe → build-bank → score → compare` 首轮 smoke。
它尚不执行 D2 的逐来源难度 signed transfer；D2 必须先取得完整真实更新快照。

> 2026-09-22 更新：D1 早期校准与 D2 闭合已完成，见 runbook §15–19。两条协议级更正：
> ① 打分须用 fp32（bf16 配置噪声底 ~1.3e-3 超过单步信号）；② 权重必须用 fp32 master
> （`scripts/replay_update_step.py --dump-only` 或 `verl.model_merger --dtype float32`），
> bf16 合并目录的逐 response 区间差分噪声 ~7e-3 且带方向性偏置。D2 更新快照/回放已实现
> （`verl/trainer/ppo/update_snapshot.py` + `scripts/replay_update_step.py`），闭合测试通过。

## 1. 前置条件

- 在远程训练环境运行；环境需已有 `torch`、`transformers`、`pandas`、`pyarrow`。
- tokenizer 和待打分模型必须是本地目录。工具默认 `local_files_only=True` 且
  `trust_remote_code=False`，不会从模型参数触发网络下载或执行仓库自定义代码。
- checkpoint 若仍是 FSDP 分片，先用仓库已有的 `verl.model_merger` 合并为 HF 目录。
- 所有输出均拒绝覆盖；协议或输入改变时新建输出目录。

以下示例中的路径按服务器实际挂载修改：

```bash
EXP006_STORAGE=/mnt/amedelastic-et117-aidc/common/binzhou.cy
EXP006_CODE=/ossfs/workspace/XRL
EXP006_OUT="$EXP006_STORAGE/ckpt/XRL/EXP-006-math/seed42_probe64_v1"
EXP006_DATA="$EXP006_STORAGE/dataset/math/EXP-005"
EXP006_TOKENIZER="$EXP006_STORAGE/models/Qwen2.5-Math-1.5B"
cd "$EXP006_CODE"
mkdir -p "$EXP006_OUT/manifests" "$EXP006_OUT/data" "$EXP006_OUT/scores" \
  "$EXP006_OUT/decomposition" "$EXP006_OUT/scratch"
```

不要把示例变量名改成 `HOME` 或 `CODEX_HOME`。

## 2. 冻结四层各 16 题

```bash
python3 -m xrl_analysis.output_dynamics freeze-probe \
  --source "$EXP006_DATA/probe.parquet" \
  --per-layer 16 \
  --selection-seed 20260908 \
  --output "$EXP006_OUT/data/probe64.parquet" \
  --sample-ids "$EXP006_OUT/data/probe64_sample_ids.txt" \
  --manifest "$EXP006_OUT/manifests/probe64_manifest.json"
```

自动 family 规则目前只合并完全相同的原始 prompt。运行后必须完成人工/保守近重复审计；未完成前，
manifest 会明确保留 `near-duplicate audit pending`，不能将它称为最终 family-isolated confirmation 集。

## 3. 从 base rollout 冻结 response/token bank

`--rollouts` 应指向一份包含全部 probe64 sample ID 的 base/step0 rollout JSONL。每题默认最多两条：
若同时存在正确和错误回答则各取一条，否则按冻结哈希顺序取前两条。不能依据后续 checkpoint 分数换回答。

```bash
python3 -m xrl_analysis.output_dynamics build-bank \
  --rollouts "$EXP006_STORAGE/ckpt/XRL/EXP-005-math/frontier_only/seeds/seed42/analysis_artifacts/rollouts/probe/0.jsonl" \
  --sample-ids "$EXP006_OUT/data/probe64_sample_ids.txt" \
  --tokenizer "$EXP006_TOKENIZER" \
  --max-per-sample 2 \
  --output "$EXP006_OUT/data/response_bank.jsonl" \
  --manifest "$EXP006_OUT/manifests/response_bank_manifest.json"
```

若解码后的 prompt 在 token 化后不是完整 `prompt+response` 的严格 token 前缀，工具会停止，
而不会猜测 response boundary。此时应从原始 token IDs 重建 bank。

## 4. 合并并打分一个 checkpoint

```bash
python3 -m verl.model_merger merge \
  --backend fsdp \
  --local_dir "$EXP006_STORAGE/ckpt/XRL/math/exp005a/frontier_only/seeds/seed42/checkpoints/global_step_1/actor" \
  --target_dir "$EXP006_OUT/scratch/frontier_only_step1_hf"

python3 -m xrl_analysis.output_dynamics score \
  --model "$EXP006_OUT/scratch/frontier_only_step1_hf" \
  --bank "$EXP006_OUT/data/response_bank.jsonl" \
  --checkpoint-id frontier_only/seed42/step1 \
  --device cuda \
  --dtype bfloat16 \
  --output "$EXP006_OUT/scores/frontier_only_seed42_step1.parquet"
```

base 模型以及 matched arm 使用同一 bank 分别打分。smoke 阶段先跑 base、frontier step1、
matched-frontier step1；确认记录数、bank ID、token shift 和重复运行数值一致后再扩展。

## 5. 计算 checkpoint-interval 变化

```bash
python3 -m xrl_analysis.output_dynamics compare \
  --old "$EXP006_OUT/scores/base_step0.parquet" \
  --new "$EXP006_OUT/scores/frontier_only_seed42_step1.parquet" \
  --output "$EXP006_OUT/decomposition/base_to_frontier_step1.parquet" \
  --summary "$EXP006_OUT/decomposition/base_to_frontier_step1_by_difficulty.json"
```

输出按 response 保存：

- `delta_mean_logp`；
- `delta_mean_target_logit`；
- `delta_mean_logsumexp`。

汇总时先在同题多个 response 内平均，再按 `difficulty_initial` 跨题平均，避免长题或多 response 题
获得更大权重。

## 6. D2 启动门槛

在 D1 smoke 的一对相邻状态上校准一阶预测。首次只取冻结 bank 顺序中的 8 条 response；通过显存、
参数对齐和数值检查后移除 `--max-records`。两个模型需同时驻留指定 device；显存不足时先用
`--parameter-prefix` 明确运行参数子集 smoke，但不能把子集结果写成全参数校准。

```bash
python3 -m xrl_analysis.output_dynamics linearize \
  --old-model "$EXP006_OUT/scratch/frontier_only_step0_hf" \
  --new-model "$EXP006_OUT/scratch/frontier_only_step1_hf" \
  --bank "$EXP006_OUT/data/response_bank.jsonl" \
  --old-checkpoint-id frontier_only/seed42/step0 \
  --new-checkpoint-id frontier_only/seed42/step1 \
  --device cuda \
  --dtype bfloat16 \
  --max-records 8 \
  --output "$EXP006_OUT/decomposition/frontier_step0_to_step1_linearization.parquet" \
  --summary "$EXP006_OUT/decomposition/frontier_step0_to_step1_linearization.json"
```

`linearize` 使用旧状态目标梯度与实际参数差，计算
`predicted_delta_mean_logp = <grad F(theta_old), theta_new-theta_old>`，并同时计算真实变化、残差和符号一致性。
若 checkpoint 之间含多个 optimizer updates，只能称 checkpoint-interval linearization。

## 7. D2 启动门槛

已有 `bucket_metrics.jsonl` 只有梯度范数，不能产生 signed transfer。新的 instrumented run 至少需要
保存 anchor model、optimizer/scheduler/RNG 状态、完整 G=8 rollout group、old/ref log-prob、advantage
和实际 loss contract。可先把拟使用的快照 manifest 交给：

```bash
python3 -m xrl_analysis.output_dynamics d2-readiness \
  --snapshot-manifest "$EXP006_OUT/manifests/update_snapshot.json"
```

返回码 0 才表示字段齐备；返回码 2 会列出缺失字段。该检查只验证 manifest 完整性，不能替代张量读回、
loss 回放和真实参数位移闭合测试。

## 8. 当前代码边界

已经实现：

1. 稳定四层抽样与 sample-ID allowlist；
2. 正误响应确定性选择和固定 token/target bank；
3. causal shift（`logits[j-1] → input_ids[j]`）的 teacher-forced scorer；
4. target-logit / log-normalizer / log-prob 的区间分解；
5. 全参数或显式参数子集的 `∇FᵀΔθ` 线性化校准；
6. D2 更新快照 readiness gate。

尚未实现：

1. 训练器内 optimizer-substep snapshot/replay；
2. 来源难度 × 目标难度 signed-transfer 热图；
3. layerwise hidden change 与 shared SAE。

因此第一轮先运行 D1 smoke 并读回产物。没有通过固定 bank、数值重复性和 checkpoint 读取检查前，
不要启动 D2/SAE，也不要把本工具输出写成训练样本因果归因。
