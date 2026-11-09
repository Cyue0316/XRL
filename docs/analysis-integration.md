# XRL × 3rdparty 分析接线手册

> 状态：基础接线已实现；不代表 SAE、J-Lens 或 MDA 正式实验已经运行。
> 入口：python -m xrl_analysis

> 2026-09-20研究决策见 [XRL × RLVR](rlvr/README.md)：主字典采用共享Matryoshka BatchTopK，
> 增加base-only、普通BatchTopK与Temporal对照。2026-09-22 的单设备共享特征→GRPO→真实更新适配
> 已实现于 [`xrl_analysis.mechanisms`](rlvr/mechanism-experiments.md)；本页的第三方 MDA/EKFAC launcher
> 仍只是入口，不代表上游 CE/head objective 已适配本项目 RL，也不代表机制实验已经通过。

## 1. 接线结构

~~~text
Math RL (root verl)                 RAGEN agent RL
        │ stable sample/trajectory/state IDs │
        └──────────────────┬──────────────────┘
                           ↓
                analysis_artifacts/<experiment>/
          rollouts / gradients / checkpoints / representations
                           ↓
        SAE-Reasoning / Temporal-SAE / Jacobian Lens / MDA
                           ↓
             one-sample / one-state / group intervention
~~~

xrl_analysis 是轻量顶层包，不放在 verl 命名空间下，原因是数据准备和解释性工具不应仅为
执行路径检查就强制导入 Ray、vLLM 或训练依赖。

## 2. 第三方健康检查

~~~bash
python -m xrl_analysis doctor
python -m xrl_analysis doctor --json
python -m xrl_analysis doctor --strict
~~~

- source=ok：vendored 源码和 XRL 所需入口存在；
- runtime=ok：当前 Python 环境也具备该项目的可选依赖；
- --strict 在任一运行依赖缺失时返回非零状态。

各项目使用独立 Python 环境更安全，尤其不能在一个长期训练进程中混用 SAE-Reasoning 和 MDA
携带的不同 TransformerLens 实现。command 只打印隔离后的命令，run 才实际执行：

~~~bash
python -m xrl_analysis command sae train -- /path/to/sae.yaml
python -m xrl_analysis run sae train -- /path/to/sae.yaml

python -m xrl_analysis command tsae train -- --help
python -m xrl_analysis command mda influence -- --config /path/to/mda.yaml
~~~

## 3. 初始化统一产物目录

~~~bash
python -m xrl_analysis init-artifacts \
  --root /path/to/analysis_artifacts/EXP-004a \
  --experiment EXP-004a
~~~

主要目录：

~~~text
manifest/
rollouts/
gradients/
checkpoints/
representations/sae/
representations/temporal_sae/
representations/jlens/
attribution/
one_sample/
interventions/
~~~

若同一路径已有不同 manifest，初始化默认失败，防止不同配置混写；明确重建时才使用
--overwrite-manifest。

## 4. Math RL 日志与稳定 ID

RLHFDataset 现在保留已有 sample_id，否则根据 data_source + source_index + prompt +
environment_fingerprint 生成稳定 ID。每个 rollout 另外生成：

- rollout_group_index；
- rollout_index；
- trajectory_id。

其中 rollout_group_index 同时作为本 step 内的 exposure_index，避免同一个 sample 在同一批次重复出现时
产生 trajectory ID 冲突。ID 在 repeat 之后、DP balance 重排之前生成，随后作为 batch 字段一起重排。

启用离线 rollout/validation JSONL：

~~~text
trainer.rollout_data_dir=/path/to/analysis_artifacts/EXP-004a/rollouts/train
trainer.validation_data_dir=/path/to/analysis_artifacts/EXP-004a/rollouts/validation
~~~

训练 rollout JSONL 除 input/output/score 外可包含：

- difficulty / mix@k 字段；
- response entropy；
- response advantage mean；
- reference KL；
- response token count；
- sample/trajectory identity。

## 5. Analysis-only 梯度分解

配置示例：

~~~text
trainer.xrl_analysis.gradient.enabled=true
trainer.xrl_analysis.gradient.every=10
trainer.xrl_analysis.gradient.bucket_field=difficulty
trainer.xrl_analysis.gradient.buckets='[hard,medium,easy]'
trainer.xrl_analysis.gradient.include_all=true
trainer.xrl_analysis.gradient.artifact_dir=/path/to/analysis_artifacts/EXP-004a
~~~

bucket_field 必须是训练 Parquet 经 collate 后保留的一维字段；Math mix@k 数据通常使用 mix_label，
若数据中使用 difficulty，则按上例配置。未显式给 buckets 时会按字段实际取值稳定排序发现。

每次分析分别 backward：

- task actor loss；
- entropy term（系数非零时）；
- KL term（启用 KL loss 时）；
- total actor loss。

这里 entropy 与 KL 的 grad norm 均包含训练配置中的实际系数，表示它们对本次 optimizer update 的
真实贡献，而不是去系数后的纯几何梯度；task/entropy/KL/total 都按桶内实际样本归一化，
token-mean 模式按桶内 response token 数归一化，避免小桶的梯度被桶大小机械压低。

分析 batch 会设置 skip_optimizer_step=true，FSDP worker 不执行 optimizer step，也不推进
learning-rate scheduler。产物写到：

~~~text
gradients/step=<step>/bucket_metrics.jsonl
~~~

当前版本支持 text-only FSDP actor；multimodal 和 Megatron component analysis 尚未接入。

## 6. RAGEN

根入口已经统一为 3rdparty/RAGEN：

~~~bash
RAGEN_TASK=sokoban bash train_scripts/ragen_agentic_mixk_selection.sh
RAGEN_TASK=sokoban bash train_scripts/ragen_agentic_selection.sh
~~~

离线 mix@k 产物现在额外包含：

- environment_fingerprint；
- sample_id；
- agentic_initial_state_sha256；
- selection_fingerprint。

正式 RAGEN GPU 实验仍受 Math Gate M3 约束；当前接线只保证数据和代码契约一致。

## 7. Jacobian Lens

可以直接使用 XRL rollout JSONL 拟合 checkpoint-specific lens：

~~~bash
python -m xrl_analysis fit-jlens \
  --model /path/to/hf-checkpoint \
  --rollout-jsonl '/path/to/rollouts/validation/*.jsonl' \
  --output /path/to/analysis_artifacts/EXP-006/representations/jlens/step-100.pt \
  --layers 7,14,21 \
  --prompt-limit 100
~~~

输入文本会确定性去重，lens 旁边写入 prompt/model/source-layer manifest 和可恢复的 fitting
checkpoint。

## 8. SAE、Temporal-SAE 与 MDA 的当前边界

已经接通：

- 源码注册、路径解析和隔离启动；
- 统一 sample/trajectory/artifact contract；
- SAE/J-Lens/MDA 可消费的 rollout、checkpoint 和 gradient 入口；
- MDA RL bridge manifest 的字段验证。

仍需在对应实验阶段完成的算法适配：

1. SAE-Reasoning 原入口一次只加载一个 model checkpoint；跨 RL checkpoint 的 shared SAE
   需要增加 balanced activation stream，不能用多个独立 SAE 冒充对齐。
2. Temporal-SAE 原入口使用普通文本流；RAGEN 需要把 history 显式切成 observation/think/action/
   feedback/turn 段后再输入。
3. MDA 原目标是 next-token CE 下 attention head Q/K/V/O；正式 EXP-006 必须把 loss 换成冻结
   advantage/old-log-prob 的 PPO/GRPO actor objective，并把 probe 换成 SAE/J-Lens target。

这些适配没有完成前，CLI 只允许运行上游原始能力，不能把其输出写成 RL 样本—特征因果结论。
