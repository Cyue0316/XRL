# SAE → GRPO attribution → real updates → feature pathway：运行入口

2026-09-22。代码入口为 `python -m xrl_analysis.mechanisms`，与既有
`python -m xrl_analysis.sae` 共用 bank、冻结字典、hook 和模型标识。
本页记录工程实现与离线测试；没有启动真实 GPU 实验，也没有通过正式科学 gate。
正式运行仍按 [统一方案](README.md) 的 D3–D9 顺序登记实际实验。

## 1. 已实现的连接

| 命令 | 输入 → 输出 | 解释边界 |
|---|---|---|
| `freeze-target` | bank + dictionary + 特征/位置规则 → 带 hash 的目标定义 | 选型在 discovery 完成；后续不能静默换特征、字典、split 或位置 |
| `freeze-gradient` | anchor + 冻结 target → target 全参数梯度 .pt + hash sidecar | 供分片 `score --target-gradient` 共用同一梯度向量；digest/参数集/有限性校验，拒绝覆盖 |
| `target-check` | 冻结目标 + anchor → 参数梯度、中心差分、阈值 crossing、实际扰动范数 | 输出数值诊断，不把零梯度/低精度噪声自动判为通过 |
| `cards` | 同一字典/缓存/bank → 高低激活上下文与原坐标 decoder norm | 候选解释材料；不自动给特征冠以推理能力名称 |
| `lens` | 同一 anchor 的 J-Lens + SAE decoder → 词表排名与 direct-unembedding 对照 | 语义辅助；不是目标输出的精确 Jacobian |
| `output-link` | 固定上下文 + decoder 方向 → 精确局部输出导数与低幅干预差分 | 固定 checkpoint 的全 response mean logp；不解释全部 checkpoint 差异 |
| `sample` | 固定 anchor + 训练题 → 完整 G-rollout groups | screening/calibration/curvature 分开命名；每组重新采样 |
| `freeze-groups` | 已有完整 token/loss 记录 → 不可覆盖、可校验的 group artifact | 不从文本猜测历史 old logp 或 optimizer state |
| `score` | 固定 feature target + 完整 GRPO groups → task/KL/entropy/total 分数 | 主分数是局部 SGD 内积；可选阻尼 Hessian 对照，非 Adam 实际更新 |
| `select` | 逐题/多 group 分数 → positive、negative、norm/random-matched 短名单 | 同难度、reward、有效组率、长度和 norm 匹配；缺失对照显式留空 |
| `calibrate` | 独立新 group + 同一模型/optimizer 起点 → 预测与真实一步 ΔF | total/task-zero 成对校准；保留 momentum、decay、clipping；no-update 为零变化基线 |
| `marginal` | 同一个背景 batch + w±ε → 中心差分 | 仅改 task 权重，保持原顺序、分母、组内 advantage 和 optimizer 起点 |
| `run` | 单题或混合 prompt 日程 → fresh-group 在线更新、剂量快照、安全续跑 | 单设备 HF restart；一份日程元素对应一次完整 optimizer update |
| `generate-eval` | held-out prompts + 可选特征干预 → 逐次生成与平均成功率 | 只看当前可见前缀；平均成功率不是 pass@k |
| `pathway` | 两个训练分支的固定文本干预报告 → 数据处理×feature干预 2×2 | 推理期特征依赖，不宣称唯一训练中介 |

主关系是 `x → Δθ → F_j → Y`：`F_j` 由冻结 SAE 定义，
`score`/`calibrate` 计算来源题对这个相同目标的作用，`output-link`/干预检验特征与输出的联系。
J-Lens 不参与 feature target 求导，也不替代局部 `∂Y/∂h`。

## 2. 环境与实际支持范围

沿用 [SAE 环境](sae-experiments.md#环境)：Python ≥3.10、torch、numpy、transformers、safetensors。
真实采样/生成评测另外需要**与训练时一致版本的 `math-verify`**；调用的是仓库
`verl/utils/reward_score/math_verify.py`。缺少依赖直接失败，不转换成全零 reward。
运行产物记录实际包版本、机制模块源码 hash、bank/dictionary/target/model 标识。

本入口加载本地 merged HF safetensors，禁止 remote code/隐式下载，模型参数与优化器使用 fp32。
CUDA 运行需要容纳 actor、固定 reference、反向图和 optimizer；target 梯度与分支备份放 CPU，
因此还需要主机内存。它是用于受控机制实验的实现，**不保证 1.5B/长上下文可在小显存卡运行**。
未实现分布式 offload、FSDP optimizer shard 转换或原训练逐子步精确回放；不能据此宣称恢复了旧 Adam 状态。

默认读取 [`mechanisms_restart.json`](../../config/analysis/mechanisms_restart.json)：G=8、温度1、
PPO dual clip、low-var KL、AdamW、恒定 lr、microbatch=1。正式实验前按 resolved run config 审计并冻结。
`loss_aggregation=token-mean, accumulation=verl-static` **在 microbatch=1 时等于先每条 response 求均值再平均**；
这是当前 actor 的 microbatch loss/gradient_accumulation 语义，不能误写成整个组的 token 均值。
`global-tokens` 是另一个明确的对照口径。只支持 vanilla PPO loss、outcome GRPO、完整单次更新 batch，
不支持 KL-in-reward、动态 packing/DDP reduction 的历史重建或多轮环境 trajectory。

默认全参数归因。资源不足可用重复的 `--parameter-prefix` 限定参数；scope 写入报告，
这种结果是所选参数子空间的结果，不能冒充全模型作用。

## 3. 冻结目标与数据

先完成 SAE 字典质量和变化量质量检查。在 discovery 上选择 feature/小簇，再创建 JSON，示例：

```json
{"features":[0],"weights":[1.0],"split":"discovery","segments":["reasoning","response"],"mode":"hard"}
```

这里的 feature 0 **仅展示文件格式**，不是预选科学目标。`preactivation` 是另名代理目标；
不能在 confirmation 失败后静默替换 `hard`。均值按位置→response→question 聚合；没有指定 segment 的 response 排除，
位置清单保存在目标定义中。主目标的 hard activation、firing rate 也随更新报告。

以下路径变量均需指向真实产物；所有输出拒绝覆盖：

```bash
MECH_BANK=/path/to/frozen_bank
MECH_DICT=/path/to/frozen_dictionary
MECH_ANCHOR=/path/to/merged_anchor
MECH_BASE=/path/to/original_base_reference
MECH_TOK=/path/to/local_tokenizer
MECH_OUT=/path/to/new_mechanism_artifacts
MECH_CFG=config/analysis/mechanisms_restart.json

python -m xrl_analysis.mechanisms freeze-target \
  --bank "$MECH_BANK" --dictionary "$MECH_DICT" --spec /path/to/target-spec.json \
  --output "$MECH_OUT/target.json"

python -m xrl_analysis.mechanisms target-check \
  --model "$MECH_ANCHOR" --bank "$MECH_BANK" --dictionary "$MECH_DICT" \
  --target "$MECH_OUT/target.json" --config "$MECH_CFG" --device cuda \
  --epsilon 0.01 0.003 --output "$MECH_OUT/target-check.json"
```

训练 prompt JSONL 每行需要 `sample_id, family_id, tokenizer_id, difficulty_initial, prompt_ids, ground_truth`。
`prompt_ids` 已包含冻结模板/BOS 等完整输入；五层难度沿用离线标签。
训练候选会与整个 observation bank 按 ID、family、完全相同 prompt tokens 排除重叠。
`tokenizer_id` 必须与 bank 相同；调用方负责真实 tokenizer/template 的语义对应，运行时另外记录词表 hash。

已有 token-level rollout 导入 `freeze-groups` 时，每条需要：

- 身份：上述 sample/family/tokenizer/difficulty，`group_id, trajectory_id, actor_id, reference_id, phase, rollout_seed`。
- 完整 `input_ids`、非空 prompt 后的 `response_start`，以及长度等于 response 的
  `response_mask, old_log_probs, ref_log_probs, advantages`。
- `reward`：同一 group 由完整 G 条 outcome reward 按当前实现的 sample std（ddof=1）重算 advantage 并核验。

同题不同 exposure 使用不同 group/trajectory ID；绝不按 sample_id 合并 groups。
历史缺字段的日志应另行标记 surrogate，不能通过此入口伪造完整记录。

## 4. 特征解释与 J-Lens

```bash
python -m xrl_analysis.mechanisms cards \
  --bank "$MECH_BANK" --dictionary "$MECH_DICT" --cache /path/to/activation_cache \
  --features 0 --output "$MECH_OUT/cards.json"

python -m xrl_analysis fit-jlens --model "$MECH_ANCHOR" --tokenizer "$MECH_TOK" \
  --rollout-jsonl /path/to/anchor_text.jsonl --fields input,output \
  --layers 13 --dtype float32 --output "$MECH_OUT/lens.pt"

python -m xrl_analysis.mechanisms lens --model "$MECH_ANCHOR" \
  --dictionary "$MECH_DICT" --lens "$MECH_OUT/lens.pt" --tokenizer "$MECH_TOK" \
  --features 0 --device cuda --output "$MECH_OUT/feature-lens.json"

python -m xrl_analysis.mechanisms output-link --model "$MECH_ANCHOR" \
  --bank "$MECH_BANK" --dictionary "$MECH_DICT" --features 0 \
  --dose 0.001 --device cuda --output "$MECH_OUT/output-link.json"
```

所有示例的 feature 0 和 layer 13 均需替换成字典中的实际选定值。
新版 `fit-jlens` 记录模型和 lens 文件 hash；旧版无这些字段的 lens 需重新拟合/独立审计，不能猜测对应关系。
J-Lens 的拟合语料可截到其显式 `max-seq-len`，这是辅助 lens 的拟合协议；
SAE target/GRPO teacher forcing 始终保留完整历史，超长直接报错。

## 5. 归因、独立校准与曲率对照

```bash
python -m xrl_analysis.mechanisms sample --model "$MECH_ANCHOR" --reference "$MECH_BASE" \
  --tokenizer "$MECH_TOK" --prompts /path/to/candidates.jsonl --bank "$MECH_BANK" \
  --config "$MECH_CFG" --groups-per-prompt 4 --phase screening --seed 42 --device cuda \
  --output "$MECH_OUT/screening"

python -m xrl_analysis.mechanisms freeze-gradient --model "$MECH_ANCHOR" --bank "$MECH_BANK" \
  --dictionary "$MECH_DICT" --target "$MECH_OUT/target.json" --device cuda \
  --output "$MECH_OUT/target-gradient.pt"

python -m xrl_analysis.mechanisms score --model "$MECH_ANCHOR" --bank "$MECH_BANK" \
  --dictionary "$MECH_DICT" --target "$MECH_OUT/target.json" --groups "$MECH_OUT/screening" \
  --target-gradient "$MECH_OUT/target-gradient.pt" \
  --config "$MECH_CFG" --device cuda --output "$MECH_OUT/influence.json"

`freeze-gradient` 一次算出 frozen target 的全参数梯度（带 hash sidecar、拒绝覆盖）；
分片 score 用 `--target-gradient` 复用同一向量，每 shard 省去梯度重算，报告记录
`frozen_gradient_sha256`。组内 `entropy_coefficient=0` 时 entropy 分量按精确零报告
（不再为其做 backward），等价关系见源码注释与单测。

```bash
python -m xrl_analysis.mechanisms select --report "$MECH_OUT/influence.json" \
  --count 1 --seed 42 --output "$MECH_OUT/shortlist.json"
```

按短名单导出相同格式的 `shortlist-prompts.jsonl`；不要自动把缺失负向或近零对照用无信号题补齐。
初筛每题4组、精排16组是组作用的分布，仍逐组计算，不能并成32/128-rollout大组。

```bash
python -m xrl_analysis.mechanisms sample --model "$MECH_ANCHOR" --reference "$MECH_BASE" \
  --tokenizer "$MECH_TOK" --prompts /path/to/shortlist-prompts.jsonl --bank "$MECH_BANK" \
  --config "$MECH_CFG" --groups-per-prompt 4 --phase calibration --seed 142 --device cuda \
  --output "$MECH_OUT/calibration-groups"

python -m xrl_analysis.mechanisms calibrate --model "$MECH_ANCHOR" --bank "$MECH_BANK" \
  --dictionary "$MECH_DICT" --target "$MECH_OUT/target.json" --groups "$MECH_OUT/calibration-groups" \
  --screening-report "$MECH_OUT/influence.json" --config "$MECH_CFG" --device cuda \
  --output "$MECH_OUT/calibration.json"
```

校准强制检查同一 actor/reference/target/loss/参数集合，以及与 screening 不重叠的新采样 seed。
报告 `∇FᵀΔθ`、实际 ΔF、梯度和更新范数、clipping、符号一致性、相关性与误差。
total/task-zero 每次重置相同模型与 optimizer 状态；后者仍执行真实 optimizer step。
这些数值和随机/匹配基线是否满足预登记 gate，须在独立 validation/calibration 中验收；CLI 不自动宣布机制成立。

可选 `score --curvature-groups <artifact> --damping <positive>` 使用完整冻结 GRPO loss 的
阻尼 Hessian-vector products + CG，默认最多2M个选定参数。它不是 MDA/EKFAC，也不是 Fisher；
遇非正曲率或残差未收敛直接失败。需要扩大参数上限时显式使用 `--max-curvature-parameters`，
并校准所选 scope。曲率分数 `−∇Fᵀ(H+λI)⁻¹g` 不乘 SGD lr，作为局部 upweighting 对照单列，不能冒充 Adam 更新。

## 6. 单题、多题日程与恢复

一步校准和特征功能检查通过后，从同一个 anchor **分别启动**每条候选/对照分支：

```bash
python -m xrl_analysis.mechanisms run --model "$MECH_ANCHOR" --reference "$MECH_BASE" \
  --tokenizer "$MECH_TOK" --prompts /path/to/shortlist-prompts.jsonl --prompt-id selected-prompt-id \
  --steps 64 --stop-after 4 --doses 0 1 4 16 64 --condition total --seed 242 \
  --bank "$MECH_BANK" --dictionary "$MECH_DICT" --target "$MECH_OUT/target.json" \
  --config "$MECH_CFG" --device cuda --output "$MECH_OUT/positive"
```

每步当前策略 fresh G 条、组内重算 advantage、一轮完整 batch 的单次 optimizer update。
`--condition task-zero` 在自身在线轨迹中保留其余更新项；`no-update` 不训练，记录实际0次更新。
相同 seed 可配对，但后续策略变了，生成内容不保证相同。按实际生成 tokens、优化 tokens、optimizer steps 分别记账。
首轮主分支/对照数量与 rollout 预算继续按总方案，不由这个单分支 runner 自动选择科学矩阵。

继续到16步时重用完整64步日程和原配置，换：

```text
--model <positive>/step_4/model
--optimizer-state <positive>/step_4/optimizer
--stop-after 16
--output <新的续跑目录>
```

保存的是 merged safetensors + JSON/safetensors optimizer，恢复时校验权重、参数名、配置、reference、
日程、target、seed。逐 step/slot 的随机种子可重现，不依赖未保存的 Python 全局 RNG；lr 恒定，无隐式 scheduler。
续跑功能只适用于本入口导出的状态，不能直接传旧 FSDP optimizer shard。

混合训练使用 `--schedule schedule.json` 替代 `--prompt-id`，格式为
`[["q1","q2"],["q3","q1"]]`（两次更新、每次两个 prompt groups）。预先为各条件冻结同长度、同难度槽位日程，
替换样本时显式补 matched exposure；`--task-weights weights.json` 可改变指定 sample 的 task 权重而不改变分母。
仅保持槽位数不保证实际 tokens 成本相同，报告中保留差异。背景局部导数用 `marginal --group-id ...`，不要与在线总效应混报。

## 7. 固定文本和自由生成干预

固定文本使用已有 `sae intervene --mode feature-scale --features ... --scale 0`，
分别在 positive 与 matched checkpoint 上生成报告，再运行：

```bash
python -m xrl_analysis.mechanisms pathway \
  --positive /path/to/positive-ablation.json --matched /path/to/matched-ablation.json \
  --output "$MECH_OUT/pathway.json"
```

工具按 response ID 严格配对，计算 `(Y_positive,intact−Y_matched,intact)−(Y_positive,ablated−Y_matched,ablated)`，
再按题汇总。仍需相同层的等 norm/频率特征对照、低剂量、no-op 和恢复对照来排除普遍破坏。

自由生成入口示例：

```bash
python -m xrl_analysis.mechanisms generate-eval --model /path/to/branch_checkpoint \
  --tokenizer "$MECH_TOK" --prompts /path/to/heldout-prompts.jsonl --samples-per-prompt 32 --seed 342 \
  --dictionary "$MECH_DICT" --features 0 --feature-scale 0 \
  --config "$MECH_CFG" --device cuda --output "$MECH_OUT/generated-ablation.json"
```

省略 dictionary/features 得到 intact 基线；scale=1 用于 self/no-op 检查。
这里 patch 当前可见的 last-prompt/response prefix，禁用 KV cache 以保持每次完整前向的干预语义，
不使用正确答案或未来标签选择 mask。该入口因此优先保证语义清楚，尚未做高吞吐优化。
每个 dose 的生成评测需单独调度；固定 CE、采样成功率和训练题 reward 是不同 endpoint。
停止阈值及正式统计检验按方案预登记，本 runner 不自行引入或宣称通过科学阈值。

## 8. 离线验证

```bash
python -m pytest -q tests/analysis
ruff check xrl_analysis/mechanisms xrl_analysis/jlens_bridge.py xrl_analysis/sae tests/analysis/test_mechanisms.py
```

测试使用合成 bank 和随机初始化 tiny Qwen，覆盖仓库实际 PPO/GRPO/KL 表达式与梯度、microbatch reduction、
目标有限差分、真实 SGD/Adam 更新、动量下 task-zero、优化器安全读回、完整 group/family 隔离、
Hessian-CG、J-Lens 实际拟合/读出、输出方向干预、fresh sampling、在线训练与中断续跑、CLI 参数与不可覆盖产物。
测试不下载真实模型，不消耗正式实验题，也不新增 EXP 编号。数学 verifier 的科研一致性和大模型/GPU性能仍需真实环境验收。
