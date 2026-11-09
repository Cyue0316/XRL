# 共享 SAE 实验代码与运行入口

2026-09-21。实现入口为 [`python -m xrl_analysis.sae`](../../xrl_analysis/sae/__main__.py)。这是代码准备与测试说明；没有启动新的 GPU 实验，也没有取得真实模型的 SAE 机制结果。正式训练前按项目规约登记对应实验组。

第四章 4.2–4.3 的全 checkpoint 批处理入口现为 `python -m xrl_analysis.feature_dynamics`，见[特征统计与轨迹手册](chapter4-feature-dynamics.md)。它扫描实际缓存和模型目录中的所有时点，复用冻结字典，补充缺失激活，并导出逐题统计、matched 比较和参考风格轨迹图；分析状态不限于训练共享 SAE 时的 25 个状态。

## 实现范围

| 步骤 | 命令 | 产物 / 约束 |
|---|---|---|
| 固定语料 | `freeze-bank` | 将显式 family/split 分配附到已有 token records；检查题目、family、完全相同 prompt tokens 的跨 split 泄漏；不按正确性筛选回答 |
| 交叉读取 | `extract` | 完整上下文 teacher forcing；精确零基 post-residual hook；分片 FP32 激活、位置索引、模型/语料/文件 hash |
| 均衡训练 | `train` | vendored Matryoshka BatchTopK；同一个全局仿射预处理；state→difficulty→question→response→position 均衡曝光；base-only 和 plain BatchTopK 对照 |
| 字典质量 | `evaluate` | 按难度和 segment 的 EV、NMSE、L0、dead latents、feature mean/firing；该命令不测 CE |
| 模型间变化 | `compare` | 同一文本和位置的 Δh、DΔz、Δr、变化重构误差、阈值 crossing 与特征变化 |
| 固定文本干预 | `intervene` | no-op、重构替换、feature scaling/ablation、donor feature restoration，测完整 response 的 CE 变化 |

T-SAE 仍使用独立的既有 Temporal adapter；本入口没有把 token-history temporal loss 混入跨 checkpoint 共享训练。
2026-09-22新增的[机制实验入口](mechanism-experiments.md)已将共享特征接到 J-Lens、GRPO 归因、真实更新、自由生成干预及 pathway 报告。
自动特征命名和正式科学 gate 不由 CLI 自动完成；此处的固定文本 CE 不代表自由生成能力。

## 环境

使用 Python **3.10+** 的独立分析环境，已有 `torch`、`numpy` 后安装：

```bash
python -m pip install -r requirements-analysis-sae.txt
python -m xrl_analysis.sae --help
```

本入口不需要安装 nnsight 或任何 TransformerLens fork。训练只在私有模块命名空间加载仓库内已固定的 dictionary/trainer 源文件，记录文件 hash，保留上游训练算法。适配层修正 geometric median 遇到重复点时的除零问题；不调用上游使用无限制 `torch.load` 的加载入口。

模型须先由 `verl.model_merger` 合并/导出为本地 HF **safetensors** 目录。激活使用 NPY、字典使用 NPZ，均以 `allow_pickle=False` 读取；所有输出拒绝覆盖。改变语料、位置、hook、训练池或字典配置时使用新目录和新 ID。

## 1. 输入与 split 合同

`records.jsonl` 每行是一条已冻结且未 padding 的完整 prompt+response。可读取 D1 `output_dynamics build-bank` 产物；正式 v2 应先按统一方案汇集参考解、base 与各训练臂输出，完成去重和来源预算冻结。D1 v1 的正确/错误配额选择不能冒充 v2 的无条件来源采样。

必须具备：

```json
{"sample_id":"math:q001","response_id":"math:q001:base:0","tokenizer_id":"frozen-tokenizer-hash","difficulty_initial":"frontier-hard","input_ids":[101,203,405,607],"response_start":2}
```

这里只是 schema 示例，数字不是可用于实验的真实 token。`response_start` 是完整序列中 response 的零基起点。实际所有模型须使用与这些 tokens 相同的 tokenizer/vocabulary；工具检查 token 合同一致，不将一个手写 tokenizer ID 视为语义兼容的证明。来源、score、截断情况等已有字段会保留。

可附 `token_segments`，与 `input_ids` 等长，标签为 `prompt/response/reasoning/answer/format/eos`。没有标注时只区分 `last_prompt` 与 `response`，不根据连接词猜测推理段。

`assignments.jsonl` 为每道题指定一个用途；同一题所有回答必须同组，近重复 family 也必须同组：

```json
{"sample_id":"math:q001","family_id":"math-family:001","split":"fit"}
```

split 只允许 `fit / validation / discovery / confirmation`。v2 的 2000/250/500/500 是目标题数，不会在数据不足时自动借用最终评测或 confirmation。调用方先审计 MATH-500、训练集、原 probe、其他最终评测的 ID/文本/近重复排除，再提供分配；代码不会仅凭题目 ID 宣称已完成语义去重。

```bash
SAE_OUT=/path/to/EXP006/shared_sae_v2
python -m xrl_analysis.sae freeze-bank \
  --records /path/to/records.jsonl \
  --assignments /path/to/assignments.jsonl \
  --excluded-ids /path/to/training_and_final_eval_ids.txt \
  --max-positions 128 --selection-seed 42 \
  --output "$SAE_OUT/bank"
```

每条文本固定保留最后一个 prompt token，以及最多 127 个由稳定哈希选择的 response token 位置。这只是缓存抽样预算，不截断 LM 输入。位置选择与正确性、checkpoint 无关；若要全 token 缓存，提前把 `--max-positions` 设置为覆盖最长序列的值。稀有 EOS/格式位置是否入选以冻结位置清单为准。

## 2. 每个 checkpoint 交叉读取同一 bank

`base_state.json` 示例：

```json
{"state_id":"base","kind":"base","arm":"base","seed":0,"trainer_step":0}
```

RL 状态如 `{"state_id":"frontier_only/seed42/step16","kind":"rl","arm":"frontier_only","seed":42,"trainer_step":16}`。这里的 step 是 trainer iteration，未假定它等于 optimizer update。

```bash
python -m xrl_analysis.sae extract \
  --bank "$SAE_OUT/bank" --model /path/to/Qwen2.5-Math-1.5B \
  --state /path/to/base_state.json --layer middle \
  --device cuda --dtype bfloat16 --max-length 8192 \
  --output "$SAE_OUT/activations/base"
```

`middle` 从模型的实际层数计算零基 index，缓存 manifest 保存精确 `model.layers.N`。所有 forward 均从序列开头读起；过长输入报错，不默默切块或截断。当前采用一条完整文本一次 forward，以保证因果历史和位置最容易核对；缓存默认每 65,536 个位置分片。

依次为 `base + 六臂 × {4,16,64,116}` 的 seed42 状态执行，共 25 个去重状态。缺失 checkpoint 不插值。43/44 后续读取同一 bank 并使用已冻结字典。模型权重和配置会做文件 hash，额外 I/O 属于可追溯成本。

`caches.json` 是缓存目录数组，相对路径以该 JSON 所在目录为基准，也接受显式绝对路径：

```json
["activations/base","activations/frontier_only_seed42_step16","activations/matched_frontier_seed42_step16"]
```

上面仅是工程校准的小例子。正式共享字典应列齐预定 25 个状态；训练会拒绝重复 state ID、重复模型指纹、不同 bank/hook/文本/位置。不将一个三状态试跑称为完整共享字典。

## 3. Pilot、正式训练和对照

```bash
python -m xrl_analysis.sae train \
  --cache-list "$SAE_OUT/caches.json" --config config/analysis/sae_pilot.json \
  --k 32 --seed 42 --device cuda --output "$SAE_OUT/pilot_k32_seed42" --dry-run

python -m xrl_analysis.sae train \
  --cache-list "$SAE_OUT/caches.json" --config config/analysis/sae_pilot.json \
  --k 32 --seed 42 --device cuda --output "$SAE_OUT/pilot_k32_seed42"
```

用 `--k 16/32/64` 分别运行 2M exposures pilot；只根据独立 validation 的质量、实际 L0 与 CE 影响选择。随后用 [`sae_formal.json`](../../config/analysis/sae_formal.json) 的 20M exposures，显式传入选定 `--k`，用两个 SAE 初始化 seed。配置中的 k=32 只是起点，不表示已经完成选择。

- 同架构 base-only：增加 `--base-only`，只用唯一 base cache 的 fit 激活。
- 同共享训练池 plain BatchTopK：增加 `--architecture batchtopk`。
- 控制训练/预处理曝光和实际 forward 成本分别登记；不把重复 exposure 写成 distinct token 数。

每个 run 从 fit-only 均衡流取得 16,384 次预处理曝光，计算一个中心向量和标量 RMS，然后冻结并用于所有状态。预处理采样 seed 固定为 0，使同一训练池的不同 k/SAE seed 使用相同仿射变换；base-only 的变换也只取 base，不能借用 RL 状态。正式主训练曝光严格为给定总数，最后一个 batch 可较小。

2M/4096 对应 489 步，阈值从 step>24 开始更新，避免上游默认 step1000 在 pilot 中永不触发。保存前检查阈值已初始化且有限；推理始终使用冻结标量阈值，绝不按当前 batch 重新 TopK。NPZ、配置、预处理、源 cache IDs、vendor hash、运行日志与字典 ID 一同保存。当前不支持训练中断续跑，失败时保留未完成目录供诊断，重新运行使用新目录。

## 4. 质量与变化量评测

```bash
python -m xrl_analysis.sae evaluate \
  --dictionary "$SAE_OUT/pilot_k32_seed42" --cache "$SAE_OUT/activations/base" \
  --split validation --device cuda --output "$SAE_OUT/quality_base"

python -m xrl_analysis.sae compare \
  --dictionary "$SAE_OUT/pilot_k32_seed42" \
  --old "$SAE_OUT/activations/base" --new "$SAE_OUT/activations/frontier_only_seed42_step16" \
  --split discovery --noise-floor 0.000001 --device cuda \
  --output "$SAE_OUT/change_base_to_frontier16"
```

所有统计先平均同一 response 的位置，再平均同题回答，最后跨题平均；按难度和 segment 分 cell。`features.npz` 的行与 `report.json` 的 `cells` 一一对应，列为冻结字典 feature ID。

状态 NMSE 为 E||h−ĥ||² / E||h||²；EV 用中心化方差作分母。变化量 NMSE 为 E||Δh−scale·Δz·W_dec||² / E||Δh||²。两种指标分别报告；变化小于给定噪声尺度时返回 `change_resolved=false` 和 `delta_nmse=null`，不把 0/0 写成完美解释。`--noise-floor` 是配置值，应先通过相同模型重复推理校准，示例不构成已验证的容差。

按 validation 预先冻结 EV/CE 等质量阈值后才解释 discovery 的候选，确认时保持同一 dictionary ID。当前报告不会自动宣布 gate 通过，top feature 也只是均值变化排名，不能直接命名为推理能力。

## 5. CE 与特征干预

```bash
python -m xrl_analysis.sae intervene \
  --dictionary "$SAE_OUT/pilot_k32_seed42" --model /path/to/merged_checkpoint \
  --bank "$SAE_OUT/bank" --split validation --mode reconstruct \
  --device cuda --dtype bfloat16 --output "$SAE_OUT/reconstruction_ce.json"
```

对同一个设置分别运行：

- `--mode noop`：重复 forward 的数值基线。
- `--mode feature-scale --features 12 37 --scale 1`：自身 patch，应与 no-op 等价。
- `--mode feature-scale --features 12 37 --scale 0`：消融指定特征；0.5 等值提供低剂量对照。
- `--mode restore --features 12 37 --donor /path/to/aligned_donor_cache`：把特征恢复为 donor 在完全相同文本/位置上的值。

feature 操作为 `h′ = h + scale_global·(z′_F−z_F)W_dec,F`，保留原重构残差。`reconstruct` 则是单独的完整重构替换质量对照。只在 bank 中冻结的位置 patch，再测整条 response 的平均 CE，报告 `delta_ce=CE_changed−CE_baseline`；因此它并非“所有 token 全部替换”的 CE 结果。每项输出还记录权重指纹、字典 ID、特征、剂量、split 与 donor。

## 测试与正式实验边界

测试入口为 [`tests/analysis/test_shared_sae.py`](../../tests/analysis/test_shared_sae.py)，包含合成激活和随机初始化 tiny Qwen2 的离线集成测试；不下载模型，不使用正式题目，不占用新的 EXP 编号。覆盖 split/语料 hash、缓存对齐、冻结阈值批次不变性、训练曝光计数、三种配置、变化量零分母、完整因果上下文与 no-op/self/donor patch。

本次在独立 Python 3.12 / torch 2.6.0 / transformers 4.51.3 / einops 0.8.1 环境运行 `python -m pytest -q tests/analysis --tb=short`：**38 passed，5 subtests passed**。新模块与测试文件的 Ruff 检查通过。没有改动训练主环境；测试覆盖 CPU 和 tiny 模型，不能据此声明 CUDA/bfloat16 验收通过。

真实 Qwen2.5-Math-1.5B 的 CUDA/bfloat16 数值容差、完整固定语料、25 状态覆盖、字典质量和干预结果仍需要实际运行与实验记录。代码准备完成不等于这些实验已经通过。
