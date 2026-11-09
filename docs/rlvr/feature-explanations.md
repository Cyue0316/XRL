# SAE 特征解释：上下文、J-Lens 与验证

入口为 `python -m xrl_analysis.feature_explanations`，模板为
[`chapter4_feature_explanations.json`](../../config/analysis/chapter4_feature_explanations.json)。
它消费已经完成的 discovery learning dynamics 分析，不重新训练 SAE，也不在 confirmation 上挑特征。
这是代码与实验设计说明；正式 GPU 运行前仍须按 `AGENT.md` 登记真实实验。

## 解释链路与边界

1. 从 dynamics `summary.json` 读取冻结的 feature IDs、所有实际 checkpoint 的曲线、endpoint / transient 选择证据。
2. 在 discovery split 上生成上下文卡片。每题最多一个高激活例子；低激活例子必须来自另一题，匹配
   `difficulty_initial × segment × 相对 response 位置区间`，且激活更低。没有匹配对象就明确留空。
   卡片显示前文、高亮当前 token 和后文；后文只供阅读，不用于干预位置选择。
3. 在同一份 **fit split 的精确 bank token IDs** 上，分别拟合 base 和 checkpoint J-Lens。
   每题预先确定一条 response，按观察难度轮转取样；固定文本前缀可按 `max_seq_len` 截断，所有模型完全相同。
   不经过 decode → tokenize，不引入额外 BOS，不使用模型各自生成的语料。
4. 固定 base 模型和 base lens 的关键词作为共同语义参照。checkpoint lens 使用同一 decoder 方向，
   展示下游读出变化，并报告与 base 的正/负 top-k token Jaccard。直接 unembedding 结果作为对照。
   词表读出包含 Jacobian、最终归一化及 LM head 的共同变化，不能把差异全部归因于 Jacobian。
5. 在预先冻结的 validation 或 confirmation 题上计算精确局部导数、中心有限差分及干预。
   每题固定一条 response，干预仅作用于配置的 segment 中原本保留的位置，使用完整文本历史。
6. 汇总为逐特征 HTML 与 JSON：共享关键词、全 checkpoint 曲线、各锚点读出、上下文、逐题导数、
   目标特征和匹配控制特征的干预结果，以及可选的自由生成结果。

**J-Lens 关键词是辅助语义提示，不能直接命名为“验证答案”“回溯”等功能。**
报告中的 `candidate_label` 保持 `null`，需要研究者根据 discovery 例子先提出行为假设，再做独立验证。
不要为得到期望标签反复查看 confirmation、修改筛选规则或差分容差。需要调试/校准时先使用 validation。

### J-Lens 的具体定义

复用仓库固定版本的 `3rdparty/jacobian-lens/jlens/fitting.py`：对于每个输出维度，在所有有效目标位置注入
cotangent，求对源层激活的梯度，再对有效源位置取均值；最后对各条 fit 文本取平均。
它包含后续 token 对当前位置的依赖，不是逐 token 对角 Jacobian。
默认跳过最初 16 个位置和最后一个位置；SAE hook 必须在最终 decoder layer 之前。

用原坐标 decoder 方向 `d_f = scale × W_dec[f]` 计算 `J @ d_f`，再经模型最终 norm 和 LM head 排序。
这把方向当作虚拟 residual，**不是某个真实上下文的精确 logit 导数**。
拟合的数值矩阵保存为 `jacobian.npy`，无 pickle；同一 base lens 只拟合一次。

### 干预与数值检查

- `output_link` 的目标是完整固定 response 的 mean log probability。
  在该 segment 的所有冻结位置沿 `d_f` 加同一个小系数，比较 autograd 投影和中心有限差分。
  `dose` 及 `fd_atol + fd_rtol × |finite_difference|` 必须在独立校准后冻结；模板值不是已验证的科学阈值。
- 特征缩放为 `h' = h + (scale - 1) z_f d_f`，保留其他特征与原始重建残差。
  默认 scale 为 0、0.5、1、1.5；分别有 no-op 与 scale=1 自检。
- `restore-base` 将当前 checkpoint 的特征系数换成同文本、同位置的 base 系数，不替换整个 hidden state。
  base checkpoint 自身不重复做恢复。缓存和解释模型的 dtype 均记录；缓存较低精度会引入恢复误差。
- 控制特征只根据 **base discovery** 的 firing rate 与原坐标 decoder norm 匹配，
  排除所有目标与已用控制，不使用 held-out 效果挑控制。找不到满足倍率上限的控制就记录缺失，不放宽规则。
- 输出正 `ΔCE` 表示固定 response 变得更不可能，不能解释为生成准确率下降。
  自检或差分检查失败时仍保留原始结果，但 HTML 显示失败，不能据此作机制结论。
- 当前干预结果是描述性的逐题结果与等题权均值，没有多重检验或置信区间，也没有自动计算训练中介效应。
  尚不能据此声称 feature 专属于某难度、两个特征功能等价，或解释了难度训练收益。

## 最小运行流程

使用已有 analysis Python 环境，依赖与 `requirements-analysis-sae.txt` 相同；无需 API key 或远程解释服务。
先修改模板中的 dynamics 路径、tokenizer 路径、**实际 bank `tokenizer_id`** 和兼容性核查说明。
词表包含这些 token IDs 只是最低检查，tokenizer 的 revision/template 兼容性仍需来自 bank 构造记录。

```bash
python -m xrl_analysis.feature_explanations freeze \
  --config /path/to/resolved-feature-explanations.json \
  --output /path/to/new-explanations-run

python -m xrl_analysis.feature_explanations status \
  --plan /path/to/new-explanations-run

python -m xrl_analysis.feature_explanations run \
  --plan /path/to/new-explanations-run

python -m xrl_analysis.feature_explanations summarize \
  --plan /path/to/new-explanations-run \
  --output /path/to/new-explanations-report
```

打开 `new-explanations-report/index.html`，可展开每个 checkpoint 的上下文卡片。
`report.json` 保留完整逐题证据；`jobs/model-<state-key>/jacobian.npy` 是对应 J-Lens。
所有输出目录均须新建，不能写到冻结输入目录中。新模块没有修改已有 dynamics/SAE 源码，
因此不会仅因新增解释模块而让旧 dynamics plan 的源码哈希失效。

### seed 42 的 116 个 checkpoint

动态曲线直接包含已完成 dynamics 报告中的全部 checkpoint。默认只对 **base、step 116、所选 transient 的 peak step，
以及精确同 step 的 matched 对照** 拟合 J-Lens、生成卡片和做干预。缺失锚点逐项记录，绝不拿邻近 step 替代。
`include_peaks` 需要 dynamics selection 中保存了 transient 候选证据；显式 feature IDs 没有该证据时不会猜峰值。

如果只想补齐每个 checkpoint 的上下文，将 `cards.scope` 改为 `all`；它复用原有激活缓存。
如果希望每个 checkpoint 都做 J-Lens 和干预，把 **实际 trainer step 清单** 写入 `anchors.steps`。
checkpoint 数量 116 不代表实际 step 必然是 1–116，应从 dynamics plan 的 inventory/states 读取。
`anchors.arms` 与 `seeds` 控制所选训练条件；base 始终包含。

J-Lens 对每条 fit 文本约需一次前向及 `ceil(hidden_size / dim_batch)` 次反向，
逐 checkpoint 成本明显高于从缓存计算动态。默认不加载多个模型；`float32` 便于导数校验，显存不足可调整
`dim_batch`、fit 文本长度和预先冻结的样本数。`bfloat16` 是可选项，但小剂量差分可能被量化吞没，不能为通过检查事后放宽容差。

### 权重来源、续跑与多 GPU

卡片需要已验证的缓存；模型任务需要与该缓存 **model fingerprint 完全相同** 的本地 HF 权重。
优先使用 dynamics 已准备的模型；有来源 fingerprint 的 FSDP 可安全合并后核验。
如果旧缓存未关联权重，可通过 `model_overrides` 提供 `{ "state-实际哈希": "/path/to/matching/hf" }`。
仅坐标、名称相同不构成权重相同；不匹配会在 freeze 阶段拒绝。

```bash
# 两个独立终端，每张 GPU 一个 worker，workers 总数保持一致。
CUDA_VISIBLE_DEVICES=0 python -m xrl_analysis.feature_explanations run \
  --plan /path/to/new-explanations-run --workers 2 --worker-index 0
CUDA_VISIBLE_DEVICES=1 python -m xrl_analysis.feature_explanations run \
  --plan /path/to/new-explanations-run --workers 2 --worker-index 1
```

`--max-jobs 1` 可按任务预算分批执行；重新运行会核验并跳过已完成任务。
worker 的 `complete` 只表示其分配任务完成，`status` 查看全局，`summarize` 必须全部完成。
当前续跑粒度是整个卡片/模型任务，不在单次 J-Lens 内保存反向计算进度。
中断留下的目录会被明确标为 partial，不能静默覆盖；确认无活跃进程后，将该失败任务目录及遗留 lock 移到
运行目录之外保存，再重跑，或冻结到全新的输出目录。输入、代码和已完成数值产物发生变化都会被拒绝。

## 可选自由生成验证

默认 `generation: null`，报告准确标记“未测量”。启用时在配置中添加：

```json
{
  "generation": {
    "prompts": "/path/to/heldout-prompts.jsonl",
    "excluded_prompts": "/path/to/training-exclusions.jsonl",
    "samples_per_prompt": 8,
    "seed": 42,
    "sampling": {
      "max_new_tokens": 2048,
      "max_length": 8192,
      "temperature": 1.0,
      "top_p": 1.0,
      "top_k": 0
    }
  }
}
```

每条 prompt 需 `sample_id`、`family_id`、`difficulty_initial`、`tokenizer_id`、`prompt_ids`、`ground_truth`，
且身份、难度及 prompt token 必须与配置的 held-out bank split 完全一致。
排除清单至少需 `sample_id`、`family_id`、`tokenizer_id`、`prompt_ids`，按任一身份或精确 token 重叠拒绝。
排除清单可省略，但报告会明确训练重叠未审计；近重复语义检测及清单完整性不由该代码保证。

运行环境须额外安装仓库 MATH verifier 所需的 `math_verify`；缺依赖直接报错，不把失败当作零准确率。
完整模型、目标特征缩放、匹配控制共享每题每次采样种子。生成时仅干预可见生成前缀及最后 prompt token，
不使用固定教师答案的位置掩码；保存生成 token、文本、verifier 得分、截断状态及 paired Δscore。
scale=1 必须复现完整模型的采样结果；报告同样显示自检失败。
数学正确性支持评估行为后果，但若标签是假设的“检查/回溯”等具体行为，仍需独立的行为指标和对照实验。

## 代码验证范围

`tests/analysis/test_feature_explanations.py` 使用真实两层 tiny Qwen、真实 HF 缓存和 vendored J-Lens，
执行冻结、双 worker、恢复、导数/有限差分、残差保持干预、报告及输入变更检测。
自由生成测试使用真实模型采样和可控测试评分函数；它不是正式数学评测，不证明外部 grader 的准确性。
这些测试不产生真实科研结论，不登记实验编号。
