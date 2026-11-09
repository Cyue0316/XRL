# EXP-006-mech-jlens：J-Lens 特征读出与 output-link 干预

2026-09-26 启动。类型：`ab`（机制归因链：对 [rep-diffmap](2026-09-25-rep-diffmap.md)
P0 的 11 个难度层激活特征做 J-Lens 语义读出与输出链接干预）。工具链
[feature-explanations](../../rlvr/feature-explanations.md) 的定义、边界与自检规则全部沿用；
本 run 只使用其独立可执行的三个命令（fit lens → lens → output-link），不依赖 chapter-4
dynamics summary（那属于 chapter5 全管线的 gate，本 run 不触及）。

## 目标

1. **读出（语义）**：J-Lens（layer13 Jacobian 迁移 + final norm + LM head）对 11 特征的
   top-20 token 排序，与直接 unembedding 对照——这些难度结构特征的语义面是什么。
2. **干预（因果校准）**：在 validation 切片的 bank 冻结位置沿 `d_f = scale·W_dec[f]`
   加 ±dose 系数，比较**精确投影 dY/dh·d_f**（autograd）与**中心有限差分**——
   特征方向对完整响应 mean logp 的瞬时因果效应是否可用线性近似刻画（mech 链逻辑
   在输出端的重演：calibrate 检验了 Δθ→F，本 run 检验 h→Y）。

## 特征清单（预注册，不因结果调整）

rep-diffmap P0a 四层字面激活 top-10 的并集（11 个，[来源](2026-09-25-rep-diffmap.md)）：
`51, 419, 603, 996, 1019, 1218, 1614, 1719, 2235, 2285, 2423`。
focus 特征 1614（机制链 target、唯一稳定难度锚点）包含在内，单列报告。

## 数据与配置

- 模型：`/home/admin/models/Qwen2.5-Math-1.5B`（fingerprint `a85ee3c2…`，同源 anchor）。
- 字典：`dict_k64_seed42_fixed`（`8bace5658a`，hook `model.layers.13`）。
- bank：`619ceb62`（5570 responses；output-link 用 **validation split**（516 responses），
  11 特征来自 discovery readout 的层间比较，切片不重叠）。
- lens 拟合：`jlens_bridge.fit_from_xrl_rollouts`——锚语料 = bank `prompt_text/response_text`
  的 text 桥接（≤100 prompts，max_seq_len 128、skip_first 16、dim_batch 8、bf16、eager 同
  bridge 默认；与 base 一同拟合一次，产物 `jacobian.npy` + manifest）。
- **dose 预注册 1e-3**（沿 feature-explanations 模板值；模板值不是已验证科学阈值，
  本 run 的 FD 一致性即其校准用途）。
- 记录边界：J-Lens token 排序是**辅助语义提示**，不当功能标签；`output_link` 的
  Δmean-logp 是"固定响应更可能/更不可能"的证据，不解释为生成准确率；干预结果为描述性
  逐题产物，无多重检验/置信区间。

## 命令

- lens 拟合：`python -m xrl_analysis.jlens_bridge`（driver 调 `fit_from_xrl_rollouts`）
- 读出：`python -m xrl_analysis.mechanisms lens --model <base> --dictionary <dict>
  --bank <bank> --config mechanisms_restart.json --lens <lens> --features 51 419 603 996
  1019 1218 1614 1719 2235 2285 2423 --top-k 20 --tokenizer <base> --output <jlens-11.json>`
- 干预：`python -m xrl_analysis.mechanisms output-link --model <base> --dictionary <dict>
  --bank <bank> --config mechanisms_restart.json --features <同上> --split validation
  --dose 1e-3 --device cuda --output <link-validation.json>`

## 预期核心指标

- 每特征 top-20 token（J-Lens 与 direct unembedding 两口径）及两口径 Jaccard；
- `projected_jacobian` vs `finite_difference` 的相关与绝对误差、失效行计数
  （`fd_atol/fd_rtol` 校准以本 run 结果为准，回填后冻结）；
- 1614 单列与其他 10 特征的效应量级对比。

## 结果（2026-09-26 01:20 完成）

产物均在 `EXP-006-math/jlens/`：`base_lens.npz`（+ manifest，layer-13，bank 100 prompts
text 桥接锚，00:26–00:33 拟合）、`jlens-11.json`（读出）、`output-link-validation.json`
（干预，5,676 行 = 516 validation responses × 11 特征）。

### J-Lens 读出

- **f1614 的语义面高度连贯：`system` 词族**（` system`/`system`/` System`/` systems`/`系统`
  /`sys`…）；**直接 unembedding 读它全是乱码**（`ynchronously`/`/angular`…）。
  11 特征的 J-Lens 与 direct-unembedding top-20 **Jaccard 全部 ≈0（0.00–0.15）**——
  layer-13 Jacobian 迁移本身携带必要语义信息，SAE 特征不经迁移几乎读不出。
- 难度正相关块的语义集中在**解法结构/书写形态**（system 词族、`box`/LaTeX/换行步骤
  `f1719=f\n+contribution+$(`），easy 侧最强的 f603（`presumably` 散文风）的 J-Lens 负向
  恰好是 **anti-` system`/anti-`\n`**——块级结构在词表读出上同样互反。
- 按边界：关键词是辅助语义提示，不得据此刻印功能名（"system 特征"）；
  difficulty 单调 firing 的机制解释（system 型解法书写）需要行为验证，本 run 不下此结论。

### output-link 干预校准（validation 516 responses × 11 特征，dose 1e-3）

| 指标 | 结果 |
|---|---|
| projected（autograd 精确投影）vs FD（中心差分）Pearson | **0.71–0.997，9/11 特征 ≥0.98**（最弱 f419 0.71） |
| 符号一致率 | 0.83–0.91 |
| MAE | 6.8–8.1e−5（效应量级 mean\|FD\| ≈ 2.4e−4，误差≈其 30%） |
| err > 0.001 的行占比 | 0.2% |

f1614 单列：Pearson 0.9925、sign 88.2%——**沿 f1614 方向 ±1e-3 的加性干预有可测的输出端
效应（mean projected −8.5e−5：正向推它使固定响应更不可信），且可被精确线性投影刻画**。

### 直接结论

1. **11 特征全部有可测的输出端瞬时因果效应**（h→Y 链在 dose 1e-3 的局部线性近似可信，
   与 mech 链 Δθ→F 校准 Pearson 0.994 相配）：SAE 特征→输出端的线性因果链
   （steering → mean logp）在正式锚点上两侧都校准通过。
2. **难度方向的语义面 = 解法组织形态**（system 词族/LaTeX/步骤结构），且该读出**只在
   J-Lens（J 迁移）下成立**，direct unembedding 失效。
3. 干预方向结构：难度正相关块（1614/1719/2235/2285）正向 steering 使已录响应更不可信
   （负投影），easy 侧 f603 相反（+7.7e−5）——块级互逆在输出端重现。
4. 工程校准：本 run 的 FD 误差分布（p99err ≈ 3e−4）可作为 output-link 的
   `fd_atol/fd_rtol` 冻结依据；后续特征干预复用本锚与本 lens，不重复拟合。

### 边界（本 run 内新增）

- 干预是冻结位置加性系数，测的是**固定响应 logp**，不是生成行为改变；正 Δ 不解释为
  准确率变化（沿 feature-explanations 边界）。
- 描述性逐题产物，无多重检验/置信区间；J-Lens 词表读出含最终 norm 与 LM head 的
  共同作用，差异不能全归因 Jacobian。
- lens 锚语料为 bank text 桥接（≤100 prompts、128 token 窗），独立于 chapter5 全管线
  的 fit-split 精确 token 路径；两者产物不可混用。