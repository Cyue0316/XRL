# EXP-006 D2：Difficulty-conditioned Update Transfer 分解（S/K/I）

2026-09-22。类型：`smoke`（机制链分析；单 seed、8 步 instrumented run，产出 paper
Section 3 实验的 discovery 级结果，不作为 Gate M2/M3 依据）。

## 目的

把 `prop:per_step_influence` 的单步更新分解

```text
Δlog π_τ(o) ≈ −η_τ · 𝒯_τ(o) · 𝒦_τ(o, U_x^τ) · 𝒢_τ(x)
```

在 easy / frontier / hard 三类训练臂上定量化，回答 difficulty-dependent learning
dynamics 的来源是：learning signal 是否可获得（S）、update 是否能通过共享参数迁移
（K），还是二者共同作用（I）。结果为 Section 4 的 feature-level 分析提供动机。

## 数据与运行

- **三臂 instrumented run（exp006_d2probe）**：`easy_only` / `frontier_only` /
  `hard_only`，seed42，各 8 个 trainer step 后手动停止。训练数学与 exp005a 同源
  （G8、token-mean、clip 0.2、low_var_kl 1e-3、lr 3e-6 cosine、AdamW wd 0.01），
  `save_contents=['model','optimizer','extra']` + `update_snapshot.every=1`。
  `frontier_only` 已完成（§18，8 步闭合验证通过）；本轮补跑 `easy_only`、`hard_only`。
  路径：`ckpt/XRL/math/exp006_d2probe/<arm>/seeds/seed42/checkpoints/global_step_{1..8}`、
  `ckpt/XRL/EXP-006-math/exp006_d2probe/<arm>/.../update_snapshots/step_{1..8}.pt`。
- **probe 集 𝒪（held-out）**：冻结的 probe64 response bank
  （`/home/admin/analysis/EXP-006/seed42_probe64_v2/data/response_bank.jsonl`，
  ≤128 条固定 response，family-isolated，四难度层均衡；与训练池零重叠）。
  o = 一条 probe response；readout 位置 = response 内容 token 位置（bank 冻结 index）。

### 2026-09-22 执行环境事件登记（bank 确定性重建）

执行机本地盘被重装，`/home/admin/analysis/EXP-006/`（含原 v2 bank 与 D1/D2 产物）丢失；
共享盘无归档。按冻结协议确定性重建：

1. `freeze-probe`（selection_seed=20260908，源 `EXP-005/probe.parquet`）→
   64 题（四层各 16，64 families），`probe_id=e426a1c2…75a20`，
   `probe64.parquet sha256=80499586…4a2a`。
2. 发现 1 题（hard 层 `xrl:sample:d71e2793…`，prompt 1073 token > 1024 训练上限）
   在任何臂的 step0 probe dump 中都不存在（`filter_overlong_prompts` 丢弃）。
   按 runbook §6.1 预登记 fallback：base 模型补采 32 条（`generation_seed=20260909`，
   per-request seed = sha256(seed|sample_id|rollout_index)，T=1.0/top_p=1.0/top_k=-1/
   max 3072，单次不反复采），verifier 复验一致（math_verify 对既有 dump 80/80 逐分一致），
   `scripts/resample_probe_fallback.py`（8 卡分片执行）。32/32 全错（p0≈0.045，符合）。
3. `build-bank`（原 dump + 补采合并）→ **128 条 response / 64 题 / 四层各 32 条**
   （57 正 71 错），`bank_id=e4bb45b21…0ce73c`，`response_bank.jsonl
   sha256=0c771431…44c40`。注意：tokenizer 合同含路径成分（原 modelhub 挂载点失效，
   本机以 modelhub id 114003/version 61100149 重新下载同版本到
   `/home/admin/models/Qwen2.5-Math-1.5B`），故 bank_id 与原 v2 不可逐哈希比对；
   选题、response 选择规则、seed 与输入均相同，内容确定性等价。
   runbook §16 B1 的近重复审计（0 排除）针对同一选题，结论沿用。

### 操作化修订（2026-09-22，执行前登记）

- **A. K_F sketch 默认关闭（n_sk=0）**：K_T（实测 per-sample 更新方向的 JVP 读出，
  无 sketch 噪声、无 eps 依赖）已在脚本中登记为 PRIMARY；K_F（floored-M Frobenius
  sketch）作为次要指标只在需要时开启。每组的 K 成本因此减半。
- **B. tangent 子集 = 64/128**：phase-2 的 jvp tangent pass（K_T 与 gate D 一阶项）
  在按 （难度层×正误） 分层、response_id 序、等距抽取的 64 条子集上计算（成本减半）；
  I / I_lin / drift / batch / gate A 的 variant 读出仍在完整 128 条 bank 上。
  子集保持全 bank 的长度排序相对序，gate D 的逐位置向量按子集成员掩码对齐。
- **C. 数值等价的工程修复**：readout 归约（variant/tangent/stats）原先在
  `t.W`（tied embedding，requires_grad=True）上构建 autograd 图，每 pass 每条 probe
  滞留一份 [n_pos, vocab] 图节点（16 pass 后 137GB → OOM）；三个读出函数已改为
  no_grad（归约本不需要图）。修复后峰值 52GB（全 bank 冒烟），数值变化在 bf16
  前向噪声量级内（I 相对差 ~1e-3，与 run 间 bf16 非确定性一致）。
- **D. probe 批切分改为长度同质 + `B·L² ≤ 1.2e7` 预算**（jvp 无 checkpoint 的
  MATH-sdpa 峰值随 B·L² 增长；最长 3302 token 单独成批，峰值 ~30GB）。

主对比口径（预注册重申）：**τ=1 / substep-1 的跨臂对比为主**（三臂锚点完全相同：
同 base θ、fresh Adam、只差训练分布）；τ 演化为次要（各臂携带各自 (θ,m,v) 轨迹）。

## 操作化定义（预注册）

**τ 的粒度**：每 trainer step 含 2 个 AdamW substep（mini-batch=256 行/batch）。
τ 索引 optimizer substep：substep (T,s)（trainer step T ∈ {1..8}，s ∈ {1,2}）的
anchor 态 = 上一 substep 结束后的 (θ, m, v, step)。substep 归属由行号精确推导：
rank = row//64，local = row%64，substep = local//32（`DataProto.chunk`. 连续切分
+ `TensorDict.split` 顺序，§17 已核）。

**𝒢_τ(x)（logit 空间学习信号，闭式）**：在 θ^τ 前向 group U_x（8 行），
per-token 系数

```text
c_t = −A_t·r_t + β_kl·g_kl(ℓθ_t(y_t))
    其中 r_t = exp(ℓ_t − old_logp_t)（clip 在 [0.8,1.2] 内 inactive，逐 token 断言），
    low_var_kl: kld = e^{ref−ℓ} − (ref−ℓ) − 1，∂kld/∂ℓ = 1 − e^{ref−ℓ}，β_kl = 1e-3
```

则 G_{t,v} = c_t·(δ_{v=y_t} − π_{t,v})（softmax Jacobian 的精确转置作用）。

```text
S_τ(x) = ‖G_τ(x)‖₂ ，Σ_v (δ−π)² = 1 − 2π_t[y] + Σ_v π_t,v²  （分块归约，不落全词表）
```

归一化记账：真实实现的 per-sample 权重是 `1/(n_micro·T_micro)`（micro 级 token-mean
+ 梯度累积），c_t 按此加权后 Σ_x g_x 严格等于 batch 梯度（线性叠加验收）。
同时报告 per-sample token-mean 版本（除以 x 自身 token 数）作为尺度无关信号强度。

**M_τ（AdamW 预条件）**：torch AdamW 单步的逐坐标分母（v̂_τ + eps 修正，含 bias
correction），**不含** momentum 的共享偏移（β1·m_τ 是同 substep 所有样本共享的常量
漂移，单独记为 shared drift，不影响组间对比）。M_τ 对全部 x 在同一 substep 相同，
随 (θ,m,v) 由真实 optimizer 状态决定（checkpoint 落盘的 m/v/step）。

**K_τ(x)（迁移核强度；K_T 为主、K_F sketch 为次）**：

```text
𝒦_τ(o, U_x) = J_u^τ(o) · M_τ · J_u^τ(U_x)^⊤
K_τ(x) = (1/|𝒪|) Σ_o ‖𝒦_τ(o, U_x)‖_F
```

主指标 **K_T**（2026-09-22 修订登记为 primary）：取 per-sample 实测 AdamW 更新
Δθ_x（见 I_τ 定义），单位化后做 probe JVP：

```text
K_T(x, o) = ‖J_u(o) · Δθ_x‖₂ / ‖Δθ_x‖₂      （逐 probe 精确值，无 sketch 噪声）
K_T(x) = (1/|𝒪_sub|) Σ_o K_T(x, o)
```

K_T 是 Δθ_x 方向在 probe logit 空间的增益，跨臂可比较（对 ‖g_x‖ 不变，
不依赖 M_τ 的 eps 处理）。次要指标 K_F 为原方案的 Frobenius sketch
（J(U_x)^⊤ z 一次 group backward + J(o)·w 一次 probe JVP，z 按
(sample, step, sketch) 固定 seed；n_sk=0 默认关闭，需要时开启）。
tangent 读出按修订 B 在 64 条分层子集上。

**I_τ(x)（实测输出影响）**：per-sample 反事实单步更新——从 (θ^τ, m_τ, v_τ, step)
恢复优化器状态，对 g_x（含真实权重 `1/(n_micro·T_micro)`）执行一次 AdamW step
（wd 按真实合同保留；clip 1.0 断言 inactive），得 θ_x^+。probe 读出 fp32：

```text
Δlogπ(o) = log π_{θ_x^+}(o) − log π_{θ^τ}(o)      （逐位置全词表向量）
I_τ(x) = (1/|𝒪|) Σ_o mean_pos ‖Δlogπ_pos(o)‖₂
```

另存逐位置 target-token Δlogp（与 D1 的 Δmean_logp 口径直连）与 wd/momentum
shared drift 的 I_drift（同一 substep 所有 x 相同，一次一遍即可）。

**精度协议**：分析全程 fp32 加载 / fp32 前向（D1 §B2 + §19 的 fp32 master 结论）。
训练真实路径是 bf16 前向 + fp32 master；本分析与真实训练之间构成 fp32 双胎，
偏差按 substeps 用函数级闭合验收（对比实际 checkpoint 的 Δmean_logp：预期
pearson ≥0.99、相对残差 ~1–2%，量级同 §18 函数级闭合）。

## 验收（每臂逐步执行）

1. **batch 复现**：分析双胎上跑同 substep 的 full-batch AdamW step，比对下一
   checkpoint 固定 bank Δmean_logp：函数级 r、相对残差、符号一致率；不达标先查实现。
2. **线性叠加**：‖Σ_x g_x − g_batch‖_fp32/‖g_batch‖ ≤ 1e-4（同 substep 全部 64 组）。
3. **clip inactive**：所分析 substep 的 grad_norm < 1.0（训练日志复核）。
4. **一阶一致性**：per-sample I 的实测值与 −η·𝒯·𝒦·𝒢 一阶预测的相关性
   （预期 r≥0.95；残差归非线性与 fp32/bf16 双胎差）。

## 核心指标与产物

Per (arm, τ, x, o) parquet + 按臂/难度层聚合 csv：

- `S`（两种归一）、`K`（sketch 均值 + n_sk）、`I`（实测 + 一阶预测 + drift 拆分）、
  per-probe Δlogp/‖Δlogπ‖、g_x 范数、Adam v̂ 统计；
- 组级汇总：arm×τ 的 S/K/I 分布（box/均值±区间），跨臂 Kendall/比率；
- 判定输出：`S_frontier/S_easy`、`K_frontier/K_easy`…——回答
  signal-acquisition vs transfer-limitation vs 共同作用。

产物根：`/home/admin/analysis/EXP-006/update_transfer/`（分析不写 /ossfs 原始产物区）。

## 边界与风险

- 单 seed（42）、8 步、每臂 64 group：分布结论是 discovery 级；不外推跨 seed。
- τ=1 substep-1 是三臂完全对齐的锚点（same base θ、same fresh Adam 态、只差训练
  分布），该点的跨臂对比最干净；后续 τ 含各臂各自的 (θ,m,v) 演化。
- substep-2 的优化器状态由分析双胎自行推进得到（检查点只落在 step 边界），
  与真实 mid-step 态存在 bf16 双胎差；已用验收 1 的逐步闭合覆盖该风险并登记。
- momentum（m_τ 共享漂移）与 wd 是 per-sample 分解之外的共享项，按记账列报告，
  不消除绝对 I 的共同成分，但组间对比不受影响。

## 结果（执行中回填）

（待执行）

## 结论

（待回填）