# mix@k 分桶（math / Qwen2.5-Math-1.5B）

> 实验组：用 `main_selection3.py` 的 mix@k 难度轴分桶产出 math 训练数据。
> 对应 `experiment-index.md` 下一步第 2 条；gsm8k 侧同流程见
> [`../gsm8k/2026-08-20-mixk-selection-gsm8k.md`](../gsm8k/2026-08-20-mixk-selection-gsm8k.md)。

## EXP-002：全量 run（2026-08-23）

**类型**：baseline（全量数据筛选 run）

### 目标

对 math 全量 train（7,500 题）逐题做 1,024 次采样，按答对计数做无参数 mix@k 分桶，
产出分桶 parquet、全量标注 `mix_difficulty.parquet` 与 `mix_summary.json`，
作为后续课程化与混合采样实验的输入数据。

### 命令与配置

```bash
bash train_scripts/select_samples.sh
```

脚本实际执行：

```bash
python3 -m verl.trainer.main_selection3 \
    trainer.nnodes=1 trainer.n_gpus_per_node=8 \
    data.path=/ossfs/workspace/XRL/datasets/math/train.parquet \
    data.prompt_key=prompt \
    data.n_samples=1024 \
    data.output_path=/ossfs/workspace/XRL/datasets/math/Qwen2.5-Math-1.5B_mixk \
    data.batch_size=128 \
    model.path=/mnt/amedelastic-et117-aidc/common/binzhou.cy/models/Qwen2.5-Math-1.5B \
    +model.trust_remote_code=True \
    rollout.temperature=0.7 rollout.top_k=20 rollout.top_p=0.8 \
    rollout.prompt_length=1024 rollout.response_length=3072 \
    rollout.tensor_model_parallel_size=2 rollout.gpu_memory_utilization=0.8
```

- 数据：`datasets/math/train.parquet`（7,500 行，MATH-lighteval；含 `prompt` / `reward_model` / `data_source` 列）
- 模型：`Qwen2.5-Math-1.5B`（/mnt 侧实体文件，2026-08-23 补齐；此前为指向 `/.aistudio` 的失效符号链接）
- 环境：8×H20-3e（143GB），ray + vllm，TP=2
- 代码：`verl/trainer/main_selection3.py` + `verl/trainer/difficulty.py`
- 落盘：`save_path` 指向 /ossfs（gsm8k 经验：/mnt 挂载不支持 pyarrow 流式写，先落 /ossfs 再人工转移）
- 日志：`/ossfs/workspace/XRL/logs/select_samples_math_20260823.log`（gsm8k 全量 run 未留存日志，本次保留）

### 预期产物

`/ossfs/workspace/XRL/datasets/math/Qwen2.5-Math-1.5B_mixk/`：

- `mix_difficulty.parquet`：7,500 行全量标注（含 `mix_label` / `mix_onset` / `difficulty_num_correct` 等列）；
- 每个非空桶一个 parquet（intractable@1024 / hard@k / mix@2 / easy@k / trivial@1024）；
- `mix_summary.json`：各桶数量、占比、平均原始成功率。

### 核心指标

（待 run 结束后回填：各桶分布、wall-clock 耗时。）

### 观察与校验

- 2026-08-23 12:39 首次启动（日志 `logs/select_samples_math_20260823.log`）：第 1 个 batch
  生成正常（约 33 min），13:15 进入判分阶段时崩溃——`math_verify` 包当时未安装，
  `verl/utils/reward_score/math_verify.py` 的 `try/except ImportError` 吞掉异常，
  判分时 `NameError: math_metric is not defined`。
  注：gsm8k 全量 run 走的是 `gsm8k.compute_score` 分支，不经过 math_verify，
  因此此前流水线端到端验证未覆盖该分支。
- 修复：13:51 环境装上 `math-verify 0.9.0`；随后在 shell 直接验证
  `default_compute_score("DigitalLearningGmbH/MATH-lighteval", ...)` 正确/错误用例
  分别得 1.0 / 0.0，判分路径可用。
- 14:05 左右重启 run（日志 `logs/select_samples_math_20260823_run2.log`）。
  注：`compute_score` 内 `except Exception: pass` 会把判分异常吞成 0 分，
  存在"全量 intractable"隐性失败风险，run 结束后需用分布合理性（对照 gsm8k 先验）复核。

- 14:52 巡检：run2 第 1 个 batch（[1/59]）正常完成，判分正常执行——日志中仅见
  math_verify 对无法抽取答案的样本给出的 WARNING（"did not manage to extract a
  prediction"），属正常判分行为；无 "To use Math-Verify" / NameError。
  单 batch 耗时 39.5 min（2369 s/it），tqdm 推算全程约 38 小时。
  8×H20 利用率 68–84%，显存占用 ~116–120 GB/卡。
- 08-24 10:06 run2 崩溃：NCCL ALLREDUCE watchdog 超时（Rank 6/7 等待 30 min 后 abort，
  `Timeout(ms)=1800000`），崩溃前最后开始 `[25/59]`，约 24 个 batch（~16 h 算力）完成但丢失——
  `correct_counts` 只在内存累积，无中途落盘。dmesg 的 OOM 记录为 8月12日历史事件、与本次无关；
  GPU ECC 错误计数全 0。判定为 vLLM/NCCL 偶发挂起，不能排除复发。
- **改动（checkpoint 续跑）**：`main_selection3.py` 增加逐 batch checkpoint——
  每个 batch 判分后把 `correct_counts` 与 `next_batch` 以 `np.savez` 原子写（tmp + rename）
  到 `output_path/correct_counts.ckpt.npz`；重启时若存在则跳过已完成 batch。
  目的：38 小时级 run 中途崩溃不再全损。等价关系：只持久化中间状态，不改生成/判分语义；
  采样有随机性，续跑与不间断跑是统计等价而非逐位一致（与任何重启相同）。
  验证：写读单测通过；run3 启动后确认 checkpoint 文件随第 1 个 batch 出现。
- 08-24 重启 run3（日志 `logs/select_samples_math_20260824_run3.log`），从头开始
  （run2 无 checkpoint 可续）。
- 08-25 01:47 run3 崩溃：**与 run2 完全相同的签名**——NCCL ALLREDUCE watchdog 超时
  （Rank 5，`NumelIn=2` 控制面集合通信，`Timeout(ms)=1800000`）。崩溃前 checkpoint
  已保存 20 个 batch（`next_batch=20`，2,530 题非零计数），**续跑机制首次生效**。
  两次崩溃均在 ~15 h / 20+ batch 后发生，判定为系统性问题而非偶发：
  sharding manager 的 `__exit__` 每个 batch 无条件 `inference_engine.sleep(level=1)`、
  `__enter__` 再 wake（`verl/workers/sharding_manager/fsdp_vllm.py:101,207`），
  sleep/wake 周期的控制面集合通信在 20+ 周期后 wedge 单个 rank。
  `rollout.free_cache_engine` 只控制 KV cache 释放，管不到该 sleep。
  处置：不 patch sleep/wake（`__enter__` 内含权重同步与 RNG 状态保存，改坏损失更大），
  走 checkpoint 续跑——单次崩溃成本 ≈ 30 min watchdog + 1 个 batch 重跑 ≈ 1.5 h，
  崩溃通知是即时的（不依赖巡检周期）。若后续崩溃频率显著升高再评估 patch。
- 08-25 重启 run4（日志 `logs/select_samples_math_20260825_run4.log`），
  从 batch 20 续跑。
- 08-25 17:30 run4 崩溃：第三次相同签名（Rank 6，ALLREDUCE watchdog 超时）。
  **崩溃周期在缩短：15h → 14.5h → 10.3h；且 batch 耗时进行性恶化**
  （run4 内 53 → 71 → 107 min，run2/3 稳定 ~40 min）。batch 25 的 4 个 TP 组
  sleep 时刻偏斜达 16 min（17:00:44 vs 17:16:38），先到场的 rank 在全局
  `reduce_timing` ALLREDUCE 里等满 30 min 触发 watchdog——**生成阶段的组间
  straggler 逐步恶化，最终某个 rank 在 sleep/wake 中 wedge**。
  判定为机器层面退化而非代码问题：NVSwitch 有 2025-07 的 SXid 22013 历史记录；
  宿主机为共享环境（08-23 有其他租户安装包的痕迹）；空闲态 GPU 温度/时钟/ECC 正常。
  checkpoint 保住 24/59（3,006 题非零计数）。
- 08-25 重启 run5（日志 `logs/select_samples_math_20260825_run5.log`），
  从 batch 24 续跑。**观察点：run5 首个 batch 若仍 >60 min，说明节点退化持续，
  建议迁移节点重跑（checkpoint 文件可随产物目录一起搬走续跑）。**
- 08-25 21:38 run5 崩溃：第四次相同签名（Rank 7，ALLREDUCE watchdog），
  且从重启到崩溃仅 ~4 h（崩溃周期 15 → 14.5 → 10.3 → 4 h 持续缩短），
  checkpoint 未推进（仍 24/59）。
- **根因复核（08-26）**：纯 NCCL 裸层压测通过（600 次 × 8 卡 × 2 元素 ALLREDUCE，
  306 s 全完成；首次失败是测试脚本自身 `x.item()` 用于 2 元素张量的 bug，已修正），
  **排除节点硬件硬退化**。重新定性：wedge 点在 vLLM sleep/wake 软件路径——
  sharding manager 每 batch 的 `sleep(level=1)` / `wake_up` 控制面集合通信
  在多周期后 wedge 单个 rank（run4 日志显示 4 个 TP 组 sleep 时刻偏斜达 16 min，
  先到场的 rank 在全局 `reduce_timing` ALLREDUCE 等满 30 min 超时）。
- **改动（skip_sleep_wake）**：`FSDPVLLMShardingManager` 新增 `skip_sleep_wake`
  参数（`fsdp_vllm.py`），开启后 `__exit__` 不再 `sleep(level=1)`、
  除首次 `__enter__` 灌权重外跳过后续 wake_up + 权重重同步（RNG 状态交换保留）。
  目的：消除 wedge 点 + 去掉对纯 rollout 选择任务完全冗余的每 batch 权重重同步。
  等价关系：选择场景权重全程不变，sleep/wake 只服务训练时的显存腾挪，
  本任务判分在 CPU 上、无训练阶段竞争显存，跳过语义等价。
  仅通过 `rollout.skip_sleep_wake` 开启（selection.yaml 默认 false，
  训练配置不受影响）。冒烟验证：64 题 × 8 采样 × 2 batch（batch 2 走 skip 路径）
  全绿——61/64 题非零答对、桶分布合理、checkpoint 正常。
- 08-26 15:51 重启 run6（日志 `logs/select_samples_math_20260826_run6.log`），
  `rollout.skip_sleep_wake=True`，从 batch 24 续跑；启动后确认显存稳定 ~116 GB
  （引擎不再 sleep）。若后续仍出现 watchdog 超时，则 wedge 点在 sleep/wake 之外，
  回到节点迁移选项。

（后续待回填：桶互斥穷尽校验、读回校验。）

### 结论

（待回填。）
