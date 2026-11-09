# RAGEN agentic selection 接入

## 目标

在不改变现有 math `mix@k` 流程的前提下，引入 RAGEN 的多轮环境和
trajectory-level selection。首批覆盖 Sokoban、FrozenLake 和 two-armed bandit。

## 已接入资产

- 上游源码：`3rdparty/RAGEN/`，固定 commit 见 `UPSTREAM.md`；其中包含 RAGEN
  固定的 `verl 0.6.1` 子模块快照；
- 官方数据：`datasets/ragen/`，共 8 个环境变体、16 个 parquet、81,550 行；
- 可复现下载：`python3 scripts/download_ragen_data.py`，默认走
  `https://hf-mirror.com`，下载后校验 parquet magic bytes 与 Hugging Face LFS
  SHA-256；
- 离线 1,024 次 mix@k 入口：`train_scripts/ragen_agentic_mixk_selection.sh`；
- 在线训练入口：`train_scripts/ragen_agentic_selection.sh`；
- Hydra 配置：`3rdparty/RAGEN/config/xrl_*_mixk_selection.yaml`（离线）与
  `3rdparty/RAGEN/config/xrl_*_selection.yaml`（在线）。

`datasets/` 已由项目 `.gitignore` 排除，因此数据保留在本地/训练机，不进入代码仓库。
SearchQA 的检索索引约 87 GB，本次没有下载，也没有在默认配置中启用。

## 为什么不用 math 的 `main_selection3.py`

RAGEN parquet 里的 prompt 是环境初始状态，模型需要多轮输出动作、接收新状态，最终由
环境给 trajectory reward。`reward_model.ground_truth` 不是可供单轮字符串匹配的答案。
因此 agentic 数据不能走 `default_compute_score`；必须在完整轨迹结束后，按同一初始状态
的多条 rollout 组成 group 再做 selection。

## Math-compatible 离线 mix@k（默认 1,024 条）

用户要求的离线评估已经对齐当前 math 全量 run：对**每个初始状态**固定采样 1,024 条
完整 trajectory，以环境最终的 `*/success` 作为二值正确性，统计成功条数 `c`，再直接调用
仓库根目录 `verl/trainer/difficulty.py` 的同一套 `add_mix_metadata`。因此标签和 Math 完全一致：

- `c=0`：`intractable@1024`；
- `0<c<512`：`hard@k`；
- `c=512`：`mix@2`；
- `512<c<1024`：`easy@k`；
- `c=1024`：`trivial@1024`。

这里的“同一”指分桶算法、采样温度 `0.7`、`top_p=0.8`、`top_k=20` 和每题 1,024
次的统计语义相同。Agentic 侧仍有不可消除的任务差异：一次样本是最多 5 轮、10 个动作的
环境轨迹，判分来自环境 success；Math 一次样本是单轮 3,072-token 解答并做答案匹配。
Agentic 的 `response_length=400` 是**每轮**上限，不能机械改成 Math 的 3,072。

实现按一个初始状态一组顺序推进，模型只初始化一次，不会同时常驻“全数据 × 1,024”个
环境。每完成一个状态即原子更新 `correct_counts.ckpt.npz`；重启相同命令自动续跑，且
checkpoint 会校验模型、环境、采样参数和 seed，防止把不同设置的计数混在一起。每组还会
校验 1,024 条轨迹的初始状态哈希完全相同。最新版 RAGEN Bandit 默认给副本增加内部 seed，
离线入口会把它归一为同一个初始状态后再评估。

HF parquet 在这里作为初始状态清单：读取每行 `extra_info.index`，再由固定版本的 RAGEN
环境重建状态。parquet 内保留的是 RAGEN v1 的旧 prompt 模板，而当前固定代码是 RAGEN-2，
所以模型实际看到的是当前 RAGEN 环境生成的 prompt；原 `prompt` 列只作为来源信息保留在
最终 parquet 中。

默认对所选 task 的完整 train parquet（10,000 个 row）执行，即每个 task 合计
10,240,000 条 trajectory。运行示例：

```bash
python3 scripts/download_ragen_data.py --check-only

export RAGEN_MODEL_PATH=/path/to/Qwen2.5-3B-Instruct
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export RAGEN_TP=8

# 默认 Sokoban：10,000 个状态 × 1,024 条 trajectory
bash train_scripts/ragen_agentic_mixk_selection.sh

# 另两个已配置 task
RAGEN_TASK=frozenlake bash train_scripts/ragen_agentic_mixk_selection.sh
RAGEN_TASK=bandit bash train_scripts/ragen_agentic_mixk_selection.sh
```

建议在正式全量前先做一个不会改变正式目录的 GPU smoke：

```bash
RAGEN_SELECTION_OUTPUT=/tmp/ragen-sokoban-mixk-smoke \
  bash train_scripts/ragen_agentic_mixk_selection.sh selection.row_count=1
```

默认产物目录是 `datasets/ragen/<task>/mixk_1024/`（Bandit 对应
`two_armed_bandit/mixk_1024/`）：

- `mix_difficulty.parquet`：全量标注，含 `difficulty_num_correct`、`mix_label`、
  `mix_onset`、环境 tag、seed 和初始状态 SHA-256；
- 每个非空 bucket 一个 parquet；
- `mix_summary.json`：总量、1,024 次预算、配置 fingerprint 与桶分布；
- `correct_counts.ckpt.npz`：逐状态续跑 checkpoint。

如果只希望先跑数据的一段，可追加 `selection.row_start=... selection.row_count=...`，并为
这一段指定独立 `RAGEN_SELECTION_OUTPUT`。

## 环境依赖与关键修复（2026-08-24，run 前）

运行前环境实际缺以下包，已安装并在 8 卡 H20 上验证：

```bash
pip install gym==0.26.2 gym-sokoban gymnasium==1.3.0 pygame together
```

`together` 是 `ragen/llm_agent/base_llm.py` 的模块级 import，即使只用 vLLM 也必须装。
torch 2.6.0+cu124、vllm 0.8.5.post1、ray 2.47.1、hydra 1.3.2 用机器上现成版本即可。

**阻塞修复：** `third_party/RAGEN/.gitignore` 沿用 RAGEN 上游的裸 `data` 规则，在 XRL
里把 vendored `verl/verl/trainer/config/data/` 整个目录排除出 git（RAGEN 上游 verl 是
submodule，该规则本来碰不到它；XRL 内联快照后才开始误伤）。缺失的
`legacy_data.yaml` 会让 hydra 在 `ppo_trainer` 组装时直接报
`Could not find 'data/legacy_data'`，即提交时的离线入口在全新 checkout 上不可用。
已从 UPSTREAM.md 固定的 verl commit `d62da49` 恢复
`verl/verl/trainer/config/data/legacy_data.yaml`（blob SHA-256 校验一致），并在该
`.gitignore` 中加回 `!verl/verl/trainer/config/data/` 反排除，防止再次丢失。

## 已执行的 smoke（2026-08-24）

三个 task 各跑 1 个状态的 GPU smoke（TP=1、单卡，输出在 `/tmp` 不影响正式目录）：

| task | 状态 1 结果 | 标签 | 单状态耗时 |
| --- | --- | --- | --- |
| sokoban | 48/1024 | `hard@32` | ~70 s |
| frozenlake | 11/1024 | `hard@128` | ~48 s |
| bandit | 670→680/1024（两次 run） | `easy@4` | ~10 s |

bandit 两次独立 run 得到 670 和 680，符合采样统计涨落；engine 启动另需 ~1.5-2 分钟。
同时验证了 frozenlake+bandit 双进程分占不同 GPU 并发无冲突。

## 全量分片执行（2026-08-24 启动）

单状态 ~70 s × 10,000 状态是 ~8 GPU·天级别的任务，TP=8 单进程方式反而浪费在小模型通信
上。全量按"每 GPU 一个独立 TP=1 进程、每个进程负责一段连续行区间"分片执行；分片 shard
写入 `mixk_1024/shards/shard_<start>_<stop>/`，结束后用 `scripts/ragen_mixk_merge.py`
合并成与单进程全量 run 完全一致的正式产物。

分片布局（8 卡，model `Qwen2.5-3B-Instruct`）：

| task | GPU | 分片（行区间） | 预计耗时 |
| --- | --- | --- | --- |
| sokoban | 0-3 | 0-2500 / 2500-5000 / 5000-7500 / 7500-10000 | ~2.0 天（关键路径） |
| frozenlake | 4-6 | 0-3334 / 3334-6667 / 6667-10000 | ~1.9 天 |
| bandit | 7 | 0-10000 单分片 | ~1.1 天 |

启动脚本（幂等：已完成的 shard 秒级跳过，未完成的从 checkpoint 续跑）：

```bash
bash datasets/ragen/mixk_ops/launch_shards.sh   # 启动/续跑全部分片
bash datasets/ragen/mixk_ops/shard_status.sh    # 各分片进度 + 进程存活
```

单个 shard 的原始命令形如：

```bash
RAGEN_MODEL_PATH=/mnt/amedelastic-et117-aidc/common/binzhou.cy/models/Qwen2.5-3B-Instruct \
CUDA_VISIBLE_DEVICES=0 RAGEN_TP=1 RAGEN_TASK=sokoban \
RAGEN_SELECTION_OUTPUT=$PWD/datasets/ragen/sokoban/mixk_1024/shards/shard_00000_02500 \
bash train_scripts/ragen_agentic_mixk_selection.sh \
  selection.row_start=0 selection.row_count=2500
```

### 分片合并

`scripts/ragen_mixk_merge.py` 按 `ragen_row_index` 顺序拼接各 shard 的
`correct_counts.ckpt.npz`，并逐一校验：分片区间无缝覆盖 `[0, 10000)`、每个 shard 的
fingerprint 与当前配置逐字段重算结果一致（模型/环境/采样参数/seeds/数据路径）、所有行
完成。合并不触碰 trajectory——mix 标签是 (c, n) 的逐行函数，拼接等价于单进程全量计算。
已用 bandit 前 2 行的 GPU 真实分片验证：合并产物的全部 mix/difficulty 列与 shard 产物
拼接逐 cell 一致，合并 checkpoint 的 fingerprint 等于全量范围独立重算值。

```bash
MODEL=/mnt/amedelastic-et117-aidc/common/binzhou.cy/models/Qwen2.5-3B-Instruct

# sokoban
RAGEN_MODEL_PATH=$MODEL RAGEN_DATA_ROOT=$PWD/datasets/ragen \
  python3 scripts/ragen_mixk_merge.py --config-name xrl_sokoban_mixk_selection \
  +merger.shard_root=$PWD/datasets/ragen/sokoban/mixk_1024/shards \
  +merger.output_path=$PWD/datasets/ragen/sokoban/mixk_1024

# frozenlake
RAGEN_MODEL_PATH=$MODEL RAGEN_DATA_ROOT=$PWD/datasets/ragen \
  python3 scripts/ragen_mixk_merge.py --config-name xrl_frozenlake_mixk_selection \
  +merger.shard_root=$PWD/datasets/ragen/frozenlake/mixk_1024/shards \
  +merger.output_path=$PWD/datasets/ragen/frozenlake/mixk_1024

# bandit（配置名是 bandit，数据目录是 two_armed_bandit）
RAGEN_MODEL_PATH=$MODEL RAGEN_DATA_ROOT=$PWD/datasets/ragen \
  python3 scripts/ragen_mixk_merge.py --config-name xrl_bandit_mixk_selection \
  +merger.shard_root=$PWD/datasets/ragen/two_armed_bandit/mixk_1024/shards \
  +merger.output_path=$PWD/datasets/ragen/two_armed_bandit/mixk_1024
```

（merge 还需要 `RAGEN_ROOT=third_party/RAGEN` 的绝对路径与 `RAGEN_SELECTION_OUTPUT`
非空，惯用做法是从仓库根目录调用并 export
`RAGEN_ROOT=$PWD/third_party/RAGEN RAGEN_SELECTION_OUTPUT=/tmp/unused`。）合并后
`mixk_1024/` 下的 `mix_difficulty.parquet`、各 bucket parquet、`mix_summary.json`
和 `correct_counts.ckpt.npz` 即为该 task 的正式产物。

### 全量分桶完成（2026-08-26）

三个 task 的 10,000 状态 × 1,024 trajectory 离线 mix@k 分桶全部跑完并合并，
正式产物落盘 `datasets/ragen/<task>/mixk_1024/`（bandit 目录为
`two_armed_bandit/`）。模型 `Qwen2.5-3B-Instruct`，采样温度 0.7 / top_p 0.8 /
top_k 20，与 Math 全量 run 同语义。各 task 桶分布（`mix_summary.json`）：

| task | intractable@1024 | hard 集中区间 | easy 侧 | trivial |
| --- | --- | --- | --- | --- |
| bandit | 极少（近全成功） | — | 主导 | — |
| frozenlake | 185 (1.9%) | @4–@1024，峰值 @4 (1669) | 866 easy@4 / 220 easy@8 / 27 easy@16 | 0 |
| sokoban | **3557 (35.6%)** | @4–@1024，峰值 @16 (886) | 319 easy@4 / 140 easy@8 … 2 easy@512 | 0 |

sokoban 的 intractable 高占比符合 Sokoban 对 3B 底座偏难的预期；frozenlake 难度
更分散且偏易；bandit 几乎全成功。三个 task 均 0 trivial，表明 1,024 次采样下无
"100% 全对"的退化为 trivial 的题（agentic 一次样本是多轮环境轨迹，与单轮 Math
的 trivial 语义本就不同）。

执行路径回顾：8 卡分片 → frozenlake 三段、bandit 单段先完成；sokoban 收尾阶段
经 `ops_retile_sokoban.py` 把剩余 1,136 行切成 7 路 piece（GPU 0-5,7）补缺，
补缺完成后用 `scripts/ragen_mixk_merge.py` 逐 task 合并。补缺阶段
`launch_shards.sh` 的两个启动 bug（见下节）已修；修复后 7 路正常跑完，无数据
损失。`launch_shards.sh` / `ops_retile_sokoban.py` 在 `datasets/` 下、被项目
`.gitignore` 排除，仅本机生效。

## 在线训练时的 Selection 策略

在线训练入口仍采用 RAGEN-2 推荐的 SNR-adaptive Top-p：

1. 每个环境初始状态生成 16 条 trajectory；
2. 对每组 trajectory reward 计算组内标准差（配置名仍为 `reward_variance`）；
3. 去掉标准差为 0 的组（全成功、全失败或完全同分都没有组内学习信号）；
4. 按标准差从高到低排序，保留累计覆盖 90% 方差质量的最小前缀；
5. 选中的整组 trajectory 进入 PPO/GRPO 更新。

关键配置：

```yaml
actor_rollout_ref:
  rollout:
    rollout_filter_strategy: top_p
    rollout_filter_value: 0.9
    rollout_filter_type: largest
    rollout_filter_include_zero: false
    rollout_filter_top_p_prob_mode: linear
    rollout_filter_selection_eps: 0.01
    rollout_filter_metric: reward_variance
```

这与 math 的 `mix@k` 是两种不同层级的选择：`mix@k` 产出可复用的离线难度桶；这里的
Top-p 使用当前 policy 的在线轨迹奖励，每个训练 step 都会重算。

## 在线训练使用

先校验本地数据：

```bash
python3 scripts/download_ragen_data.py --check-only
```

运行前需要补齐 RAGEN 环境依赖（至少 `hydra-core`、`gym`、`gym-sokoban`、
`gymnasium` 以及 vendored `verl 0.6.1` 所需的 Ray/vLLM 依赖）。启动脚本会优先加载
`3rdparty/RAGEN/verl`，不会混用仓库根目录给 math 流程使用的 `verl 0.4.0.dev`。
然后设置模型路径：

```bash
export RAGEN_MODEL_PATH=/path/to/Qwen2.5-3B-Instruct
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export RAGEN_NUM_GPUS=8

# 默认 Sokoban
bash train_scripts/ragen_agentic_selection.sh

# FrozenLake 或 bandit
RAGEN_TASK=frozenlake bash train_scripts/ragen_agentic_selection.sh
RAGEN_TASK=bandit bash train_scripts/ragen_agentic_selection.sh
```

任意 Hydra override 可继续追加在命令末尾。例如把 Top-p 调得更保守：

```bash
bash train_scripts/ragen_agentic_selection.sh \
  actor_rollout_ref.rollout.rollout_filter_value=0.95
```

首轮建议保留 `0.9`，同时观察 `rollout/filter_kept_ratio`、
`rollout/in_group_reward_std` 和各环境 success；若连续多步无组被保留，应先检查奖励是否
正确落到完整 trajectory，而不是直接把 `include_zero` 改回 true。

## 全量分片补缺启动的两个 launcher bug（2026-08-26）

re-tile 后的 `datasets/ragen/mixk_ops/launch_shards.sh` 存在两个会让 sokoban
gap 分片无法启动的 bug，已就地修复（该脚本在 `datasets/` 下、被项目
`.gitignore` 排除，仅本机生效）：

1. **pid_file 命名错位**：每个 GPU 块的 `pid_file` 都比实际 GPU 少 1（块2
   gpu1 用 `sokoban_gpu0.pid`，依此类推），导致块2 复用块1 的 pid 被误判
   "已运行"而 skip，使 `2373-2500` + `4728-4764`（163 行）漏跑。已改为各块
   用 `sokoban_gpuN.pid` 对应自身 GPU。
2. **`run_piece` 对子 shell 不可见**：所有 sokoban 块用
   `setsid nohup bash -c 'run_piece ...'`，但 `run_piece` 是 launcher 进程的
   shell 函数，新起的 `bash -c` 子 shell 看不到它，也不继承未 export 的
   `repo_root/model_path`，结果 7 路 `run_piece: command not found` 秒退
   （错误被 `> /dev/null` 吞掉，表象为 gap piece 的 log 不创建、pid 短暂存活
   后 DEAD、GPU 不起）。已在函数定义后加 `export repo_root model_path` +
   `export -f run_piece`。

修复后 7 路补缺（GPU 0-5,7，每路连续跑一段或两段 piece，共 1136 行）全部
正常启动并满载。各 piece ckpt 续跑、由 `scripts/ragen_mixk_merge.py`
合并为正式 `mixk_1024/` 产物的流程不变。下一步候选：同步修
`ops_retile_sokoban.py` 生成器，避免下次 re-tile 复现上述两处。
