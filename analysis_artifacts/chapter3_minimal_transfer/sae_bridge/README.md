# SAE readout 桥接校准 —— 轻量数据产物（入 git 镜像）

> 实验组文档：`docs/experiments/math/2026-09-23-chapter3-minimal-transfer-example.md`（§9 SAE readout 桥接校准）
> 运行：2026-09-24，单卡 H20-3e，墙钟 1333 s（另有前置 freeze-bank/extract/train 见日志）

本目录只放**该次桥接校准**的轻量结论产物；字典权重（145 MB `dictionary.npz`）、96 MB 激活缓存
与 47 GB 分片梯度缓存不入 git，留在服务器
`/mnt/amedelastic-et117-aidc/common/binzhou.cy/ckpt/XRL/EXP-006-math/chapter3_minimal_transfer/sae_bridge/`
（按 `dictionary_id` / `run_id` / `selection_id` 回连）。

## 运行口径（指纹链）

- 与 4×4 输出 run 同一 anchor、同一 `selection_id=12deb1af…`、同一 `shard_run_id=84dd4688…`；
  来源梯度直接复用 `run_eta1e-3_8gpu/shards/`（按 digest 校验加载，零重算）。
- 冻结 SAE：同批 128 条 bank 记录重冻 fit/validation（4 条 probe 的 family 全部留在
  validation，fit 60 题），anchor fp32 `model.layers.13` 抽取，`sae_pilot.json`
  （matryoshka 12288 特征，k=32，seed 42）；`dictionary_id=c0e1a6e7…`。
- readout `F_r` = 冻结特征在 probe 目标位的平均激活；特征规则 = 每 probe 在 anchor 的
  argmax 平均目标激活（梯度前冻结）：hard→725、frontier-hard→156、frontier-easy→112、easy→1681。
- η=1e-3（与输出 run 一致），校准 = 2 缓存来源（hard、frontier-hard）× {η, η/2} × 4 probe = 16 项。

## 文件语义

- `bridge_inputs.json`：运行输入与指纹（run/selection/model/dictionary id、code drift 记录）。
- `report.json` / `report.md`：汇总（baselines、no-update 噪声、restore 漂移、16 项校准、
  resolved 16/16、sign 16/16、wall_seconds）。
- `bridge.csv`：16 项逐行（κ、ideal/implemented 预测、实测、残差、fp32 位移诊断、resolved/sign）。
- `bridge_figure.{png,pdf,svg}`：predicted(stored fp32 step) vs measured 散点（ggplot 风格）。
- `dictionary_manifest.json`：冻结字典元数据（bank_id、hook、config、weights_sha256）。
- `eval_validation_report.json`：字典在 validation（probe family）上的重建质量
  （NMSE 0.24–0.33、EV 0.52–0.63、L0 63–85）。
- `extract.log` / `train.log` / `bridge.log`：三段 stdout 日志。

## 结论边界

`ΔF_φ ≈ −η⟨∇F_φ, g_x⟩` 在同一 anchor、同一更新下对冻结 SAE readout 定量闭合
（16/16 resolved、16/16 符号、残差 ≤1.1e-6 贴噪声）。不证明 SAE 特征是迁移中介；
该字典为小数据演示字典，特征语义解读受其质量约束，不继承旧 EXP-006 字典结论。
