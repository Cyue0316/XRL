# 环境与镜像

## Conda 环境

本仓库约定使用 **`conda activate verl`**（见仓库根目录 `AGENTS.md`）。

若直接执行 `conda activate` 报错 *Run `conda init`*，可先：

```bash
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate verl
```

或在当前 shell 一次性用解释器路径调用：

```bash
~/.conda/envs/verl/bin/python -m sae.train ...
```

## Hugging Face 国内镜像

下载模型或 `huggingface_hub` 拉取时，可设置：

```bash
export HF_ENDPOINT=https://hf-mirror.com
```

## TensorBoard

依赖包名：`tensorboard`（已列入项目 `setup.py` 的 `install_requires`；若环境旧可 `pip install tensorboard`）。

查看某次训练的日志（路径以你本机 `checkpoints/.../sae/tensorboard/...` 为准）：

```bash
python -m tensorboard.main --logdir checkpoints/<model>/sae/tensorboard
```

常见问题：

- **`tensorboard: command not found`**：未激活装有 tensorboard 的环境，或改用 `python -m tensorboard.main`。
- **`--logdir` 拼错或目录为空**：确认训练是否成功创建 `events.out.tfevents.*`；`--logdir` 应对准**包含事件文件的目录**或其**父目录**（TensorBoard 会递归查找）。
- **远程服务器上看不到界面**：使用 SSH 端口转发（如 `ssh -L 6006:127.0.0.1:6006 user@host`），或 `tensorboard ... --bind_all` 后通过可访问的 IP 打开（注意防火墙与安全策略）。
