set -x

# 自动重定向 stdout/stderr 到 logs/ 下的日志文件，文件名含 benchmark 和启动日期+时间。
# 若想同时看到输出，可加环境变量 SELECT_SAMPLES_TEE=1（需要 tee 命令存在）。
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export MODEL="Qwen2.5-Math-1.5B"
# 关闭 stdout 缓冲，让 print() 进度实时落盘（否则重定向到文件后是块缓冲，看不到实时进度）。
export PYTHONUNBUFFERED=1

data_path=/ossfs/workspace/XRL/datasets/math/train.parquet
save_path=/ossfs/workspace/XRL/datasets/math/${MODEL}_mixk
model_path=/mnt/amedelastic-et117-aidc/common/binzhou.cy/models/${MODEL}

# 自动重定向 stdout/stderr 到 logs/ 下，文件名含 benchmark 名与启动日期时间。
# 由 data_path 反推 benchmark（取数据集目录最后一段，如 math）。
benchmark=$(basename "$(dirname "$data_path")")
: "${benchmark:=unknown}"
log_dir=/ossfs/workspace/XRL/logs
mkdir -p "$log_dir"
timestamp=$(date +%Y%m%d_%H%M%S)
log_file=${log_dir}/select_samples_${timestamp}_${benchmark}.log

if [ "${SELECT_SAMPLES_TEE:-0}" = "1" ] && command -v tee >/dev/null 2>&1; then
    # 同时输出到终端和日志文件。
    exec > >(tee "$log_file") 2>&1
else
    exec > "$log_file" 2>&1
fi

python3 -m verl.trainer.main_selection3 \
    trainer.nnodes=1 \
    trainer.n_gpus_per_node=8 \
    data.path=$data_path \
    data.prompt_key=prompt \
    data.n_samples=512 \
    data.output_path=$save_path \
    data.batch_size=64 \
    model.path=$model_path \
    +model.trust_remote_code=True \
    rollout.temperature=0.7 \
    rollout.top_k=20 \
    rollout.top_p=0.8 \
    rollout.prompt_length=1024 \
    rollout.response_length=3072 \
    rollout.tensor_model_parallel_size=2 \
    rollout.gpu_memory_utilization=0.7 \
    rollout.skip_sleep_wake=True
