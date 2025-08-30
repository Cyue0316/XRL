set -x

export CUDA_VISIBLE_DEVICES=1
data_path=/obs/users/jiajun/verl/datasets/gsm8k/train.parquet
save_path=/obs/users/jiajun/verl/datasets/gsm8k/Qwen2.5-Math-1.5B
model_path=/obs/pretrained_models/Qwen/Qwen2.5-Math-1.5B

python3 -m verl.trainer.main_selection \
    trainer.nnodes=1 \
    trainer.n_gpus_per_node=1 \
    data.path=$data_path \
    data.prompt_key=prompt \
    data.n_samples=64 \
    data.output_path=$save_path \
    model.path=$model_path \
    +model.trust_remote_code=True \
    rollout.temperature=0.7 \
    rollout.top_k=20 \
    rollout.top_p=0.8 \
    rollout.prompt_length=1024 \
    rollout.response_length=3072 \
    rollout.tensor_model_parallel_size=1 \
    rollout.gpu_memory_utilization=0.8
