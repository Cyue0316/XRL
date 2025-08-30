set -x

export CUDA_VISIBLE_DEVICES=0,1,2,3
data_path=/obs/users/jiajun/verl/datasets/math/train.parquet
save_path=/obs/users/jiajun/verl/datasets/math/Qwen2.5-Math-1.5B_2
model_path=/obs/pretrained_models/Qwen/Qwen2.5-Math-1.5B

python3 -m verl.trainer.main_selection2 \
    trainer.nnodes=1 \
    trainer.n_gpus_per_node=4 \
    data.path=$data_path \
    data.prompt_key=prompt \
    data.n_samples=8 \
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
    rollout.gpu_memory_utilization=0.8
