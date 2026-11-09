set -x

export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export MODEL="Qwen3-4B-Instruct-2507"
export DATASET="dapo_math"
data_path=/ossfs/workspace/verl/datasets/${DATASET}/train.parquet
save_path=/ossfs/workspace/verl/datasets/${DATASET}/${MODEL}_2
model_path=/mntnlp/common_base_model/${MODEL}

python3 -m verl.trainer.main_selection2 \
    trainer.nnodes=1 \
    trainer.n_gpus_per_node=8 \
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