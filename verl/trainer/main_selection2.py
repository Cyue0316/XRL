# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
Generate responses given a dataset of prompts
"""

import os

import hydra
import numpy as np
import ray
from tqdm import tqdm
os.environ["NCCL_DEBUG"] = "WARN"
os.environ["TOKENIZERS_PARALLELISM"] = "true"
# os.environ['TORCH_COMPILE_DISABLE'] = '1'

from pprint import pprint
import pandas as pd
from omegaconf import OmegaConf

from verl import DataProto
from verl.protocol import pad_dataproto_to_divisor, unpad_dataproto
from verl.single_controller.ray import RayClassWithInitArgs, RayResourcePool, RayWorkerGroup
from verl.trainer.difficulty import DifficultyConfig, add_difficulty_metadata
from verl.utils import hf_tokenizer
from verl.utils.fs import copy_to_local
from verl.utils.hdfs_io import makedirs
from verl.utils.model import compute_position_id_with_mask
from verl.utils.reward_score import default_compute_score
from verl.workers.fsdp_workers import ActorRolloutRefWorker


@hydra.main(config_path="config", config_name="selection", version_base=None)
def main(config):
    run_selection(config)


def run_selection(config) -> None:
    if not ray.is_initialized():
        # this is for local ray cluster
        ray.init(
            runtime_env={"env_vars": {"TOKENIZERS_PARALLELISM": "true", "NCCL_DEBUG": "WARN"}},
            num_cpus=config.ray_init.num_cpus,
        )

    ray.get(main_task.remote(config))


def extract_answer(data_source, response_str):
    if data_source == "openai/gsm8k":
        from verl.utils.reward_score import gsm8k
        extracted_answer = gsm8k.extract_solution(response_str, method="flexible")
    elif data_source in ['lighteval/MATH', 'DigitalLearningGmbH/MATH-lighteval', 'xDAN2099/lighteval-MATH', 'haizhongzheng/DAPO-Math-17K-cleaned', 'open-r1/OpenR1-Math-220k', 'HuggingFaceH4/aime_2024', 'AI-MO/aimo-validation-amc', 'HuggingFaceH4/MATH-500', 'math-ai/minervamath', 'math-ai/olympiadbench']:
        from verl.utils.reward_score import math
        try:
            string_in_last_boxed = math.last_boxed_only_string(response_str)
            if string_in_last_boxed is not None:
                extracted_answer = math.remove_boxed(string_in_last_boxed)
            else:
                extracted_answer = None
        except Exception as e:
            print(f"Error extracting answer from {response_str}: {e}")
            extracted_answer = None
    elif data_source in ['Idavidrein/gpqa']:
        from verl.utils.reward_score import gpqa
        extracted_answer = gpqa.extract_solution(response_str)
    # elif "countdown" in data_source.lower():
    #     from verl.utils.reward_score import countdown
    #     extracted_answer = countdown.extract_solution(response_str)
    else:
        raise NotImplementedError(f"Reward function is not implemented for {data_source=}")  
    return extracted_answer


@ray.remote(num_cpus=1)
def main_task(config):
    pprint(OmegaConf.to_container(config, resolve=True))  # resolve=True will eval symbol values
    OmegaConf.resolve(config)

    local_path = copy_to_local(config.model.path)
    trust_remote_code = config.data.get("trust_remote_code", False)
    tokenizer = hf_tokenizer(local_path, trust_remote_code=trust_remote_code)

    if config.rollout.temperature == 0.0:
        assert config.data.n_samples == 1, "When temperature=0, n_samples must be 1."
    assert config.data.n_samples >= 1, "n_samples should always >= 1"

    # read dataset. Note that the dataset should directly contain chat template format (e.g., a list of dictionary)
    dataset = pd.read_parquet(config.data.path)
    chat_lst = dataset[config.data.prompt_key].tolist()
    chat_lst = [chat.tolist() for chat in chat_lst]

    reward_list = dataset[config.data.reward_key].tolist()
    data_source_list = dataset[config.data.source_key].tolist()

    chat_lst = [
        [
            {**msg, "ground_truth": reward["ground_truth"], "data_source": source}
            for msg in chat
        ]
        for chat, reward, source in zip(chat_lst, reward_list, data_source_list)
    ]

    # chat_lst = dataset.to_dict(orient="records")

    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    ray_cls_with_init = RayClassWithInitArgs(cls=ray.remote(ActorRolloutRefWorker), config=config, role="rollout")
    resource_pool = RayResourcePool(process_on_nodes=[config.trainer.n_gpus_per_node] * config.trainer.nnodes)
    wg = RayWorkerGroup(
        resource_pool=resource_pool,
        ray_cls_with_init=ray_cls_with_init,
        device_name=config.trainer.device,
    )
    wg.init_model()

    total_samples = len(dataset)
    config_batch_size = config.data.batch_size
    num_batch = -(-total_samples // config_batch_size)
    # Keep one count per prompt. Difficulty buckets are produced only after all
    # rollouts have completed, which makes them exhaustive and mutually exclusive.
    correct_counts = np.zeros(total_samples, dtype=np.int32)

    for batch_idx in tqdm(range(num_batch)):
        print(f"[{batch_idx + 1}/{num_batch}] Start to process.")
        batch_chat_lst = chat_lst[batch_idx * config_batch_size : (batch_idx + 1) * config_batch_size]
        inputs = tokenizer.apply_chat_template(
            batch_chat_lst,
            add_generation_prompt=True,
            padding=True,
            truncation=True,
            max_length=config.rollout.prompt_length,
            return_tensors="pt",
            return_dict=True,
            tokenize=True,
        )
        input_ids = inputs["input_ids"]
        attention_mask = inputs["attention_mask"]
        position_ids = compute_position_id_with_mask(attention_mask)
        batch_dict = {"input_ids": input_ids, "attention_mask": attention_mask, "position_ids": position_ids}

        data = DataProto.from_dict(batch_dict)
        data = data.repeat(repeat_times=config.data.n_samples, interleave=True)
        data_padded, pad_size = pad_dataproto_to_divisor(data, wg.world_size)

        # START TO GENERATE FOR n_samples TIMES
        print(f"[{batch_idx + 1}/{num_batch}] Start to generate.")

        output_padded = wg.generate_sequences(data_padded)
        output = unpad_dataproto(output_padded, pad_size=pad_size)
        for i in range(len(batch_chat_lst)):
            correct_count = 0
            sample = batch_chat_lst[i][0]
            for n_sample in range(config.data.n_samples):
                data_item = output[i * config.data.n_samples + n_sample]
                response_str = tokenizer.decode(data_item.batch['responses'], skip_special_tokens=True)
                if default_compute_score(sample["data_source"], response_str, sample["ground_truth"], method="flexible") == 1.0:
                    correct_count += 1
            row_index = batch_idx * config_batch_size + i
            correct_counts[row_index] = correct_count

    print("total number of dataset:", len(dataset))

    difficulty_cfg = config.data.get("difficulty", {})
    difficulty_config = DifficultyConfig(
        hard_max_success_rate=difficulty_cfg.get(
            "hard_max_success_rate", 0.20
        ),
        easy_min_success_rate=difficulty_cfg.get(
            "easy_min_success_rate", 0.80
        ),
        prior_alpha=difficulty_cfg.get("prior_alpha", 1.0),
        prior_beta=difficulty_cfg.get("prior_beta", 1.0),
    )
    annotated_dataset = add_difficulty_metadata(
        dataset, correct_counts, config.data.n_samples, difficulty_config
    )

    makedirs(config.data.output_path, exist_ok=True)
    annotated_dataset.to_parquet(
        os.path.join(config.data.output_path, "difficulty.parquet")
    )
    for label in ("easy", "medium", "hard"):
        bucket = annotated_dataset[annotated_dataset["difficulty"] == label]
        print(f"total number of {label} dataset:", len(bucket))
        bucket.to_parquet(os.path.join(config.data.output_path, f"{label}.parquet"))

    # Preserve the old overlapping correct_N/wrong_N artifacts while existing
    # experiment scripts still reference them. They are compatibility outputs,
    # not the recommended difficulty buckets.
    if difficulty_cfg.get("write_legacy_splits", True):
        threshold = 1
        while threshold <= config.data.n_samples:
            correct_mask = correct_counts >= threshold
            correct_dataset = dataset[correct_mask]
            wrong_dataset = dataset[~correct_mask]
            print(
                f"legacy correct_{threshold}/wrong_{threshold} dataset sizes:",
                len(correct_dataset),
                len(wrong_dataset),
            )
            correct_dataset.to_parquet(
                os.path.join(config.data.output_path, f"correct_{threshold}.parquet")
            )
            wrong_dataset.to_parquet(
                os.path.join(config.data.output_path, f"wrong_{threshold}.parquet")
            )
            threshold *= 2

if __name__ == "__main__":
    main()
