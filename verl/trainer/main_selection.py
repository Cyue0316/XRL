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
import math
import pandas as pd
from omegaconf import OmegaConf

from verl import DataProto
from verl.protocol import pad_dataproto_to_divisor, unpad_dataproto
from verl.single_controller.ray import RayClassWithInitArgs, RayResourcePool, RayWorkerGroup
from verl.utils import hf_tokenizer
from verl.utils.fs import copy_to_local
from verl.utils.hdfs_io import makedirs
from verl.utils.model import compute_position_id_with_mask
from verl.workers.fsdp_workers import ActorRolloutRefWorker
from verl.utils.reward_score import default_compute_score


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


# def extract_answer(data_source, response_str):
#     if data_source == "openai/gsm8k":
#         from verl.utils.reward_score import gsm8k
#         extracted_answer = gsm8k.extract_solution(response_str, method="flexible")
#     elif data_source in ['lighteval/MATH', 'DigitalLearningGmbH/MATH-lighteval', 'xDAN2099/lighteval-MATH', 'haizhongzheng/DAPO-Math-17K-cleaned', 'open-r1/OpenR1-Math-220k', 'HuggingFaceH4/aime_2024', 'AI-MO/aimo-validation-amc', 'HuggingFaceH4/MATH-500', 'math-ai/minervamath', 'math-ai/olympiadbench']:
#         from verl.utils.reward_score import math
#         try:
#             string_in_last_boxed = math.last_boxed_only_string(response_str)
#             if string_in_last_boxed is not None:
#                 extracted_answer = math.remove_boxed(string_in_last_boxed)
#             else:
#                 extracted_answer = None
#         except Exception as e:
#             print(f"Error extracting answer from {response_str}: {e}")
#             extracted_answer = None
#     elif data_source in ['Idavidrein/gpqa']:
#         from verl.utils.reward_score import gpqa
#         extracted_answer = gpqa.extract_solution(response_str)
#     # elif "countdown" in data_source.lower():
#     #     from verl.utils.reward_score import countdown
#     #     extracted_answer = countdown.extract_solution(response_str)
#     else:
#         raise NotImplementedError(f"Reward function is not implemented for {data_source=}")  
#     return extracted_answer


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
    k = int(math.log2(config.data.n_samples)) + 1
    threshold_list = [2**i for i in range(k)]
    easy_list = [[] for _ in range(k)]
    hard_list = [[] for _ in range(k)]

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
        flag_list = [False] * config_batch_size

        data = DataProto.from_dict(batch_dict)
        data_padded, pad_size = pad_dataproto_to_divisor(data, wg.world_size)

        # START TO GENERATE FOR n_samples TIMES
        print(f"[{batch_idx + 1}/{num_batch}] Start to generate.")
        for n_sample in range(config.data.n_samples):
            if np.all(np.array(flag_list)):
                break
            output_padded = wg.generate_sequences(data_padded)
            output = unpad_dataproto(output_padded, pad_size=pad_size)

            for i in range(len(output)):
                i_sample = batch_idx * config_batch_size + i
                if flag_list[i]: 
                    continue
                sample = batch_chat_lst[i][0]
                data_item = output[i]
                prompt_length = data_item.batch["prompts"].shape[-1]
                valid_response_length = data_item.batch["attention_mask"][prompt_length:].sum()
                valid_response_ids = data_item.batch["responses"][:valid_response_length]
                response_str = tokenizer.decode(output[i].batch['responses'], skip_special_tokens=True)
                # extracted_answer = extract_answer(sample["data_source"], response_str)
                # if extracted_answer == sample["ground_truth"]:
                if default_compute_score(sample["data_source"], response_str, sample["ground_truth"]) == 1.0:
                    for j in range(k):
                        if n_sample + 1 <= threshold_list[j]:
                            easy_list[j].append(i_sample)
                    # easy_list.append(i_sample)
                    flag_list[i] = True
                else:
                    if n_sample + 1 in threshold_list:
                        j = threshold_list.index(n_sample + 1)
                        hard_list[j].append(i_sample)
                # if n_sample == config.data.n_samples-1 and extracted_answer != sample["ground_truth"]:
                #     hard_list.append(i_sample)

    print("total number of dataset:", len(dataset))

    for i in range(k):
        n_sample = threshold_list[i]
        # assert len(easy_list[i]) == len(set(easy_list[i])), f"Easy list {n_sample} contains duplicate elements."
        # assert len(hard_list[i]) == len(set(hard_list[i])), f"Hard list {n_sample} contains duplicate elements."
        # assert len(easy_list[i]) + len(hard_list[i]) == len(dataset), f"The length of easy list {n_sample} and hard list {n_sample} does not match the length of the dataset."

        print(f"total number of easy pass@{n_sample} dataset:", len(easy_list[i]))
        print(f"total number of hard pass@{n_sample} dataset:", len(hard_list[i]))
        
        easy_dataset = dataset.iloc[easy_list[i]]
        hard_dataset = dataset.iloc[hard_list[i]]

        # write to a new parquet
        easy_path = os.path.join(config.data.output_path, f"easy_{n_sample}.parquet")
        easy_dir = os.path.dirname(easy_path)
        makedirs(easy_dir, exist_ok=True)
        easy_dataset.to_parquet(easy_path)

        hard_path = os.path.join(config.data.output_path, f"hard_{n_sample}.parquet")
        hard_dir = os.path.dirname(hard_path)
        makedirs(hard_dir, exist_ok=True)
        hard_dataset.to_parquet(hard_path)

if __name__ == "__main__":
    main()
