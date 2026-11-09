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
Generate responses given a dataset of prompts, then bucket every prompt with
intractable@n / hard@k / mix@2 / easy@k / trivial@n difficulty labels.

Same rollout pipeline as main_selection2.py (fixed n_samples rollouts per
prompt, correct-count statistics), but the bucketing is parameter-free:
intractable@n (0 correct), trivial@n (n correct), and hard@k / easy@k bands
on the minority count m = min(c, n - c), where k = n/m rounded up to a power
of two (hard@k on the c < n/2 side, easy@k on the c > n/2 side, unsigned
mix@2 at the exact center). Buckets are mutually exclusive and totally
ordered along the difficulty axis.
"""

import os

import hydra
import numpy as np
import ray
from tqdm import tqdm
os.environ["NCCL_DEBUG"] = "WARN"
os.environ["TOKENIZERS_PARALLELISM"] = "true"
# os.environ['TORCH_COMPILE_DISABLE'] = '1'

import json
import shutil
import tempfile
from pprint import pprint
import pandas as pd
from omegaconf import OmegaConf

from verl import DataProto
from verl.protocol import pad_dataproto_to_divisor, unpad_dataproto
from verl.single_controller.ray import RayClassWithInitArgs, RayResourcePool, RayWorkerGroup
from verl.trainer.difficulty import (
    add_mix_metadata,
    mix_label_order,
    mix_label_to_filename,
)
from verl.utils import hf_tokenizer
from verl.utils.fs import copy_to_local
from verl.utils.hdfs_io import makedirs
from verl.utils.model import compute_position_id_with_mask
from verl.utils.reward_score import default_compute_score
from verl.workers.fsdp_workers import ActorRolloutRefWorker


def safe_to_parquet(df: pd.DataFrame, path: str) -> None:
    """Write a parquet, staging on the local FS first.

    pyarrow's own writer opens the output via ``open_output_stream`` which
    errors with ``errno 5`` on the /mnt Alluxio-FUSE output path (plain
    buffered IO works). We stage with pyarrow on /tmp, copy via
    ``shutil.copyfile`` to a sibling tmp file, then ``os.replace`` — the rename
    is required for Alluxio-FUSE to actually commit the bytes (a copyfile
    straight to the final path can leave a 0-byte / unreadable file).
    """
    path = os.fspath(path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".fuse_tmp"
    try:
        with tempfile.TemporaryDirectory() as td:
            staging = os.path.join(td, os.path.basename(path))
            df.to_parquet(staging)
            shutil.copyfile(staging, tmp)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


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
    # Keep one count per prompt. Mix labels are derived only after all rollouts
    # have completed, which makes the buckets exhaustive and mutually exclusive.
    #
    # Checkpoint correct_counts after every batch: a full run is dozens of
    # hours, and without persistence a mid-run crash (e.g. NCCL watchdog
    # timeout) loses all completed rollout work. On restart, completed batches
    # are skipped. Sampling is stochastic, so a resumed run is statistically
    # equivalent to an uninterrupted one, not bit-identical.
    #
    # In addition to the counts checkpoint, each batch's annotated rows (the
    # original dataset slice plus all mix_* / difficulty_* columns) are written
    # to a shard parquet under shards_dir. Because the mix label is a per-row
    # pure function of the correct count c, annotation can happen per batch as
    # soon as c is known. The final artifact is produced by concatenating all
    # shard files after the loop, so partial results are inspectable mid-run
    # and a resume never re-annotates finished batches. Shards are written
    # BEFORE advancing the counts checkpoint so that "next_batch == B" implies
    # "shards for batches < B are on disk"; this keeps shard set and counts
    # checkpoint consistent across crashes (a re-rolled edge batch only changes
    # that one batch's stochastic counts, statistically equivalent to a clean
    # run).
    makedirs(config.data.output_path, exist_ok=True)
    shards_dir = os.path.join(config.data.output_path, "mix_shards")
    makedirs(shards_dir, exist_ok=True)
    ckpt_path = os.path.join(config.data.output_path, "correct_counts.ckpt.npz")
    start_batch = 0
    if os.path.exists(ckpt_path):
        ckpt = np.load(ckpt_path)
        correct_counts = ckpt["correct_counts"]
        start_batch = int(ckpt["next_batch"])
        assert len(correct_counts) == total_samples, "checkpoint does not match dataset size"
        print(f"Resuming from checkpoint: {start_batch}/{num_batch} batches already done.")
        # Backfill any shard missing for already-completed batches (e.g. a
        # checkpoint written by a version of this script that did not emit
        # shards). Those batches will never be re-rolled, so the checkpoint's
        # correct_counts are authoritative for them; annotating from those
        # counts is GPU-free and makes the shard set consistent with the
        # counts checkpoint before the loop resumes.
        existing_shards = {f for f in os.listdir(shards_dir) if f.startswith("shard_") and f.endswith(".parquet")}
        backfilled = 0
        for done_batch in range(start_batch):
            s, e = done_batch * config_batch_size, min((done_batch + 1) * config_batch_size, total_samples)
            shard_name = f"shard_{done_batch:05d}_{s:07d}_{e:07d}.parquet"
            if shard_name in existing_shards:
                continue
            batch_dataset = add_mix_metadata(
                dataset.iloc[s:e].reset_index(drop=True),
                correct_counts[s:e],
                config.data.n_samples,
            )
            tmp_shard_path = os.path.join(shards_dir, shard_name + ".tmp")
            safe_to_parquet(batch_dataset, tmp_shard_path)
            os.replace(tmp_shard_path, os.path.join(shards_dir, shard_name))
            backfilled += 1
        if backfilled > 0:
            print(f"Backfilled {backfilled} shard(s) for already-completed batches.")
    else:
        correct_counts = np.zeros(total_samples, dtype=np.int32)

    for batch_idx in tqdm(range(start_batch, num_batch), initial=start_batch, total=num_batch):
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
            score_method = config.data.get("score_method", "flexible")
            for n_sample in range(config.data.n_samples):
                data_item = output[i * config.data.n_samples + n_sample]
                response_str = tokenizer.decode(data_item.batch['responses'], skip_special_tokens=True)
                if default_compute_score(sample["data_source"], response_str, sample["ground_truth"], method=score_method) == 1.0:
                    correct_count += 1
            row_index = batch_idx * config_batch_size + i
            correct_counts[row_index] = correct_count

        # Write this batch's annotated rows to a shard before advancing the
        # counts checkpoint (see the ordering rationale above).
        start_row = batch_idx * config_batch_size
        end_row = min(start_row + config_batch_size, total_samples)
        batch_dataset = add_mix_metadata(
            dataset.iloc[start_row:end_row].reset_index(drop=True),
            correct_counts[start_row:end_row],
            config.data.n_samples,
        )
        shard_name = f"shard_{batch_idx:05d}_{start_row:07d}_{end_row:07d}.parquet"
        tmp_shard_path = os.path.join(shards_dir, shard_name + ".tmp")
        safe_to_parquet(batch_dataset, tmp_shard_path)
        os.replace(tmp_shard_path, os.path.join(shards_dir, shard_name))

        # Write-then-rename so a crash mid-write cannot corrupt the checkpoint.
        # (np.savez appends .npz to names lacking it, so keep the suffix.)
        tmp_ckpt_path = ckpt_path + ".tmp.npz"
        np.savez(tmp_ckpt_path, correct_counts=correct_counts, next_batch=batch_idx + 1)
        os.replace(tmp_ckpt_path, ckpt_path)

    print("total number of dataset:", len(dataset))

    # Reconstruct the full annotated dataset by concatenating the per-batch
    # shards written during the loop. The concat preserves batch order, which
    # is the same as the original dataset order, so the result is identical to
    # annotating the whole dataset at once (minus the stochastic edge-batch
    # caveat already noted for resumes).
    shard_paths = sorted(
        os.path.join(shards_dir, f)
        for f in os.listdir(shards_dir)
        if f.startswith("shard_") and f.endswith(".parquet")
    )
    missing = num_batch - len(shard_paths)
    if missing > 0:
        raise RuntimeError(
            f"expected {num_batch} shard files but found {len(shard_paths)}; "
            f"{missing} batch(es) missing under {shards_dir}"
        )
    annotated_dataset = pd.concat(
        (pd.read_parquet(p) for p in shard_paths), ignore_index=True
    )

    makedirs(config.data.output_path, exist_ok=True)
    safe_to_parquet(
        annotated_dataset,
        os.path.join(config.data.output_path, "mix_difficulty.parquet"),
    )

    # Write one parquet per non-empty bucket, in hardest-to-easiest order, and
    # record every bucket (including empty ones) in the summary.
    summary = {
        "total_count": int(len(dataset)),
        "num_rollouts": int(config.data.n_samples),
        "scorer": {
            "method": score_method,
            "note": "flexible_norm canonicalises numeric tokens (drops .00 / thousands sep / trailing period) before comparing",
        },
        "sampling": {
            "temperature": float(config.rollout.temperature),
            "top_k": int(config.rollout.top_k),
            "top_p": float(config.rollout.top_p),
            "prompt_length": int(config.rollout.prompt_length),
            "response_length": int(config.rollout.response_length),
        },
        "buckets": {},
    }
    for label in mix_label_order(config.data.n_samples):
        bucket = annotated_dataset[annotated_dataset["mix_label"] == label]
        print(f"total number of {label} dataset:", len(bucket))
        summary["buckets"][label] = {
            "count": int(len(bucket)),
            "fraction": float(len(bucket) / len(dataset)),
            "mean_raw_success_rate": (
                float(bucket["difficulty_raw_success_rate"].mean())
                if len(bucket)
                else None
            ),
        }
        if len(bucket):
            filename = mix_label_to_filename(label)
            safe_to_parquet(bucket, os.path.join(config.data.output_path, f"{filename}.parquet"))

    summary_path = os.path.join(config.data.output_path, "mix_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
