import json
import pandas as pd
import numpy as np
import re


def extract_answer(response_str):
    answer = re.findall("(\\-?[0-9\\.\\,]+)", response_str)
    final_answer = None
    if len(answer) == 0:
        # no reward is there is no answer
        pass
    else:
        invalid_str = ["", "."]
        # find the last number that is not '.'
        for final_answer in reversed(answer):
            if final_answer not in invalid_str:
                break
    return final_answer

def extract_unique_jsonl(jsonl1, jsonl2, output_jsonl):
    unique_items = set()
    with open(jsonl1, 'r', encoding='utf-8') as f1:
        for line in f1:
            item = json.loads(line)
            unique_items.add(item.get('index'))

    with open(jsonl2, 'r', encoding='utf-8') as f2, open(output_jsonl, 'w', encoding='utf-8') as out_f:
        for line in f2:
            item = json.loads(line)
            if item.get('index') not in unique_items:
                out_f.write(json.dumps(item, ensure_ascii=False) + '\n')

# parquet_file = '/obs/users/jiajun/verl/datasets/gsm8k/Qwen2.5-Math-1.5B/hard_8.parquet'
# jsonl_file = '/obs/users/jiajun/verl/checkpoints/grpo/easy_8_train_gsm8k_Qwen2.5-Math-1.5B/validation/109_hard.jsonl'
# output_jsonl_file = '/obs/users/jiajun/verl/checkpoints/grpo/easy_8_train_gsm8k_Qwen2.5-Math-1.5B/validation/109_hard_correct.jsonl'

# df = pd.read_parquet(parquet_file)
# index_set = df["extra_info"].apply(lambda x: x["index"])

# filtered_data = []
# entropys = []
# with open(jsonl_file, 'r', encoding='utf-8') as f:
#     for line in f:
#         item = json.loads(line)
#         # if item.get('index') in index_set:
#         if item.get('score') == 1.0:
#         # if extract_answer(item.get('output')) != item.get('ground_truth'):
#             filtered_data.append(item)
#             entropys.append(item.get('entropys', 0.0))

# with open(output_jsonl_file, 'w', encoding='utf-8') as f:
#     for item in filtered_data:
#         f.write(json.dumps(item, ensure_ascii=False) + '\n')

# print(f"✅ 筛选完成，共保存 {len(filtered_data)} 条记录到 {output_jsonl_file}")
# print(f"平均熵值为 {np.mean(entropys)}")

jsonl1 = '/obs/users/jiajun/verl/checkpoints/grpo/grpo_train_gsm8k_Qwen2.5-Math-1.5B/validation/116_hard_correct.jsonl'
jsonl2 = '/obs/users/jiajun/verl/checkpoints/grpo/easy_8_train_gsm8k_Qwen2.5-Math-1.5B/validation/109_hard_correct.jsonl'
output_jsonl = '/obs/users/jiajun/verl/checkpoints/grpo/easy_8_train_gsm8k_Qwen2.5-Math-1.5B/validation/easy_8_correct_full_incorrect.jsonl'
extract_unique_jsonl(jsonl1, jsonl2, output_jsonl)