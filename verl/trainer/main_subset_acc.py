import pandas as pd
import json

def load_result_scores(result_file):
    scores = []
    with open(result_file, 'r', encoding='utf-8') as f:
        for line in f:
            entry = json.loads(line)
            score = entry.get("score", entry.get("reward", 0))
            scores.append(score)
    return scores

def compute_subset_accuracy(subset_file, result_scores):
    df = pd.read_parquet(subset_file)

    indices = df["extra_info"].apply(lambda x: x["index"]).values
    matched_scores = [result_scores[i] for i in indices if i < len(result_scores)]
    accuracy = sum(matched_scores) / len(matched_scores)
    return accuracy, len(matched_scores), len(df)

result_scores = load_result_scores("/obs/users/jiajun/verl/checkpoints/grpo/medium_8_format0.5_gsm8k_Qwen2.5-Math-1.5B/validation/28.jsonl")

for subset in ["easy", "medium", "hard"]:
    file = f"/obs/users/jiajun/verl/datasets/gsm8k/Qwen2.5-Math-1.5B/test/{subset}.parquet"
    acc, matched, total = compute_subset_accuracy(file, result_scores)
    print(f"{subset.capitalize()} Set Accuracy: {acc:.2%} ({matched}/{total} matched)")
