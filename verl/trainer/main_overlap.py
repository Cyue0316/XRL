import json
import pandas as pd

def load_scores(file_path):
    with open(file_path, 'r') as f:
        return [json.loads(line.strip())["score"] for line in f]

def analyze_overlap(baseline_scores, model_scores):
    both_correct = 0
    baseline_correct_model_wrong = 0
    baseline_wrong_model_correct = 0

    for b, m in zip(baseline_scores, model_scores):
        if b == 1 and m == 1:
            both_correct += 1
        elif b == 1 and m == 0:
            baseline_correct_model_wrong += 1
        elif b == 0 and m == 1:
            baseline_wrong_model_correct += 1

    return {
        "both_correct": both_correct,
        "baseline_correct_model_wrong": baseline_correct_model_wrong,
        "baseline_wrong_model_correct": baseline_wrong_model_correct
    }

def compute_accuracy(scores):
    return sum(scores) / len(scores)

def compute_jaccard_overlap(baseline_scores, model_scores):
    both_correct = 0
    either_correct = 0

    for b, m in zip(baseline_scores, model_scores):
        if b == 1 or m == 1:
            either_correct += 1
        if b == 1 and m == 1:
            both_correct += 1

    return both_correct / either_correct if either_correct > 0 else 0.0

def load_indices(subset_path):
    df = pd.read_parquet(subset_path)
    return df["extra_info"].apply(lambda x: x["index"]).values

grpo_file = "/obs/users/jiajun/verl/checkpoints/grpo/grpo_gsm8k_Qwen2.5-Math-1.5B/validation/116.jsonl"
model_names = ["easy_1", "easy_2", "easy_4", "easy_8"]
model_files = ["/obs/users/jiajun/verl/checkpoints/grpo/easy_1_gsm8k_Qwen2.5-Math-1.5B/validation/81.jsonl", "/obs/users/jiajun/verl/checkpoints/grpo/easy_2_gsm8k_Qwen2.5-Math-1.5B/validation/96.jsonl",
               "/obs/users/jiajun/verl/checkpoints/grpo/easy_4_gsm8k_Qwen2.5-Math-1.5B/validation/105.jsonl", "/obs/users/jiajun/verl/checkpoints/grpo/easy_8_gsm8k_Qwen2.5-Math-1.5B/validation/109.jsonl"]

grpo_scores = load_scores(grpo_file)
grpo_acc = compute_accuracy(grpo_scores)
print(f"[grpo Accuracy] {grpo_acc:.2%}")
print("-" * 50)

easy_idx = load_indices(f"/obs/users/jiajun/verl/datasets/gsm8k/Qwen2.5-Math-1.5B/test/easy.parquet")
medium_idx = load_indices(f"/obs/users/jiajun/verl/datasets/gsm8k/Qwen2.5-Math-1.5B/test/medium.parquet")
hard_idx = load_indices(f"/obs/users/jiajun/verl/datasets/gsm8k/Qwen2.5-Math-1.5B/test/hard.parquet")

for i in range(len(model_files)):
    model_name = model_names[i]
    model_file = model_files[i]
    model_scores = load_scores(model_file)
    model_acc = compute_accuracy(model_scores)
    result = analyze_overlap(grpo_scores, model_scores)
    overlap = compute_jaccard_overlap(grpo_scores, model_scores)
    correct_wrong = [
        idx for idx, (b, m) in enumerate(zip(grpo_scores, model_scores))
        if b == 1 and m == 0
    ]
    easy_correct_wrong = [i for i in correct_wrong if i in easy_idx]
    medium_correct_wrong = [i for i in correct_wrong if i in medium_idx]
    hard_correct_wrong = [i for i in correct_wrong if i in hard_idx]

    wrong_correct = [
        idx for idx, (b, m) in enumerate(zip(grpo_scores, model_scores))
        if b == 0 and m == 1
    ]
    easy_wrong_correct = [i for i in wrong_correct if i in easy_idx]
    medium_wrong_correct = [i for i in wrong_correct if i in medium_idx]
    hard_wrong_correct = [i for i in wrong_correct if i in hard_idx]
    print(f"Comparison with {model_name}:")
    print(f"  {model_name} Accuracy: {model_acc:.2%}")
    print(f"  Both correct: {result['both_correct']}")
    print(f"  grpo correct, {model_name} wrong: {result['baseline_correct_model_wrong']}")
    print(f"- Easy: {len(easy_correct_wrong)} samples ({len(easy_correct_wrong)/len(correct_wrong):.2%})")
    print(f"- Medium: {len(medium_correct_wrong)} samples ({len(medium_correct_wrong)/len(correct_wrong):.2%})")
    print(f"- Hard: {len(hard_correct_wrong)} samples ({len(hard_correct_wrong)/len(correct_wrong):.2%})")
    print(f"  grpo wrong, {model_name} correct: {result['baseline_wrong_model_correct']}")
    print(f"- Easy: {len(easy_wrong_correct)} samples ({len(easy_wrong_correct)/len(wrong_correct):.2%})")
    print(f"- Medium: {len(medium_wrong_correct)} samples ({len(medium_wrong_correct)/len(wrong_correct):.2%})")
    print(f"- Hard: {len(hard_wrong_correct)} samples ({len(hard_wrong_correct)/len(wrong_correct):.2%})")
    print(f"  Jaccard Overlap (both correct / either correct): {overlap:.2%}")
    print("-" * 50)
