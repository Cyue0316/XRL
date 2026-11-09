import pandas as pd
import os


ratio = 0.5
data_dir = "/obs/users/jiajun/verl/datasets/gsm8k/Qwen2.5-Math-1.5B"
dataset1 = pd.read_parquet(os.path.join(data_dir, "easy_1.parquet"))
dataset2 = pd.read_parquet(os.path.join(data_dir, "easy_2.parquet"))
dataset3 = pd.read_parquet(os.path.join(data_dir, "easy_4.parquet"))
dataset4 = pd.read_parquet(os.path.join(data_dir, "easy_8.parquet"))
dataset5 = pd.read_parquet(os.path.join(data_dir, "hard_8.parquet"))

dataset1_ids = dataset1["extra_info"].apply(lambda x: x["index"])
dataset2_ids = dataset2["extra_info"].apply(lambda x: x["index"])
dataset3_ids = dataset3["extra_info"].apply(lambda x: x["index"])
dataset4_ids = dataset4["extra_info"].apply(lambda x: x["index"])

mask1 = ~dataset2_ids.isin(dataset1_ids)
mask2 = ~dataset3_ids.isin(dataset2_ids)
mask3 = ~dataset4_ids.isin(dataset3_ids)

dataset2_1 = dataset2[mask1]
dataset3_2 = dataset3[mask2]
dataset4_3 = dataset4[mask3]

sample1 = dataset1.sample(frac=ratio, random_state=42)
sample2 = dataset2_1.sample(frac=ratio, random_state=42)
sample3 = dataset3_2.sample(frac=ratio, random_state=42)
sample4 = dataset4_3.sample(frac=ratio, random_state=42)

mix_dataset = pd.concat([sample1, sample2, sample3, sample4]).reset_index(drop=True)
mix_dataset = mix_dataset.sort_values(
    by="extra_info",
    key=lambda col: col.apply(lambda x: x["index"])
).reset_index(drop=True)

output_path = os.path.join(data_dir, f"mix{int(ratio*100)}_8.parquet")
mix_dataset.to_parquet(output_path)

# mix_dataset = pd.concat([dataset1, dataset2_1, dataset3_2, dataset4_3, dataset5]).reset_index(drop=True)
# output_path = os.path.join(data_dir, f"curriculum.parquet")
# mix_dataset.to_parquet(output_path)

print("number of mixed dataset:", len(mix_dataset))