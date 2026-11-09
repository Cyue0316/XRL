import pandas as pd
import os


data_dir = "/obs/users/jiajun/verl/datasets/gsm8k/Qwen2.5-Math-1.5B/test"
dataset1 = pd.read_parquet(os.path.join(data_dir, "easy_1.parquet"))
dataset2 = pd.read_parquet(os.path.join(data_dir, "easy_8.parquet"))

dataset1_ids = dataset1["extra_info"].apply(lambda x: x["index"])
dataset2_ids = dataset2["extra_info"].apply(lambda x: x["index"])

mask = ~dataset2_ids.isin(dataset1_ids)

dataset3 = dataset2[mask]

output_path = os.path.join(data_dir, f"medium.parquet")
dataset3.to_parquet(output_path)

print("number of duplicated dataset:", len(dataset3))