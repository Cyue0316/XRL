import pandas as pd
import os


data_dir = "/mnt/data3/XRL/datasets/math/Qwen2.5-Math-1.5B_2"
dataset1 = pd.read_parquet(os.path.join(data_dir, "wrong_1.parquet"))

sample = dataset1.sample(n=1, random_state=42)

sample_128 = pd.concat([sample] * 128, ignore_index=True)

output_path = os.path.join(data_dir, "wrong_1_os_1.parquet")

sample_128.to_parquet(output_path, index=False)

print(f"保存完成: {output_path}")