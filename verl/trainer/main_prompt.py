import pandas as pd
import os

data_dir = "data/gsm8k_raw"

train_dataset = pd.read_parquet(os.path.join(data_dir, "train.parquet"))
test_dataset = pd.read_parquet(os.path.join(data_dir, "test.parquet"))

selected_indices = [0, 34, 26, 36, 69]

contents, answers, ground_truths = [], [], []

prompt_1 = """<|im_start|>system\n\
You are an expert math assistant. Your role is to provide step-by-step calculations for each problem and deliver the correct final answer. Each solution should be logically structured, with no extra commentary or deviation from the required steps. \
Your responses must be concise, accurate, and in the exact format specified below. Your sole focus should be on solving the problem as efficiently as possible. Do not include any extraneous information.\n\
### Guidelines for your response:\n\
1. Your response must contain only step-by-step calculations and the final answer.\n\
2. The final output **must** be formatted as: #### <number>.\n\
Replace `<number>` with the correct final result (either an integer or a floating-point number). No deviations or alternative formats are allowed.\n\
3. Do not add any commentary, questions, greetings, or extra remarks.\n\
4. Ensure your calculations are clear, concise, and correct, but only include the steps required to arrive at the final answer.\n\
Please answer each question step by step and provide the final answer following the instructions below.\n\
<|im_end|>\n<|im_start|>user\n\
Below are some demonstrations of how to format your answers:\n
Question: {question}\nAnswer:\n{answer}\n
### Now, based on the provided questions, respond to the following mathematical problem:{promblem}\n<|im_end|>\n\n<|im_start|>assistant"""

prompt_2 = """You are a careful mathematician.\n
Your goal is to solve the given math problem step by step,\n
showing ALL intermediate calculations before arriving at the final answer.\n
Never skip reasoning steps.\n
The final answer must be placed after '####'.\n
\n
---\n
\n
### Example 1\n
**Problem:** {question}\n
\n
**Step-by-step reasoning:**\n
{answer}
\n
**Final Answer:**{ground_truth}\n
\n
---\n
\n
…
### Now solve:\n
**Problem:** {promblem}\n
\n
**Step-by-step reasoning:**\n"""

prompt_3 = """You are an expert mathematician. Solve the following math problems. For each problem, you must **show all intermediate steps** and the formula used to arrive at the final answer. Present the solution in a clear, step-by-step manner. Your final, exact answer should be a single number or short phrase placed after the '####' delimiter.\n\n### Example 1\n**Problem:** {question}\n**Solution:**\n{answer}\n- **Final Answer:** {ground_truth}\n\n---\n\n### New Problem\n**Problem:** {promblem}\n**Solution:**\n"""

prompt_4 = """**## Role & Instruction**\nYou are a mathematical reasoning specialist. You MUST solve problems by explicitly showing your step-by-step reasoning process. Never skip intermediate calculations. Always place your final answer after `####` on its own line.\n\n
**## Demonstration Examples**\n\n
**User:**\n{question}\n\n
**Assistant:**\n{answer}\n\n
**## Current Task**\nApply the same step-by-step reasoning to solve this problem:\n\n
**User:**\n{promblem}"""

prompt_5 = """You are a careful mathematical reasoner.\n  
For every problem you MUST:\n\n  
1. Declare every intermediate formula on its own line.\n  
2. Show the numeric substitution in parentheses immediately after the formula.\n  
3. Only when all steps are finished, write the exact final number after the marker “####”.\n\n  
Below are some examples.  Your actual question comes after the dashed line.\n\n  
---\n\n**Example 1**\n  
{question}\n\n  
{answer}\n\n  
---\n\nNow solve the following problem exactly as shown above.\n  
{promblem}
"""

prompt_6 = """<|im_start|>system\n\
You are an expert math assistant. Your role is to provide step-by-step calculations for each problem and deliver the correct final answer. Each solution should be logically structured, with no extra commentary or deviation from the required steps. \
Your responses must be concise, accurate, and in the exact format specified below. Your sole focus should be on solving the problem as efficiently as possible. Do not include any extraneous information.\n\
### Guidelines for your response:\n\
1. Your response must contain only step-by-step calculations and the final answer.\n\
2. The final output **must** be formatted as: #### <number>.\n\
Replace `<number>` with the correct final result (either an integer or a floating-point number). No deviations or alternative formats are allowed.\n\
3. Do not add any commentary, questions, greetings, or extra remarks.\n\
4. Ensure your calculations are clear, concise, and correct, but only include the steps required to arrive at the final answer.\n\
Please answer each question step by step and provide the final answer following the instructions below.\n\
<|im_end|>\n<|im_start|>user\n\
Below are some demonstrations of how to format your answers:\n
Question1: {question_1}\nAnswer1:\n{answer_1}\n
Question2: {question_2}\nAnswer2:\n{answer_2}\n
Question3: {question_3}\nAnswer3:\n{answer_3}\n
### Now, based on the provided questions, respond to the following mathematical problem:{promblem}\n<|im_end|>\n\n<|im_start|>assistant"""

prompts = [prompt_1, prompt_2, prompt_3, prompt_4, prompt_5]

for i in selected_indices:
    row = train_dataset.iloc[i]
    content = row["prompt"][0]["content"]
    answer = row["extra_info"]["answer"]
    ground_truth = row["reward_model"]["ground_truth"]
    contents.append(content)
    answers.append(answer)
    ground_truths.append(ground_truth)

values = {"question": contents[0], "answer": answers[0], "ground_truth": ground_truths[0]}

for idx in range(len(prompts)):
    prompt = prompts[idx]
    train_dataset = pd.read_parquet(os.path.join(data_dir, "train.parquet"))
    test_dataset = pd.read_parquet(os.path.join(data_dir, "test.parquet"))
    
    def modify_content(row):
        old_content = row["prompt"][0]["content"]

        new_content = prompt.format(promblem=old_content, **values)

        row["prompt"][0]["content"] = new_content
        return row

    train_dataset = train_dataset.apply(modify_content, axis=1)
    test_dataset = test_dataset.apply(modify_content, axis=1)

    train_dataset.to_parquet(os.path.join(data_dir, f"train_prompt{idx+1}.parquet"), index=False)
    test_dataset.to_parquet(os.path.join(data_dir, f"test_prompt{idx+1}.parquet"), index=False)
