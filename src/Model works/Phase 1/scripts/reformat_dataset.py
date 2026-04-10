
import os
import torch
import pandas as pd
import json
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel



BASE_MODEL_NAME = "codellama/CodeLlama-7b-Instruct-hf"
ADAPTER_PATH = "../models/security_llama_7b_validated"


INPUT_DATA_PATH = "../data/processed/filtered_security_findings.csv"

OUTPUT_DATA_PATH = "../data/processed/training_dataset_llama_style.jsonl"


print("--- Loading the fine-tuned Code Llama model to act as the teacher... ---")
quant_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=False
)
base_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL_NAME,
    quantization_config=quant_config,
    device_map="auto",
    torch_dtype=torch.float16,
    offload_folder="../models/offload_base"
)
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_NAME)
model = PeftModel.from_pretrained(base_model, ADAPTER_PATH)
print("--- ✅ Teacher model loaded successfully ---")


def reformat_dataset(model, tokenizer, input_path, output_path):
    """
    Reads raw findings, reformats them using our fine-tuned Llama model,
    and saves them in a new instruction dataset for Gemma.
    """
    print("--- Starting dataset reformatting process ---")
    
    source_df = pd.read_csv(input_path)
    processed_ids = set()
    
    if os.path.isfile(output_path):
        with open(output_path, 'r') as f:
            for line in f:
                entry = json.loads(line)
                processed_ids.add(entry['id'])
        print(f"--- Resuming. {len(processed_ids)} entries already reformatted. ---")

    rows_to_process = [row for index, row in source_df.iterrows() if row['id'] not in processed_ids]
    if not rows_to_process:
        print("\n--- ✅ All entries have already been reformatted. ---")
        return

    print(f"--- {len(rows_to_process)} entries remaining to be reformatted. ---")

    
    reformat_instruction = """Your task is to rewrite the following raw security finding into a clean, numbered list format.

Your response MUST start with a single introductory sentence like "The provided code has security vulnerabilities:".
Each item in the list must follow this exact format: `1. [Vulnerability Title]: [One-sentence description]`.
Do NOT use markdown, bolding, recommendations, or any text after the numbered list.

Raw finding to reformat:
"""

    with open(output_path, 'a') as f:
        for row in tqdm(rows_to_process, desc="Reformatting entries"):
            try:
                raw_description = row['description']
                prompt = f"<s>[INST] {reformat_instruction}{raw_description} [/INST]"
                
                input_ids = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1024).input_ids.cuda()
                outputs = model.generate(input_ids=input_ids, max_new_tokens=256)
                
                result = tokenizer.decode(outputs[0], skip_special_tokens=True)
                formatted_analysis = result.split("[/INST]")[1].strip()

                new_entry = {
                    "id": int(row['id']),
                    "instruction": "Analyze the provided Python code and identify security vulnerabilities.",
                    "input": "", 
                    "output": formatted_analysis
                }
                f.write(json.dumps(new_entry) + "\n")
            except Exception as e:
                print(f"Failed to process ID {row['id']}. Error: {e}")
                continue
    
    print(f"\n--- ✅ Dataset reformatting complete! ---")

if __name__ == "__main__":
    reformat_dataset(model, tokenizer, INPUT_DATA_PATH, OUTPUT_DATA_PATH)