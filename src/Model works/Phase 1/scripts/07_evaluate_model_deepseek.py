
import os
import torch
import pandas as pd
import csv
import glob
import random
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel


BASE_MODEL_NAME = "deepseek-ai/deepseek-coder-6.7b-instruct"
ADAPTER_PATH = "../models/security_deepseek_6.7b"
CODEBASE_DIR = "../data/python_code_files/"
RESULTS_PATH = "../data/processed/deepseek_model_evaluation_results.csv"
SAMPLE_SIZE = 5000


print("--- Loading fine-tuned DeepSeek model... ---")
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
    torch_dtype=torch.float16
)
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_NAME)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

model = PeftModel.from_pretrained(base_model, ADAPTER_PATH)
model = model.merge_and_unload()
print("--- ✅ Model loaded successfully ---")


def run_evaluation_loop(model, tokenizer, codebase_path, results_path, sample_size):
    print(f"\n--- Starting bulk inference for a random sample of {sample_size} files... ---")

    processed_files, file_exists = set(), os.path.isfile(results_path)
    if file_exists:
        try:
            results_df = pd.read_csv(results_path)
            if 'filepath' in results_df.columns:
                processed_files = set(results_df['filepath'])
            print(f"--- Resuming. {len(processed_files)} files have already been processed. ---")
        except pd.errors.EmptyDataError:
            file_exists = False

    file_list = glob.glob(os.path.join(codebase_path, '**/*.py'), recursive=True)
    random.shuffle(file_list)
    sample_file_list = file_list[:sample_size]
    
    files_to_process = [f for f in sample_file_list if os.path.relpath(f, codebase_path) not in processed_files]
    
    if not files_to_process:
        print("\n--- ✅ All files in the sample have already been processed. Evaluation complete! ---")
        return

    print(f"--- {len(files_to_process)} files remaining to be analyzed. ---")
    
    instruction = """Analyze the following Python code for security vulnerabilities.
- List the identified vulnerabilities using a bulleted list (e.g., using '-').
- Be concise and do not include conversational text.
- If no vulnerabilities are found, please state 'No vulnerabilities found.'"""

    with open(results_path, 'a', newline='', encoding='utf-8') as f:
        writer = csv.writer(f, quoting=csv.QUOTE_ALL)
        if not file_exists or len(processed_files) == 0:
            writer.writerow(['filepath', 'model_analysis'])

        for filepath in tqdm(files_to_process, desc="Analyzing files"):
            try:
                with open(filepath, 'r', errors='ignore') as code_file:
                    content = code_file.read()
                if not content.strip(): continue

                prompt = f"## Instruction:\n{instruction}\n\n## Input:\n{content}\n\n## Response:\n"
                
                inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=4096).to(model.device)
                
                
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=256,
                    do_sample=True,
                    temperature=0.1,
                    repetition_penalty=1.15  
                )
                
                full_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
                
                try:
                    analysis = full_text.split("## Response:\n")[1].strip()
                except IndexError:
                    analysis = "Error: Model did not follow the expected output format."

                relative_path = os.path.relpath(filepath, codebase_path)
                writer.writerow([relative_path, analysis])

            except Exception as e:
                print(f"Failed to process {filepath}. Error: {e}")
                continue
    
    print(f"\n--- ✅ Evaluation complete! Results for all {sample_size} files saved to {results_path} ---")

def main():
    run_evaluation_loop(model, tokenizer, CODEBASE_DIR, RESULTS_PATH, SAMPLE_SIZE)

if __name__ == "__main__":
    main()