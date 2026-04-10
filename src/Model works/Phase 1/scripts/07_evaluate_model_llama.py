
import os
import torch
import pandas as pd
import json
import csv
import glob
import random
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel


BASE_MODEL_NAME = "codellama/CodeLlama-7b-Instruct-hf"
ADAPTER_PATH = "../models/security_llama_7b_validated"
CODEBASE_DIR = "../data/python_code_files/"
RESULTS_PATH = "../data/processed/llama_model_evaluation_results.csv"
SAMPLE_SIZE = 5000


print("--- Loading fine-tuned model... ---")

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
print("--- ✅ Model loaded successfully ---")


def run_evaluation_loop(model, tokenizer, codebase_path, results_path, sample_size):
    """Runs inference on a random sample, with the ability to resume."""
    print(f"\n--- Starting bulk inference for a random sample of {sample_size} files... ---")

    
    processed_files = set()
    file_exists = os.path.isfile(results_path)

    if file_exists:
        print(f"--- Found existing results file at '{results_path}'. Reading progress... ---")
        results_df = pd.read_csv(results_path)
        processed_files = set(results_df['filepath'])
        print(f"--- Resuming. {len(processed_files)} files have already been processed. ---")
    

    file_list = glob.glob(os.path.join(codebase_path, '**/*.py'), recursive=True)
    random.shuffle(file_list)
    sample_file_list = file_list[:sample_size]
    
    
    files_to_process = [f for f in sample_file_list if os.path.relpath(f, codebase_path) not in processed_files]
    
    if not files_to_process:
        print("\n--- ✅ All files in the sample have already been processed. Evaluation complete! ---")
        return

    print(f"--- {len(files_to_process)} files remaining to be analyzed. ---")
    
    instruction = "Analyze the provided Python code and identify security vulnerabilities."

    
    with open(results_path, 'a', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        
        if not file_exists:
            writer.writerow(['filepath', 'model_analysis'])

        for filepath in tqdm(files_to_process, desc="Analyzing files"):
            try:
                with open(filepath, 'r', errors='ignore') as code_file:
                    content = code_file.read()
                if not content.strip(): continue
                prompt = f"<s>[INST] {instruction} \n\n{content} [/INST]"
                input_ids = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=4096).input_ids.cuda()
                outputs = model.generate(input_ids=input_ids, max_new_tokens=256)
                result = tokenizer.decode(outputs[0], skip_special_tokens=True)
                analysis = result.split("[/INST]")[1].strip()
                relative_path = os.path.relpath(filepath, codebase_path)
                writer.writerow([relative_path, analysis])

            except Exception as e:
                print(f"Failed to process {filepath}. Error: {e}")
                continue
    
    print(f"\n--- ✅ Evaluation complete! Results for all {sample_size} files saved to {results_path} ---")


def main():
    """Main function to run the full evaluation."""
    run_evaluation_loop(model, tokenizer, CODEBASE_DIR, RESULTS_PATH, SAMPLE_SIZE)

if __name__ == "__main__":
    main()