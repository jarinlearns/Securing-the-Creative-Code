
import os
import pandas as pd
import csv
import glob
import random
import time
from tqdm import tqdm
from models import GoogleGemini 


CODEBASE_DIR = "../data/python_code_files/"
RESULTS_PATH = "../data/processed/gemini_evaluation_results.csv" 
SAMPLE_SIZE = 5000


def run_gemini_evaluation(codebase_path, results_path, sample_size):
    """Runs Gemini API inference on a random sample, with the ability to resume."""
    print(f"\n--- Starting Gemini API bulk inference for a random sample of {sample_size} files... ---")

    
    processed_files = set()
    file_is_valid = os.path.isfile(results_path) and os.path.getsize(results_path) > 0

    if file_is_valid:
        print(f"--- Found existing results file at '{results_path}'. Reading progress... ---")
        results_df = pd.read_csv(results_path)
        if 'filepath' in results_df.columns:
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
    
    
    with open(results_path, 'a', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        if not file_is_valid:
            writer.writerow(['filepath', 'model_analysis'])

        for filepath in tqdm(files_to_process, desc="Analyzing files with Gemini"):
            try:
                with open(filepath, 'r', errors='ignore') as code_file:
                    content = code_file.read()
                if not content.strip(): continue

                
                
                prompt = f"""
                You are an expert software security analyst. Your task is to perform a security audit of the following Python code.
                Analyze the code for any potential security vulnerabilities, such as command injection, SQL injection, insecure cryptography, path traversal, or buffer overflows.
                If you find one or more vulnerabilities, describe each one clearly.
                If you are confident that the code is secure and contains no vulnerabilities, you must respond with the exact phrase: "No vulnerabilities found."

                Python Code:
                ```python
                {content}
                ```
                """
                
                
                gemini = GoogleGemini()
                analysis = gemini.generate_text(prompt)

                relative_path = os.path.relpath(filepath, codebase_path)
                writer.writerow([relative_path, analysis])
                
                
                time.sleep(.1)

            except Exception as e:
                print(f"Failed to process {filepath}. Error: {e}")
                continue
    
    print(f"\n--- ✅ Evaluation complete! Gemini's results saved to {results_path} ---")


def main():
    """Main function to run the full evaluation."""
    run_gemini_evaluation(CODEBASE_DIR, RESULTS_PATH, SAMPLE_SIZE)

if __name__ == "__main__":
    main()