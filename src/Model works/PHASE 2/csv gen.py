import pandas as pd
import os
import random

def create_multilabel_dataset(ground_truth_csv, model_report_csv, source_code_dir, output_csv, sample_size=5000):
    """
    Creates a balanced dataset with multi-label vulnerability categories.
    """
    
    if not os.path.exists(ground_truth_csv) or not os.path.exists(model_report_csv) or not os.path.isdir(source_code_dir):
        print("[ERROR] One or more input files/directories not found. Please check paths.")
        if SOURCE_CODE_DIR == "path/to/your/python/source/code/folder":
             print("[FATAL] You must update the 'SOURCE_CODE_DIR' variable in the script before running!")
        return

    print("--> Loading data sources...")
    gt_df = pd.read_csv(ground_truth_csv, dtype=str).dropna(subset=['file_path', 'vulnerability_category'])
    model_df = pd.read_csv(model_report_csv, dtype=str).dropna(subset=['file_path'])

    
    print("--> Aggregating vulnerability categories for vulnerable files...")
    
    vulnerable_df = gt_df[gt_df['vulnerability_category'] != 'No Vulnerability Found'].groupby('file_path')['vulnerability_category'].unique().apply(lambda x: ', '.join(sorted(x))).reset_index()
    vulnerable_df.rename(columns={'vulnerability_category': 'label'}, inplace=True)
    
    
    print("--> Identifying secure files...")
    secure_df = pd.DataFrame(model_df[model_df['vulnerability_category'] == 'No Vulnerability Found']['file_path'].unique(), columns=['file_path'])
    secure_df['label'] = 'secure'
    
    vulnerable_files = vulnerable_df['file_path'].tolist()
    secure_files = secure_df['file_path'].tolist()
    
    print(f"    Found {len(vulnerable_files)} potential vulnerable files with aggregated labels.")
    print(f"    Found {len(secure_files)} potential secure files.")

    
    if len(vulnerable_files) < sample_size or len(secure_files) < sample_size:
        print(f"[ERROR] Not enough files to create a sample of size {sample_size}.")
        
        sample_size = min(len(vulnerable_files), len(secure_files))
        print(f"[INFO] Adjusting sample size to {sample_size} to match the smaller pool.")

    vulnerable_sample_paths = random.sample(vulnerable_files, sample_size)
    secure_sample_paths = random.sample(secure_files, sample_size)

    
    vulnerable_sample_df = vulnerable_df[vulnerable_df['file_path'].isin(vulnerable_sample_paths)]
    secure_sample_df = secure_df[secure_df['file_path'].isin(secure_sample_paths)]
    
    
    final_sample_df = pd.concat([vulnerable_sample_df, secure_sample_df], ignore_index=True)

    
    dataset_rows = []
    print(f"--> Reading source code for {len(final_sample_df)} files and building the final dataset...")
    
    for _, row in final_sample_df.iterrows():
        filename = row['file_path']
        label = row['label']
        try:
            with open(os.path.join(source_code_dir, filename), 'r', encoding='utf-8') as f:
                code_content = f.read()
            dataset_rows.append({'code': code_content, 'label': label})
        except FileNotFoundError:
            print(f"    [WARNING] Could not find source file: {filename}. Skipping.")
        except Exception as e:
            print(f"    [ERROR] Could not read {filename}: {e}. Skipping.")

    
    final_df = pd.DataFrame(dataset_rows).sample(frac=1).reset_index(drop=True)
    final_df.to_csv(output_csv, index=False)

    print("\n--------------------------------------------------")
    print("     MULTI-LABEL DATASET CREATED SUCCESSFULLY     ")
    print("--------------------------------------------------")
    print(f"Total samples in dataset: {len(final_df)}")
    print(f"Output saved to: {output_csv}")
    print("\nExample Labels:")
    print(final_df.head(5)[['label']].to_markdown(index=False))
    print("--------------------------------------------------")

if __name__ == "__main__":
    
    SOURCE_CODE_DIR = "./training_py"

    
    GT_FILE = 'formai_v1_ground_truths_categorized.csv'
    MODEL_REPORT_FILE = 'gemini_output_cleaned_categorized.csv'
    OUTPUT_FILE = 'finetuning_multilabel_dataset.csv'
    
    if SOURCE_CODE_DIR == "path/to/your/python/source/code/folder":
        print("[FATAL] Please update the 'SOURCE_CODE_DIR' variable in the script before running!")
    else:
        create_multilabel_dataset(
            ground_truth_csv=GT_FILE,
            model_report_csv=MODEL_REPORT_FILE,
            source_code_dir=SOURCE_CODE_DIR,
            output_csv=OUTPUT_FILE,
            sample_size=5000
        )