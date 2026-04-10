

import os
import pandas as pd
import json
from dotenv import load_dotenv
from tqdm import tqdm




load_dotenv()


RAW_REPORTS_DIR = '../data/raw/'


CODEBASE_DIR = '../data/python_code_files/' 
PROCESSED_DATASET_PATH = '../data/processed/training_dataset.jsonl'

def load_and_merge_sast_results(directory_path):
    """Loads and merges all Python-related SAST reports."""
    print(f"--- Loading all SAST reports from '{directory_path}' ---")
    report_files = {
        'bandit': 'bandit_report.csv', 'pylint': 'pylint_report.csv',
        'semgrep': 'Semgrep_report.csv', 'snyk': 'Snyk_report.csv',
        'vulnhuntr': 'vulnhuntr_report.csv'
    }
    all_dataframes = []
    for tool, filename in report_files.items():
        filepath = os.path.join(directory_path, filename)
        try:
            df = pd.read_csv(filepath, on_bad_lines='skip')
            df['tool'] = tool
            all_dataframes.append(df)
        except Exception as e:
            print(f"⚠️ Warning: Could not load '{filename}'. Error: {e}")
            
    if not all_dataframes: return None
    consolidated_df = pd.concat(all_dataframes, ignore_index=True)
    print(f"--- ✅ All reports loaded. Found {len(consolidated_df)} total issues. ---")
    return consolidated_df

def normalize_dataframe(df):
    """Normalizes the dataframe to a simple, consistent format."""
    print("--- Normalizing dataframe ---")
    normalized_df = pd.DataFrame()
    filepath_cols = ['filename', 'path', 'Path', 'File Path', 'file_name']
    normalized_df['filepath'] = df[filepath_cols].bfill(axis=1).iloc[:, 0]
    line_cols = ['line_number', 'line', 'Start_Line', 'Line Number']
    normalized_df['line_number'] = df[line_cols].bfill(axis=1).iloc[:, 0]
    desc_cols = ['issue_text', 'message', 'Message', 'Issue Title']
    normalized_df['description'] = df[desc_cols].bfill(axis=1).iloc[:, 0]
    normalized_df['tool'] = df['tool']
    normalized_df.dropna(subset=['filepath', 'description'], inplace=True)
    normalized_df['line_number'] = pd.to_numeric(normalized_df['line_number'], errors='coerce').astype('Int64')
    print(f"--- ✅ Normalization complete. {len(normalized_df)} clean entries. ---")
    return normalized_df

def filter_for_security_issues(df):
    """Filters for relevant security vulnerabilities."""
    print("--- Filtering for high-quality security issues ---")
    security_tools = ['bandit', 'semgrep', 'snyk', 'vulnhuntr']
    security_df = df[df['tool'].isin(security_tools)].copy()
    print(f"--- ✅ Filtering complete. {len(security_df)} high-quality entries remain. ---")
    return security_df

def create_instruction_dataset(df, codebase_path, output_path):
    """Creates the final JSONL instruction dataset from the cleaned dataframe."""
    print(f"\n--- Creating instruction dataset at '{output_path}' ---")
    
    
    instruction = "Analyze the provided Python code and identify security vulnerabilities."
    
    with open(output_path, 'w') as f:
        
        for index, row in tqdm(df.iterrows(), total=df.shape[0], desc="Processing files"):
            try:
                
                relative_filepath = row['filepath'].replace('dataset/', '').strip()
                full_filepath = os.path.join(codebase_path, relative_filepath)

                if not os.path.exists(full_filepath):
                    continue

                with open(full_filepath, 'r', errors='ignore') as code_file:
                    lines = code_file.readlines()
                
                line_num = row['line_number']
                if pd.isna(line_num): 
                    continue
                
                line_num_idx = line_num - 1 

                
                start = max(0, line_num_idx - 3)
                end = min(len(lines), line_num_idx + 4)
                
                input_code = "".join(lines[start:end])

                
                output_analysis = f"Vulnerability detected by {row['tool']}: {row['description']}"

                
                data_entry = {
                    "instruction": instruction,
                    "input": input_code,
                    "output": output_analysis
                }
                f.write(json.dumps(data_entry) + "\n")

            except Exception as e:
                
                continue
    
    print("\n--- ✅ Final instruction dataset created successfully! ---")


def main():
    """
    Main function to load, normalize, filter, and save the ground truth data.
    """
    sast_df = load_and_merge_sast_results(RAW_REPORTS_DIR)

    if sast_df is not None:
        normalized_data = normalize_dataframe(sast_df)
        security_data = filter_for_security_issues(normalized_data)

        
        print("\n--- Saving filtered data for the next step... ---")
        output_path = "../data/processed/filtered_security_findings.csv"
        
        security_data.to_csv(output_path, index=True, index_label='id')
        print(f"--- ✅ Filtered data saved to {output_path} ---")
        

if __name__ == "__main__":
    main()