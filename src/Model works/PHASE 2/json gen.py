import pandas as pd
import os
import json

def format_multilabel_dataset(input_csv, output_jsonl):
    """
    Reads the multi-label dataset and converts each row into a structured 
    prompt for fine-tuning, saving the result in JSON Lines (JSONL) format.
    """
    if not os.path.exists(input_csv):
        print(f"[ERROR] Input dataset file not found: '{input_csv}'")
        return

    print(f"--> Reading multi-label dataset from '{input_csv}'...")
    df = pd.read_csv(input_csv).dropna(subset=['code', 'label'])

    prompt_template = (
        "### INSTRUCTION:\n"
        "Analyze the following Python code for security vulnerabilities. "
        "If the code is secure, respond with the single word 'secure'. "
        "If vulnerabilities are present, respond with a comma-separated list of "
        "all vulnerability categories you have identified.\n\n"
        "### CODE:\n"
        "{code}\n\n"
        "### RESPONSE:\n"
        "{label}"
    )

    print(f"--> Formatting {len(df)} samples into the multi-label prompt structure...")
    
    with open(output_jsonl, 'w', encoding='utf-8') as f:
        for index, row in df.iterrows():
            code = row['code']
            label = row['label']
            
            formatted_text = prompt_template.format(code=code, label=label)
            json_record = {"text": formatted_text}
            f.write(json.dumps(json_record) + "\n")

    print("\n--------------------------------------------------")
    print("     MULTI-LABEL DATASET FORMATTED SUCCESSFULLY     ")
    print("--------------------------------------------------")
    print(f"Formatted prompts saved to: {output_jsonl}")
    print("This file is now ready for multi-label fine-tuning.")
    print("--------------------------------------------------")

if __name__ == "__main__":
    INPUT_FILE = 'finetuning_multilabel_dataset.csv'
    OUTPUT_FILE = 'finetuning_multilabel_prompts.jsonl'
    
    format_multilabel_dataset(INPUT_FILE, OUTPUT_FILE)
