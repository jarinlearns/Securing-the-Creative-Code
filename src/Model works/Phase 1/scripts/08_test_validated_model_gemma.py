import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline, BitsAndBytesConfig
from peft import PeftModel
import pandas as pd
from tqdm import tqdm


base_model_name = "google/gemma-7b-it"
adapter_path = "../models/security_gemma_7b"
validation_file_path = '../data/processed/training_dataset.jsonl'
output_file_path = '../data/processed/gemma_model_evaluation_input.csv'
sample_size = 5


tokenizer = AutoTokenizer.from_pretrained(base_model_name, trust_remote_code=True)
tokenizer.pad_token = tokenizer.eos_token

quant_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=False,
)

base_model = AutoModelForCausalLM.from_pretrained(
    base_model_name,
    quantization_config=quant_config,
    device_map="auto",
    torch_dtype=torch.bfloat16,
)

model = PeftModel.from_pretrained(base_model, adapter_path)
model = model.merge_and_unload() 


validation_df = pd.read_json(validation_file_path, lines=True)
if sample_size is not None and sample_size < len(validation_df):
    validation_df = validation_df.sample(n=sample_size, random_state=42)


pipe = pipeline(
    "text-generation",
    model=model,
    tokenizer=tokenizer,
    torch_dtype=torch.bfloat16,
    device_map="auto"
)


results = []
for index, row in tqdm(validation_df.iterrows(), total=validation_df.shape[0], desc="Generating predictions"):
    
    code = row['input'] 
    actual_vulnerabilities = row['output']

    
    system_message = "You are a specialized AI assistant for software security. Your task is to identify vulnerabilities in a given Python code snippet and return the findings in a structured JSON format."
    user_instruction = f"""Analyze the following Python code and identify potential vulnerabilities. Provide your output ONLY in a raw JSON format without any explanations, conversational text, or markdown formatting. The JSON object should contain a single key 'vulnerabilities' which is a list of strings.

    Code:
    ```python
    {code}
    ```
    """
    chat = [{"role": "user", "content": f"{system_message}\n\n{user_instruction}"}]
    prompt = tokenizer.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
    
    outputs = pipe(prompt, max_new_tokens=256, do_sample=True, temperature=0.1, top_k=50, top_p=0.95)
    
    prediction_only = outputs[0]['generated_text'][len(prompt):].strip()

    results.append({
        'code': code, 
        'actual_vulnerabilities': actual_vulnerabilities,
        'predicted_vulnerabilities': prediction_only
    })

results_df = pd.DataFrame(results)
results_df.to_csv(output_file_path, index=False)
print(f"Predictions saved to {output_file_path}")