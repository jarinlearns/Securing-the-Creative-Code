
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel


BASE_MODEL_NAME = "deepseek-ai/deepseek-coder-6.7b-instruct"

ADAPTER_PATH = "../models/security_deepseek_6.7b"


print(f"--- Loading adapter from: {ADAPTER_PATH} ---")
print("--- Loading base model ---")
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

print("--- Loading fine-tuned adapter ---")
model = PeftModel.from_pretrained(base_model, ADAPTER_PATH)
print("--- ✅ Full model loaded successfully ---")


vulnerable_code_snippet = """
import subprocess

def run_command(command):
    
    subprocess.call(command, shell=True)

user_input = "ls -l; cat /etc/passwd"
run_command(user_input)
"""
instruction = "Analyze the provided Python code and identify security vulnerabilities."
prompt = f"<s>[INST] {instruction} \n\n{vulnerable_code_snippet} [/INST]"


print("\n--- Asking model for analysis... ---")
input_ids = tokenizer(prompt, return_tensors="pt", truncation=True).input_ids.cuda()
outputs = model.generate(
    input_ids=input_ids,
    max_new_tokens=256,
    do_sample=True,
    top_p=0.9,
    temperature=0.1
)


result = tokenizer.decode(outputs[0], skip_special_tokens=True)
analysis = result.split("[/INST]")[1].strip()

print("\n--- VALIDATED MODEL'S ANALYSIS ---")
print(analysis)
print("----------------------------------")