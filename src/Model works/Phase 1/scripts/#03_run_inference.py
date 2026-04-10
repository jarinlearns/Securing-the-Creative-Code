
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer



MODEL_PATH = "../models/security_llama_7b"


print("--- Loading fine-tuned model and tokenizer ---")

model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    device_map="auto",
    torch_dtype=torch.float16,
    offload_folder="../models/offload"  
)
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
print("--- ✅ Model and tokenizer loaded successfully ---")




vulnerable_code_snippet = """
import subprocess

def run_command(command):
    
    subprocess.call(command, shell=True)

user_input = "ls -l"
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

print("\n--- MODEL'S ANALYSIS ---")
print(analysis)
print("------------------------")