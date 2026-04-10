
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel


BASE_MODEL_NAME = "codellama/CodeLlama-7b-Instruct-hf"
ADAPTER_PATH = "../models/security_llama_7b"

print("--- STEP 1: Attempting to load the BASE model with offloading... ---")
try:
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
    print("--- ✅ STEP 1 SUCCESS: Base model loaded correctly! ---")

except Exception as e:
    print(f"\n--- ❌ STEP 1 FAILED: Could not load the base model. ---")
    print(f"Error: {e}")
    exit() 

print("\n--- STEP 2: Attempting to load your fine-tuned ADAPTER on top... ---")
try:
    
    model = PeftModel.from_pretrained(base_model, ADAPTER_PATH)
    print("--- ✅ STEP 2 SUCCESS: Your adapter was loaded successfully! ---")

except Exception as e:
    print(f"\n--- ❌ STEP 2 FAILED: Could not load the adapter. ---")
    print(f"Error: {e}")
    exit()

print("\n--- ✅✅✅ Full model loading was successful with this method. ---")
