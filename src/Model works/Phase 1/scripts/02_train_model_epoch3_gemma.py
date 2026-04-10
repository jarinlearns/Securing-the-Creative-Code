
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments, BitsAndBytesConfig
from trl import SFTTrainer
from peft import LoraConfig


BASE_MODEL_NAME = "google/gemma-7b-it"
DATASET_PATH = "../data/processed/training_dataset.jsonl"
NEW_MODEL_NAME = "../models/security_gemma_7b" 


print("--- Loading dataset ---")
dataset = load_dataset("json", data_files=DATASET_PATH, split="train")

split_dataset = dataset.train_test_split(test_size=0.1, shuffle=True, seed=42)
print(f"--- Dataset split: {len(split_dataset['train'])} for training, {len(split_dataset['test'])} for validation ---")



print("--- Loading base model and tokenizer ---")
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_NAME, trust_remote_code=True)
tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "right"

quant_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=False
)

model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL_NAME,
    quantization_config=quant_config,
    device_map={"": 0}
)
model.config.use_cache = False
model.config.pretraining_tp = 1


peft_config = LoraConfig(
    lora_alpha=16,
    lora_dropout=0.1,
    r=64,
    bias="none",
    task_type="CAUSAL_LM"
)


training_args = TrainingArguments(
    output_dir=NEW_MODEL_NAME,
    num_train_epochs=3,                     
    per_device_train_batch_size=1,
    gradient_accumulation_steps=4,
    
    evaluation_strategy="steps",            
    eval_steps=200,                         
    save_strategy="steps",                  
    save_steps=200,                         
    load_best_model_at_end=True,            
    save_total_limit=2,                     
    
    logging_steps=25,
    learning_rate=2e-4,
    fp16=True,
    max_grad_norm=0.3,
    max_steps=-1,
    warmup_ratio=0.03,
    lr_scheduler_type="constant"
)


print("--- Setting up SFT Trainer ---")
trainer = SFTTrainer(
    model=model,
    args=training_args,
    train_dataset=split_dataset["train"],   
    eval_dataset=split_dataset["test"],     
    peft_config=peft_config,
    tokenizer=tokenizer,
    max_seq_length=1024,
    #formatting_func=lambda example: [f"<s>[INST] {example['instruction']} \n\n{example['input']} [/INST] {example['output']} </s>"]
    formatting_func=lambda example: [f"<start_of_turn>user\n{example['instruction']}\n\n{example['input']}<end_of_turn>\n<start_of_turn>model\n{example['output']}<end_of_turn>"]
)

print("--- Starting training ---")
trainer.train()

print("--- Training complete! Saving the best model... ---")
trainer.save_model(NEW_MODEL_NAME)
print(f"--- Best model saved to {NEW_MODEL_NAME} ---")