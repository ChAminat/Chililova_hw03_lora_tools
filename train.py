#new
import json
import time
import torch
import random
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model
from trl import SFTTrainer, SFTConfig

MODEL_ID = "Qwen/Qwen3.5-0.8B"

SYSTEM_PROMPT = (
    "You are a tool-calling assistant. Given a user query and a list of "
    "available tools, return a JSON array of calls.\n\n"
    "Example output for a query that needs two calls:\n"
    '[{"name": "get_weather", "arguments": {"city": "Paris"}}, '
    '{"name": "get_weather", "arguments": {"city": "London"}}]\n\n'
    "Rules:\n"
    "- Each element MUST be an object with exactly two keys: 'name' (string) and 'arguments' (object).\n"
    "- Do NOT use function names as keys.\n"
    "- Do NOT output bare arguments.\n"
    "- 'arguments' MUST be an object, not an array.\n"
    "- If no tool is suitable, return [].\n"
    "- Return ONLY the JSON array.\n\n"
    "Available tools:\n<<TOOLS>>"
)

TARGET_MODULES = [
    "q_proj", "k_proj", "v_proj", "o_proj",
    "in_proj_qkv", "in_proj_z", "out_proj",
    "gate_proj", "up_proj", "down_proj",
]


def to_messages(ex):
    system = SYSTEM_PROMPT.replace(
        "<<TOOLS>>", json.dumps(ex["tools"], ensure_ascii=False)
    )
    return {
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": ex["query"]},
            {"role": "assistant", "content": json.dumps(ex["answers"], ensure_ascii=False)},
        ]
    }

def main():
    torch.manual_seed(0)

    with open("data/train.jsonl") as f:
        train_orig = [json.loads(l) for l in f]
    with open("data/train_notool.jsonl") as f:
        train_notool = [json.loads(l) for l in f]

    # 1:1 — 5000 оригинальных + 5000 synthetic
    train_data = train_orig + train_notool
    random.seed(0)
    random.shuffle(train_data)

    dataset = Dataset.from_list([to_messages(ex) for ex in train_data])
    print(f"Train examples: {len(dataset)} (orig={len(train_orig)}, notool={len(train_notool)})")

    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, dtype=torch.float32, device_map="auto"
    )

    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=TARGET_MODULES,
    )
    model = get_peft_model(model, lora_config)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable params: {trainable}")

    sft_config = SFTConfig(
        output_dir="./lora_out",
        num_train_epochs=1,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=8,
        learning_rate=2e-4,
        lr_scheduler_type="cosine",
        warmup_steps=0.03,
        max_grad_norm=1.0,
        fp16=True,
        bf16=False,
        logging_steps=50,
        save_strategy="no",
        optim="adamw_torch",
        report_to="none",
        seed=0,
        max_length=2048,
    )

    trainer = SFTTrainer(
        model=model,
        args=sft_config,
        train_dataset=dataset,
        processing_class=tok,
    )

    torch.cuda.reset_peak_memory_stats()
    start = time.time()
    trainer.train()
    elapsed = (time.time() - start) / 60
    peak_mem = torch.cuda.max_memory_allocated() / 1e9

    print(f"Training time: {elapsed:.1f} min")
    print(f"Peak memory: {peak_mem:.2f} GB")

    model.save_pretrained("./lora_out")
    tok.save_pretrained("./lora_out")
    print("Adapter saved to ./lora_out")


if __name__ == "__main__":
    main()