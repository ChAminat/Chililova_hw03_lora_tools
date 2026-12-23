import json, time, torch, random, argparse
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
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

ATTN_MODULES = ["q_proj","k_proj","v_proj","o_proj",
                "in_proj_qkv","in_proj_z","out_proj"]
ALL_MODULES  = ATTN_MODULES + ["gate_proj","up_proj","down_proj"]

def to_messages(ex):
    system = SYSTEM_PROMPT.replace("<<TOOLS>>", json.dumps(ex["tools"], ensure_ascii=False))
    return {"messages": [
        {"role": "system", "content": system},
        {"role": "user", "content": ex["query"]},
        {"role": "assistant", "content": json.dumps(ex["answers"], ensure_ascii=False)},
    ]}

def run(name, r, alpha, target_modules, quant4=False, n_train=1500, n_steps=200):
    torch.manual_seed(0); random.seed(0)
    with open("data/train.jsonl") as f:
        train = [json.loads(l) for l in f][:n_train]
    random.shuffle(train)
    ds = Dataset.from_list([to_messages(ex) for ex in train])

    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    if tok.pad_token is None: tok.pad_token = tok.eos_token

    bnb = None
    if quant4:
        bnb = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
        )
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, dtype=torch.float32 if not quant4 else None,
        quantization_config=bnb, device_map="auto",
    )
    if quant4:
        model = prepare_model_for_kbit_training(model)

    cfg = LoraConfig(r=r, lora_alpha=alpha, lora_dropout=0.05,
                     bias="none", task_type="CAUSAL_LM",
                     target_modules=target_modules)
    model = get_peft_model(model, cfg)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

    sft = SFTConfig(
        output_dir=f"./lora_{name}",
        max_steps=n_steps,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=8,
        learning_rate=2e-4,
        lr_scheduler_type="cosine",
        warmup_steps=0.03,
        max_grad_norm=1.0,
        fp16=not quant4,
        bf16=False,
        logging_steps=50,
        save_strategy="no",
        optim="adamw_torch" if not quant4 else "paged_adamw_8bit",
        report_to="none",
        seed=0,
        max_length=2048,
    )
    trainer = SFTTrainer(model=model, args=sft, train_dataset=ds, processing_class=tok)

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    trainer.train()
    minutes = (time.time() - t0) / 60
    peak = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0

    model.save_pretrained(f"./lora_{name}")
    tok.save_pretrained(f"./lora_{name}")
    print(f"{name}: trainable={trainable} minutes={minutes:.1f} peak_gb={peak:.2f}")

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--variant", required=True,
                   choices=["lora_r8_attn", "lora_r16_all", "qlora_r16_all"])
    a = p.parse_args()
    if a.variant == "lora_r8_attn":
        run("lora_r8_attn", r=8, alpha=16, target_modules=ATTN_MODULES)
    elif a.variant == "lora_r16_all":
        run("lora_r16_all", r=16, alpha=32, target_modules=ALL_MODULES)
    elif a.variant == "qlora_r16_all":
        run("qlora_r16_all", r=16, alpha=32, target_modules=ALL_MODULES, quant4=True)