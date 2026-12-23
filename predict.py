import argparse
import json
import re

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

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


def load_jsonl(path, limit=None):
    with open(path) as f:
        lines = [json.loads(line) for line in f]
    return lines[:limit] if limit is not None else lines


def parse_calls(text):
    if text is None:
        return None
    text = re.sub(r"```(?:json)?\s*", "", text).strip()
    start = text.find("[")
    if start == -1:
        return None
    depth = 0
    for i, ch in enumerate(text[start:], start=start):
        if ch == "[":
            depth += 1
        elif ch == "]":
            depth -= 1
            if depth == 0:
                try:
                    calls = json.loads(text[start:i + 1])
                except json.JSONDecodeError:
                    return None
                return calls if isinstance(calls, list) else None
    return None


def build_messages(query, tools, few_shot=None):
    system = SYSTEM_PROMPT.replace("<<TOOLS>>", json.dumps(tools, ensure_ascii=False))
    messages = [{"role": "system", "content": system}]
    for fs in few_shot or []:
        messages.append({"role": "user", "content": fs["query"]})
        messages.append({
            "role": "assistant",
            "content": json.dumps(fs["answers"], ensure_ascii=False),
        })
    messages.append({"role": "user", "content": query})
    return messages


def load_model(adapter):
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, dtype=torch.float32, device_map="auto"
    )
    if adapter != "none":
        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    return model, tok


def generate_one_prediction(model, tok, messages, max_new_tokens):
    prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tok(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tok.pad_token_id,
        )
    new_ids = out[0][inputs["input_ids"].shape[1]:]
    return tok.decode(new_ids, skip_special_tokens=True)


def main():
    torch.manual_seed(0)
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter", required=True, help="путь или id адаптера")
    parser.add_argument("--input", required=True, help="Путь к файлу с данными для предсказаний")
    parser.add_argument("--output", required=True, help="Путь к файлу для записи предсказаний")
    parser.add_argument("--few_shot", help="jsonl с примерами")
    parser.add_argument("--max_new_tokens", type=int, default=256)
    args = parser.parse_args()

    model, tok = load_model(args.adapter)
    few_shot = load_jsonl(args.few_shot, limit=3) if args.few_shot else None
    examples = load_jsonl(args.input)

    results = []
    for i, example in enumerate(examples, 1):
        messages = build_messages(example["query"], example["tools"], few_shot)
        gen = generate_one_prediction(model, tok, messages, args.max_new_tokens)
        results.append({"id": example["id"], "calls": parse_calls(gen)})
        if i % 20 == 0:
            print(f"{i}/{len(examples)} done")

    with open(args.output, "w") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Wrote {len(results)} lines to {args.output}")


if __name__ == "__main__":
    main()