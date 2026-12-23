import json
import random
import copy

random.seed(0)

def make_notool_example(ex):
    called_names = {call["name"] for call in ex["answers"]}
    remaining_tools = [t for t in ex["tools"] if t["name"] not in called_names]

    new_ex = copy.deepcopy(ex)
    new_ex["id"] = ex["id"] + "_notool"
    new_ex["tools"] = remaining_tools
    new_ex["answers"] = []
    return new_ex


def main():
    with open("data/train.jsonl") as f:
        train = [json.loads(l) for l in f]

    notool = []
    skipped = 0
    for ex in train:
        if not ex["answers"]:
            continue
        new_ex = make_notool_example(ex)
        if len(new_ex["tools"]) == 0:
            skipped += 1
            continue
        notool.append(new_ex)

    print(f"Original train: {len(train)}")
    print(f"Synthetic no-tool: {len(notool)} (skipped {skipped} with empty tools)")

    with open("data/train_notool.jsonl", "w") as f:
        for ex in notool:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")
    print("Wrote data/train_notool.jsonl")


if __name__ == "__main__":
    main()