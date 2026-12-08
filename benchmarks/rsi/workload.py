"""Freeze raw chat prompts or caller-supplied token IDs using the experiment checkpoint's tokenizer."""
import json
from pathlib import Path
import sys

from gb10infer.tokenization import load_tokenizer


def main():
    opts = json.load(sys.stdin)
    tokenizer = load_tokenizer(Path(opts["model"]))
    seen = set()
    tasks = []
    for row in opts["rows"]:
        if "ids" in row:
            ids = row["ids"]
        elif row.get("format", "chat") == "chat" and getattr(tokenizer, "chat_template", True):
            ids = tokenizer.apply_chat_template([{"role": "user", "content": row["prompt"]}],
                                               tokenize=True, add_generation_prompt=True, return_dict=False,
                                               enable_thinking=False)
        else:
            ids = tokenizer.encode(row["prompt"], add_special_tokens=False)
        if not isinstance(ids, list) or not ids or any(type(i) is not int or not 0 <= i < opts["vocab"] for i in ids):
            raise ValueError("expected a nonempty list of valid token IDs")
        if len(ids) + opts["tokens"] > opts["context"] or tuple(ids) in seen:
            continue
        seen.add(tuple(ids))
        task = {"key": row["key"], "ids": ids}
        if "score_data" in row:
            task["score_data"] = row["score_data"]
        tasks.append(task)
        if len(tasks) == opts["count"]:
            break
    if len(tasks) < opts["count"]:
        raise ValueError(f"only {len(tasks)} distinct prompts fit unchanged within the context")
    print(json.dumps(tasks))


if __name__ == "__main__":
    main()
