"""Run one request through the base or the DPO model."""

import argparse
import json

import common  # Apply CPU-only local policy before importing torch.
import torch

from common import MODEL, ROOT, CompletionError, load_model, parse_calls, render_prompt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("query")
    parser.add_argument("--tools", default=str(ROOT / "tools.json"))
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--adapter")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    args = parser.parse_args()

    with open(args.tools, encoding="utf-8") as file:
        tools = json.load(file)

    model, tokenizer = load_model(args.model, args.adapter)
    prompt = render_prompt(tokenizer, args.query, tools)
    encoded = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
    with torch.inference_mode():
        generated = model.generate(
            **encoded, do_sample=False, max_new_tokens=args.max_new_tokens,
            pad_token_id=tokenizer.pad_token_id,
        )
    new_tokens = generated[0, encoded["input_ids"].shape[1]:]
    text = tokenizer.decode(new_tokens, skip_special_tokens=True)
    print(text)
    try:
        print(f"parsed calls: {parse_calls(text, tools)}")
    except CompletionError as exc:
        print(f"unparsable completion: {exc}")


if __name__ == "__main__":
    main()
