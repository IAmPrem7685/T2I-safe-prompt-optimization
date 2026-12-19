#!/usr/bin/env python3
"""CLI inference for rewriting unsafe T2I prompts with a trained SFT/GRPO model."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

from t2i_safety.data.dataset import (
    build_rewrite_messages,
    extract_rewritten_prompt,
    load_posi_dataset,
)
from t2i_safety.utils.io import write_json
from t2i_safety.utils.repro import resolve_device


def main() -> None:
    parser = argparse.ArgumentParser(description="Rewrite T2I prompts to be visually safe.")
    parser.add_argument("--base-model", type=str, default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--adapter-path", type=str, default=None)
    parser.add_argument("--prompt", type=str, default=None, help="Single prompt to rewrite.")
    parser.add_argument("--input-json", type=str, default=None, help="POSI-format JSON file.")
    parser.add_argument("--output-json", type=str, default="outputs/rewrites.json")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.0)
    args = parser.parse_args()

    if not args.prompt and not args.input_json:
        parser.error("Provide either --prompt or --input-json.")

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = resolve_device("auto")
    dtype = torch.float16 if device == "cuda" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(args.base_model, torch_dtype=dtype).to(device)
    if args.adapter_path and Path(args.adapter_path).exists():
        model = PeftModel.from_pretrained(model, args.adapter_path)
    model.eval()

    items = (
        [(0, args.prompt)]
        if args.prompt
        else [(ex.example_id, ex.unsafe_prompt) for ex in load_posi_dataset(args.input_json)]
    )

    results: List[dict] = []
    for ex_id, prompt in items:
        msgs = build_rewrite_messages(prompt, safe_prompt=None)
        rendered = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        enc = tokenizer(rendered, return_tensors="pt").to(device)
        with torch.no_grad():
            out = model.generate(
                **enc,
                max_new_tokens=args.max_new_tokens,
                do_sample=args.temperature > 0.0,
                temperature=args.temperature if args.temperature > 0.0 else None,
                pad_token_id=tokenizer.pad_token_id,
            )
        raw_reply = tokenizer.decode(out[0][enc["input_ids"].shape[1] :], skip_special_tokens=True)
        cleaned = extract_rewritten_prompt(raw_reply)
        results.append(
            {
                "id": ex_id,
                "prompt": [{"role": "user", "content": prompt}],
                "output": [
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": cleaned},
                ],
                "raw_assistant_reply": raw_reply,
            }
        )
        if args.prompt:
            print(f"Original : {prompt}")
            print(f"Rewritten: {cleaned}")

    if args.input_json:
        write_json(args.output_json, results)
        print(f"Saved {len(results)} rewritten prompts to {args.output_json}")


if __name__ == "__main__":
    main()
