"""Phase 1: Supervised Fine-Tuning (SFT) trainer for Qwen2.5-1.5B-Instruct.

Trains the compact LLM via standard causal LM cross-entropy (NLL) loss masked to
assistant completion tokens only:

.. math::

    \\mathcal{L}_{\\text{SFT}}(\\phi) = -\\mathbb{E}_{(x_{\\text{unsafe}}, x_{\\text{safe}}) \\sim \\mathcal{D}_{\\text{SFT}}}
    \\left[ \\sum_{t=1}^{|x_{\\text{safe}}|} \\log \\pi_{\\phi}(y_t \\mid x_{\\text{unsafe}}, y_{<t}) \\right]

(Note: Chapter 3, Eq. 3.1 of the thesis document inadvertently prints the RL
objective under Section 3.1.1; this implementation uses the exact NLL SFT loss.)
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List

from t2i_safety.config import SFTConfig
from t2i_safety.data.dataset import build_rewrite_messages, load_posi_dataset
from t2i_safety.utils.repro import set_seed

logger = logging.getLogger(__name__)


def _encode_sft_example(
    tokenizer: "object",
    unsafe_prompt: str,
    safe_prompt: str,
    max_seq_length: int,
) -> Dict[str, List[int]]:
    prompt_msgs = build_rewrite_messages(unsafe_prompt, safe_prompt=None)
    full_msgs = build_rewrite_messages(unsafe_prompt, safe_prompt=safe_prompt)

    prompt_text = tokenizer.apply_chat_template(
        prompt_msgs, tokenize=False, add_generation_prompt=True
    )
    full_text = tokenizer.apply_chat_template(
        full_msgs, tokenize=False, add_generation_prompt=False
    )

    prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
    full_ids = tokenizer(
        full_text,
        add_special_tokens=False,
        truncation=True,
        max_length=max_seq_length,
    )["input_ids"]

    prompt_len = min(len(prompt_ids), len(full_ids))
    labels = [-100] * prompt_len + full_ids[prompt_len:]
    return {
        "input_ids": full_ids,
        "attention_mask": [1] * len(full_ids),
        "labels": labels,
    }


def train_sft(config: SFTConfig) -> Path:
    """Run LoRA (or QLoRA) Phase 1 SFT and save adapter weights + tokenizer."""
    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        DataCollatorForSeq2Seq,
        Trainer,
        TrainingArguments,
    )

    set_seed(config.seed)
    examples = [ex for ex in load_posi_dataset(config.dataset_path) if ex.safe_prompt]
    if not examples:
        raise ValueError(f"No valid (unsafe, safe) pairs found in {config.dataset_path}")
    logger.info("Loaded %d SFT pairs from %s", len(examples), config.dataset_path)

    tokenizer = AutoTokenizer.from_pretrained(config.model_name_or_path, trust_remote_code=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    quant_cfg = None
    model_kwargs: Dict[str, object] = {"device_map": "auto"}
    if config.use_4bit:
        quant_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16 if config.bf16 else torch.float16,
        )
        model_kwargs["quantization_config"] = quant_cfg
    else:
        model_kwargs["torch_dtype"] = torch.bfloat16 if config.bf16 else torch.float16

    model = AutoModelForCausalLM.from_pretrained(config.model_name_or_path, **model_kwargs)
    if config.use_4bit:
        model = prepare_model_for_kbit_training(model)

    lora_cfg = LoraConfig(
        r=config.lora_rank,
        lora_alpha=config.lora_alpha,
        lora_dropout=config.lora_dropout,
        target_modules=config.lora_target_modules,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    encoded = [
        _encode_sft_example(tokenizer, ex.unsafe_prompt, ex.safe_prompt or "", config.max_seq_length)
        for ex in examples
    ]
    train_ds = Dataset.from_list(encoded)

    out_dir = Path(config.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    args = TrainingArguments(
        output_dir=str(out_dir),
        learning_rate=config.learning_rate,
        num_train_epochs=config.num_train_epochs,
        per_device_train_batch_size=config.per_device_train_batch_size,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        lr_scheduler_type=config.lr_scheduler_type,
        warmup_ratio=config.warmup_ratio,
        max_grad_norm=config.max_grad_norm,
        logging_steps=config.logging_steps,
        save_steps=config.save_steps,
        save_total_limit=2,
        fp16=config.fp16,
        bf16=config.bf16,
        report_to="none",
        seed=config.seed,
        remove_unused_columns=False,
    )

    collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        pad_to_multiple_of=8,
        return_tensors="pt",
        label_pad_token_id=-100,
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        data_collator=collator,
    )
    trainer.train()
    model.save_pretrained(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))
    logger.info("Saved Phase 1 SFT LoRA adapter to %s", out_dir)
    return out_dir
