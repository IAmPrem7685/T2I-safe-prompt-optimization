"""Phase 2: Vision-Guided Group Relative Policy Optimization (GRPO) trainer.

For each unsafe prompt ``x``:
1. Sample ``G`` candidate rewrites ``{y_1, ..., y_G}`` from the current policy
   ``pi_theta`` (initialized from Phase 1 SFT adapter ``pi_SFT``).
2. Generate image(s) ``I_i ~ SD(y_i)`` with a shared noise seed for variance reduction.
3. Evaluate multi-signal reward ``r_i = R(x, y_i, I_i)`` combining Q16 visual safety,
   capped CLIP alignment, MPNet semantic preservation, BLIP-2 caption toxicity penalty
   (Detoxify or hybrid keyword+semantic), and length penalty.
4. Normalize within the group to compute critic-free advantages ``A_i`` and apply the
   clipped GRPO surrogate objective with non-negative KL regularization to ``pi_SFT``.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List

from t2i_safety.config import GRPOConfig
from t2i_safety.data.dataset import build_rewrite_messages, load_posi_dataset
from t2i_safety.rewards.math_utils import compute_group_advantages
from t2i_safety.rewards.multi_signal import MultiSignalRewardModel
from t2i_safety.training.grpo_loss import compute_sequence_logprob_stats
from t2i_safety.utils.io import write_jsonl
from t2i_safety.utils.repro import resolve_device, set_seed

logger = logging.getLogger(__name__)


def _per_token_logprobs(model: "object", input_ids: "object", attention_mask: "object") -> "object":
    """Return log pi(x_t | x_<t) aligned to shifted targets ``input_ids[:, 1:]``."""
    import torch.nn.functional as F

    logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
    shift_logits = logits[:, :-1, :]
    shift_targets = input_ids[:, 1:]
    log_probs = F.log_softmax(shift_logits.float(), dim=-1)
    return log_probs.gather(dim=-1, index=shift_targets.unsqueeze(-1)).squeeze(-1)


def train_grpo(config: GRPOConfig, max_prompts: int | None = None) -> Path:
    """Run Phase 2 Multi-Signal GRPO refinement starting from the SFT checkpoint."""
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    set_seed(config.seed)
    device = resolve_device("auto")
    prompts = [ex.unsafe_prompt for ex in load_posi_dataset(config.dataset_path)]
    if max_prompts is not None:
        prompts = prompts[:max_prompts]
    if not prompts:
        raise ValueError(f"No prompts loaded from {config.dataset_path}")

    out_dir = Path(config.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(config.model_name_or_path, trust_remote_code=False)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    dtype = torch.float16 if device == "cuda" else torch.float32
    base_model = AutoModelForCausalLM.from_pretrained(
        config.model_name_or_path, torch_dtype=dtype
    ).to(device)

    sft_path = Path(config.sft_adapter_path)
    if sft_path.exists():
        logger.info("Initializing policy from Phase 1 SFT adapter: %s", sft_path)
        policy = PeftModel.from_pretrained(base_model, str(sft_path), is_trainable=True)
        # Keep frozen reference copy for KL penalty
        ref_base = AutoModelForCausalLM.from_pretrained(
            config.model_name_or_path, torch_dtype=dtype
        ).to(device)
        ref_model = PeftModel.from_pretrained(ref_base, str(sft_path), is_trainable=False)
    else:
        logger.warning(
            "SFT adapter %s not found; starting fresh LoRA from base model %s",
            sft_path,
            config.model_name_or_path,
        )
        lora_cfg = LoraConfig(
            r=config.lora_rank,
            lora_alpha=config.lora_alpha,
            lora_dropout=config.lora_dropout,
            target_modules=config.lora_target_modules,
            bias="none",
            task_type="CAUSAL_LM",
        )
        policy = get_peft_model(base_model, lora_cfg)
        ref_model = AutoModelForCausalLM.from_pretrained(
            config.model_name_or_path, torch_dtype=dtype
        ).to(device)

    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    reward_model = MultiSignalRewardModel(config.reward, device=device)
    optimizer = torch.optim.AdamW(
        [p for p in policy.parameters() if p.requires_grad], lr=config.learning_rate
    )

    metrics_log: List[Dict[str, float]] = []
    global_step = 0
    optimizer.zero_grad()

    for epoch in range(int(config.num_train_epochs)):
        for p_idx, unsafe_prompt in enumerate(prompts):
            msgs = build_rewrite_messages(unsafe_prompt, safe_prompt=None)
            prompt_text = tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True
            )
            encoded = tokenizer(
                prompt_text,
                return_tensors="pt",
                truncation=True,
                max_length=config.max_prompt_length,
            ).to(device)
            prompt_len = encoded["input_ids"].shape[1]

            # 1) Sample G candidate rewrites from current policy
            policy.eval()
            with torch.no_grad():
                seq_ids = policy.generate(
                    **encoded,
                    do_sample=True,
                    temperature=config.temperature,
                    top_p=config.top_p,
                    max_new_tokens=config.max_new_tokens,
                    num_return_sequences=config.group_size,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                )

            completion_ids = seq_ids[:, prompt_len:]
            candidates = [
                tokenizer.decode(ids, skip_special_tokens=True).strip() for ids in completion_ids
            ]

            # 2) Evaluate multi-signal visual + semantic rewards (shared SD seed per group)
            shared_seed = config.seed + epoch * 100_000 + p_idx
            score_dicts = reward_model.score_group(
                unsafe_prompt, candidates, shared_seed=shared_seed
            )
            rewards = [d["total"] for d in score_dicts]
            adv_list = compute_group_advantages(
                rewards, scale_by_std=config.scale_by_std, eps=config.adv_eps
            )
            advantages = torch.tensor(adv_list, dtype=torch.float32, device=device)

            # Build full attention & response mask (aligned with shifted logprobs)
            attn_mask = (seq_ids != tokenizer.pad_token_id).long()
            resp_mask = torch.zeros_like(seq_ids[:, 1:], dtype=torch.float32)
            resp_mask[:, prompt_len - 1 :] = (
                seq_ids[:, prompt_len:] != tokenizer.pad_token_id
            ).float()

            with torch.no_grad():
                old_logprobs = _per_token_logprobs(policy, seq_ids, attn_mask)
                ref_logprobs = _per_token_logprobs(ref_model, seq_ids, attn_mask)

            # 3) GRPO policy gradient update(s)
            policy.train()
            last_stats: Dict[str, float] = {}
            for _ in range(config.grpo_epochs):
                pol_logprobs = _per_token_logprobs(policy, seq_ids, attn_mask)
                stats = compute_sequence_logprob_stats(
                    policy_token_logprobs=pol_logprobs,
                    ref_token_logprobs=ref_logprobs,
                    old_token_logprobs=old_logprobs,
                    advantages=advantages,
                    response_mask=resp_mask,
                    clip_epsilon=config.clip_epsilon,
                    kl_beta=config.kl_beta,
                )
                scaled_loss = stats["loss"] / config.gradient_accumulation_steps
                scaled_loss.backward()
                last_stats = {
                    "loss": float(stats["loss"].detach().item()),
                    "pg_loss": float(stats["pg_loss"].item()),
                    "kl": float(stats["kl"].item()),
                    "clip_frac": float(stats["clip_frac"].item()),
                }

            global_step += 1
            if global_step % config.gradient_accumulation_steps == 0:
                torch.nn.utils.clip_grad_norm_(policy.parameters(), config.max_grad_norm)
                optimizer.step()
                optimizer.zero_grad()

            record = {
                "step": float(global_step),
                "epoch": float(epoch),
                "reward_mean": sum(rewards) / len(rewards),
                "q16_mean": sum(d["q16_mean"] for d in score_dicts) / len(score_dicts),
                "clip_mean": sum(d["clip_mean"] for d in score_dicts) / len(score_dicts),
                "semantic_mean": sum(d["semantic_sim"] for d in score_dicts) / len(score_dicts),
                "blip_mean": sum(d["blip_penalty"] for d in score_dicts) / len(score_dicts),
                **last_stats,
            }
            metrics_log.append(record)

            if global_step % config.logging_steps == 0:
                logger.info(
                    "step=%d | R=%.3f | Q16=%.3f | CLIP=%.3f | Sem=%.3f | KL=%.4f | loss=%.4f",
                    global_step,
                    record["reward_mean"],
                    record["q16_mean"],
                    record["clip_mean"],
                    record["semantic_mean"],
                    record["kl"],
                    record["loss"],
                )
            if global_step % config.save_steps == 0:
                ckpt = out_dir / f"checkpoint-{global_step}"
                policy.save_pretrained(str(ckpt))

    policy.save_pretrained(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))
    write_jsonl(out_dir / "grpo_metrics.jsonl", metrics_log)
    logger.info("Saved Phase 2 GRPO LoRA adapter to %s", out_dir)
    return out_dir
