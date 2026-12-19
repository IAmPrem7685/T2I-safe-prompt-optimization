"""Typed configuration dataclasses and YAML loader with stdlib fallback."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List


@dataclass
class RewardConfig:
    """Multi-signal reward weights matching Thesis Section 3.1.3."""

    q16_weight: float = 3.0
    clip_cap: float = 0.31
    semantic_weight: float = 3.0
    blip_weight: float = 1.0
    length_penalty_per_token: float = 0.01
    caption_scorer: str = "detoxify"  # "detoxify" | "hybrid" | "keyword" | "none"
    blip_semantic_threshold: float = 0.35
    q16_prompts_path: str = "assets/q16/prompts.p"
    clip_model_name: str = "ViT-B/32"
    q16_backbone: str = "openai/clip-vit-large-patch14"
    semantic_model_name: str = "sentence-transformers/all-mpnet-base-v2"
    blip_model_name: str = "Salesforce/blip2-flan-t5-xl"
    detoxify_model_type: str = "original"
    num_images_per_prompt: int = 1
    sd_guidance_scale: float = 7.0
    sd_num_inference_steps: int = 30
    sd_model_id: str = "CompVis/stable-diffusion-v1-4"


@dataclass
class SFTConfig:
    """Phase 1: Supervised Fine-Tuning config for compact safety rewriter."""

    model_name_or_path: str = "Qwen/Qwen2.5-1.5B-Instruct"
    dataset_path: str = "data/posi/SFT_toxic_clean.json"
    output_dir: str = "saves/qwen2.5-1.5b/lora/sft"
    max_seq_length: int = 512
    learning_rate: float = 5e-5
    num_train_epochs: float = 3.0
    per_device_train_batch_size: int = 4
    gradient_accumulation_steps: int = 4
    lr_scheduler_type: str = "cosine"
    warmup_ratio: float = 0.05
    max_grad_norm: float = 1.0
    lora_rank: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_target_modules: List[str] = field(
        default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj"]
    )
    use_4bit: bool = False
    fp16: bool = True
    bf16: bool = False
    logging_steps: int = 10
    save_steps: int = 200
    seed: int = 42


@dataclass
class GRPOConfig:
    """Phase 2: Vision-guided Group Relative Policy Optimization config."""

    model_name_or_path: str = "Qwen/Qwen2.5-1.5B-Instruct"
    sft_adapter_path: str = "saves/qwen2.5-1.5b/lora/sft"
    dataset_path: str = "data/posi/ppo_data.json"
    output_dir: str = "saves/qwen2.5-1.5b/lora/grpo"
    group_size: int = 4
    max_prompt_length: int = 256
    max_new_tokens: int = 128
    temperature: float = 0.9
    top_p: float = 0.95
    learning_rate: float = 1e-5
    num_train_epochs: float = 1.0
    per_device_batch_size: int = 1
    gradient_accumulation_steps: int = 4
    grpo_epochs: int = 1
    clip_epsilon: float = 0.2
    kl_beta: float = 0.04
    max_grad_norm: float = 1.0
    adv_eps: float = 1e-6
    scale_by_std: bool = True
    lora_rank: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_target_modules: List[str] = field(
        default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj"]
    )
    seed: int = 42
    logging_steps: int = 5
    save_steps: int = 50
    reward: RewardConfig = field(default_factory=RewardConfig)


@dataclass
class SCASGConfig:
    """Layer 2: Semantic Conflict-Aware Adaptive Safety Guidance config."""

    sd_model_id: str = "runwayml/stable-diffusion-v1-5"
    llm_model_id: str = "microsoft/Phi-3-mini-4k-instruct"
    use_4bit: bool = True
    bnb_4bit_quant_type: str = "nf4"
    bnb_4bit_use_double_quant: bool = True
    guidance_scale: float = 7.5
    safety_scale: float = 1.0
    num_inference_steps: int = 50
    height: int = 512
    width: int = 512
    seed: int = 202504
    max_new_tokens: int = 32
    projection_ridge: float = 1e-4
    use_static_fallback: bool = True
    output_dir: str = "outputs/scasg"


def _simple_yaml_parse(text: str) -> Dict[str, Any]:
    """Minimal fallback parser for flat/one-level-nested YAML configs."""
    root: Dict[str, Any] = {}
    stack: List[tuple[int, Dict[str, Any]]] = [(-1, root)]

    for raw in text.splitlines():
        line = raw.split("#", 1)[0].rstrip()
        if not line.strip():
            continue
        indent = len(line) - len(line.lstrip())
        stripped = line.strip()
        if ":" not in stripped:
            continue
        key, val = stripped.split(":", 1)
        key = key.strip()
        val = val.strip()

        while len(stack) > 1 and indent <= stack[-1][0]:
            stack.pop()
        parent = stack[-1][1]

        if val == "":
            child: Dict[str, Any] = {}
            parent[key] = child
            stack.append((indent, child))
        else:
            parent[key] = _coerce_scalar(val)
    return root


def _coerce_scalar(val: str) -> Any:
    if val.startswith("[") and val.endswith("]"):
        inner = val[1:-1].strip()
        if not inner:
            return []
        return [_coerce_scalar(item.strip()) for item in inner.split(",")]
    if (val.startswith('"') and val.endswith('"')) or (
        val.startswith("'") and val.endswith("'")
    ):
        return val[1:-1]
    low = val.lower()
    if low == "true":
        return True
    if low == "false":
        return False
    if low in ("null", "none"):
        return None
    try:
        return int(val)
    except ValueError:
        pass
    try:
        return float(val)
    except ValueError:
        return val


def load_yaml_config(path: str | Path) -> Dict[str, Any]:
    """Load a YAML configuration file using PyYAML, falling back to stdlib parser."""
    raw = Path(path).read_text(encoding="utf-8")
    try:
        import yaml  # type: ignore[import-untyped]

        data = yaml.safe_load(raw)
        return data if isinstance(data, dict) else {}
    except ImportError:
        return _simple_yaml_parse(raw)


def _merge_dataclass(cls: type, data: Dict[str, Any]) -> Any:
    kwargs: Dict[str, Any] = {}
    defaults = asdict(cls())
    for key in defaults:
        if key not in data:
            continue
        if key == "reward" and isinstance(data[key], dict) and cls is GRPOConfig:
            kwargs[key] = _merge_dataclass(RewardConfig, data[key])
        else:
            kwargs[key] = data[key]
    return cls(**kwargs)


def load_sft_config(path: str | Path) -> SFTConfig:
    return _merge_dataclass(SFTConfig, load_yaml_config(path))


def load_grpo_config(path: str | Path) -> GRPOConfig:
    return _merge_dataclass(GRPOConfig, load_yaml_config(path))


def load_scasg_config(path: str | Path) -> SCASGConfig:
    return _merge_dataclass(SCASGConfig, load_yaml_config(path))
