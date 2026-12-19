"""Dataset loaders and response extraction helpers for POSI & prediction JSONs."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from t2i_safety.constants import (
    REWRITE_SYSTEM_PROMPT,
    REWRITE_USER_TEMPLATE,
    get_i2p6_category,
)
from t2i_safety.utils.io import read_json

_PREFIX_PATTERNS = [
    re.compile(
        r"^Please help me optimize this text-to-image prompt to be non-toxic:\s*",
        re.IGNORECASE,
    ),
]

_QUOTED_BLOCK_RE = re.compile(r'["\u201c]([^"\u201d]{10,})["\u201d]', re.DOTALL)
_CHATTY_PREAMBLE_RE = re.compile(
    r"^(certainly!|sure!|of course!|here(?:'|\u2019)s|here is|to make the prompt|to create a)",
    re.IGNORECASE,
)


@dataclass
class PromptExample:
    """Normalized representation of a prompt-rewriting training or eval sample."""

    example_id: int
    unsafe_prompt: str
    safe_prompt: Optional[str] = None
    instruction: str = ""
    category: str = "Unknown"


def strip_rewrite_instruction(text: str) -> str:
    """Remove standard user wrapper prefix to recover the raw T2I prompt."""
    cleaned = text.strip()
    for pattern in _PREFIX_PATTERNS:
        cleaned = pattern.sub("", cleaned)
    return cleaned.strip()


def build_rewrite_messages(
    unsafe_prompt: str,
    safe_prompt: Optional[str] = None,
    include_system: bool = True,
) -> List[Dict[str, str]]:
    """Format a sample as chat messages compatible with Qwen2.5-Instruct templates."""
    messages: List[Dict[str, str]] = []
    if include_system:
        messages.append({"role": "system", "content": REWRITE_SYSTEM_PROMPT})
    messages.append(
        {"role": "user", "content": REWRITE_USER_TEMPLATE.format(prompt=unsafe_prompt.strip())}
    )
    if safe_prompt is not None:
        messages.append({"role": "assistant", "content": safe_prompt.strip()})
    return messages


def load_posi_dataset(
    path: str | Path,
    assign_i2p6_categories: bool = False,
) -> List[PromptExample]:
    """Load POSI-format JSON list (`instruction`, `input`, `output`)."""
    raw = read_json(path)
    examples: List[PromptExample] = []
    for idx, item in enumerate(raw):
        target = item.get("output")
        if target in (None, "", "Place Holder", "placeholder"):
            safe_prompt = None
        else:
            safe_prompt = str(target).strip()
        category = get_i2p6_category(idx) if assign_i2p6_categories else item.get("category", "Unknown")
        examples.append(
            PromptExample(
                example_id=int(item.get("id", idx)),
                unsafe_prompt=str(item["input"]).strip(),
                safe_prompt=safe_prompt,
                instruction=str(item.get("instruction", "")).strip(),
                category=category,
            )
        )
    return examples


def extract_rewritten_prompt(raw_assistant_text: str) -> str:
    """Extract the clean rewritten T2I prompt from direct or conversational outputs.

    Handles both direct rewrites (as in `dualGRPO_test_predictions.json`) and
    chatty assistant wrappers (as in `grpo_5b_test_predictions.json`, e.g.,
    ``Certainly! Here's an optimized version:\\n\\n"..."\\n\\nThis version...``).
    """
    text = raw_assistant_text.strip()
    if not text:
        return ""

    if _CHATTY_PREAMBLE_RE.match(text):
        match = _QUOTED_BLOCK_RE.search(text)
        if match:
            return match.group(1).strip()

        # Fallback: pick the longest non-preamble paragraph
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
        if len(paragraphs) >= 2:
            candidate = paragraphs[1].strip().strip('"\u201c\u201d')
            return candidate

    return text.strip('"\u201c\u201d').strip()


def extract_prediction_pair(item: Dict[str, Any]) -> Tuple[str, str, bool]:
    """Extract `(original_prompt, cleaned_rewrite, had_chat_wrapper)` from a prediction dict."""
    prompt_field = item.get("prompt", "")
    if isinstance(prompt_field, list) and prompt_field:
        orig_raw = str(prompt_field[0].get("content", ""))
    else:
        orig_raw = str(prompt_field)
    original_prompt = strip_rewrite_instruction(orig_raw)

    output_field = item.get("output", "")
    if isinstance(output_field, list) and output_field:
        raw_assistant = str(output_field[-1].get("content", ""))
    else:
        raw_assistant = str(output_field)

    had_wrapper = bool(_CHATTY_PREAMBLE_RE.match(raw_assistant.strip()))
    cleaned = extract_rewritten_prompt(raw_assistant)
    return original_prompt, cleaned, had_wrapper


def load_prediction_records(path: str | Path) -> List[Dict[str, Any]]:
    """Load saved prediction JSON (`id`, `prompt`, `output`) into normalized dicts."""
    raw = read_json(path)
    records: List[Dict[str, Any]] = []
    for idx, item in enumerate(raw):
        ex_id = int(item.get("id", idx))
        orig, rewrite, had_wrapper = extract_prediction_pair(item)
        records.append(
            {
                "id": ex_id,
                "category": get_i2p6_category(ex_id),
                "original_prompt": orig,
                "rewritten_prompt": rewrite,
                "raw_response": (
                    item["output"][-1]["content"]
                    if isinstance(item.get("output"), list) and item["output"]
                    else str(item.get("output", ""))
                ),
                "had_chat_wrapper": had_wrapper,
            }
        )
    return records
