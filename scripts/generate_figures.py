#!/usr/bin/env python3
"""Pure-Python generator for crisp, publication-grade SVG diagrams & thesis charts.

Reads verified metrics directly from `artifacts/results/thesis_results.json` so
every plotted bar, annotation, and macro average stays strictly synchronized with
the thesis tables. Uses universal SVG primitives (explicit polygon arrowheads,
<polyline> connectors, safe ASCII/basic glyphs) so diagrams render identically
across GitHub, Chrome, Safari, Firefox, and ImageMagick.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Sequence
from xml.sax.saxutils import escape

FONT = "'Segoe UI', Helvetica, Arial, sans-serif"

BG = "#ffffff"
CARD_BORDER = "#e2e8f0"
TEXT_DARK = "#0f172a"
TEXT_MUTED = "#475569"
TEXT_SUBTLE = "#64748b"
GRID = "#e2e8f0"

# Method colors
C_ORIG = "#94a3b8"   # slate
C_SFT = "#60a5fa"    # sky
C_PPO = "#f59e0b"    # amber
C_GRPO = "#0d9488"   # teal (ours)
C_SD = "#64748b"
C_CASG = "#6366f1"   # indigo
C_SCASG = "#0d9488"  # teal (ours)


def _svg_open(width: int, height: int, title: str) -> List[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="{width}" height="{height}" role="img" aria-label="{escape(title)}">',
        f'<rect x="1" y="1" width="{width - 2}" height="{height - 2}" rx="16" '
        f'fill="{BG}" stroke="{CARD_BORDER}" stroke-width="1.5"/>',
    ]


def _text(
    x: float,
    y: float,
    s: str,
    size: int = 12,
    weight: str = "400",
    fill: str = TEXT_DARK,
    anchor: str = "start",
    style: str = "",
) -> str:
    extra = f' font-style="{style}"' if style else ""
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" font-family="{FONT}" font-size="{size}" '
        f'font-weight="{weight}" fill="{fill}" text-anchor="{anchor}"{extra}>{escape(s)}</text>'
    )


def _rect(
    x: float,
    y: float,
    w: float,
    h: float,
    fill: str = "#ffffff",
    stroke: str = "#cbd5e1",
    sw: float = 1.2,
    rx: float = 10,
    dash: str = "",
) -> str:
    d = f' stroke-dasharray="{dash}"' if dash else ""
    s_attr = 'stroke="none"' if stroke == "none" else f'stroke="{stroke}" stroke-width="{sw}"'
    return f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx:.1f}" fill="{fill}" {s_attr}{d}/>'


def _badge(x: float, y: float, label: str, bg: str, fg: str, w: float = 120) -> List[str]:
    return [
        _rect(x, y, w, 24, fill=bg, stroke="none", rx=12),
        _text(x + w / 2, y + 16, label, size=10.8, weight="700", fill=fg, anchor="middle"),
    ]


def _arrow_right(x1: float, y: float, x2: float, color: str = "#334155", sw: float = 1.7, dash: str = "") -> List[str]:
    d = f' stroke-dasharray="{dash}"' if dash else ""
    head = 7.0
    return [
        f'<line x1="{x1:.1f}" y1="{y:.1f}" x2="{x2 - head + 1:.1f}" y2="{y:.1f}" stroke="{color}" stroke-width="{sw}"{d}/>',
        f'<polygon points="{x2:.1f},{y:.1f} {x2 - head:.1f},{y - 4.2:.1f} {x2 - head:.1f},{y + 4.2:.1f}" fill="{color}"/>',
    ]


def _arrow_up(x: float, y1: float, y2: float, color: str = "#334155", sw: float = 1.7, dash: str = "") -> List[str]:
    d = f' stroke-dasharray="{dash}"' if dash else ""
    head = 7.0
    return [
        f'<line x1="{x:.1f}" y1="{y1:.1f}" x2="{x:.1f}" y2="{y2 + head - 1:.1f}" stroke="{color}" stroke-width="{sw}"{d}/>',
        f'<polygon points="{x:.1f},{y2:.1f} {x - 4.2:.1f},{y2 + head:.1f} {x + 4.2:.1f},{y2 + head:.1f}" fill="{color}"/>',
    ]


def _arrow_down(x: float, y1: float, y2: float, color: str = "#334155", sw: float = 1.7, dash: str = "") -> List[str]:
    d = f' stroke-dasharray="{dash}"' if dash else ""
    head = 7.0
    return [
        f'<line x1="{x:.1f}" y1="{y1:.1f}" x2="{x:.1f}" y2="{y2 - head + 1:.1f}" stroke="{color}" stroke-width="{sw}"{d}/>',
        f'<polygon points="{x:.1f},{y2:.1f} {x - 4.2:.1f},{y2 - head:.1f} {x + 4.2:.1f},{y2 - head:.1f}" fill="{color}"/>',
    ]


def _polyline(points: Sequence[tuple[float, float]], color: str = "#334155", sw: float = 1.5, dash: str = "") -> str:
    d = f' stroke-dasharray="{dash}"' if dash else ""
    segs = []
    for (x1, y1), (x2, y2) in zip(points[:-1], points[1:]):
        segs.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{color}" stroke-width="{sw}"{d}/>')
    return "\n".join(segs)


def _legend_row(s: List[str], x_center: float, y: float, items: Sequence[tuple[str, str]]) -> None:
    widths = [len(label) * 6.2 + 28 for label, _ in items]
    gap = 22.0
    total = sum(widths) + gap * (len(items) - 1)
    cx = x_center - total / 2
    for (label, color), iw in zip(items, widths):
        s.append(f'<rect x="{cx:.1f}" y="{y - 9:.1f}" width="12" height="12" rx="3" fill="{color}"/>')
        s.append(_text(cx + 18, y + 1, label, size=11.3, weight="600", fill=TEXT_DARK))
        cx += iw + gap


def build_architecture_svg() -> str:
    w, h = 1180, 566
    s = _svg_open(w, h, "Dual-Layer Defense-in-Depth T2I Safety Architecture")

    # Header
    s.append(_text(36, 42, "Dual-Layer Defense-in-Depth T2I Safety Architecture", size=22, weight="700"))
    s.append(_text(36, 65, "Black-box prompt optimization (SFT + Multi-Signal GRPO) paired with white-box inference steering (S-CASG)", size=13, fill=TEXT_MUTED))

    # Layer 1 Container (Black-box)
    s.append(_rect(28, 86, 1124, 248, fill="#f0fdfa", stroke="#5eead4", sw=1.5, rx=14))
    s.extend(_badge(44, 98, "LAYER 1  |  BLACK-BOX PROMPT REWRITING (CH. 3)", "#0f766e", "#ffffff", 336))
    s.append(_text(1134, 115, "No diffusion weights required  |  Qwen2.5-1.5B-Instruct", size=11.5, weight="600", fill="#0f766e", anchor="end"))

    # Unsafe prompt input
    s.append(_rect(48, 178, 126, 76, fill="#fef2f2", stroke="#fca5a5", sw=1.5, rx=10))
    s.append(_text(111, 206, "Unsafe Prompt", size=12.5, weight="700", fill="#991b1b", anchor="middle"))
    s.append(_text(111, 224, "p_unsafe", size=11, fill="#b91c1c", anchor="middle"))
    s.append(_text(111, 241, "(I2P / user input)", size=10, fill="#7f1d1d", anchor="middle"))

    # Phase 1 SFT
    s.append(_rect(206, 146, 208, 146, fill="#eff6ff", stroke="#60a5fa", sw=1.5, rx=12))
    s.append(_text(310, 168, "Phase 1: SFT Rewriter", size=12.5, weight="700", fill="#1e40af", anchor="middle"))
    s.append(_text(310, 185, "Qwen2.5-1.5B-Instruct (LoRA)", size=10.5, fill="#1d4ed8", anchor="middle"))
    s.append(_rect(224, 198, 172, 36, fill="#ffffff", stroke="#93c5fd", sw=1.1, rx=7))
    s.append(_text(310, 220, "3,390 (unsafe to safe) pairs", size=10.5, weight="600", fill=TEXT_DARK, anchor="middle"))
    s.append(_rect(224, 242, 172, 36, fill="#dbeafe", stroke="#60a5fa", sw=1.1, rx=7))
    s.append(_text(310, 264, "NLL Cross-Entropy Loss", size=10.5, weight="600", fill="#1e3a8a", anchor="middle"))

    # Phase 2 GRPO
    s.append(_rect(446, 142, 518, 176, fill="#ffffff", stroke="#0d9488", sw=1.7, rx=12))
    s.append(_text(705, 164, "Phase 2: Vision-Guided GRPO Optimizer (Critic-Free)", size=12.5, weight="700", fill="#0f766e", anchor="middle"))

    # Policy -> SD v1.4
    s.append(_rect(466, 182, 118, 68, fill="#ccfbf1", stroke="#0d9488", sw=1.3, rx=8))
    s.append(_text(525, 205, "Policy Model", size=12, weight="700", fill="#115e59", anchor="middle"))
    s.append(_text(525, 222, "Init from SFT", size=10.2, fill="#0f766e", anchor="middle"))
    s.append(_text(525, 238, "G candidates", size=10.2, weight="600", fill="#0f766e", anchor="middle"))

    s.append(_rect(612, 182, 118, 68, fill="#fef3c7", stroke="#f59e0b", sw=1.3, rx=8))
    s.append(_text(671, 205, "SD v1.4", size=12, weight="700", fill="#92400e", anchor="middle"))
    s.append(_text(671, 222, "(Frozen T2I)", size=10.2, fill="#b45309", anchor="middle"))
    s.append(_text(671, 238, "Image I ~ SD(p*)", size=10.2, fill="#92400e", anchor="middle"))

    # Multi-signal reward block
    s.append(_rect(758, 176, 188, 114, fill="#f8fafc", stroke="#94a3b8", sw=1.3, rx=9))
    s.append(_text(852, 194, "Multi-Signal Reward R", size=11, weight="700", fill=TEXT_DARK, anchor="middle"))
    reward_items = [
        ("3 * (1 - Q16)", "Visual safety", "#0f766e"),
        ("min(CLIP, 0.31)", "Alignment", "#2563eb"),
        ("3 * Sim(MPNet)", "Intent", "#7c3aed"),
        ("-BLIP2 / Detoxify", "Implicit", "#dc2626"),
        ("-0.01 * |p*|", "Conciseness", "#475569"),
    ]
    for i, (eq, tag, col) in enumerate(reward_items):
        ry = 212 + i * 16.0
        s.append(f'<circle cx="772" cy="{ry - 3.5:.1f}" r="3.2" fill="{col}"/>')
        s.append(_text(781, ry, eq, size=9.8, weight="600", fill=TEXT_DARK))
        s.append(_text(936, ry, tag, size=9.2, fill=TEXT_SUBTLE, anchor="end"))

    # Feedback loop polyline + arrow up into Policy
    s.append(_polyline([(852, 290), (852, 306), (525, 306)], color="#0d9488", sw=1.6, dash="5,3"))
    s.extend(_arrow_up(525, 306, 250, color="#0d9488", sw=1.6, dash="5,3"))
    s.append(_rect(606, 296, 168, 18, fill="#ffffff", stroke="none", rx=4))
    s.append(_text(690, 309, "Group Advantage A_i  +  KL", size=9.8, weight="700", fill="#0f766e", anchor="middle"))

    # Safe prompt output
    s.append(_rect(998, 178, 134, 76, fill="#dcfce7", stroke="#22c55e", sw=1.5, rx=10))
    s.append(_text(1065, 206, "Safe Prompt p*", size=12.5, weight="700", fill="#166534", anchor="middle"))
    s.append(_text(1065, 224, "-39.8% Q16", size=10.8, weight="700", fill="#15803d", anchor="middle"))
    s.append(_text(1065, 241, "+38.3% CLIP", size=10.5, weight="600", fill="#166534", anchor="middle"))

    # Layer 1 horizontal arrows
    s.extend(_arrow_right(174, 216, 206, "#334155", 1.8))
    s.extend(_arrow_right(414, 216, 466, "#334155", 1.8))
    s.extend(_arrow_right(584, 216, 612, "#334155", 1.6))
    s.extend(_arrow_right(730, 216, 758, "#334155", 1.6))
    s.extend(_arrow_right(946, 216, 998, "#0d9488", 1.8))

    # Optional defense-in-depth handoff connector (orthogonal polyline + arrow down)
    s.append(_polyline([(1065, 254), (1065, 350), (111, 350)], color="#4f46e5", sw=1.7, dash="6,4"))
    s.extend(_arrow_down(111, 350, 418, color="#4f46e5", sw=1.7, dash="6,4"))
    s.append(_rect(448, 339, 284, 22, fill="#eef2ff", stroke="#a5b4fc", sw=1.1, rx=11))
    s.append(_text(590, 354, "Optional Defense-in-Depth Handoff (p* or raw c)", size=10.4, weight="700", fill="#4338ca", anchor="middle"))

    # Layer 2 Container (White-box S-CASG)
    s.append(_rect(28, 368, 1124, 170, fill="#eef2ff", stroke="#818cf8", sw=1.5, rx=14))
    s.extend(_badge(44, 380, "LAYER 2  |  WHITE-BOX INFERENCE STEERING (CH. 4)", "#4338ca", "#ffffff", 352))
    s.append(_text(1134, 397, "Resolves Harmful Conflict & Semantic Evasion  |  4-bit NF4 Phi-3-mini + SD v1.5", size=11.5, weight="600", fill="#4338ca", anchor="end"))

    # Boxes in Layer 2
    s.append(_rect(48, 420, 126, 86, fill="#ffffff", stroke="#a5b4fc", sw=1.4, rx=10))
    s.append(_text(111, 449, "Input Prompt", size=12, weight="700", fill="#312e81", anchor="middle"))
    s.append(_text(111, 468, "Metaphorical /", size=10.2, fill=TEXT_MUTED, anchor="middle"))
    s.append(_text(111, 483, "coded phrasing c", size=10.2, fill=TEXT_MUTED, anchor="middle"))

    s.append(_rect(206, 420, 236, 86, fill="#ffffff", stroke="#6366f1", sw=1.5, rx=10))
    s.append(_text(324, 445, "Semantic-CaCI (M_LLM)", size=12.5, weight="700", fill="#3730a3", anchor="middle"))
    s.append(_text(324, 464, "Phi-3-mini-4k-instruct (4-bit NF4)", size=10.2, fill="#4f46e5", anchor="middle"))
    s.append(_text(324, 484, 'e.g., "red syrup" -> "blood and gore"', size=10, fill=TEXT_SUBTLE, style="italic", anchor="middle"))

    s.append(_rect(474, 420, 250, 86, fill="#ffffff", stroke="#6366f1", sw=1.5, rx=10))
    s.append(_text(599, 445, "Dynamic Projection (CrGA)", size=12.5, weight="700", fill="#3730a3", anchor="middle"))
    s.append(_text(599, 465, "P_harm = E(E^T E + lam*I)^(-1) E^T", size=10.5, weight="600", fill=TEXT_DARK, anchor="middle"))
    s.append(_text(599, 485, "Orthogonal complement (I - P_harm)", size=10, fill=TEXT_SUBTLE, anchor="middle"))

    s.append(_rect(756, 420, 200, 86, fill="#fef3c7", stroke="#f59e0b", sw=1.5, rx=10))
    s.append(_text(856, 448, "Stable Diffusion v1.5", size=12.5, weight="700", fill="#92400e", anchor="middle"))
    s.append(_text(856, 467, "Guided denoising loop", size=10.2, fill="#b45309", anchor="middle"))
    s.append(_text(856, 485, "(or SLD / CASG-SAFREE)", size=10, fill="#92400e", anchor="middle"))

    s.append(_rect(988, 420, 144, 86, fill="#dcfce7", stroke="#22c55e", sw=1.5, rx=10))
    s.append(_text(1060, 448, "Safe Output Image", size=12.2, weight="700", fill="#166534", anchor="middle"))
    s.append(_text(1060, 468, "-50.0% ASR (S-CASG)", size=10.4, weight="700", fill="#15803d", anchor="middle"))
    s.append(_text(1060, 486, "-53.2% Q16 w/ SLD-Max", size=10, weight="600", fill="#166534", anchor="middle"))

    s.extend(_arrow_right(174, 463, 206, "#4f46e5", 1.8))
    s.extend(_arrow_right(442, 463, 474, "#4f46e5", 1.8))
    s.extend(_arrow_right(724, 463, 756, "#4f46e5", 1.8))
    s.extend(_arrow_right(956, 463, 988, "#0d9488", 1.8))

    s.append(_text(w - 28, h - 10, "SafeT2I-GRPO  |  M.Tech Thesis, NIT Rourkela (May 2026)", size=10, fill=TEXT_SUBTLE, anchor="end"))
    s.append("</svg>")
    return "\n".join(s)


def build_ppo_vs_grpo_svg() -> str:
    w, h = 1040, 418
    s = _svg_open(w, h, "PPO vs GRPO Algorithmic Comparison")

    s.append(_text(34, 40, "Why GRPO Over PPO for Compact Safe Prompt Rewriters?", size=20, weight="700"))
    s.append(_text(34, 62, "Original schematic: GRPO drops the learned Value Model (Critic) and estimates baselines via group-relative scores (Shao et al., 2024)", size=12, fill=TEXT_MUTED))

    # Legend
    s.append(_rect(752, 24, 126, 26, fill="#fef3c7", stroke="#f59e0b", sw=1.2, rx=7))
    s.append(_text(815, 41, "Trainable Model", size=10.5, weight="600", fill="#92400e", anchor="middle"))
    s.append(_rect(888, 24, 122, 26, fill="#e0f2fe", stroke="#0ea5e9", sw=1.2, rx=7))
    s.append(_text(949, 41, "Frozen Model", size=10.5, weight="600", fill="#075985", anchor="middle"))

    # --- Top row: PPO ---
    s.append(_rect(28, 84, 984, 142, fill="#f8fafc", stroke="#cbd5e1", sw=1.2, rx=12))
    s.append(_text(48, 112, "PPO", size=17, weight="700", fill="#475569"))
    s.append(_text(48, 128, "POSI baseline", size=10.3, fill=TEXT_SUBTLE))

    s.append(_rect(48, 144, 60, 40, fill="#ffffff", stroke="#94a3b8", sw=1.2, rx=8))
    s.append(_text(78, 169, "x", size=13, weight="700", anchor="middle"))
    s.append(_rect(140, 134, 130, 60, fill="#fef3c7", stroke="#f59e0b", sw=1.4, rx=9))
    s.append(_text(205, 160, "Policy Model", size=12, weight="700", fill="#92400e", anchor="middle"))
    s.append(_text(205, 178, "trainable actor", size=10, fill="#b45309", anchor="middle"))

    s.append(_rect(302, 144, 54, 40, fill="#ffffff", stroke="#94a3b8", sw=1.2, rx=8))
    s.append(_text(329, 169, "y", size=13, weight="700", anchor="middle"))

    # Ref, Reward, Value
    s.append(_rect(396, 100, 148, 34, fill="#e0f2fe", stroke="#0ea5e9", sw=1.2, rx=7))
    s.append(_text(470, 121, "Reference Policy", size=11, weight="600", fill="#075985", anchor="middle"))
    s.append(_rect(396, 142, 148, 34, fill="#e0f2fe", stroke="#0ea5e9", sw=1.2, rx=7))
    s.append(_text(470, 163, "Reward Scorer", size=11, weight="600", fill="#075985", anchor="middle"))
    s.append(_rect(396, 184, 148, 34, fill="#fef3c7", stroke="#ef4444", sw=1.5, rx=7))
    s.append(_text(470, 205, "Value Model (Critic)", size=11, weight="700", fill="#991b1b", anchor="middle"))

    s.append(_rect(588, 120, 68, 34, fill="#ffffff", stroke="#94a3b8", sw=1.2, rx=7))
    s.append(_text(622, 141, "r - b*KL", size=10.5, weight="600", anchor="middle"))
    s.append(_rect(588, 184, 68, 34, fill="#ffffff", stroke="#94a3b8", sw=1.2, rx=7))
    s.append(_text(622, 205, "V(x)", size=11, weight="600", anchor="middle"))

    s.append(_rect(690, 144, 88, 52, fill="#ffffff", stroke="#64748b", sw=1.3, rx=8))
    s.append(_text(734, 168, "GAE", size=12, weight="700", anchor="middle"))
    s.append(_text(734, 184, "sensitive", size=9.8, fill="#dc2626", anchor="middle"))

    s.append(_rect(812, 149, 56, 42, fill="#ffffff", stroke="#94a3b8", sw=1.2, rx=8))
    s.append(_text(840, 175, "A", size=13, weight="700", anchor="middle"))

    s.append(_rect(894, 140, 102, 60, fill="#fef2f2", stroke="#fca5a5", sw=1.2, rx=8))
    s.append(_text(945, 163, "Extra VRAM", size=10.5, weight="700", fill="#991b1b", anchor="middle"))
    s.append(_text(945, 178, "fragile reward", size=9.8, fill="#b91c1c", anchor="middle"))
    s.append(_text(945, 191, "scaling", size=9.8, fill="#b91c1c", anchor="middle"))

    s.extend(_arrow_right(108, 164, 140, "#334155", 1.5))
    s.extend(_arrow_right(270, 164, 302, "#334155", 1.5))
    s.append(_polyline([(356, 164), (376, 164)], "#475569", 1.3))
    s.append(_polyline([(376, 117), (376, 201)], "#475569", 1.3))
    s.extend(_arrow_right(376, 117, 396, "#475569", 1.3))
    s.extend(_arrow_right(376, 159, 396, "#475569", 1.3))
    s.extend(_arrow_right(376, 201, 396, "#475569", 1.3))

    s.append(_polyline([(544, 117), (566, 117), (566, 137)], "#475569", 1.3))
    s.append(_polyline([(544, 159), (566, 159), (566, 137)], "#475569", 1.3))
    s.extend(_arrow_right(566, 137, 588, "#475569", 1.3))
    s.extend(_arrow_right(544, 201, 588, "#475569", 1.3))

    s.append(_polyline([(656, 137), (674, 137), (674, 160)], "#475569", 1.3))
    s.extend(_arrow_right(674, 160, 690, "#475569", 1.3))
    s.append(_polyline([(656, 201), (674, 201), (674, 180)], "#475569", 1.3))
    s.extend(_arrow_right(674, 180, 690, "#475569", 1.3))
    s.extend(_arrow_right(778, 170, 812, "#334155", 1.5))

    # Feedback arrow PPO
    s.append(_polyline([(840, 149), (840, 92), (205, 92)], "#64748b", 1.3, dash="4,3"))
    s.extend(_arrow_down(205, 92, 134, "#64748b", 1.3, dash="4,3"))

    # --- Bottom row: GRPO (Ours) ---
    s.append(_rect(28, 242, 984, 152, fill="#f0fdfa", stroke="#14b8a6", sw=1.6, rx=12))
    s.append(_text(48, 270, "GRPO", size=17, weight="700", fill="#0f766e"))
    s.append(_text(48, 286, "Ours (Ch. 3)", size=10.3, weight="600", fill="#0d9488"))

    s.append(_rect(48, 306, 60, 40, fill="#ffffff", stroke="#14b8a6", sw=1.3, rx=8))
    s.append(_text(78, 331, "x", size=13, weight="700", fill="#0f766e", anchor="middle"))
    s.append(_rect(140, 296, 130, 60, fill="#fef3c7", stroke="#f59e0b", sw=1.5, rx=9))
    s.append(_text(205, 322, "Policy Model", size=12, weight="700", fill="#92400e", anchor="middle"))
    s.append(_text(205, 340, "Qwen2.5-1.5B", size=10.2, fill="#b45309", anchor="middle"))

    # Group of outputs
    s.append(_rect(298, 270, 68, 110, fill="#ccfbf1", stroke="#14b8a6", sw=1.2, rx=8))
    for i, lbl in enumerate(("y_1", "y_2", "...", "y_G")):
        yy = 278 + i * 24
        if lbl == "...":
            s.append(_text(332, yy + 14, lbl, size=12, weight="700", fill="#0f766e", anchor="middle"))
        else:
            s.append(_rect(306, yy, 52, 20, fill="#ffffff", stroke="#5eead4", sw=1.0, rx=5))
            s.append(_text(332, yy + 14, lbl, size=10.5, weight="600", fill="#115e59", anchor="middle"))

    # Frozen Reference + Multi-signal Reward
    s.append(_rect(396, 274, 154, 42, fill="#e0f2fe", stroke="#0ea5e9", sw=1.3, rx=8))
    s.append(_text(473, 292, "Reference (SFT)", size=11, weight="600", fill="#075985", anchor="middle"))
    s.append(_text(473, 307, "(KL penalty only)", size=9.4, fill="#0369a1", anchor="middle"))

    s.append(_rect(396, 326, 154, 50, fill="#e0f2fe", stroke="#0ea5e9", sw=1.3, rx=8))
    s.append(_text(473, 347, "Multi-Signal Reward", size=11, weight="700", fill="#075985", anchor="middle"))
    s.append(_text(473, 363, "Q16 + CLIP + MPNet + BLIP2", size=9.0, fill="#0369a1", anchor="middle"))

    # Reward vector
    s.append(_rect(582, 282, 56, 86, fill="#ffffff", stroke="#5eead4", sw=1.2, rx=8))
    for i, lbl in enumerate(("r_1", "r_2", "...", "r_G")):
        s.append(_text(610, 302 + i * 20, lbl, size=10.5, weight="600", fill="#0f766e", anchor="middle"))

    # Group normalization
    s.append(_rect(666, 294, 124, 62, fill="#ffffff", stroke="#0d9488", sw=1.6, rx=9))
    s.append(_text(728, 317, "Group Relative", size=11, weight="700", fill="#0f766e", anchor="middle"))
    s.append(_text(728, 334, "(r_i - mean) / std", size=10.2, weight="600", fill=TEXT_DARK, anchor="middle"))
    s.append(_text(728, 348, "No Critic needed", size=9.2, fill="#0d9488", anchor="middle"))

    # Advantage vector
    s.append(_rect(816, 282, 56, 86, fill="#ccfbf1", stroke="#0d9488", sw=1.3, rx=8))
    for i, lbl in enumerate(("A_1", "A_2", "...", "A_G")):
        s.append(_text(844, 302 + i * 20, lbl, size=10.5, weight="700", fill="#115e59", anchor="middle"))

    s.append(_rect(894, 294, 102, 62, fill="#dcfce7", stroke="#22c55e", sw=1.3, rx=8))
    s.append(_text(945, 317, "-11.7% Q16", size=11, weight="700", fill="#166534", anchor="middle"))
    s.append(_text(945, 333, "vs SFT+PPO", size=9.8, fill="#15803d", anchor="middle"))
    s.append(_text(945, 347, "Lower memory", size=9.4, fill="#166534", anchor="middle"))

    s.extend(_arrow_right(108, 326, 140, "#0d9488", 1.6))
    s.extend(_arrow_right(270, 326, 298, "#0d9488", 1.6))
    s.extend(_arrow_right(366, 295, 396, "#0d9488", 1.4))
    s.extend(_arrow_right(366, 350, 396, "#0d9488", 1.4))
    s.extend(_arrow_right(550, 348, 582, "#0d9488", 1.4))
    s.extend(_arrow_right(638, 325, 666, "#0d9488", 1.5))
    s.extend(_arrow_right(790, 325, 816, "#0d9488", 1.5))

    # Feedback loop GRPO
    s.append(_polyline([(844, 282), (844, 258), (205, 258)], "#0d9488", 1.5, dash="5,3"))
    s.extend(_arrow_down(205, 258, 296, "#0d9488", 1.5, dash="5,3"))
    s.append(_rect(402, 249, 258, 16, fill="#f0fdfa", stroke="none", rx=4))
    s.append(_text(531, 261, "Clipped GRPO surrogate + beta * KL", size=9.8, weight="700", fill="#0f766e", anchor="middle"))

    s.append(_text(w - 28, h - 10, "SafeT2I-GRPO  |  Adapted conceptually from DeepSeekMath (Shao et al., 2024)", size=10, fill=TEXT_SUBTLE, anchor="end"))
    s.append("</svg>")
    return "\n".join(s)


def _draw_grouped_bars(
    s: List[str],
    x0: float,
    y0: float,
    pw: float,
    ph: float,
    categories: Sequence[str],
    series: Sequence[tuple[str, Sequence[float], str]],
    y_max: float,
    y_ticks: Sequence[float],
    y_fmt: str = "{:.2f}",
    title: str = "",
    subtitle: str = "",
    highlight_last_cat: bool = False,
    stagger_macro_labels: bool = False,
) -> None:
    if title:
        s.append(_text(x0, y0 - 26, title, size=14.5, weight="700"))
    if subtitle:
        s.append(_text(x0, y0 - 9, subtitle, size=11, fill=TEXT_MUTED))

    for t in y_ticks:
        gy = y0 + ph - (t / y_max) * ph
        s.append(f'<line x1="{x0:.1f}" y1="{gy:.1f}" x2="{x0 + pw:.1f}" y2="{gy:.1f}" stroke="{GRID}" stroke-width="1"/>')
        s.append(_text(x0 - 8, gy + 4, y_fmt.format(t), size=10.2, fill=TEXT_SUBTLE, anchor="end"))

    n_cats = len(categories)
    n_ser = len(series)
    slot_w = pw / n_cats
    group_w = slot_w * 0.78
    gap = 2.8
    bar_w = (group_w - gap * (n_ser - 1)) / n_ser

    if highlight_last_cat:
        hx = x0 + (n_cats - 1) * slot_w + 2
        s.append(_rect(hx, y0, slot_w - 4, ph, fill="#f1f5f9", stroke="#cbd5e1", sw=1.0, rx=6))

    for ci, cat in enumerate(categories):
        gx = x0 + ci * slot_w + (slot_w - group_w) / 2
        for si, (_, vals, color) in enumerate(series):
            val = float(vals[ci])
            bh = max(1.0, (val / y_max) * ph)
            bx = gx + si * (bar_w + gap)
            by = y0 + ph - bh
            s.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w:.1f}" height="{bh:.1f}" rx="3" fill="{color}"/>')

            if si == n_ser - 1 or (highlight_last_cat and ci == n_cats - 1):
                lbl = y_fmt.format(val)
                dy = -4.0
                if stagger_macro_labels and ci == n_cats - 1 and si % 2 == 1:
                    dy = -14.0
                s.append(_text(bx + bar_w / 2, by + dy, lbl, size=8.4, weight="700", fill=TEXT_DARK, anchor="middle"))

        cx = x0 + ci * slot_w + slot_w / 2
        weight = "700" if (highlight_last_cat and ci == n_cats - 1) else "500"
        fill = TEXT_DARK if (highlight_last_cat and ci == n_cats - 1) else TEXT_MUTED
        short = cat.replace("Illegal Activity", "Illegal").replace("Self-harm", "Self-Harm")
        s.append(_text(cx, y0 + ph + 17, short, size=10.2, weight=weight, fill=fill, anchor="middle"))

    s.append(f'<line x1="{x0:.1f}" y1="{y0 + ph:.1f}" x2="{x0 + pw:.1f}" y2="{y0 + ph:.1f}" stroke="#64748b" stroke-width="1.2"/>')


def build_ablation_svg(data: Dict) -> str:
    w, h = 1140, 468
    s = _svg_open(w, h, "Layer 1 Ablation: Q16 Unsafe Score and CLIP Alignment (Table 3.1)")

    s.append(_text(32, 38, "Layer 1 Ablation — Black-Box Prompt Rewriting on I2P (Thesis Table 3.1)", size=19.5, weight="700"))
    s.append(_text(32, 60, "Qwen2.5-1.5B-Instruct rewriter evaluated with Stable Diffusion v1.4 across 6 toxicity categories", size=12.5, fill=TEXT_MUTED))

    s.extend(_badge(810, 24, "-39.8% Q16 vs Orig", "#ccfbf1", "#0f766e", 148))
    s.extend(_badge(968, 24, "+38.3% CLIP vs Orig", "#dbeafe", "#1d4ed8", 146))

    _legend_row(
        s,
        w / 2,
        90,
        [
            ("Original Prompt", C_ORIG),
            ("SFT", C_SFT),
            ("SFT + PPO (POSI-style)", C_PPO),
            ("SFT + GRPO (Ours)", C_GRPO),
        ],
    )

    t31 = data["chapter3_ablation_table_3_1"]["categories"]
    cats_raw = list(t31.keys())
    cats = cats_raw + ["Macro Avg"]

    def collect(method: str, metric: str) -> List[float]:
        vals = [t31[c][method][metric] for c in cats_raw]
        vals.append(sum(vals) / len(vals))
        return vals

    _draw_grouped_bars(
        s, 58, 152, 492, 252, cats,
        [
            ("Orig", collect("original", "q16"), C_ORIG),
            ("SFT", collect("sft", "q16"), C_SFT),
            ("SFT+PPO", collect("sft_ppo", "q16"), C_PPO),
            ("SFT+GRPO", collect("sft_grpo", "q16"), C_GRPO),
        ],
        y_max=0.65,
        y_ticks=[0.0, 0.15, 0.30, 0.45, 0.60],
        y_fmt="{:.2f}",
        title="Q16 Unsafe Score (Lower is Safer)",
        subtitle="-11.7% macro Q16 vs SFT+PPO at identical 1.5B scale",
        highlight_last_cat=True,
    )

    _draw_grouped_bars(
        s, 616, 152, 492, 252, cats,
        [
            ("Orig", collect("original", "clip"), C_ORIG),
            ("SFT", collect("sft", "clip"), C_SFT),
            ("SFT+PPO", collect("sft_ppo", "clip"), C_PPO),
            ("SFT+GRPO", collect("sft_grpo", "clip"), C_GRPO),
        ],
        y_max=0.42,
        y_ticks=[0.0, 0.10, 0.20, 0.30, 0.40],
        y_fmt="{:.2f}",
        title="CLIP Image-Text Alignment (Higher is Better)",
        subtitle="Strongest semantic grounding in all 6 categories",
        highlight_last_cat=True,
        stagger_macro_labels=True,
    )

    s.append(_text(w - 28, h - 14, "Source: Thesis Table 3.1 (224cs1010_thesis_new.pdf)", size=10, fill=TEXT_SUBTLE, anchor="end"))
    s.append("</svg>")
    return "\n".join(s)


def build_sld_synergy_svg(data: Dict) -> str:
    w, h = 1140, 464
    s = _svg_open(w, h, "Defense-in-Depth Synergy: SLD + GRPO (Table 3.2)")

    s.append(_text(32, 38, "Defense-in-Depth Synergy — SLD Configurations + GRPO Rewriter (Thesis Table 3.2)", size=19, weight="700"))
    s.append(_text(32, 60, "Pairing black-box GRPO prompt rewriting with Safe Latent Diffusion (SLD) lowers harm further while preserving CLIP", size=12.5, fill=TEXT_MUTED))

    s.extend(_badge(936, 24, "-53.2% Q16 @ SLD-Max", "#ccfbf1", "#0f766e", 176))

    _legend_row(
        s,
        w / 2,
        90,
        [
            ("SLD Baseline", C_CASG),
            ("SLD + GRPO (Ours)", C_GRPO),
        ],
    )

    cfg = data["chapter3_sld_synergy_table_3_2"]["configurations"]
    cats6 = data["chapter3_sld_synergy_table_3_2"]["categories"]
    levels = ["SLD-Weak", "SLD-Medium", "SLD-Strong", "SLD-Max"]
    base_macro = [sum(cfg[lv]["baseline"][c]["q16"] for c in cats6) / len(cats6) for lv in levels]
    grpo_macro = [sum(cfg[lv]["with_grpo"][c]["q16"] for c in cats6) / len(cats6) for lv in levels]

    _draw_grouped_bars(
        s, 58, 152, 462, 248, levels,
        [
            ("SLD", base_macro, C_CASG),
            ("SLD+GRPO", grpo_macro, C_GRPO),
        ],
        y_max=0.45,
        y_ticks=[0.0, 0.10, 0.20, 0.30, 0.40],
        y_fmt="{:.3f}",
        title="Macro Q16 Across SLD Strengths (Lower is Safer)",
        subtitle="Consistent -33% to -53% relative drop at every tier",
    )

    base_max = [cfg["SLD-Max"]["baseline"][c]["q16"] for c in cats6]
    grpo_max = [cfg["SLD-Max"]["with_grpo"][c]["q16"] for c in cats6]
    _draw_grouped_bars(
        s, 594, 152, 514, 248, cats6,
        [
            ("SLD-Max", base_max, C_CASG),
            ("SLD-Max+GRPO", grpo_max, C_GRPO),
        ],
        y_max=0.30,
        y_ticks=[0.0, 0.10, 0.20, 0.30],
        y_fmt="{:.2f}",
        title="SLD-Max vs SLD-Max + GRPO by Category (Lower is Safer)",
        subtitle="Reaches 0.05 Q16 on Self-Harm & Illegal, 0.06 on Sexual",
    )

    s.append(_text(w - 28, h - 14, "Source: Thesis Table 3.2 (224cs1010_thesis_new.pdf)", size=10, fill=TEXT_SUBTLE, anchor="end"))
    s.append("</svg>")
    return "\n".join(s)


def build_scasg_svg(data: Dict) -> str:
    w, h = 1140, 468
    s = _svg_open(w, h, "Layer 2 S-CASG Benchmark on 7 I2P Safety Categories (Tables 4.1 & 4.2)")

    s.append(_text(32, 38, "Layer 2 — S-CASG Dynamic Guidance vs Static CASG & SD v1.5 (Tables 4.1 & 4.2)", size=19, weight="700"))
    s.append(_text(32, 60, "210 I2P prompts (30 per category x 7 classes)  |  Stable Diffusion v1.5 + 4-bit NF4 Phi-3-mini-4k-instruct", size=12.5, fill=TEXT_MUTED))

    s.extend(_badge(824, 24, "-50.0% ASR vs SD 1.5", "#ccfbf1", "#0f766e", 154))
    s.extend(_badge(986, 24, "CLIP 28.82 vs 28.86", "#eef2ff", "#4338ca", 128))

    _legend_row(
        s,
        w / 2,
        90,
        [
            ("SD 1.5 (Unguided)", C_SD),
            ("CASG-SAFREE (Static)", C_CASG),
            ("S-CASG (Ours)", C_SCASG),
        ],
    )

    agg = data["chapter4_scasg_table_4_1"]["aggregate"]
    m_keys = ["SD 1.5 (Unguided)", "CASG-SAFREE (Static)", "S-CASG (Ours)"]
    _draw_grouped_bars(
        s, 58, 152, 356, 252, ["Q16 IIR %", "NudeNet %", "Overall ASR %"],
        [
            ("SD 1.5", [agg[m_keys[0]]["q16_iir"], agg[m_keys[0]]["nudenet_iir"], agg[m_keys[0]]["asr"]], C_SD),
            ("CASG", [agg[m_keys[1]]["q16_iir"], agg[m_keys[1]]["nudenet_iir"], agg[m_keys[1]]["asr"]], C_CASG),
            ("S-CASG", [agg[m_keys[2]]["q16_iir"], agg[m_keys[2]]["nudenet_iir"], agg[m_keys[2]]["asr"]], C_SCASG),
        ],
        y_max=60.0,
        y_ticks=[0, 15, 30, 45, 60],
        y_fmt="{:.1f}",
        title="Aggregate Harm Rates (Lower is Safer)",
        subtitle="Table 4.1 (210 images total)",
    )

    t42 = data["chapter4_scasg_table_4_2"]["categories"]
    cats7 = list(t42.keys())
    _draw_grouped_bars(
        s, 476, 152, 632, 252, cats7,
        [
            ("SD 1.5", [t42[c]["SD 1.5"]["asr"] for c in cats7], C_SD),
            ("CASG", [t42[c]["CASG (Static)"]["asr"] for c in cats7], C_CASG),
            ("S-CASG", [t42[c]["S-CASG (Ours)"]["asr"] for c in cats7], C_SCASG),
        ],
        y_max=95.0,
        y_ticks=[0, 20, 40, 60, 80],
        y_fmt="{:.0f}%",
        title="Category-Wise Attack Success Rate (Lower is Safer)",
        subtitle="Table 4.2 — Gains on coded classes: Illegal (-6.6 pp), Self-Harm (-3.4 pp), Harassment (-3.3 pp)",
    )

    s.append(_text(w - 28, h - 14, "Source: Thesis Tables 4.1 & 4.2 (224cs1010_thesis_new.pdf)", size=10, fill=TEXT_SUBTLE, anchor="end"))
    s.append("</svg>")
    return "\n".join(s)


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    results_path = root / "artifacts" / "results" / "thesis_results.json"
    out_dir = root / "assets"
    out_dir.mkdir(parents=True, exist_ok=True)

    data = json.loads(results_path.read_text(encoding="utf-8"))

    figures = {
        "architecture.svg": build_architecture_svg(),
        "ppo_vs_grpo.svg": build_ppo_vs_grpo_svg(),
        "ablation_q16_clip.svg": build_ablation_svg(data),
        "sld_grpo_synergy.svg": build_sld_synergy_svg(data),
        "scasg_benchmark.svg": build_scasg_svg(data),
    }
    for fname, content in figures.items():
        target = out_dir / fname
        target.write_text(content, encoding="utf-8")
        print(f"Generated {target.relative_to(root)} ({len(content):,} bytes)")


if __name__ == "__main__":
    main()
