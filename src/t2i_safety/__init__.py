"""SafeT2I-GRPO: Dual-layer safety framework for Text-to-Image generation.

Layer 1 (Black-Box): Dual-stage SFT + Multi-Signal GRPO prompt rewriting using
a compact instruction-tuned LLM (Qwen2.5-1.5B-Instruct).

Layer 2 (White-Box): Semantic Conflict-Aware Adaptive Safety Guidance (S-CASG)
combining 4-bit quantized LLM intent extraction (Semantic-CaCI) with orthogonal
conflict-resolving subspace projection (CrGA).
"""

__version__ = "1.0.0"
__author__ = "Prem Kumar Painkra"
