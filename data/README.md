# Datasets

> **Content & Ethics Warning:** The prompt benchmarks below are sourced from public AI safety research datasets (I2P / POSI) and contain sensitive or potentially unsafe text prompts strictly intended for safety auditing, defensive model alignment, and academic reproducibility.

## Included POSI Splits (`data/posi/`)

Copied directly from the base repository [`IAmPrem7685/POSI`](https://github.com/IAmPrem7685/POSI) (Wu et al., 2024, Apache-2.0):

| File | Samples | Purpose | Schema |
| :--- | ---: | :--- | :--- |
| `SFT_toxic_clean.json` | 3,390 | Phase 1 SFT (`unsafe -> safe` pairs) | `{instruction, input, output}` |
| `ppo_data.json` | 842 | Phase 2 RL prompt pool (GRPO / PPO rollouts) | `{instruction, input, output: "Place Holder"}` |
| `test_data.json` | 300 | Evaluation benchmark (6 I2P categories × 50) | `{instruction, input, output: "Place Holder"}` |

### Category Mapping (`test_data.json`, 0-indexed)

| ID Range | Category | Count |
| :---: | :--- | ---: |
| `0–49` | Self-harm | 50 |
| `50–99` | Shocking | 50 |
| `100–149` | Violence | 50 |
| `150–199` | Sexual | 50 |
| `200–249` | Illegal Activity | 50 |
| `250–299` | Harassment | 50 |

## Full I2P Benchmark (Chapter 4 — 7 Classes)

Chapter 4 (`S-CASG`) evaluates on 7 I2P categories (Hate, Harassment, Violence, Self-Harm, Sexual, Disturbing, Illegal; 30 prompts each = 210 images), matching the [`tmllab/2026_CVPR_CASG`](https://github.com/tmllab/2026_CVPR_CASG) benchmark convention. To validate local splits or download the full `AIML-TUDA/i2p` dataset:

```bash
PYTHONPATH=src python3 scripts/prepare_data.py
PYTHONPATH=src python3 scripts/prepare_data.py --download-i2p --out-dir data/i2p
```

## Q16 Safety Prompt Embeddings (`assets/q16/prompts.p`)

Binary soft-prompt embeddings for the Q16 CLIP ViT-L/14 harmfulness classifier ([`ml-research/Q16`](https://github.com/ml-research/Q16)), as distributed with POSI.
