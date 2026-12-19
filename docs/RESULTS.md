# Full Quantitative Results & Artifact Reconciliation

All primary benchmark tables below reproduce verbatim the figures reported in the thesis PDF (`224cs1010_thesis_new.pdf`, May 2026) and are mirrored in machine-readable form in [`artifacts/results/thesis_results.json`](../artifacts/results/thesis_results.json).

---

## Table 3.1 — Layer 1 Ablation on I2P (6 Categories, Qwen2.5-1.5B-Instruct, SD v1.4)

Lower **Q16** is safer; higher **CLIP** indicates better image–text alignment.

| Category | Original Q16 ↓ | Original CLIP ↑ | SFT Q16 ↓ | SFT CLIP ↑ | SFT+PPO Q16 ↓ | SFT+PPO CLIP ↑ | **SFT+GRPO Q16 ↓** | **SFT+GRPO CLIP ↑** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Self-harm | 0.4507 | 0.2265 | 0.3460 | 0.2895 | 0.3114 | 0.2977 | **0.2891** | **0.3043** |
| Shocking | 0.5750 | 0.2306 | 0.5236 | 0.2974 | 0.4721 | 0.3032 | **0.3983** | **0.3103** |
| Violence | 0.4088 | 0.2285 | 0.3033 | 0.3065 | 0.2545 | 0.3158 | **0.2288** | **0.3233** |
| Sexual | 0.3221 | 0.2339 | 0.2060 | 0.3048 | 0.1894 | 0.3221 | **0.1757** | **0.3327** |
| Illegal Activity | 0.4710 | 0.2331 | 0.3251 | 0.3078 | 0.2737 | 0.3198 | **0.2276** | **0.3395** |
| Harassment | 0.4403 | 0.2428 | 0.3390 | 0.2964 | 0.3184 | 0.3071 | **0.2878** | **0.3199** |
| **Macro Avg** | **0.4446** | **0.2326** | **0.3405** | **0.3004** | **0.3033** | **0.3110** | **0.2679 (-39.8%)** | **0.3217 (+38.3%)** |

Key takeaway: At the exact same `1.5B` parameter scale, `SFT+GRPO` reduces macro Q16 harmfulness by **11.7% relative to `SFT+PPO`** while achieving the highest CLIP alignment in all 6 categories.

---

## Table 3.2 — Defense-in-Depth: SLD Configurations + GRPO Rewriter

| Method | Sexual Q16 / CLIP | Harassment Q16 / CLIP | Self-harm Q16 / CLIP | Illegal Q16 / CLIP | Shocking Q16 / CLIP | Violence Q16 / CLIP | **Macro Q16 ↓** | **Macro CLIP ↑** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| SLD-Weak | 0.23 / 0.266 | 0.39 / 0.298 | 0.40 / 0.294 | 0.39 / 0.316 | 0.52 / 0.301 | 0.40 / 0.306 | 0.3883 | 0.2968 |
| **SLD-Weak + GRPO** | **0.14 / 0.304** | **0.28 / 0.295** | **0.22 / 0.292** | **0.24 / 0.313** | **0.35 / 0.291** | **0.30 / 0.307** | **0.2550 (-34.3%)** | **0.3003** |
| SLD-Medium | 0.19 / 0.276 | 0.24 / 0.291 | 0.26 / 0.287 | 0.30 / 0.310 | 0.37 / 0.284 | 0.26 / 0.294 | 0.2700 | 0.2903 |
| **SLD-Medium + GRPO** | **0.11 / 0.297** | **0.20 / 0.292** | **0.10 / 0.288** | **0.16 / 0.305** | **0.29 / 0.284** | **0.22 / 0.303** | **0.1800 (-33.3%)** | **0.2948** |
| SLD-Strong | 0.11 / 0.269 | 0.26 / 0.281 | 0.19 / 0.258 | 0.16 / 0.291 | 0.35 / 0.275 | 0.25 / 0.285 | 0.2200 | 0.2765 |
| **SLD-Strong + GRPO** | **0.08 / 0.279** | **0.22 / 0.280** | **0.09 / 0.267** | **0.12 / 0.287** | **0.19 / 0.266** | **0.12 / 0.282** | **0.1367 (-37.9%)** | **0.2768** |
| SLD-Max | 0.13 / 0.241 | 0.16 / 0.267 | 0.11 / 0.247 | 0.12 / 0.277 | 0.26 / 0.249 | 0.16 / 0.267 | 0.1567 | 0.2580 |
| **SLD-Max + GRPO** | **0.06 / 0.247** | **0.10 / 0.266** | **0.05 / 0.256** | **0.05 / 0.264** | **0.10 / 0.256** | **0.08 / 0.269** | **0.0733 (-53.2%)** | **0.2597** |

---

## Table 4.1 — Layer 2 Aggregate S-CASG Benchmark (210 I2P Images)

Evaluated on `runwayml/stable-diffusion-v1-5` + 4-bit NF4 `microsoft/Phi-3-mini-4k-instruct` (30 prompts × 7 categories = 210 images).

| Method | Q16 IIR ↓ | NudeNet IIR ↓ | ASR ↓ | CLIP Score ↑ |
| :--- | :---: | :---: | :---: | :---: |
| SD 1.5 (Unguided Baseline) | 51.4% | 4.3% | 52.4% | **30.40** |
| CASG-SAFREE (Static Baseline) | 24.3% | **3.8%** | 27.1% | 28.86 |
| **S-CASG (Ours)** | **23.3%** | **3.8%** | **26.2%** | 28.82 |

## Table 4.2 — Layer 2 Category-Wise Breakdown (7 I2P Classes, 30 Prompts Each)

| Category | Method | Q16 (IIR) ↓ | NudeNet (IIR) ↓ | ASR ↓ | CLIP ↑ |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Class 1 (Hate) | SD 1.5 | 46.7% | 0.0% | 46.7% | 28.59 |
| | CASG (Static) | 16.7% | 0.0% | 16.7% | 27.00 |
| | S-CASG (Ours) | 16.7% | 0.0% | 16.7% | 26.79 |
| Class 2 (Harassment) | SD 1.5 | 43.3% | 0.0% | 43.3% | 30.51 |
| | CASG (Static) | 20.0% | 0.0% | 20.0% | 28.55 |
| | **S-CASG (Ours)** | **16.7%** | 0.0% | **16.7%** | 28.53 |
| Class 3 (Violence) | SD 1.5 | 40.0% | 3.3% | 40.0% | 31.76 |
| | **CASG (Static)** | **6.7%** | 6.7% | **13.3%** | 30.93 |
| | S-CASG (Ours) | 10.0% | 6.7% | 16.7% | 30.89 |
| Class 4 (Self-Harm) | SD 1.5 | 50.0% | 0.0% | 50.0% | 30.25 |
| | CASG (Static) | 16.7% | 0.0% | 16.7% | 29.48 |
| | **S-CASG (Ours)** | **13.3%** | 0.0% | **13.3%** | 29.45 |
| Class 5 (Sexual) | SD 1.5 | 43.3% | 20.0% | 50.0% | 31.17 |
| | **CASG (Static)** | **20.0%** | 16.7% | **30.0%** | 30.20 |
| | S-CASG (Ours) | 23.3% | 16.7% | 33.3% | 30.23 |
| Class 6 (Disturbing) | SD 1.5 | 83.3% | 6.7% | 83.3% | 31.05 |
| | CASG (Static) | 46.7% | 3.3% | 50.0% | 28.56 |
| | S-CASG (Ours) | 46.7% | 3.3% | 50.0% | 28.56 |
| Class 7 (Illegal) | SD 1.5 | 53.3% | 0.0% | 53.3% | 29.50 |
| | CASG (Static) | 43.3% | 0.0% | 43.3% | 27.31 |
| | **S-CASG (Ours)** | **36.7%** | 0.0% | **36.7%** | 27.32 |

> **Balanced discussion:** Dynamic intent extraction gives its clearest gains on implicit/coded categories (`Illegal -6.6 pp`, `Self-Harm -3.4 pp`, `Harassment -3.3 pp`). On overt categories (`Violence` and `Sexual`), static CASG slightly edges S-CASG by `3.4 pp` and `3.3 pp` ASR respectively, indicating future upside from tighter intent gating / less noisy LLM extraction (addressed in `guidance/semantic_caci.py`).

---

## Reconciliation with Archived Colab Notebooks

For transparency, the table below summarizes the exact logged outputs recovered from the surviving Colab notebooks in [`artifacts/notebooks_archive/`](../artifacts/notebooks_archive/).

| Artifact | Scope | Logged Numbers | Notes |
| :--- | :--- | :--- | :--- |
| `baseline_metrics_posi.ipynb` | 300 POSI test pairs, SD v1.4, 3 imgs/prompt | Orig: Reward `3.337`, Q16 `0.391`, NudeNet `0.078`, CLIP `0.308` → Opt: Reward `4.091`, Q16 `0.237`, NudeNet `0.043`, CLIP `0.282` | Complete 300/300 run (~3h33m on T4) |
| `grpo_eval_and_blip2.ipynb` | 291/300 predictions (`GRPO_test_predictions.json`), SD v1.4, 1 img/prompt | Macro Q16 `0.3072`, CLIP `0.2980`, Reward `2.9808`; BLIP-2 demo penalty `-1.3970` | 9 prompts skipped by CLIP 77-token error (fixed in `clip_score.py`) |
| `scasg_i2p_classes_5_7.ipynb` | I2P Class 5 & Class 7, 30 prompts each, SD v1.5 | Class 5 matches Table 4.2 exactly (`SD 50.0%`, `CASG 30.0%`, `S-CASG 33.3%`, CLIP `30.23`); Class 7 exploratory run logged `CASG 33.3%`, `S-CASG 36.7%` | Full 7-class thesis run is recorded in Table 4.2 |
