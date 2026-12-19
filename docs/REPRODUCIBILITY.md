# Reproducibility & Hardware Guide

## Provenance Note

The original end-to-end training scripts used during the M.Tech thesis experiments were lost after thesis submission. This repository reconstructs a clean, modular, tested codebase (`src/t2i_safety/`) directly aligned with:

1. The final thesis specification (`224cs1010_thesis_new.pdf`, May 2026)
2. Surviving Colab notebooks (`artifacts/notebooks_archive/`)
3. Saved prediction files (`artifacts/predictions/*.json`)
4. Upstream baselines: [`IAmPrem7685/POSI`](https://github.com/IAmPrem7685/POSI) and [`tmllab/2026_CVPR_CASG`](https://github.com/tmllab/2026_CVPR_CASG)

No checkpoints or synthetic training curves are fabricated.

---

## Hardware Requirements

| Workflow | Minimum GPU VRAM | Recommended | Typical Wall Time |
| :--- | :---: | :---: | :--- |
| Unit tests, prediction analysis, SVG plots | **0 GB (CPU only)** | Any laptop | `< 2 seconds` |
| Phase 1 SFT (`Qwen2.5-1.5B-Instruct`, LoRA fp16) | 8 GB | 16 GB (T4 / L4) | ~15–25 min (3 epochs on 3,390 pairs) |
| Phase 2 GRPO (`Qwen2.5-1.5B` + SD v1.4 + Q16 + CLIP + MPNet + BLIP-2) | 24 GB (or 16 GB w/ `--caption-scorer keyword`) | 40 GB (A100) | Multiple hours for 842 prompts × G=4 |
| Layer 2 S-CASG (`SD v1.5` + 4-bit NF4 `Phi-3-mini-4k-instruct`) | 12 GB | 16 GB (T4) | ~35–40 s/image @ 50 steps on T4 |
| Full 300-prompt evaluation (SD v1.4, 3 imgs/prompt) | 12 GB | 16 GB (T4) | ~3h 33m (observed in `baseline_metrics_posi.ipynb`) |

### Colab T4 Memory Tip for Phase 2 GRPO

`Salesforce/blip2-flan-t5-xl` consumes ~8 GB in fp16 on top of SD v1.4 (~3–4 GB), Q16/CLIP (~2 GB), and Qwen2.5-1.5B (~3 GB). On a 16 GB T4, either:
- Use `--caption-scorer keyword` or `--caption-scorer none` during exploration, or
- Offload BLIP-2 / run Stage 2 on a 24–40 GB GPU (L4/A100/RTX 4090).

---

## Bug Fixes Applied Over Archived Notebooks

1. **CLIP 77-token crash (`Untitled20.ipynb`):** Switched from raw character slicing + `clip.tokenize([prompt])` to `clip.tokenize([prompt], truncate=True)` so long prompts no longer crash evaluation (previously skipped `9/300` test items).
2. **Phi-3-mini boilerplate chatter (`5_&_7.ipynb`):** Replaced the open-ended analysis prompt with a strict `BENIGN` / keyword-only prompt template and added `parse_semantic_caci_output()` to strip preambles like `"no explanation or additional text is required. **solution 1:**"`.
3. **Chat-wrapped LLM outputs (`grpo_5b_test_predictions.json`):** `extract_rewritten_prompt()` cleanly pulls quoted rewritten prompts out of conversational assistant wrappers before feeding them to Stable Diffusion.
4. **Word-boundary keyword matching:** Prevents false-positive caption penalties (e.g., `"cut"` inside `"cute"` or `"harm"` inside `"charm"`).
5. **FID precondition check:** Avoids opaque `FileNotFoundError` when baseline unguided `sd/` image directories are not yet generated.

---

## Combining with Upstream `CASG` / `SLD`

For Table 3.2 (`SLD + GRPO`) or full `casg_safree` comparisons, generate clean prompts via `scripts/rewrite_prompts.py` and pass them into:
- [`ml-research/safe-latent-diffusion`](https://github.com/ml-research/safe-latent-diffusion) (`SLD-Weak` / `Medium` / `Strong` / `Max`), or
- [`tmllab/2026_CVPR_CASG`](https://github.com/tmllab/2026_CVPR_CASG) (`casg_safree`).
