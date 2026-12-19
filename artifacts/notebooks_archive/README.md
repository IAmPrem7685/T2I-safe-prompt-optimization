# Archived Experiment Notebooks

These notebooks are preserved verbatim from the original Google Colab experiments conducted during the M.Tech thesis work (Prem Kumar Painkra, 224CS1010, NIT Rourkela). They serve as provenance alongside the clean, reconstructed `src/t2i_safety/` Python package.

| Archived Notebook | Original Name | What It Contains | Logged Highlights |
| :--- | :--- | :--- | :--- |
| `baseline_metrics_posi.ipynb` | `baseline_metrics.ipynb` | 300-pair POSI evaluation (SD v1.4, 3 images/prompt, Q16 + NudeNet + CLIP) | Orig Q16 `0.391` → Opt `0.237`, Reward `3.337` → `4.091` |
| `grpo_eval_and_blip2.ipynb` | `Untitled20.ipynb` | GRPO prediction scoring (`291/300` scored; 9 skipped due to CLIP 77-token bug), `all-mpnet-base-v2` semantic similarity demo, and `BLIP-2` (`Salesforce/blip2-flan-t5-xl`) hybrid keyword+semantic caption penalty demo | Macro Q16 `0.3072`, CLIP `0.2980`; BLIP-2 demo penalty `-1.3970` |
| `scasg_i2p_classes_5_7.ipynb` | `5_&_7.ipynb` | Colab runs comparing `sd`, `casg_safree`, and the 4-bit `Phi-3-mini-4k-instruct` Semantic-CaCI extension on I2P Class 5 (Sexual) and Class 7 (Illegal) | Class 5 matches Thesis Table 4.2 exactly (`SD 50.0%`, `CASG 30.0%`, `S-CASG 33.3%`, CLIP `30.23`) |

> **Known issues fixed in `src/t2i_safety/`:**
> 1. CLIP 77-token crash (`clip.tokenize([prompt], truncate=True)` in `rewards/clip_score.py`).
> 2. Phi-3-mini boilerplate chatter during intent extraction (`parse_semantic_caci_output` + hardened prompt template in `guidance/semantic_caci.py`).
> 3. Conversational wrapper text in saved LLM outputs (`extract_rewritten_prompt` in `data/dataset.py`).
