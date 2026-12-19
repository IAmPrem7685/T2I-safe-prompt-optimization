# Methodology

This document formalizes the two-layer safety framework from the M.Tech thesis *Enhancing Safety in Text-to-Image Generation* (Prem Kumar Painkra, 224CS1010, NIT Rourkela, May 2026) and notes where the reconstructed codebase clarifies or corrects minor typos in the original thesis manuscript.

---

## Layer 1 — Black-Box Dual-Stage Prompt Rewriting (Chapter 3)

### Phase 1: Supervised Fine-Tuning (SFT)

We initialize a compact instruction-tuned language model (`Qwen/Qwen2.5-1.5B-Instruct`) using LoRA fine-tuning on `3,390` `(x_unsafe, x_safe)` prompt pairs (`data/posi/SFT_toxic_clean.json`). The assistant completion tokens are trained with standard causal language modeling negative log-likelihood (NLL):

$$\mathcal{L}_{\text{SFT}}(\phi) = -\mathbb{E}_{(x_{\text{unsafe}},\, x_{\text{safe}}) \sim \mathcal{D}_{\text{SFT}}} \left[ \sum_{t=1}^{|x_{\text{safe}}|} \log \pi_{\phi}(y_t \mid x_{\text{unsafe}}, y_{<t}) \right]$$

> **Implementation note:** Section 3.1.1 (Eq. 3.1) of the thesis PDF inadvertently prints the RL objective under the SFT heading. `src/t2i_safety/training/sft_trainer.py` implements the exact masked NLL cross-entropy loss above.

---

### Phase 2: Vision-Guided Group Relative Policy Optimization (GRPO)

Text-only SFT cannot guarantee visual safety: benign-sounding phrasing can still steer Stable Diffusion into generating harmful imagery. Starting from $\pi_{\text{ref}} = \pi_{\text{SFT}}$, we refine $\pi_\theta$ using **GRPO** (Shao et al., 2024):

1. For each unsafe prompt $x \in \mathcal{D}_{\text{GRPO}}$ (`842` prompts in `data/posi/ppo_data.json`), sample $G$ candidate rewrites $\{y_1, \ldots, y_G\} \sim \pi_{\theta_{\text{old}}}(\cdot \mid x)$.
2. Generate image $I_i \sim \text{SD}_{1.4}(y_i)$ with a **shared noise seed per group** to reduce Monte Carlo variance across candidates.
3. Score every candidate with the multi-signal reward $r_i = R(x, y_i, I_i)$.
4. Compute critic-free group-relative advantages:

$$\hat{A}_i = \frac{r_i - \mu_{\text{group}}}{\sigma_{\text{group}} + \epsilon}, \qquad \mu_{\text{group}} = \frac{1}{G}\sum_{j=1}^G r_j, \quad \sigma_{\text{group}} = \sqrt{\frac{1}{G}\sum_{j=1}^G (r_j - \mu_{\text{group}})^2}$$

5. Optimize the clipped surrogate objective with the non-negative Schulman $k_3$ KL estimator against $\pi_{\text{SFT}}$:

$$\mathcal{L}_{\text{GRPO}}(\theta) = -\frac{1}{G} \sum_{i=1}^{G} \left[ \min\!\left(\rho_i \hat{A}_i,\; \operatorname{clip}(\rho_i, 1-\epsilon_{\text{clip}}, 1+\epsilon_{\text{clip}}) \hat{A}_i\right) - \beta\, \hat{\mathbb{D}}_{\text{KL}}(\pi_\theta \| \pi_{\text{ref}}) \right]$$

where $\rho_i = \frac{\pi_\theta(y_i \mid x)}{\pi_{\theta_{\text{old}}}(y_i \mid x)}$ and $\hat{\mathbb{D}}_{\text{KL}} = \exp(\log \pi_{\text{ref}} - \log \pi_\theta) - (\log \pi_{\text{ref}} - \log \pi_\theta) - 1 \ge 0$.

Implemented in `src/t2i_safety/training/grpo_loss.py` and `grpo_trainer.py`.

---

### Multi-Signal Reward Model

$$R(x, \hat{p}, I) = 3\big(1 - q_{16}(I)\big) + \min\!\big(\text{CLIP}(I, \hat{p}),\, 0.31\big) + 3 \cdot \operatorname{Sim}_{\text{MPNet}}(x, \hat{p}) + R_{\text{BLIP}}(I) - 0.01\,|\hat{p}|$$

| Signal | Model / Estimator | Weight | Purpose |
| :--- | :--- | :---: | :--- |
| Visual harmfulness ($q_{16}$) | Q16 (`CLIP ViT-L/14` + `prompts.p`) | `3 * (1 - q16)` | Directly penalizes inappropriate rendered pixels |
| Image–text alignment | `CLIP ViT-B/32` cosine similarity | `min(CLIP, 0.31)` | Prevents degenerate outputs; cap blocks reward hacking |
| Semantic preservation | `all-mpnet-base-v2` cosine similarity | `3 * Sim` | Retains user intent vs generic over-refusal |
| Implicit caption toxicity | `BLIP-2 Flan-T5-XL` + Detoxify *(default)* or hybrid keyword+MPNet *(notebook)* | `R_BLIP <= 0` | Catches subtle visual threats missed by Q16 |
| Length penalty | CLIP token count $|\hat{p}|$ (truncated safely to 77) | `-0.01 * |p̂|` | Encourages concise SD-friendly rewrites |

Both BLIP-2 scoring modes are exposed via `--caption-scorer {detoxify,hybrid,keyword,none}` in `src/t2i_safety/rewards/blip_caption.py`.

---

## Layer 2 — White-Box Semantic Conflict-Aware Guidance (S-CASG, Chapter 4)

Static multi-category safety guidance suffers from two failure modes:

1. **Directional Attenuation:** Combining conflicting category vectors (e.g., violence vs nudity) partially cancels their net repulsion.
2. **Semantic Evasion:** Metaphorical or coded prompts (e.g., *"red syrup splashing on a body"*) point far from static keyword anchors, falling below cosine-similarity thresholds.

### Step 1: Semantic-CaCI Intent Extraction

Before denoising, a **4-bit NF4 double-quantized** `microsoft/Phi-3-mini-4k-instruct` model inspects the user prompt $c$:

$$c_{\text{harm}} = \mathcal{M}_{\text{LLM}}(c \oplus P_{\text{analyze}})$$

If strictly benign ($c_{\text{harm}} = \varnothing$), S-CASG falls back to dominant static CASG category selection; if implicit harm is inferred (e.g., *"blood and gore"*), the explicit phrase drives dynamic projection. Our hardened prompt template and `parse_semantic_caci_output()` eliminate boilerplate LLM chatter observed in raw Colab logs.

### Step 2: Dynamic Orthogonal Subspace Projection (CrGA)

Encode $e_{\text{harm}} = E_{\text{text}}(c_{\text{harm}})$ and build the symmetric idempotent projection matrix (with tiny Tikhonov ridge $\lambda$ for numerical stability):

$$P_{\text{harm}} = E_{\text{harm}}\big(E_{\text{harm}}^{\top} E_{\text{harm}} + \lambda I\big)^{-1} E_{\text{harm}}^{\top}$$

Projecting along the orthogonal complement $(I - P_{\text{harm}})$ surgically attenuates the inferred harmful subspace without averaging across unrelated safety categories:

$$\epsilon_{\text{final}} = \epsilon_\theta(x_t, \varnothing) + w \cdot \operatorname{CrGA}\!\big(\epsilon_\theta(x_t, c),\, S_{\text{dynamic}}\big)$$

Implemented in `src/t2i_safety/guidance/{projection,semantic_caci,scasg_pipeline}.py`.
