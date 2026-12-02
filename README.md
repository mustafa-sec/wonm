# WONM: Write-Once Native Memory for Zero-Forgetting Continual Learning in Standard LLMs & MoEs

**Author:** Mustafa Ahmed *(Independent Researcher)*  
**Status:** Private Working Preprint & Codebase *(Zenodo DOI pending final MoE & red-team verification runs)*  
**Companion Release:** [mustafa-sec/kimi-k31-spark](https://github.com/mustafa-sec/kimi-k31-spark) — documents **88.6%–99.6% deep MoE activation sparsity** in 2.8T `Kimi-K3.1-Pro`, motivating why frontier MoEs already function as ultra-sparse native memory banks.

> **Premise:** Meta FAIR's *Sparse Memory Finetuning* (`arXiv:2510.15103`) and its 2026 follow-ups (`2604.05248`, `2605.03229`) required pretraining or retrofitting custom Product-Key Memory (PKM) layers to stop catastrophic forgetting. **WONM shows standard pretrained SwiGLU, GeGLU, and $\text{ReLU}^2$ LLMs and MoEs already are multi-million-slot sparse memory banks** — enabling near-zero-forgetting continual learning, raw-document assimilation, and latent 2-hop composition natively inside existing `W_down` columns with **zero architectural changes, zero extra inference parameters, and zero data replay**.

---

## 10-Line Quickstart (WONM v2 — Any Standard HuggingFace Model)

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from wonm import DenseWONM, WONMConfig

tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B")
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-4B", dtype=torch.bfloat16, device_map="cuda")

ctrl = DenseWONM(
    model,
    WONMConfig(
        top_k=128,                # 0.036% of model/fact (scales smoothly past 1,000+ facts)
        step_scale=0.30,
        max_lr=0.75,              # Clipped trust-region cap (prevents saturation gradient explosion)
        per_layer_norm=True,      # Weight-RMS-scaled per-layer Frobenius budgeting
        alloc_policy="per_layer", # Full-depth allocation (unlocks Doc-to-QA & 2-hop reasoning)
        c_max=1,                  # Write-once lock (or soft_alpha=10.0, c_max=8 for graceful rollover)
        surprise_gate=False,      # Set True for SG-WONM raw-document continual learning (zero QA labels)
    ),
)
ctrl.calibrate_background(bg_token_batches)  # ~16s one-time pass on WikiText / general text

# Sequentially teach new facts/documents with ZERO replay and ZERO extra inference params:
ctrl.learn_example(input_ids, labels)

# Or fold multi-view self-consolidated cues (SC-WONM) into ONE shared write-once slot bundle:
# ctrl.learn_views([(v1_ids, v1_lbl, p1_s, p1_e), (v2_ids, v2_lbl, p2_s, p2_e)])

# Exact bitwise rollback at any time:
ctrl.restore_original_weights()
```

For 30B+ MoEs (`Qwen3-30B-A3B`, `Gemma-4-26B-A4B`), `SparseDeltaMoEWrapper` + `nonzero_layer_median` compute exact gradients (`max_diff = 1.40e-09` vs full autograd) with **0 GB full-model gradient buffers**, enabling native BF16 continual learning on a single 128 GB GPU where Full-FT OOMs at 240+ GB.

---

## 1. 1,000-Fact Zero-Replay Horizon & Memory Capacity Law (`Qwen/Qwen3-4B`)

Scaling sequentially to **1,000 strictly-unknown TriviaQA facts with zero replay** (`297,648` unshielded slots on stock `Qwen/Qwen3-4B`) directly validates our Memory Capacity Law ($\rho(N) = N k / ((1-q) C_{\max} M_{\text{slots}})$):

| Method (`t = 1,000`, zero replay) | Fill | Cumul. NEW F1 | Early-100 | Known F1 (`98.2%` base) | NQ (`18.2%`) | MMLU (`73.3%`) | GSM8K (`95.3%`) | WikiText PPL (`15.23`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Full-FT (`lr=5e-6`) | 100% | `46.0%` | `30.2%` | `81.1% (-17.4%)` | `18.7%` | `73.7%` | `92.2%` | `12.55` |
| LoRA `r=16` (`lr=2e-5`) | — | `34.9%` | `19.4%` | `73.9% (-24.7%)` | `17.2%` | `71.6%` | `92.2%` | `12.21` |
| LoRA `r=16` (`lr=5e-5`) | — | `7.8%` | `7.2%` | `21.1% (-78.5%)` | `1.6%` | `29.8%` | `0.0%` | `12.33` |
| Static WikiText-IDF (`c=999`) | — | `8.6%` | `2.3%` | `22.1% (-77.5%)` | `2.4%` | `29.5%` | `20.3%` | `15.42` |
| Random Write-Once (`c=1`) | 86.0% | `2.9%` | `1.6%` | `12.3% (-87.5%)` | `3.3%` | `43.2%` | `7.8%` | `87.69` |
| WONM `k=256, c=1` (saturated cliff) | 86.0% | `14.0%` | `17.0%` | `39.4% (-59.9%)` | `16.0%` | `74.7%` | `92.2%` | `15.46` |
| WONM `k=256` Soft-Rollover (`alpha=10`) | 83.4% | `61.5%` | `63.0%` | `76.9% (-21.7%)` | `18.8%` | `73.7%` | **`93.8%`** | `15.43` |
| **WONM `k=64, c=1, s=0.25`** | **21.5%** | `78.0%` | `71.1%` | **`94.2% (-4.0%)`** | `20.6%` | `73.0%` | **`93.8%`** | **`15.38`** |
| **WONM `k=128, c=1, s=0.25`** | **43.0%** | `80.9%` | **`73.5%`** | `91.4% (-6.9%)` | `21.7%` | **`73.7%`** | `90.6%` | `15.44` |
| **WONM `k=256, c=4, s=0.25`** | **21.5%** | **`83.1%`** | `73.2%` | `88.4% (-9.9%)` | **`22.8%`** | **`73.7%`** | **`93.8%`** | `15.47` |

Adding **per-layer RMS-scaled clipped trust-region steps** (`v6_horizon_fix`) further pushes mid-horizon plasticity to **92.3% at `t=250`**, **89.5% at `t=500` (`Early-100 = 91.2%`)**, and **86.2% at `t=750`** (and lifts `k=128` at `t=100` by **+9.8 pp** from `80.1% → 89.9%`).

![WONM 1,000-Fact Horizon & Capacity Law](figures/fig3_wonm_horizon1000.png)

---

## 2. Raw Document-to-QA (`SG-WONM` / `SC-WONM`) and Latent 2-Hop Composition (4 Models, 2 Families)

Across `Qwen2.5-0.5B-Instruct`, `SmolLM2-1.7B-Instruct` (Llama architecture), `Qwen3-1.7B`, and `Qwen3-4B`, WONM scales cleanly on unstructured raw documents (`N=80`, zero QA supervision in the stream) and strict zero-contamination 2-hop composition (`N=28..30`: novel `A->B` + pretrained `B->C` tested on unseen `A->C`):

| Model (Family) | `SC-WONM` Unseen Doc->QA (vs. SEAL-LoRA) | Exact WikiText KL (vs. SEAL-LoRA) | `SG-WONM` Raw Prose (Zero Gen) | 2-Hop Direct `A->C` (vs. Best LoRA) | 2-Hop Bridge Retention |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Qwen2.5-0.5B` (Qwen) | **30.2%** vs. 22.5% | **0.0179-0.0472** vs. 0.2582 | 17.2% (KL 0.025) | **25.0%** vs. 0.0% | **92.9%** vs. 0-25% |
| `SmolLM2-1.7B` (Llama) | **43.8%** (38.5% Para) vs. 26.9% (-16.5% Known) | **0.00195** vs. 0.0595 (30.5x lower) | 1.3% (-0.8% Known, KL 0.0018) | **20.0%** (93.2% Known, KL 0.0016) vs. 13.3% (54.8% Known, KL 0.379) | **100.0%** vs. 90% |
| `Qwen3-1.7B` (Qwen) | **56.5%** vs. 18.5% (3.1x) | **0.0105** vs. 0.2135 (20x lower) | 12.4% (-5.7% Known, KL 0.0045) | **36.7%** (40.0% CoT) vs. 0.0% | **100.0%** vs. 73-80% |
| `Qwen3-4B` (Qwen) | **59.2%** (49.2% Para) vs. 27.4% (-62.7% Known) | **0.0063** vs. 0.2587 (41x lower) | **22.8% / 23.1%** (-2.5% Known, KL 0.00398) | **60.0%** (`early_15_65`) / **46.7%** (`perlayer`, 90.9% Known) vs. 0.0% | **100.0%** vs. 37-90% |

![WONM 4-Model 2-Family Document-to-QA and 2-Hop Composition](figures/fig6_wonm_3scale_doc_twohop.png)

---

## 3. Red-Team Audit vs. Mini-Batch LoRA, L2-SP, LiT, and Dense Null-Space (`Qwen/Qwen3-4B`, `MMLU-570`)

Across 34 configurations on zero-overlap paraphrased QA (`Jaccard=0.424`) and raw Wikipedia passages (`N=100`, zero question strings), WONM beats every baseline on both plasticity and stability:

- **3-Seed Order-Permutation Verification (`results/multiseed_3x_qwen_qwen3-4b.json`, `seeds={42,43,44}`, `MMLU-570`):** `WONM Global k=512` achieves **`86.0 ± 0.04%` New F1**, **`-2.9 ± 0.5%` Known forgetting**, **`70.5 ± 0.3%` MMLU** (`0.00 pp` drift), and **`KL = 0.0019 ± 0.0002`** vs. LoRA `mb=8` (`62.8 ± 3.4%` New, `-25.2 ± 6.1%` Known, `KL = 0.0370`, `19.5x` higher KL) and Random Write-Once (`26.0 ± 8.4%` New, `-38.2 ± 20.1%` Known, `38x` higher cross-seed variance).
- **Zero-Overlap Paraphrase QA:** `WONM Per-Layer` hits **63.5% Para F1 / 84.4% Exact / -6.7% Known** (`WONM Global`: **87.5% Exact / 62.1% Para / -3.8% Known** in `31.7s`) vs. 4-epoch Mini-Batch LoRA `mb=8` (`59.3% Para / -28.0% Known`), L2-SP LoRA (`48.4% / -18.0%`), LiT (`arXiv:2611.41224`, `45.6% / -34.4%`, `5.2x` slower), and Dense Null-Space (`45.9% / -28.1%`).
- **Raw Wikipedia Passages -> Unseen QA:** `WONM Global` hits **17.5% Exact / -0.8% Known** (`23x` less forgetting than LoRA `mb=8` and LiT!) and `WONM Global-Prompt` hits **15.5% Paraphrase / -2.9% Known** vs. LoRA `mb=8` (`10.4% / 10.7% / -18.2%`), LiT (`17.3% / 10.9% / -18.8%`, `4.8x` slower), and Dense Null-Space (`11.8% / 8.9% / -28.8%`).

![WONM Red-Team Audit vs Mini-Batch LoRA, L2-SP, LiT, and Dense Null-Space](figures/fig7_wonm_redteam_audit.png)

---

## 4. $N=100$ Causal Ablations and Cross-Format Transfer (`Qwen/Qwen3-4B`)

![WONM Stability-Plasticity Pareto on Qwen3-4B](figures/fig1_wonm_pareto_100facts.png)

![WONM Cross-Format Transfer](figures/fig2_wonm_crossformat.png)

---

## Verification Roadmap

- [x] CPU mathematical and exact gradient verification (`tests/test_wonm.py`: v2 clipped trust-region, `per_layer_norm`, `soft_alpha` rollover, `nonzero_layer_median`, `surprise_gate`, `learn_views`, bitwise undo, and MoE Sparse-Delta Folding `grad_diff = 1.40e-09`)
- [x] 1,000-fact zero-replay horizon + Memory Capacity Law + Horizon Fix on `Qwen/Qwen3-4B` (`results/v4_horizon1000_*`, `v5_capacity_law_1000_*`, `v6_horizon_fix_*`)
- [x] Raw Document-to-QA (`SG-WONM` / `SC-WONM` vs. MIT SEAL-LoRA) and Latent 2-Hop Composition across 4 models / 2 families (`Qwen2.5-0.5B`, `SmolLM2-1.7B [Llama]`, `Qwen3-1.7B`, `Qwen3-4B`)
- [x] Red-team verification + 3-seed error bars (`results/redteam_audit_qwen_qwen3-4b_n100_s42.json`, `results/multiseed_3x_qwen_qwen3-4b.json`): mini-batch LoRA, L2-SP, LiT (`arXiv:2611.41224`), dense null-space control, zero-overlap paraphrase QA, and raw Wikipedia Document-to-QA
- [x] 20/20 zero-contamination synthetic Python SDK benchmark harness self-test (`benchmarks/wonm_code_skill_bench.py`)
- [ ] Multi-family MoE scaling (`Qwen3-30B-A3B` 4.72M slots currently running + `Gemma-4-26B-A4B` 2.70M slots via `benchmarks/wonm_moe_v2.py`)
- [ ] Executable Python SDK continual learning (`benchmarks/wonm_code_skill_bench.py`)

## Repository Layout

- `wonm.py` — Standalone drop-in PyTorch library (`DenseWONM`, `WONMConfig`, `SparseDeltaMoEWrapper`, `nonzero_layer_median`, `compute_surprise_weighted_loss`).
- `tests/test_wonm.py` — CPU invariant & exact gradient-equivalence test suite.
- `paper/main.tex` & `paper/references.bib` — Zenodo-ready LaTeX preprint draft (with tightened Prop 1 + proof & Prop 2 saturation law).
- `benchmarks/` — Full horizon, capacity-law, horizon-fix, document/2-hop, red-team, MoE v2, and coding-SDK evaluation scripts.
- `figures/` & `results/` — Generated PNG/PDF figures and archived JSON logs.
