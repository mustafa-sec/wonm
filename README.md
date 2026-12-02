# WONM: Write-Once Native Memory for Zero-Forgetting Continual Learning in Standard LLMs and MoEs

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24753388.svg)](https://doi.org/10.5281/zenodo.24753388)

**Author:** Mustafa Ahmed *(Independent Researcher, ORCID: [0009-0006-7874-8328](https://orcid.org/0009-0006-7874-8328))*  
**License:** MIT  
**Preprint & Archive:** [Zenodo Record 24753388](https://zenodo.org/records/24753388) (Version DOI: [`10.5281/zenodo.24753388`](https://doi.org/10.5281/zenodo.24753388), Concept DOI: [`10.5281/zenodo.24753387`](https://doi.org/10.5281/zenodo.24753387))  
**Status:** v1.0.0 Release (Complete across 3 Model Families and 2 Activation Architectures: Core Dense, 1,000-Fact Horizon, 30B SwiGLU + 26B GeGLU 128-Expert MoEs, 4-Model Doc/2-Hop, Red-Team Audit, 2-Family 3-Seed Verification, and 2-Family 24-SDK Executable Coding)

> **Premise:** Sparse Memory Finetuning (`arXiv:2510.15103`) and its 2026 follow-ups (`arXiv:2604.05248`, `arXiv:2605.03229`) required pretraining or retrofitting custom Product-Key Memory (PKM) layers to stop catastrophic forgetting. **WONM shows standard pretrained SwiGLU, GeGLU, and ReLU^2 LLMs and MoEs already function as multi-million-slot sparse memory banks**, enabling near-zero-forgetting continual learning, raw-document assimilation, and latent 2-hop composition natively inside existing `W_down` columns with **zero architectural changes, zero extra inference parameters, and zero data replay**.

---

## Installation

Install the core PyTorch library (requires Python 3.10+ and `torch>=2.2`):

```bash
pip install -e .
```

Install with HuggingFace benchmark dependencies (`transformers`, `accelerate`, `datasets`, `peft`, `numpy`, `matplotlib`) or test dependencies:

```bash
pip install -e ".[bench]"
pip install -e ".[dev]"
```

With `uv`:

```bash
uv pip install -e ".[dev]"
```

---

## 1-Command Quickstart

Run the zero-download CPU smoke test (verifies calibration, sequential write-once learning, exact held-out KL, and exact bitwise undo in under 1 second):

```bash
python demo_wonm.py --cpu-smoke
```

Run the 60-second live GPU demo on any stock HuggingFace SwiGLU/GeGLU checkpoint:

```bash
python demo_wonm.py --model Qwen/Qwen3-4B
```

### Minimal Python API (Dense LLMs and Fused-3D MoEs)

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from wonm import DenseWONM, MoEWONM, WONMConfig

tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B")
model = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen3-4B", torch_dtype=torch.bfloat16, device_map="cuda"
)

ctrl = DenseWONM(
    model,
    WONMConfig(
        top_k=128,                # 0.036% of model/fact (scales past 1,000+ facts)
        step_scale=0.30,
        max_lr=0.75,              # Clipped trust-region cap
        per_layer_norm=True,      # Weight-RMS-scaled per-layer Frobenius budgeting
        alloc_policy="per_layer", # Full-depth allocation (Doc-to-QA & 2-hop)
        c_max=1,                  # Write-once lock (or soft_alpha=10.0, c_max=8)
        surprise_gate=False,      # True for SG-WONM raw-document learning
    ),
)

# 1. Calibrate background energy on a small sample of general text
cal_texts = [
    "Photosynthesis converts sunlight and carbon dioxide into glucose in plants.",
    "Hash tables map keys to array indices using deterministic hash functions.",
]
bg_batches = [tok(t, return_tensors="pt").input_ids for t in cal_texts]
ctrl.calibrate_background(bg_batches)

# 2. Sequentially teach a new fact with ZERO replay and ZERO extra inference params
prompt = "Question: Where is the flagship observatory of Vaeloria?\nAnswer: "
full_ids = tok(prompt + "Mount Cinder" + (tok.eos_token or ""), return_tensors="pt").input_ids
p_len = tok(prompt, return_tensors="pt").input_ids.shape[1]
labels = full_ids.clone()
labels[:, :p_len] = -100
ctrl.learn_example(full_ids, labels, prompt_start=0, prompt_end=p_len)

# 3. Persist lightweight sparse deltas (~MB) or roll back bit-for-bit at any time
ctrl.save_deltas("wonm_deltas.pt")
ctrl.restore_original_weights()
ctrl.load_deltas("wonm_deltas.pt")
```

For fused 3D MoEs (`Qwen3-30B-A3B`, `Gemma-4-26B-A4B`), swap `DenseWONM` for `MoEWONM`. `MoEWONM` auto-detects both `out_in` (`[E, d_model, d_ff]`) and `in_out` (`[E, d_ff, d_model]`) weight layouts, handles 2D and 3D hidden states, and computes exact multi-layer sparse gradients (`< 1e-6` vs full autograd) with **0 GB full-model gradient buffers** on a single DGX Spark.

---

## 1. 1,000-Fact Zero-Replay Horizon and Memory Capacity Law (`Qwen/Qwen3-4B`)

Scaling sequentially to **1,000 strictly-unknown TriviaQA facts with zero replay** (`297,648` unshielded slots on stock `Qwen/Qwen3-4B`, `q = 0.85`) validates our Memory Capacity Law ($\rho(N) = N k / (q C_{\max} M_{\text{slots}})$):

| Method (`t = 1,000`, zero replay) | Fill | Cumul. NEW F1 | Early-100 | Known F1 (`98.2%` base) | NQ (`18.2%`) | MMLU (`73.3%`) | GSM8K (`95.3%`) | WikiText PPL (`15.23`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Full-FT (`lr=5e-6`) | 100% | `46.0%` | `30.2%` | `81.1% (-17.4%)` | `18.7%` | `73.7%` | `92.2%` | `12.55` |
| LoRA `r=16` (`lr=2e-5`) | N/A | `34.9%` | `19.4%` | `73.9% (-24.7%)` | `17.2%` | `71.6%` | `92.2%` | `12.21` |
| LoRA `r=16` (`lr=5e-5`) | N/A | `7.8%` | `7.2%` | `21.1% (-78.5%)` | `1.6%` | `29.8%` | `0.0%` | `12.33` |
| Static WikiText-IDF (`c=999`) | N/A | `8.6%` | `2.3%` | `22.1% (-77.5%)` | `2.4%` | `29.5%` | `20.3%` | `15.42` |
| Random Write-Once (`c=1`) | 86.0% | `2.9%` | `1.6%` | `12.3% (-87.5%)` | `3.3%` | `43.2%` | `7.8%` | `87.69` |
| WONM `k=256, c=1, s=0.25` (saturated cliff) | 86.0% | `14.0%` | `16.7%` | `39.4% (-59.9%)` | `10.3%` | `74.0%` | `92.2%` | `15.39` |
| WONM `k=256` Soft-Rollover (`alpha=10, c=8`) | 83.4% uniq. (10.8% budg.) | `61.5%` | `63.0%` | `76.9% (-21.7%)` | `18.8%` | `73.7%` | **`93.8%`** | `15.43` |
| **WONM `k=64, c=1, s=0.25`** | **21.5%** | `78.0%` | `71.1%` | **`94.2% (-4.0%)`** | `20.6%` | `73.0%` | **`93.8%`** | **`15.38`** |
| **WONM `k=128, c=1, s=0.25`** | **43.0%** | `80.9%` | **`73.5%`** | `91.4% (-6.9%)` | `21.7%` | **`73.7%`** | `90.6%` | `15.44` |
| **WONM `k=256, c=4, s=0.25`** | **21.5% budg.** | **`83.1%`** | `73.2%` | `88.4% (-9.9%)` | **`22.8%`** | **`73.7%`** | **`93.8%`** | `15.47` |

Adding **per-layer RMS-scaled clipped trust-region steps** (`v6_horizon_fix`) further pushes mid-horizon plasticity to **92.3% at `t=250`**, **89.5% at `t=500` (`Early-100 = 91.2%`)**, and **86.2% at `t=750`** (and lifts `k=128` at `t=100` by **+9.8 pp** from `80.1% -> 89.9%`).

![WONM 1,000-Fact Horizon & Capacity Law](figures/fig3_wonm_horizon1000.png)

---

## 2. 2-Family 3-Seed Statistical Verification (`Qwen/Qwen3-4B` & `SmolLM2-1.7B`, `N=100`, `MMLU-570`)

Across 3 independent stream permutations (`seeds 42, 43, 44`, `results/multiseed_v2_3x_*.json`, `benchmarks/wonm_multiseed_v2.py`) with faithful sparse-indexed AdamW LiT (`arXiv:2611.41224`), `Early-25 / Late-25` recall, and FP32-delta weight-RMS-scaled `DenseWONM`:

| Model (Family) | Method (`N = 100`, 3 seeds) | New F1 (`mean +/- std`) | E25 / L25 (`%`) | Known Forgetting (`%`) | MMLU-570 (`%`) | Exact WikiText KL |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `Qwen3-4B` (Qwen) | LoRA `r=16` (`bsz=1, lr=2e-5`) | `40.5 +/- 0.6%` | `48.9 / 48.7` | `16.0 +/- 4.7%` | `70.1 +/- 0.9%` | `0.0182 +/- 0.0027` |
| `Qwen3-4B` (Qwen) | LoRA `r=16` (`mb=8, lr=1e-4`) | `63.7 +/- 1.1%` | `70.9 / 65.3` | `27.0 +/- 4.4%` | `70.2 +/- 0.3%` | `0.0364 +/- 0.0015` |
| `Qwen3-4B` (Qwen) | LiT AdamW (`lr=3e-4`) | `49.7 +/- 1.9%` | `64.0 / 53.3` | `13.8 +/- 4.7%` | **`71.2 +/- 0.3%`** | `0.0147 +/- 0.0159` |
| `Qwen3-4B` (Qwen) | LiT AdamW (`lr=1e-3`) | `61.9 +/- 3.3%` | `55.0 / 61.8` | `23.9 +/- 8.9%` | `70.8 +/- 1.3%` | `0.0404 +/- 0.0208` |
| `Qwen3-4B` (Qwen) | Random Write-Once (`k=512, c=1`) | `25.4 +/- 9.6%` | `28.0 / 35.6` | `26.7 +/- 13.7%` | `70.7 +/- 0.5%` | `0.0200 +/- 0.0176` |
| `Qwen3-4B` (Qwen) | Static WikiText-IDF (`k=512, c=999`) | `84.0 +/- 4.6%` | `77.1 / 88.0` | `16.1 +/- 2.5%` | `70.0 +/- 0.6%` | **`0.0015 +/- 0.0000`** |
| `Qwen3-4B` (Qwen) | **WONM Global (`k=256, c=1`)** | `86.8 +/- 2.1%` | `89.3 / 86.7` | **`2.6 +/- 0.3%`** | `70.4 +/- 0.3%` | `0.0017 +/- 0.0000` |
| `Qwen3-4B` (Qwen) | **WONM Global (`k=512, c=1`)** | **`89.5 +/- 3.0%`** | **`91.5 / 88.0`** | `4.5 +/- 0.7%` | `70.3 +/- 0.0%` | `0.0017 +/- 0.0000` |
| `Qwen3-4B` (Qwen) | **WONM Per-Layer (`k=512, c=1`)** | `88.6 +/- 1.6%` | `89.2 / 86.7` | `5.6 +/- 2.3%` | `70.1 +/- 0.3%` | `0.0018 +/- 0.0001` |
| `SmolLM2-1.7B` (Llama) | LoRA `r=16` (`mb=8, lr=1e-4`) | `27.2 +/- 0.5%` | `24.9 / 28.2` | `12.6 +/- 2.2%` | **`46.3 +/- 0.4%`** | `0.0062 +/- 0.0000` |
| `SmolLM2-1.7B` (Llama) | LiT AdamW (`lr=1e-3`) | `44.2 +/- 2.9%` | `39.0 / 43.1` | `12.5 +/- 3.6%` | `45.6 +/- 1.1%` | `0.0053 +/- 0.0021` |
| `SmolLM2-1.7B` (Llama) | Random Write-Once (`k=512, c=1`) | `61.8 +/- 15.1%` | `46.4 / 75.6` | `25.8 +/- 6.6%` | `38.9 +/- 8.7%` | `0.1012 +/- 0.0953` |
| `SmolLM2-1.7B` (Llama) | Static WikiText-IDF (`k=512, c=999`) | `92.7 +/- 2.0%` | `89.8 / 97.7` | `23.6 +/- 6.5%` | `42.8 +/- 1.2%` | `0.0049 +/- 0.0011` |
| `SmolLM2-1.7B` (Llama) | **WONM Global (`k=256, c=1`)** | **`99.0 +/- 1.0%`** | **`100.0 / 100.0`** | `12.4 +/- 2.3%` | `44.3 +/- 2.2%` | `0.0025 +/- 0.0001` |
| `SmolLM2-1.7B` (Llama) | **WONM Global (`k=512, c=1`)** | **`99.0 +/- 0.0%`** | **`100.0 / 100.0`** | **`12.3 +/- 2.5%`** | `44.2 +/- 1.5%` | **`0.0024 +/- 0.0000`** |
| `SmolLM2-1.7B` (Llama) | **WONM Per-Layer (`k=512, c=1`)** | **`99.0 +/- 0.0%`** | **`100.0 / 100.0`** | `12.4 +/- 0.8%` | `44.5 +/- 1.8%` | `0.0027 +/- 0.0000` |

On `Qwen3-4B` (base Known `97.2%`, MMLU-570 `70.53%`), `WONM Global (k=256)` achieves **10.4x less forgetting** than mini-batch LoRA (`2.6%` vs `27.0%`) and **9.2x less forgetting** than faithful AdamW LiT (`23.9%`) at **21.4x to 23.8x lower exact WikiText KL** (`0.0017` vs `0.0364` / `0.0404`), while `WONM Global (k=512)` reaches **89.5 +/- 3.0% New F1** (`91.5%` Early-25). On Llama-family `SmolLM2-1.7B` (base Known `97.2%`, MMLU-570 `44.04%`), `WONM Global (k=512)` reaches **99.0 +/- 0.0% New F1** (`100.0%` E25 / L25, `KL = 0.0024`) vs `27.2%` LoRA-mb8 and `44.2%` AdamW LiT.

---

## 3. Raw Document-to-QA (`SG-WONM` / `SC-WONM`) and Latent 2-Hop Composition (4 Models, 2 Families)

Across `Qwen2.5-0.5B-Instruct`, `SmolLM2-1.7B-Instruct` (Llama architecture), `Qwen3-1.7B`, and `Qwen3-4B`, WONM scales cleanly on unstructured declarative documents (`N=80`, zero QA supervision in the stream) and strict zero-contamination 2-hop composition (`N=28..30`, novel `A->B` plus pretrained `B->C`, tested on unseen `A->C`):

| Model (Family) | `SC-WONM` Unseen Doc->QA (vs. SEAL-LoRA) | Exact WikiText KL (vs. SEAL-LoRA) | `SG-WONM` Raw Prose (Zero Gen) | 2-Hop Direct `A->C` (vs. Best LoRA) | 2-Hop Bridge Retention |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Qwen2.5-0.5B` (Qwen) | **30.2%** vs. 22.5% | **0.0472** vs. 0.2582 (5.5x lower) | 17.2% (KL 0.0252) | **25.0%** (KL 0.0159) vs. 0.0% (KL 0.4250) | **92.9%** vs. 25.0% |
| `SmolLM2-1.7B` (Llama) | **43.8%** (38.5% Para) vs. 26.9% (-16.5% Known) | **0.00195** vs. 0.0595 (30.5x lower) | 1.3% (-0.8% Known, KL 0.0018) | **20.0%** (93.2% Known, KL 0.0016) vs. 13.3% (54.8% Known, KL 0.3791) | **100.0%** vs. 90.0% |
| `Qwen3-1.7B` (Qwen) | **56.5%** vs. 18.5% (3.1x) | **0.0105** vs. 0.2135 (20.4x lower) | 12.4% (-5.7% Known, KL 0.0045) | **36.7%** (40.0% CoT, KL 0.0046) vs. 0.0% (KL 0.0916) | **100.0%** vs. 80.0% |
| `Qwen3-4B` (Qwen) | **59.2%** (49.2% Para) vs. 27.4% (-62.7% Known) | **0.0063** vs. 0.2587 (40.9x lower) | **22.8% / 23.1%** (-2.5% Known, KL 0.00398) | **60.0%** (`early_15_65`, KL 0.0024) / **46.7%** (`perlayer`, 90.9% Known) vs. 0.0% (KL 0.8516) | **100.0%** vs. 50.0% |

![WONM 4-Model 2-Family Document-to-QA and 2-Hop Composition](figures/fig6_wonm_3scale_doc_twohop.png)

---

## 4. Red-Team Audit vs. Mini-Batch LoRA, L2-SP, LiT, and Dense Null-Space (`Qwen/Qwen3-4B`, `MMLU-570`)

Across 34 runs (17 configurations per mode) on zero-overlap paraphrased QA (`mean Jaccard = 0.424`) and raw Wikipedia passages (`N=100`, zero question strings), WONM beats every baseline on both plasticity and stability:

- **Zero-Overlap Paraphrase QA:** `WONM Per-Layer` hits **63.5% Para F1 / 84.4% Exact / -6.7% Known** (`WONM Global`: **87.5% Exact / 62.1% Para / -3.8% Known** in `31.7s`) vs. 4-epoch Mini-Batch LoRA `mb=8` (`59.3% Para / -28.0% Known`), L2-SP LoRA (`48.4% / -18.0%`), LiT (`arXiv:2611.41224`, `45.6% / -34.4%`, `5.2x` slower), and Dense Null-Space (`45.9% / -28.1%`).
- **Raw Wikipedia Passages -> Unseen QA:** `WONM Global` hits **17.5% Exact / -0.8% Known** (`22.8x` less forgetting than LoRA `mb=8` and `23.5x` less than LiT) and `WONM Global-Prompt` hits **15.5% Paraphrase / -2.9% Known** vs. LoRA `mb=8` (`10.4% / 10.7% / -18.2%`), LiT (`17.3% / 10.9% / -18.8%`, `4.8x` slower), and Dense Null-Space (`11.8% / 8.9% / -28.8%`).

![WONM Red-Team Audit vs Mini-Batch LoRA, L2-SP, LiT, and Dense Null-Space](figures/fig7_wonm_redteam_audit.png)

---

## 5. Zero-Leakage Executable Python SDK Continual Learning (24 SDKs, 2 Model Families)

Streaming 24 synthetic Python SDKs sequentially (API documentation plus one worked example `Task A`, tested on unseen `Task B` inside an isolated Python subprocess with zero replay and zero API identifiers in prompts, `results/code_skill_v2_*.json`) across `Qwen/Qwen3-4B` and Llama-family `SmolLM2-1.7B-Instruct`:

| Model (Family) | Method (`N = 24` SDKs) | Unseen Pass (`E12 / L12`) | SeenEx Pass | HumanEval-40 (`Ret.`) | MMLU-285 | Exact WT KL |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `Qwen3-4B` (Qwen) | Base Model | `12.5%` (`0.0 / 25.0`) | `4.2%` | `77.5%` (`100.0%`) | `74.4%` | `0.00000` |
| `Qwen3-4B` (Qwen) | Best LoRA (`bsz=1, 1e-4`) | `20.8%` (`0.0 / 41.7`) | `33.3%` | `60.0%` (`71.0%`) | `63.9%` | `0.15602` |
| `Qwen3-4B` (Qwen) | LoRA (`mb=4, 2e-4`) | `16.7%` (`0.0 / 33.3`) | `41.7%` | `70.0%` (`80.6%`) | `69.5%` | `0.22459` |
| `Qwen3-4B` (Qwen) | Random Write-Once (`k=1024`) | `0.0%` (`0.0 / 0.0`) | `0.0%` | `47.5%` (`51.6%`) | `74.4%` | `0.00343` |
| `Qwen3-4B` (Qwen) | **WONM Global (`s=0.35`)** | `54.2%` (`50.0 / 58.3`) | `79.2%` | **`80.0%` (`100.0%`)** | **`74.4%`** | `0.00146` |
| `Qwen3-4B` (Qwen) | **WONM Global (`s=0.50`)** | **`62.5%` (`75.0 / 50.0`)** | `79.2%` | `72.5%` (`90.3%`) | **`74.4%`** | `0.00168` |
| `Qwen3-4B` (Qwen) | **WONM Per-Layer (`p, s=0.35`)** | `54.2%` (`58.3 / 50.0`) | **`87.5%`** | `77.5%` (`93.5%`) | `74.0%` | **`0.00145`** |
| `SmolLM2-1.7B` (Llama) | Base Model | `4.2%` (`0.0 / 8.3`) | `4.2%` | `57.5%` (`100.0%`) | `45.6%` | `0.00000` |
| `SmolLM2-1.7B` (Llama) | Best LoRA (`mb=4, 2e-4`) | `12.5%` (`0.0 / 25.0`) | `20.8%` | `35.0%` (`56.5%`) | `43.9%` | `0.05424` |
| `SmolLM2-1.7B` (Llama) | Random Write-Once (`k=1024`) | `8.3%` (`0.0 / 16.7`) | `16.7%` | `50.0%` (`87.0%`) | `46.3%` | `0.00318` |
| `SmolLM2-1.7B` (Llama) | **WONM Global (`s=0.50`)** | **`62.5%` (`66.7 / 58.3`)** | `91.7%` | **`52.5%` (`91.3%`)** | **`46.0%`** | `0.00322` |
| `SmolLM2-1.7B` (Llama) | **WONM Per-Layer (`p, s=0.35`)** | `45.8%` (`41.7 / 50.0`) | **`95.8%`** | `50.0%` (`87.0%`) | `45.3%` | **`0.00258`** |

Scaling sparse step budgets relative to layer `W_down` RMS and accumulating sparse deltas in FP32 prevents BF16 sub-ULP underflow across the `4.5x` weight-scale gap between `Qwen3-4B` (`RMS = 0.025`) and `SmolLM2-1.7B` (`RMS = 0.113`), unlocking identical **62.5% unseen executable pass rates** on both model families with zero per-model tuning while all four LoRA baselines score **0.0% Early-12**.

![WONM 2-Family Executable Python SDK Continual Learning](figures/fig8_wonm_code_skill.png)

---

## 6. Cross-Family Frontier MoE Scaling (26B to 30B, SwiGLU and GeGLU)

### 6A. 30B SwiGLU 128-Expert MoE (`Qwen/Qwen3-30B-A3B-Instruct-2507`, 1,000 Facts)

Scaling the exact same `k=256, c=1` setting that saturated dense `Qwen3-4B` (`86.0%` fill, `14.0%` New F1) to 30B 128-expert `Qwen/Qwen3-30B-A3B-Instruct-2507` (`4,718,592` native SwiGLU slots, BF16 Sparse-Delta Folding on 1x DGX Spark, `results/wonm_moe_v2_qwen_qwen3-30b-a3b-instruct-2507_n1000.json`, zero replay) directly confirms Proposition 2:

| Method (`30B MoE, N = 1,000`, 0 Replay) | NEW F1 | Early / Late | PARA100 | Known F1 (`96.8%` base) | MMLU (`85.26%`) | PPL (`8.55`) | Slots Used | Max Hits |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **WONM-MoE Global (`k=256, c=1, s=0.4`)** | **`85.6%`** | **`89.3 / 83.4`** | **`68.2%`** | **`94.0% (-2.9%)`** | `84.6%` | **`8.55`** | `5.425%` | `1` |
| LoRA Mini-Batch (`mb=8, 1.5e-4`, attn Q/K/V/O) | `46.5%` | `36.5 / 75.5` | `24.7%` | `90.2% (-6.8%)` | `83.2%` | `8.36` | `N/A` | `N/A` |
| Static-IDF (unlocked, `c=999`) | `25.5%` | `36.1 / 39.7` | `26.3%` | `62.7% (-35.2%)` | `82.8%` | `8.54` | `0.422%` | `999` |
| Random Write-Once (routed, `c=1`) | `23.9%` | `22.6 / 29.1` | `15.7%` | `93.1% (-3.8%)` | **`85.6%`** | `8.76` | `5.425%` | `1` |

`WONM-MoE` stays flat across `t=100` (`88.4%`), `t=250` (`87.7%`), `t=500` (`88.0%`), and `t=1,000` (`85.6%`, `26.9%` NQ vs `27.0%` base, `0.00` PPL drift, `2.50s` bitwise undo of all `256,000` columns), leading `LoRA mb=8` by **+39.1 pp NEW**, **+52.8 pp Early-100**, **2.76x PARA100**, and **2.3x less forgetting** (and **12.1x less forgetting** than unlocked `Static-IDF`). Note that standard PEFT LoRA wraps attention `nn.Linear` projections (`q/k/v/o_proj`) rather than fused 3D expert tensors on `Qwen3-30B-A3B`, while `WONM-MoE` updates `524K` sparse expert parameters per fact (`0.0017%` of the 30.5B model) with zero added inference parameters.

![WONM 30B 128-Expert MoE 1,000-Fact Scaling](figures/fig9_wonm_moe_30b.png)

### 6B. 26B GeGLU Hybrid 128-Expert MoE (`google/gemma-4-26B-A4B-it`, 500 Facts)

Validating a third independent model family and second activation architecture (Google DeepMind GeGLU + parallel shared dense MLP + double post-RMSNorm, `2,703,360` native slots, `results/wonm_moe_v2_google_gemma-4-26b-a4b-it_n500.json`, zero replay):

| Method (`Gemma-4-26B MoE, N = 500`, 0 Replay) | NEW F1 | Early / Late | PARA100 | Known F1 (`99.1%` base) | MMLU (`85.6%`) | NQ-300 (`40.9%`) | Slots Used | Max Hits |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **WONM-MoE Global (`k=256, c=1, s=1.0`)** | **`61.2%`** | **`56.3 / 61.8`** | **`50.5%`** | **`96.3% (-2.8%)`** | **`85.3%`** | **`40.0%`** | `4.735%` | `1` |
| LoRA Mini-Batch (`mb=8, 1.5e-4`, 205 text mods) | `44.5%` | `26.5 / 65.2` | `20.9%` | `82.5% (-16.8%)` | `79.0%` | `34.0%` | `N/A` | `N/A` |
| Static-IDF (unlocked, `c=999`) | `82.6%` | `70.1 / 92.3` | `61.2%` | `87.5% (-11.7%)` | `82.5%` | `37.3%` | `0.519%` | `500` |
| Random Write-Once (routed, `c=1`) | `25.3%` | `28.1 / 22.8` | `19.1%` | `81.8% (-17.4%)` | `85.6%` | `35.7%` | `4.735%` | `1` |

Because `Gemma-4-26B-A4B-it` includes a parallel shared dense MLP, PEFT LoRA adapts **all 205 text-decoder `nn.Linear` projections** (`q/k/v/o_proj` plus shared `gate/up/down_proj`). Even against full attention+MLP LoRA, `WONM-MoE` wins decisively at `t=500` (`+16.7 pp` NEW, `2.1x` Early-100, `2.4x` PARA100, `6.0x` less Known forgetting, `7.6x` smaller NQ drop, `19.0x` smaller MMLU drop, `1.28s` bitwise undo across `128,000` columns). Double post-RMSNorm bounds single-write expert displacement (`59.7% -> 60.1% -> 61.2%` flat across `t=100 -> 500`), while unlocked `Static-IDF` (`c=999`) reaches higher raw recall only while suffering a **`-27.36 pp` MMLU collapse at `t=100`** (`85.61% -> 58.25%`), `4.2x` higher Known forgetting (`-11.7%`), and `9.0x` larger MMLU loss (`-3.15 pp`) at `t=500`. On instruction-tuned multimodal Gemma-4, unformatted WikiText token-chunk NLL without `<|turn>` chat framing is uncalibrated across all methods including base, so retention is evaluated via Known F1, `NQ-300`, and `MMLU-285`.

---

## 7. `N=100` Causal Ablations and Cross-Format Transfer (`Qwen/Qwen3-4B`)

![WONM Stability-Plasticity Pareto on Qwen3-4B](figures/fig1_wonm_pareto_100facts.png)

![WONM Cross-Format Transfer](figures/fig2_wonm_crossformat.png)

---

## Verification Roadmap

- [x] CPU mathematical, edge-case, checkpoint roundtrip, and multi-layer exact MoE gradient verification (`tests/test_wonm.py`: 39/39 tests passing, `< 1e-6` multi-layer step-2 grad diff in `out_in` and `in_out`)
- [x] 60-second standalone demo (`demo_wonm.py --cpu-smoke` and `--model Qwen/Qwen3-4B`)
- [x] 1,000-fact zero-replay horizon, Memory Capacity Law, and Horizon Fix on `Qwen/Qwen3-4B` (`results/v4_horizon1000_*`, `v5_capacity_law_1000_*`, `v6_horizon_fix_*`)
- [x] 2-family 3-seed statistical verification with faithful AdamW LiT + E25/L25 on `Qwen/Qwen3-4B` and `SmolLM2-1.7B` (`results/multiseed_v2_3x_*.json`, `benchmarks/wonm_multiseed_v2.py`)
- [x] Raw Document-to-QA (`SG-WONM` / `SC-WONM` vs. `SEAL-LoRA`) and Latent 2-Hop Composition across 4 models and 2 families (`Qwen2.5-0.5B`, `SmolLM2-1.7B`, `Qwen3-1.7B`, `Qwen3-4B`)
- [x] 34-run Red-Team Audit (`results/redteam_audit_qwen_qwen3-4b_n100_s42.json`): mini-batch LoRA, L2-SP, LiT (`arXiv:2611.41224`), dense null-space, zero-overlap paraphrase QA, and raw Wikipedia Document-to-QA
- [x] 24/24 zero-leakage synthetic Python SDK benchmark harness self-test (`benchmarks/wonm_code_skill_v2.py --self-test`)
- [x] Executable 24-SDK continual Python coding evaluation across 2 families (`results/code_skill_v2_qwen_qwen3-4b.json`, `results/code_skill_v2_huggingfacetb_smollm2-1.7b-instruct.json`)
- [x] Frontier 30B 128-expert MoE scaling on `Qwen/Qwen3-30B-A3B-Instruct-2507` (4.72M slots, 1,000 facts, 4 trajectories, `results/wonm_moe_v2_qwen_qwen3-30b-a3b-instruct-2507_n1000.json`)
- [x] Companion GeGLU MoE scaling on `google/gemma-4-26B-A4B-it` (2.70M slots, 500 facts, 4 trajectories, `results/wonm_moe_v2_google_gemma-4-26b-a4b-it_n500.json`)

## Repository Layout

- `wonm.py`: Standalone drop-in PyTorch library (`DenseWONM`, `MoEWONM`, `WONMConfig`, `SparseDeltaMoEWrapper`, `inspect_expert_layout`, `nonzero_layer_median`, `nonzero_moe_median`, `compute_surprise_weighted_loss`).
- `demo_wonm.py`: 60-second live continual learning and bitwise undo demo (`--cpu-smoke` and `--model <hf-id>`).
- `tests/test_wonm.py`: Comprehensive CPU pytest suite (39 tests across dense and fused-3D MoE layouts).
- `scripts/sanitize_check.py`: Automated pre-publish hygiene and style scanner (wired into GitHub Actions CI).
- `paper/wonm_preprint.pdf`, `paper/main.tex`, and `paper/references.bib`: Compiled v1.0.0 preprint PDF, LaTeX source, and bibliography.
- `benchmarks/`: Horizon, capacity-law, horizon-fix, multiseed, document/2-hop, red-team, MoE v2, and 24-SDK code-skill evaluation scripts.
- `figures/` and `results/`: Generated PNG/PDF figures and archived JSON logs.

## Citation

If you use WONM in your research, please cite the v1.0.0 Zenodo archive (Version DOI `10.5281/zenodo.24753388`, Concept DOI `10.5281/zenodo.24753387` for all versions):

```bibtex
@misc{ahmed2026wonm,
  title={You Don't Need Memory Layers: Zero-Forgetting Continual Learning in Standard Pretrained {LLMs} and {MoEs} via Write-Once Native Memory},
  author={Ahmed, Mustafa},
  year={2026},
  month={dec},
  publisher={Zenodo},
  version={1.0.0},
  doi={10.5281/zenodo.24753388},
  url={https://doi.org/10.5281/zenodo.24753388}
}
```
