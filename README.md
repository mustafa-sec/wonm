# WONM: Write-Once Native Memory for Zero-Forgetting Continual Learning in Standard LLMs & MoEs

**Author:** Mustafa Ahmed *(Independent Researcher)*  
**Status:** Private Working Preprint & Codebase *(Zenodo DOI pending final 1,000-fact, MoE, and red-team verification runs)*

> **Premise:** Meta FAIR's *Sparse Memory Finetuning* (`arXiv:2510.15103`) and its 2026 follow-ups (`2604.05248`, `2605.03229`) required pretraining or retrofitting custom Product-Key Memory (PKM) layers to stop catastrophic forgetting. **WONM shows standard pretrained SwiGLU, GeGLU, and $\text{ReLU}^2$ LLMs and MoEs already are multi-million-slot sparse memory banks** — enabling near-zero-forgetting continual learning natively inside existing `W_down` columns with **zero architectural changes, zero extra inference parameters, and zero data replay**.

---

## 10-Line Quickstart (Any Standard HuggingFace Model)

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from wonm import DenseWONM, WONMConfig

tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B")
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-4B", dtype=torch.bfloat16, device_map="cuda")

ctrl = DenseWONM(model, WONMConfig(top_k=512, step_scale=0.30, c_max=1, bg_protect_quantile=0.85))
ctrl.calibrate_background(bg_token_batches)  # ~16s one-time pass on WikiText / general text

# Sequentially teach new examples with ZERO replay and ZERO extra inference params:
ctrl.learn_example(input_ids, labels)

# Exact bitwise rollback at any time:
ctrl.restore_original_weights()
```

For 30B+ MoEs (`Qwen3-30B-A3B`, `Gemma-4-26B-A4B`), `SparseDeltaMoEWrapper` computes exact gradients (`max_diff = 1.40e-09` vs full autograd) with **0 GB full-model gradient buffers**, enabling native BF16 continual learning on a single 128 GB GPU where Full-FT OOMs at 240+ GB.

---

## Verified Early Results on Stock `Qwen/Qwen3-4B` ($N=100$ Sequential Facts, Zero Replay)

| Method (`100` strictly-unknown TriviaQA facts, `0` replay) | New F1 | Early / Late | Known F1 (`98.9%` base) | MMLU (`73.3%`) | WikiText PPL (`15.23`) | Max Slot Hits |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Full-FT (best `5e-6`) | `46.7%` | `60.2 / 38.0` | `89.0% (-10.1%)` | `72.3%` | `14.10 (-1.13)` | `100` |
| LoRA `r=16` (best `2e-5`) | `47.7%` | `52.2 / 50.0` | `91.0% (-8.1%)` | `71.9%` | `13.40 (-1.83)` | `100` |
| Control: Random Write-Once (`c=1`) | `56.7%` | `46.7 / 46.0` | `61.4% (-38.0%)` | `71.9%` | `21.28 (+6.05)` | `1` |
| Ablation: Static WikiText-IDF (`c=999`, SMF-style) | `84.4%` | `75.9 / 95.2` | `82.7% (-16.4%)` | `73.3%` | `15.29 (+0.06)` | `100` |
| **WONM (`k=256`, `0.07%` of model)** | `81.6%` | `82.3 / 84.0` | `94.8% (-4.2%)` | **`73.7%`** | `15.29 (+0.06)` | **`1`** |
| **WONM (`k=1024`, `s=0.25`, `c=1`)** | **`90.9%`** | **`86.3 / 93.1`** | **`94.7% (-4.3%)`** | `72.3%` | **`15.24 (+0.01)`** | **`1`** |

![WONM Stability-Plasticity Pareto on Qwen3-4B](figures/fig1_wonm_pareto_100facts.png)

### Cross-Format Generalization (Train Plain Declarative Prose $\to$ Eval Unseen Chat QA)

![WONM Cross-Format Transfer](figures/fig2_wonm_crossformat.png)

---

## Verification Roadmap (In Progress Before Public Release)

- [x] CPU mathematical & exact gradient verification (`tests/test_wonm.py`: write-once locking, hub shield, bitwise undo, MoE Sparse-Delta Folding `grad_diff = 1.40e-09`)
- [x] 20/20 zero-contamination synthetic Python SDK benchmark harness self-test (`benchmarks/wonm_code_skill_bench.py`)
- [ ] Full 1,000-fact zero-replay sequential horizon (`benchmarks/scale_1000_qwen3_4b.py`)
- [ ] Multi-family MoE scaling (`Qwen3-30B-A3B` 4.72M slots + `Gemma-4-26B-A4B` 2.70M slots via `benchmarks/wonm_moe.py`)
- [ ] Red-team verification (`benchmarks/wonm_redteam_audit.py`): mid-band layer-balanced WONM, zero-overlap paraphrase & encyclopedia Document-to-QA, mini-batch LoRA, L2-SP, LiT (`arXiv:2611.41224`), dense null-space control, and 3-seed error bars
- [ ] Executable Python SDK continual learning (`benchmarks/wonm_code_skill_bench.py`)

## Repository Layout

- `wonm.py` — Standalone drop-in PyTorch library (`DenseWONM`, `SparseDeltaMoEWrapper`).
- `tests/test_wonm.py` — CPU invariant & exact gradient-equivalence test suite.
- `paper/main.tex` & `paper/references.bib` — Zenodo-ready LaTeX preprint draft.
- `benchmarks/` — Full evaluation, red-team, MoE scaling, coding-SDK, and figure-plotting scripts.
- `figures/` & `results/` — Generated PNG/PDF figures and archived JSON logs.
