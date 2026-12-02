# WONM Paper Blueprint & Reviewer-Proof Publication Checklist

**Working Title:** *You Don't Need Memory Layers: Zero-Forgetting Continual Learning in Standard Pretrained LLMs & MoEs via Write-Once Native Memory (WONM)*  
**Author:** Mustafa Ahmed *(Independent Researcher)*  
**Status:** Active experimental verification (December 1, 2026)

---

## 1. The Core Thesis (1-Tweet Premise)

Meta FAIR's *Sparse Memory Finetuning* (`arXiv:2510.15103`) slashed continual-learning catastrophic forgetting from `71–89%` (LoRA/Full-FT) down to `11%`, **but required pretraining custom 1M-slot Product-Key Memory (PKM) layers** — making it unusable on off-the-shelf models (`Qwen`, `Gemma`, `Llama`, `DeepSeek`, `Amazon Ergo`).

**Our core discovery:** Standard pretrained SwiGLU/GeGLU/$\text{ReLU}^2$ MLPs and fine-grained MoEs **already are** multi-million-slot sparse key-value memory banks (`350K` slots in dense `Qwen3-4B`; `2.70M–5.24M` router-gated slots in `Gemma-4-26B-A4B` / `Qwen3-30B-A3B`; `66.1M` hard-zero $\text{ReLU}^2$ slots in `Amazon Ergo`). By treating frozen `(W_gate, W_up)` as native read-only keys and applying **Online Stream-IDF Activation Specificity + Hub Shielding + Write-Once Slot Locking (`C_max=1`) + Trust-Region Frobenius-Normalized Sparse SGD** strictly to `k = 256..1024` `W_down` columns (`0.01%–0.29%` of neurons per fact) — with **zero extra parameters, zero architecture changes, zero data replay, and zero inference overhead** — we achieve near-zero forgetting natively in stock HuggingFace LLMs and MoEs.

---

## 2. Related-Work Positioning Matrix (How WONM Differs From Everything Prior)

| Method / Paper | Requires Custom Architecture? | Works on Unstructured Text / Docs / Skills (No `(s,r,o)` Triples)? | Zero Inference Overhead & Zero Extra Params? | Native 30B+ MoE Support on 1× 128 GB GPU? | Primary Weakness WONM Fixes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Full Fine-Tuning / LoRA** | No | Yes | Yes (merged) | LoRA only (Full-FT OOMs `240+ GB`) | Severe catastrophic forgetting (`50–95%` Known drop; PPL drift) because dense/low-rank updates collide globally. |
| **Meta SMF** (`Lin et al., arXiv:2510.15103`, ICLR 2026) | **Yes** (custom PKM memory layers) | Yes | No (custom PKM lookup) | No (not in stock checkpoints) | **1)** Requires custom PKM pretraining; **2)** Static pretraining-corpus IDF fails under domain shift (e.g., Chat QA boilerplate collides on the same slots `maxH=100`). |
| **Retrofitted SMF + KL-Selection** (`Goyal et al., arXiv:2604.05248`; `Gupta et al., arXiv:2605.03229`, ICML 2026 FoGen) | **Yes** (retrofits explicit PKM/KV modules onto Qwen-2.5-0.5B) | Yes | **No** (extra retrofitted memory layer) | No | Still treats stock SwiGLU/MoE weights as dense & requires grafting external memory layers; WONM operates natively on stock checkpoints with 0 extra params. |
| **LiT — Random Sparse Coordinate CL** (`Lei et al., arXiv:2611.41224`, Nov 2026) | No | Yes | Yes | Partial (full-model masks) | Updates a **uniformly random** coordinate subset. Our matched random-sparse controls prove random slots still lose `-38%` Known & `+6.05` PPL at 100 facts (vs `-4.3%` / `+0.01` PPL for WONM) and collapse `4.1×` lower on cross-format transfer (`4.3%` vs `17.6%`). |
| **Mechanistic CL / LRCP & MoE CL** (`LRCP arXiv:2601.18699`; `CP-MoE arXiv:2605.20247`; `SETA arXiv:2606.07500`) | Partial (`CP-MoE`/`SETA` add experts/routing regs) | Yes | No (extra experts or projectors) | No | Confirms forgetting localizes in mid-to-deep FFNs & MoE routers (`2601.18699`), validating WONM's FFN/MoE target — without adding transient experts or low-rank circuit projectors. |
| **MEMIT / AlphaEdit** (`Meng et al.`; `Fang et al., ICLR 2025`) | No | **No** (requires explicit entity-subject localization `(s,r,o)`) | Yes | No (dense per-layer covariance inversion) | Restricted to entity-centric factual triples; cannot run as a general continual trainer over prose paragraphs, multi-hop QA, or coding skills. |
| **WISE** (`Wang et al., NeurIPS 2024`) | **Yes** (dual side-memory + learned router) | Partial | **No** (extra side weights + router) | No | Adds architectural overhead and inference routing; not a pure weight-space update. |
| **Three-Interface CL Diagnosis** (`Kim et al., Nov 2026`) | Evaluation / Diagnostic | Yes | — | — | Shows forgetting mixes representation drift with LM-head readout mismatch — explaining why locking hubs & avoiding late-layer `L31..L35` monopoly (via mid-band WONM) is critical. |
| **WONM (Ours)** | **No** (drop-in on stock HF models) | **Yes** (QA, prose docs, multi-view, code) | **Yes** (in-place `W_down` columns) | **Yes** (`0 GB` grad buffers via Sparse-Delta Folding) | Solves Meta/Michigan SMF's custom-layer barrier, LiT's random-slot collision, and static-IDF domain shift simultaneously. |

---

## 3. Exact Publication Readiness Scorecard (Honest Audit as of Dec 1, 2026)

### Already Proven (`cl-breakthrough/results/`)
- [x] **Mechanism physics probe** ([probe_swiglu_qwen3_4b.json](file:///Users/mustafa/Projects/lab/cl-breakthrough/results/probe_swiglu_qwen3_4b.json)): Top `256` fact-specific SwiGLU neurons (`0.07%`) fire `161.5×` stronger on the target fact than WikiText-103 (`64.7×` selectivity, touching `0.013%` of background energy).
- [x] **100-fact sequential Pareto dominance on `Qwen/Qwen3-4B`** ([v3_wonm_act_qa_qwen_qwen3-4b.json](file:///Users/mustafa/Projects/lab/cl-breakthrough/results/v3_wonm_act_qa_qwen_qwen3-4b.json), [killtest_v2_qwen3_4b.json](file:///Users/mustafa/Projects/lab/cl-breakthrough/results/killtest_v2_qwen3_4b.json)):
  - `WONM (s=0.25, k=1024, c=1)`: **`90.9%` New F1** (`86.3%` early / `93.1%` late), **`-4.3%` Known**, **`+0.01` PPL** — vs **`47.7%` LoRA** (`-8.1%` Known, `-1.83` PPL) and **`46.7%` Full-FT** (`-10.1%` Known, `-9.4 pp` GSM8K).
  - `WONM (k=256, 0.07% of model)`: **`81.6%` New F1**, **`-4.2%` Known**, **`73.7%` MMLU (`+0.35 pp`)**.
- [x] **Clean causal ablations:**
  - Dropping `E_bg` (`osnf_nocorpus` in v2) collapses MMLU `-44.6 pp` & GSM8K `-73.4 pp`.
  - Random write-once (`sparse_rand_wo_sgd`) loses `-38.0%` Known & `+6.05` PPL.
  - Static WikiText-IDF (`wonm_static_sgd`, SMF-style) suffers `3.8×` more Known forgetting (`-16.4%` vs `-4.3%`) & `maxH = 100` slot collision.
  - Activation specificity beats gradient-norm (`osnf_lagr`) by `+25.3 pp` New F1 (`80.4%` vs `55.1%`) by avoiding shared answer-head hub neurons (`maxH = 6` vs `90`).
- [x] **Initial cross-format sanity check** ([v3_crossformat_qwen_qwen3-4b.json](file:///Users/mustafa/Projects/lab/cl-breakthrough/results/v3_crossformat_qwen_qwen3-4b.json) + Stage 1 Part A): Multi-view Declarative → unseen Chat QA hits **`17.6%`** vs `12.1%` Full-FT / `11.2%` LoRA / `4.3%` Random with **`-1.9%` Known** (`8.6×` less forgetting) and **`0.00 pp` MMLU drop**.

### Currently Running / Queued in `agy-fortress-lab`
- [ ] **1,000-fact sequential horizon (`t = 100 → 250 → 500 → 1,000`)** + zero-truncation GSM8K-512 ([scale_1000_qwen3_4b.py](file:///Users/mustafa/Projects/lab/cl-breakthrough/scale_1000_qwen3_4b.py) — currently running on `spark`!).
- [ ] **Fine-grained MoE Scaling across 2 Independent Model Families** ([wonm_moe.py](file:///Users/mustafa/Projects/lab/cl-breakthrough/wonm_moe.py)):
  - `Qwen/Qwen3-30B-A3B-Instruct-2507` (`4.72M` native slots, `93.75%` hard router sparsity, native BF16 on 1× Spark via zero-grad-buffer Sparse-Delta Folding).
  - `google/gemma-4-26B-A4B-it` (`2.70M` native slots, second model family + GeGLU activation).

### Must-Run Before Publishing (Built in [wonm_redteam_audit.py](file:///Users/mustafa/Projects/lab/cl-breakthrough/wonm_redteam_audit.py))
- [ ] **Kill-Shot #1 — Fix `L31..L35` Layer Clustering:** Audit revealed global top-$k$ places nearly all updates in the final 5 output layers (`[31..35]`). Run `wonm_per_layer`, `wonm_zscore`, `wonm_mid_band` (`L9..L28`), and `wonm_mid_prompt` (prompt-only activation energy) to see if distributing updates into mid-network factual recall layers jumps **Paraphrase** and **Doc-to-QA** transfer dramatically!
- [ ] **Kill-Shot #2 — Zero-Overlap Paraphrased QA & True Document-to-QA (Meta-SMF Match):** Prove WONM recalls facts when (a) evaluation questions are genuinely rewritten (`para1, para2`, low Jaccard overlap) and (b) training sees ONLY natural encyclopedia sentences (`doc1, doc2`) with **zero question strings** and standard LM loss.
- [ ] **Kill-Shot #3 — Bulletproof Fair Baselines:** Beat **mini-batch (`bsz=8`) LoRA**, **zero-momentum SGD LoRA**, **L2-SP regularized LoRA**, and **AlphaEdit-style dense null-space mid-layer `W_down` projection** on identical splits (proving sparse write-once slot selection beats dense null-space updates too!).
- [ ] **Kill-Shot #4 — Statistical Rigor:** Run 3 stream-order seeds (`--seed 42, 43, 44`) on `MMLU-570` (`10/subject`) + zero-truncation `GSM8K-128` for tight mean ± std error bars.
- [ ] **Kill-Shot #5 (Bonus Multiplier) — Non-Fact Skill / Domain Continual Learning:** Show WONM works on at least one non-trivia streaming task (e.g., private/novel Python API documentation → code generation, or sequential instruction/domain batches) to shut down the *"only works for short trivia facts"* critique permanently.

---

## 4. Paper Structure (8 Pages, Clean NeurIPS / ICLR Style)

1. **Title & Abstract:** Lead with the killer contrast against Meta SMF (*custom 1M PKM layers* → *0 extra params inside stock Qwen / Gemma dense & MoE checkpoints*) and the 3 headline numbers (`1,000`-fact horizon, `MoE 4.72M`-slot scaling on 1× `$4K` GPU, zero-overlap Paraphrase / Doc-to-QA transfer).
2. **Section 1 — Introduction + Hero Figure (Figure 1):** Single clean 2-panel figure:
   - *Left:* 1,000-fact sequential New Recall vs. Known/MMLU Retention Pareto curves (Full-FT, Mini-Batch LoRA, Static-IDF, Random-WO, Dense Null-Space, WONM).
   - *Right:* Native 30B/26B MoE scaling on 1× DGX Spark (`Qwen3-30B-A3B` & `Gemma-4-26B-A4B`, showing `4.72M` native slots beat LoRA at zero gradient-buffer overhead).
3. **Section 2 — Standard Pretrained FFNs & MoEs Are Already Sparse Memory Banks:**
   - Empirical selectivity measurements (`161.5×` specificity, `90–99.6%` SwiGLU / router sparsity, connection to $\text{ReLU}^2$ exact hard-zero MoEs like Amazon Ergo).
   - Why naive sparse fine-tuning fails: (i) static-corpus IDF domain-shift collision, (ii) Adam step amplification on high-activation neurons, (iii) late-layer `L31..L35` specificity monopoly.
4. **Section 3 — Write-Once Native Memory (WONM) & Sparse-Delta Folding:**
   - The clean 50-line algorithm: Online Stream-IDF + Hub Shield + Write-Once Locking (`C_max=1`) + Layer-Balanced Mid-Band Selection + Trust-Region Frobenius-Normalized Sparse SGD.
   - Zero-Gradient-Buffer Sparse-Delta Folding for 30B+ MoEs (enabling native BF16 continual learning on a single 128 GB GPU where Full-FT needs `240+ GB`).
5. **Section 4 — Experiments:**
   - 4.1 Dense Sequential Continual Learning (`N=100` & `N=1,000` horizon, 3 seeds, `Qwen3-4B`).
   - 4.2 Zero-Overlap Paraphrase & Document-to-QA Transfer + Layer-Allocation Analysis (`L31..L35` vs Mid-Band `L9..L28`).
   - 4.3 Fine-Grained MoE Scaling Across Two Families (`Qwen3-30B-A3B`, `Gemma-4-26B-A4B`).
   - 4.4 Causal Ablations & Fair Baseline Stress-Test (Mini-Batch LoRA, SGD LoRA, L2-SP, Dense Null-Space, Static-IDF, Random-WO, Zero-Corpus).
6. **Section 5 — Honest Limitations & Future Work:**
   - Capacity saturation on small dense models (`c_max=1` uses `86%` of unlocked 4B slots at 1,000 facts → why MoEs are the natural substrate for lifelong memory).
   - Multi-hop / compositional reasoning over newly injected facts vs single-hop recall.
   - Open-source drop-in PyTorch wrapper (`wonm.py`, ~50 lines) for any HuggingFace model.

---

## 5. Turnkey Spark Commands (Run ONLY After `agy-fortress-lab` Finishes Active Jobs!)

```bash
# 1. Copy standalone red-team verification suite to Spark (zero conflict with existing scripts)
scp /Users/mustafa/Projects/lab/cl-breakthrough/wonm_redteam_audit.py spark:~/fortress-lab/cl-breakthrough/

# 2. Run full Layer-Clustering Fix + Zero-Overlap Paraphrase/Doc-to-QA + Fair Baselines on Qwen3-4B (~20-25 min)
ssh spark 'docker run --rm --gpus all --ipc=host \
  -v $HOME/fortress-lab:/workspace -v $HOME/.cache/huggingface:/root/.cache/huggingface \
  fortress-cl python3 /workspace/cl-breakthrough/wonm_redteam_audit.py \
    --model Qwen/Qwen3-4B --suite all --n-train 100 --mmlu-per-subject 10 --seed 42'

# 3. Optional 3-seed confirmation with GSM8K-128 on winning mid-layer/prompt config (~25 min/seed)
ssh spark 'for s in 43 44; do \
  docker run --rm --gpus all --ipc=host \
    -v $HOME/fortress-lab:/workspace -v $HOME/.cache/huggingface:/root/.cache/huggingface \
    fortress-cl python3 /workspace/cl-breakthrough/wonm_redteam_audit.py \
      --model Qwen/Qwen3-4B --suite all --n-train 100 --mmlu-per-subject 10 --gsm-n 64 --seed $s; \
done'
```
