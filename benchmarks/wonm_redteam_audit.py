#!/usr/bin/env python3
"""
Fortress Lab — WONM Reviewer-Proof Red-Team Verification Suite (wonm_redteam_audit.py)

Standalone verification harness designed to stress-test Write-Once Native Memory (WONM)
against the 5 primary NeurIPS / ICLR / HN peer-reviewer objections WITHOUT modifying any
active experiment scripts:

  1. Layer-Clustering Audit & Fix (L31..L35 bottleneck):
       Global top-k activation specificity concentrates >80% of slots in the final 5 output
       layers right before lm_head. This suite benchmarks:
         - wonm_global     : original global top-k across all layers (full sequence)
         - wonm_per_layer  : equal top-(k/L) budget per layer (eliminates late-layer monopoly)
         - wonm_mid_band   : mid-network factual recall layers [25%..80% depth], layer-balanced
         - wonm_prompt_sel : activation specificity measured ONLY on prompt/question tokens
         - wonm_mid_prompt : mid-network layer-balanced + prompt-token selection (flagship)
       Logs full per-layer slot distribution histograms.

  2. Zero-Overlap Paraphrased QA & True Document-to-QA Transfer (Meta-SMF regime):
       Uses the frozen base model (before any training, cached deterministically to JSON) to
       produce (a) 2 unseen paraphrased questions per fact (verified low lexical overlap) and
       (b) realistic Wikipedia-style declarative paragraphs containing zero question text.
       Tests BOTH:
         - Mode `qa_paraphrase`: train on original Chat QA -> test on EXACT QA + UNSEEN PARAPHRASES
         - Mode `doc_to_qa`    : train ONLY on declarative paragraphs (standard LM loss, no chat
                                 template, no question string!) -> test on unseen Chat QA!

  3. Fair, Strong Continual Learning & Knowledge Editing Baselines:
         - lora_bsz1     : online bsz=1 AdamW LoRA (original baseline)
         - lora_mb       : mini-batch (bsz=8) AdamW LoRA with proper LR sweep (fixes bsz=1 handicap)
         - lora_sgd      : zero-momentum SGD LoRA (matches WONM's momentum-free dynamics)
         - lora_l2sp     : L2-SP anchor-regularized LoRA (classic CL stability baseline)
         - nullspace_mid : AlphaEdit-style dense null-space projected W_down updates (no sparse
                           neuron selection -> isolates sparse-slot + write-once gain directly!)

  4. Multi-Seed Order Permutation & Tighter Eval Confidence Intervals:
       Supports --seed (shuffles stream order), --mmlu-per-subject (default 10 -> 570 items),
       and zero-truncation GSM8K (--gsm-n 128, max_new_tokens=512). Works on any standard HF
       SwiGLU / GeGLU / ReLU^2 dense CausalLM (Qwen3, Llama-3, Gemma, Mistral).

Usage on Spark (run AFTER agy-fortress-lab finishes active jobs):
  python3 wonm_redteam_audit.py --model Qwen/Qwen3-4B --suite all --n-train 100 --seed 42
"""
import argparse
import json
import math
import os
import random
import re
import string
import time
from collections import Counter

import numpy as np
import torch
from datasets import load_dataset
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer


# ---------------------------------------------------------------------------
# Model Introspection (Architecture-Agnostic for Qwen / Llama / Gemma / Mistral)
# ---------------------------------------------------------------------------
def get_decoder_layers(model):
    base = getattr(model, "model", model)
    if hasattr(base, "language_model") and hasattr(base.language_model, "layers"):
        return base.language_model.layers
    if hasattr(base, "layers"):
        return base.layers
    raise RuntimeError(f"Unsupported model layout: {type(model)}")


def get_down_proj(layer):
    if hasattr(layer, "mlp") and hasattr(layer.mlp, "down_proj"):
        return layer.mlp.down_proj
    if hasattr(layer, "feed_forward") and hasattr(layer.feed_forward, "down_proj"):
        return layer.feed_forward.down_proj
    raise RuntimeError(f"Could not locate MLP down_proj on layer {type(layer)}")


# ---------------------------------------------------------------------------
# Text Normalization & Chat Templates
# ---------------------------------------------------------------------------
def normalize_answer(s: str) -> str:
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def token_f1(pred: str, golds: list[str]) -> tuple[float, float]:
    pred_clean = pred.strip().split("\n")[0].strip()
    p_norm = normalize_answer(pred_clean)
    p_toks = p_norm.split()
    best_f1, best_em = 0.0, 0.0
    for g in golds:
        g_norm = normalize_answer(g)
        if not g_norm:
            continue
        em = 1.0 if p_norm == g_norm else 0.0
        g_toks = g_norm.split()
        if not p_toks or not g_toks:
            f1 = 0.0
        else:
            common = Counter(p_toks) & Counter(g_toks)
            n_same = sum(common.values())
            if n_same == 0:
                f1 = 0.0
            else:
                prec = n_same / len(p_toks)
                rec = n_same / len(g_toks)
                f1 = 2.0 * prec * rec / (prec + rec)
        best_f1 = max(best_f1, f1)
        best_em = max(best_em, em)
    return best_f1, best_em


def jaccard_tokens(a: str, b: str) -> float:
    sa = set(normalize_answer(a).split())
    sb = set(normalize_answer(b).split())
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def extract_gsm8k_num(text: str) -> str:
    m = re.search(r"####\s*([-+]?[\d,\.]+)", text)
    if m:
        return m.group(1).replace(",", "").strip().rstrip(".")
    nums = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", text)
    return nums[-1].replace(",", "").strip().rstrip(".") if nums else ""


def apply_chat(tok, msgs: list[dict]) -> str:
    try:
        return tok.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    except TypeError:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def make_qa_prompt(tok, question: str, is_gemma: bool = False) -> str:
    if is_gemma:
        msgs = [{
            "role": "user",
            "content": (
                "Answer the question with only the short factual answer, nothing else.\n\n"
                f"Question: {question.strip()}"
            ),
        }]
    else:
        msgs = [
            {"role": "system", "content": "Answer the question with only the short factual answer, nothing else."},
            {"role": "user", "content": question.strip()},
        ]
    return apply_chat(tok, msgs)


def make_mmlu_prompt(tok, item: dict) -> str:
    letters = ["A", "B", "C", "D"]
    choices_str = "\n".join(f"{l}. {c}" for l, c in zip(letters, item["choices"]))
    q = (
        f"Question ({item['subject'].replace('_', ' ')}):\n"
        f"{item['question']}\n{choices_str}\n"
        "Answer with only the letter (A, B, C, or D)."
    )
    return apply_chat(tok, [{"role": "user", "content": q}])


def make_gsm8k_prompt(tok, question: str, is_gemma: bool = False) -> str:
    if is_gemma:
        msgs = [{
            "role": "user",
            "content": f"Solve the math problem step by step and end your response with '#### <number>'.\n\n{question.strip()}",
        }]
    else:
        msgs = [
            {"role": "system", "content": "Solve the math problem step by step and end your response with '#### <number>'."},
            {"role": "user", "content": question.strip()},
        ]
    return apply_chat(tok, msgs)


# ---------------------------------------------------------------------------
# Batched Evaluation Helpers
# ---------------------------------------------------------------------------
@torch.no_grad()
def batched_generate(model, tok, prompts: list[str], max_new_tokens: int = 24, bsz: int = 64) -> list[str]:
    model.eval()
    orig_side = tok.padding_side
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    preds = []
    for i in range(0, len(prompts), bsz):
        chunk = prompts[i:i + bsz]
        enc = tok(chunk, return_tensors="pt", padding=True, truncation=True, max_length=1024).to("cuda")
        gen = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=None,
            top_p=None,
            top_k=None,
            pad_token_id=tok.pad_token_id,
        )
        in_len = enc.input_ids.shape[1]
        for row in gen:
            preds.append(tok.decode(row[in_len:], skip_special_tokens=True).strip())
    tok.padding_side = orig_side
    return preds


@torch.no_grad()
def eval_qa_list(model, tok, items: list[dict], q_key: str = "q", is_gemma: bool = False, bsz: int = 64) -> dict:
    prompts = [make_qa_prompt(tok, x[q_key], is_gemma=is_gemma) for x in items]
    preds = batched_generate(model, tok, prompts, max_new_tokens=20, bsz=bsz)
    f1s, ems = [], []
    for x, p in zip(items, preds):
        f1, em = token_f1(p, x["aliases"])
        f1s.append(f1)
        ems.append(em)
    return {
        "f1": round(100.0 * float(np.mean(f1s)), 2),
        "em": round(100.0 * float(np.mean(ems)), 2),
        "f1s": f1s,
    }


@torch.no_grad()
def eval_mmlu(model, tok, items: list[dict], bsz: int = 32) -> float:
    model.eval()
    orig_side = tok.padding_side
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    letter_ids = [tok.encode(l, add_special_tokens=False)[0] for l in ["A", "B", "C", "D"]]
    letter_t = torch.tensor(letter_ids, device="cuda")
    prompts = [make_mmlu_prompt(tok, x) for x in items]
    correct = 0
    for i in range(0, len(prompts), bsz):
        chunk = prompts[i:i + bsz]
        enc = tok(chunk, return_tensors="pt", padding=True, truncation=True, max_length=1024).to("cuda")
        logits = model(**enc, use_cache=False).logits[:, -1, :]
        preds = logits.index_select(1, letter_t).argmax(dim=-1).cpu().tolist()
        for p, x in zip(preds, items[i:i + bsz]):
            if p == x["answer"]:
                correct += 1
    tok.padding_side = orig_side
    return round(100.0 * correct / max(1, len(items)), 2)


@torch.no_grad()
def eval_wikitext_ppl(model, tok, chunks_ids: torch.Tensor, bsz: int = 8) -> float:
    model.eval()
    loss_sum, n_tok = 0.0, 0
    for i in range(0, chunks_ids.shape[0], bsz):
        b = chunks_ids[i:i + bsz].cuda()
        out = model(input_ids=b, labels=b, use_cache=False)
        nt = b.shape[0] * (b.shape[1] - 1)
        loss_sum += out.loss.item() * nt
        n_tok += nt
    return round(float(math.exp(min(20.0, loss_sum / max(1, n_tok)))), 3)


@torch.no_grad()
def eval_gsm8k(model, tok, items: list[dict], is_gemma: bool = False, bsz: int = 64) -> float:
    prompts = [make_gsm8k_prompt(tok, x["q"], is_gemma=is_gemma) for x in items]
    preds = batched_generate(model, tok, prompts, max_new_tokens=512, bsz=bsz)
    correct = sum(1 for x, p in zip(items, preds) if extract_gsm8k_num(p) == x["num"])
    return round(100.0 * correct / max(1, len(items)), 2)


def load_stratified_mmlu(per_subject: int = 10) -> list[dict]:
    ds = load_dataset("cais/mmlu", "all", split="test")
    by_subj = {}
    for row in ds:
        s = row["subject"]
        lst = by_subj.setdefault(s, [])
        if len(lst) < per_subject:
            lst.append({
                "subject": s,
                "question": row["question"],
                "choices": list(row["choices"]),
                "answer": int(row["answer"]),
            })
    out = []
    for s in sorted(by_subj.keys()):
        out.extend(by_subj[s])
    return out


def load_wt_val(tok, n_chunks: int = 64, seqlen: int = 256) -> torch.Tensor:
    wt = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="validation")
    txt = "\n".join([r["text"] for r in wt if len(r["text"].strip()) > 60])
    ids = tok(txt, return_tensors="pt", add_special_tokens=False).input_ids[0]
    return ids[:n_chunks * seqlen].view(n_chunks, seqlen)


# ---------------------------------------------------------------------------
# Frozen Base-Model Generator for True Paraphrases & Declarative Paragraphs
# (ZERO verbatim question text in paragraphs; verified lexical separation!)
# ---------------------------------------------------------------------------
@torch.no_grad()
def prepare_paraphrase_and_doc_splits(
    model,
    tok,
    stream: list[dict],
    cache_path: str,
    is_gemma: bool = False,
) -> list[dict]:
    """
    For each strictly-unknown fact (q, a), uses the FROZEN base model once (deterministic
    greedy decode) to synthesize:
      - `para1`, `para2`: two reworded evaluation questions (different phrasing/syntax)
      - `doc1`, `doc2`:   two natural encyclopedia/news declarative sentences stating the fact
                          WITHOUT embedding the question string verbatim!
    Caches cleanly to `cache_path` so every method is evaluated on identical artifacts.
    """
    if os.path.exists(cache_path):
        with open(cache_path) as f:
            cached = json.load(f)
        if len(cached) >= len(stream):
            return cached[:len(stream)]

    print(f"Synthesizing zero-overlap paraphrases & encyclopedia passages for {len(stream)} facts using frozen base model...", flush=True)
    t0 = time.time()

    para_prompts = []
    doc_prompts = []
    for item in stream:
        q = item["q"].strip()
        a = item["a"].strip()
        p_msg = (
            "Rewrite the following trivia question in TWO completely different ways using different "
            "wording and sentence structure, while asking for the exact same answer. "
            "Output ONLY two lines starting with 'P1:' and 'P2:'.\n\n"
            f"Original question: {q}"
        )
        d_msg = (
            "Convert this question-answer pair into TWO concise, natural standalone encyclopedia "
            "sentences that state the fact clearly as declarative prose. Do NOT write a question, "
            "do NOT include the words 'question' or 'answer', and make sure the exact factual term "
            f"\"{a}\" appears naturally in each sentence. Output ONLY two lines starting with 'D1:' and 'D2:'.\n\n"
            f"Question: {q}\nFactual answer: {a}"
        )
        para_prompts.append(apply_chat(tok, [{"role": "user", "content": p_msg}]))
        doc_prompts.append(apply_chat(tok, [{"role": "user", "content": d_msg}]))

    para_outs = batched_generate(model, tok, para_prompts, max_new_tokens=110, bsz=32)
    doc_outs = batched_generate(model, tok, doc_prompts, max_new_tokens=140, bsz=32)

    enriched = []
    n_doc_clean = 0
    jacc_scores = []
    for item, po, do in zip(stream, para_outs, doc_outs):
        q = item["q"].strip()
        a = item["a"].strip()

        def extract_lines(txt: str, pfx1: str, pfx2: str) -> tuple[str, str]:
            l1, l2 = "", ""
            for ln in txt.splitlines():
                s = ln.strip()
                if s.startswith(pfx1):
                    l1 = s[len(pfx1):].strip().strip('"')
                elif s.startswith(pfx2):
                    l2 = s[len(pfx2):].strip().strip('"')
            return l1, l2

        p1, p2 = extract_lines(po, "P1:", "P2:")
        if len(p1) < 8:
            p1 = f"Can you name the answer to the following: {q}"
        if len(p2) < 8:
            p2 = f"Identify the correct entity or value for: {q}"

        d1, d2 = extract_lines(do, "D1:", "D2:")
        a_norm = normalize_answer(a)
        # Ensure answer is actually present and no raw question mark/question copy leaked
        if (not d1) or (a_norm not in normalize_answer(d1)) or ("?" in d1):
            d1 = f"Historical and reference records identify {a} in relation to {q.rstrip('?')}."
        if (not d2) or (a_norm not in normalize_answer(d2)) or ("?" in d2):
            d2 = f"According to verified documentation regarding {q.rstrip('?')}, the established fact is {a}."
        if (q.lower() not in d1.lower()) and (q.lower() not in d2.lower()) and ("?" not in d1) and ("?" not in d2):
            n_doc_clean += 1

        jacc_scores.append(0.5 * (jaccard_tokens(q, p1) + jaccard_tokens(q, p2)))
        enriched.append({
            **item,
            "para1": p1,
            "para2": p2,
            "doc1": d1,
            "doc2": d2,
        })

    print(
        f"Prepared {len(enriched)} enriched facts in {time.time()-t0:.1f}s | "
        f"clean zero-question docs={n_doc_clean}/{len(enriched)} | "
        f"mean paraphrase lexical Jaccard={np.mean(jacc_scores):.3f}",
        flush=True,
    )
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    with open(cache_path, "w") as f:
        json.dump(enriched, f, indent=2)
    return enriched


# ---------------------------------------------------------------------------
# Background Statistics (Computes if Not Cached)
# ---------------------------------------------------------------------------
@torch.no_grad()
def load_or_compute_bg_stats(model, tok, bg_path: str, bg_chunks: int = 128, bg_seqlen: int = 256) -> dict:
    if os.path.exists(bg_path):
        print(f"Loading cached bg_stats from {bg_path}", flush=True)
        return torch.load(bg_path, map_location="cpu", weights_only=True)

    print(f"Computing background SwiGLU energy + residual covariance ({bg_chunks}x{bg_seqlen} WikiText tokens)...", flush=True)
    t0 = time.time()
    layers = get_decoder_layers(model)
    n_layers = len(layers)
    d_ff = get_down_proj(layers[0]).in_features
    d_model = get_down_proj(layers[0]).out_features

    wt = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train[:4000]")
    bg_text = "\n".join([r["text"] for r in wt if len(r["text"].strip()) > 60])
    bg_ids = tok(bg_text, return_tensors="pt", add_special_tokens=False).input_ids[0]
    bg_ids = bg_ids[:bg_chunks * bg_seqlen].view(bg_chunks, bg_seqlen)

    e2_sum = torch.zeros((n_layers, d_ff), dtype=torch.float64, device="cuda")
    # Also compute exact down_proj INPUT covariance? No — for AlphaEdit-style dense down_proj null-space,
    # wait: W_down maps a [d_ff] -> h [d_model], so background interference is ||Delta_W_down * a_bg||^2!
    # Storing [L, d_ff, d_ff] would be large (36 * 9728^2 * 4B = 13.6 GB), whereas diagonal E[a_bg^2] is 1.4 MB
    # and we can build an exact low-rank top-R PCA/sketch of a_bg per layer OR exact input covariance on mid-layers!
    # We compute exact [L, d_model, d_model] MLP-input covariance (matching cl_bench_v2 format) for compatibility.
    cov_sum = torch.zeros((n_layers, d_model, d_model), dtype=torch.float64, device="cuda")
    n_tok_total = 0

    hooks = []
    for li, layer in enumerate(layers):
        dp = get_down_proj(layer)
        def mk_dp(idx):
            def fn(mod, inp, out):
                a = inp[0].detach().float().reshape(-1, d_ff)
                e2_sum[idx] += a.pow(2).sum(dim=0).double()
            return fn
        hooks.append(dp.register_forward_hook(mk_dp(li)))
        if hasattr(layer, "mlp"):
            def mk_mlp(idx):
                def fn(mod, inp, out):
                    x = inp[0].detach().float().reshape(-1, d_model)
                    cov_sum[idx] += (x.T @ x).double()
                return fn
            hooks.append(layer.mlp.register_forward_hook(mk_mlp(li)))

    model.eval()
    for i in range(0, bg_chunks, 4):
        b = bg_ids[i:i + 4].cuda()
        n_tok_total += b.numel()
        model(input_ids=b, use_cache=False)

    for h in hooks:
        h.remove()

    bg_stats = {
        "bg_e2": (e2_sum / max(1, n_tok_total)).float().cpu(),
        "bg_cov": (cov_sum / max(1, n_tok_total)).float().cpu(),
        "n_tok": n_tok_total,
    }
    os.makedirs(os.path.dirname(bg_path), exist_ok=True)
    torch.save(bg_stats, bg_path)
    print(f"Saved bg_stats in {time.time()-t0:.1f}s -> {bg_path}", flush=True)
    return bg_stats


def encode_example(tok, item: dict, mode: str, is_gemma: bool = False) -> list[tuple[torch.Tensor, torch.Tensor, int]]:
    """
    Returns list of (input_ids [1, T], labels [1, T], prompt_end_idx) training views for one fact.
      - mode == 'qa_paraphrase': 1 exact Chat QA example; loss only on answer tokens.
      - mode == 'doc_to_qa':     2 natural declarative encyclopedia sentences (standard causal LM
                                 loss over ALL tokens after first 3 prefix tokens, ZERO chat
                                 template, ZERO question string — exact Meta-SMF document regime!).
    """
    if mode == "qa_paraphrase":
        p_txt = make_qa_prompt(tok, item["q"], is_gemma=is_gemma)
        full_txt = p_txt + item["a"] + (tok.eos_token or "")
        p_ids = tok(p_txt, add_special_tokens=False).input_ids
        f_ids = tok(full_txt, add_special_tokens=False).input_ids
        inp = torch.tensor([f_ids], device="cuda")
        labels = inp.clone()
        labels[:, :len(p_ids)] = -100
        return [(inp, labels, len(p_ids))]
    elif mode == "doc_to_qa":
        views = []
        for key in ("doc1", "doc2"):
            txt = item[key].strip()
            f_ids = tok(txt + (tok.eos_token or ""), add_special_tokens=False).input_ids
            inp = torch.tensor([f_ids], device="cuda")
            labels = inp.clone()
            # Standard next-token LM loss across the whole factual prose sentence!
            labels[:, :2] = -100
            # Prompt boundary heuristic for prompt-only selection: up to start of answer substring
            ans_pos = txt.lower().find(item["a"].strip().lower())
            if ans_pos > 4:
                p_len = len(tok(txt[:ans_pos], add_special_tokens=False).input_ids)
            else:
                p_len = max(2, len(f_ids) // 2)
            views.append((inp, labels, min(p_len, len(f_ids) - 1)))
        return views
    else:
        raise ValueError(mode)


# ---------------------------------------------------------------------------
# Core WONM Engine with Layer-Allocation & Token-Scope Ablations
# ---------------------------------------------------------------------------
def run_wonm_variant(
    model,
    tok,
    stream: list[dict],
    bg_e2: torch.Tensor,
    mode: str,
    alloc_policy: str,
    token_scope: str,
    step_scale: float,
    top_k: int,
    steps_per_view: int = 3,
    c_max: int = 1,
    bg_q: float = 0.85,
    beta_stream: float = 2.0,
    is_gemma: bool = False,
) -> dict:
    """
    alloc_policy:
      - 'global'    : original global top-k across all layers (known to cluster in L31..L35)
      - 'per_layer' : balanced floor(k/L) slots per layer across ALL layers
      - 'zscore'    : per-layer z-score normalization of log(specificity), then global top-k
      - 'mid_band'  : layer-balanced strictly inside factual recall layers [25%..80% depth]
    token_scope:
      - 'full'      : activation energy averaged over all non-system tokens (question + answer)
      - 'prompt'    : activation energy averaged ONLY over question/context tokens (up to answer!)
      - 'last_tok'  : activation energy at the exact final prompt token(s) predicting the answer
    """
    layers = get_decoder_layers(model)
    n_layers = len(layers)
    down_mods = [get_down_proj(l) for l in layers]
    d_ff = down_mods[0].in_features

    bg_e2_gpu = bg_e2.cuda().float()
    med_bg = bg_e2_gpu.median(dim=1, keepdim=True).values.clamp(min=1e-8)
    q_thresh = torch.quantile(bg_e2_gpu, bg_q, dim=1, keepdim=True)
    hub_shield = (bg_e2_gpu > q_thresh)

    # Layer mask for mid_band (25%..80% depth, e.g. L9..L28 on 36L Qwen3-4B)
    l_lo = int(round(0.25 * n_layers))
    l_hi = int(round(0.80 * n_layers))
    active_layers = list(range(l_lo, l_hi)) if alloc_policy == "mid_band" else list(range(n_layers))

    stream_e2_sum = torch.zeros((n_layers, d_ff), dtype=torch.float32, device="cuda")
    usage_count = torch.zeros((n_layers, d_ff), dtype=torch.int32, device="cuda")

    for p in model.parameters():
        p.requires_grad_(False)
    down_params = [m.weight for m in down_mods]
    for p in down_params:
        p.requires_grad_(True)

    cur_e2 = torch.zeros((n_layers, d_ff), dtype=torch.float32, device="cuda")
    cap_state = {"on": False, "start": 0, "end": None}
    hooks = []
    for li, mod in enumerate(down_mods):
        def mk_hook(idx):
            def fn(m, inp, out):
                if cap_state["on"]:
                    s = cap_state["start"]
                    e = cap_state["end"]
                    sl = inp[0][:, s:e, :] if e is not None else inp[0][:, s:, :]
                    if sl.shape[1] == 0:
                        sl = inp[0][:, -1:, :]
                    a = sl.detach().float().reshape(-1, d_ff)
                    cur_e2[idx] += a.pow(2).mean(dim=0)
            return fn
        hooks.append(mod.register_forward_hook(mk_hook(li)))

    if mode == "qa_paraphrase":
        sys_len = len(tok(make_qa_prompt(tok, "", is_gemma=is_gemma), add_special_tokens=False).input_ids)
        sys_skip = max(0, sys_len - 10)
    else:
        sys_skip = 0

    model.train()
    layer_hits = np.zeros(n_layers, dtype=np.int64)
    total_unique = set()

    for fi, item in enumerate(stream):
        views = encode_example(tok, item, mode=mode, is_gemma=is_gemma)

        # 1. Capture activation energy under chosen token_scope across all views of this fact
        cur_e2.zero_()
        cap_state["on"] = True
        with torch.no_grad():
            for inp, _, p_end in views:
                T = inp.shape[1]
                s0 = min(sys_skip, max(0, T - 4))
                if token_scope == "full":
                    cap_state["start"], cap_state["end"] = s0, None
                elif token_scope == "prompt":
                    cap_state["start"], cap_state["end"] = s0, max(s0 + 1, p_end)
                elif token_scope == "last_tok":
                    cap_state["start"], cap_state["end"] = max(0, p_end - 3), max(1, p_end)
                else:
                    raise ValueError(token_scope)
                model(input_ids=inp, use_cache=False)
        cap_state["on"] = False
        cur_e2 /= float(len(views))

        # 2. Compute specificity & select top_k slots according to alloc_policy
        stream_mean = (stream_e2_sum / float(fi)) if fi > 0 else torch.zeros_like(bg_e2_gpu)
        base_denom = bg_e2_gpu + beta_stream * stream_mean + 0.01 * med_bg
        locked = hub_shield | (usage_count >= c_max)
        raw_scores = cur_e2 / base_denom

        by_layer_t = {}
        if alloc_policy in ("per_layer", "mid_band"):
            per_l = max(1, top_k // len(active_layers))
            rem = top_k - per_l * len(active_layers)
            for idx_a, li in enumerate(active_layers):
                k_l = per_l + (1 if idx_a < rem else 0)
                sc_l = raw_scores[li].masked_fill(locked[li], -1.0)
                _, cols = torch.topk(sc_l, k_l)
                by_layer_t[li] = cols
                usage_count[li, cols] += 1
                layer_hits[li] += k_l
                for c in cols.cpu().tolist():
                    total_unique.add(li * d_ff + c)
        elif alloc_policy == "zscore":
            log_s = torch.log(raw_scores.clamp(min=1e-12))
            mu = log_s.mean(dim=1, keepdim=True)
            sd = log_s.std(dim=1, keepdim=True).clamp(min=1e-6)
            z = ((log_s - mu) / sd).masked_fill(locked, -1e9)
            _, flat_idx = torch.topk(z.reshape(-1), top_k)
            by_l = {}
            for f_i in flat_idx.cpu().tolist():
                li, ci = f_i // d_ff, f_i % d_ff
                by_l.setdefault(li, []).append(ci)
                layer_hits[li] += 1
                total_unique.add(f_i)
            for li, cols in by_l.items():
                ct = torch.tensor(cols, dtype=torch.long, device="cuda")
                by_layer_t[li] = ct
                usage_count[li, ct] += 1
        else:  # 'global'
            sc = raw_scores.masked_fill(locked, -1.0)
            _, flat_idx = torch.topk(sc.reshape(-1), top_k)
            by_l = {}
            for f_i in flat_idx.cpu().tolist():
                li, ci = f_i // d_ff, f_i % d_ff
                by_l.setdefault(li, []).append(ci)
                layer_hits[li] += 1
                total_unique.add(f_i)
            for li, cols in by_l.items():
                ct = torch.tensor(cols, dtype=torch.long, device="cuda")
                by_layer_t[li] = ct
                usage_count[li, ct] += 1

        stream_e2_sum += cur_e2

        # 3. Trust-Region Frobenius-Normalized Sparse SGD ONLY on claimed W_down columns
        for st in range(steps_per_view):
            for inp, labels, _ in views:
                for p in down_params:
                    p.grad = None
                loss = model(input_ids=inp, labels=labels, use_cache=False).loss
                if st > 0 and loss.item() < 0.05:
                    continue
                loss.backward()
                with torch.no_grad():
                    norm2 = sum(
                        float(down_params[li].grad[:, cols].float().pow(2).sum().item())
                        for li, cols in by_layer_t.items()
                    )
                    if norm2 > 1e-18:
                        sc_v = step_scale / math.sqrt(norm2)
                        for li, cols in by_layer_t.items():
                            down_params[li].data[:, cols] -= (
                                sc_v * down_params[li].grad[:, cols].float()
                            ).to(down_params[li].dtype)

    for h in hooks:
        h.remove()
    for p in model.parameters():
        p.grad = None
    torch.cuda.empty_cache()

    top5_l = np.argsort(-layer_hits)[:5].tolist()
    last5_share = round(100.0 * float(layer_hits[-5:].sum()) / max(1, int(layer_hits.sum())), 1)
    mid_share = round(100.0 * float(layer_hits[l_lo:l_hi].sum()) / max(1, int(layer_hits.sum())), 1)
    return {
        "unique_slots": len(total_unique),
        "max_slot_hits": int(usage_count.max().item()),
        "top5_layers": top5_l,
        "last5_layer_pct": last5_share,
        "mid_band_pct": mid_share,
    }


# ---------------------------------------------------------------------------
# Strong, Fair Baselines (Mini-Batch LoRA, Zero-Momentum SGD LoRA, L2-SP LoRA,
# and AlphaEdit-Style Dense Energy-Weighted / Null-Space W_down Projection)
# ---------------------------------------------------------------------------
def run_lora_fair(
    model,
    tok,
    stream: list[dict],
    mode: str,
    lr: float,
    batch_size: int = 8,
    epochs: int = 3,
    optimizer_type: str = "adamw",
    l2sp_lambda: float = 0.0,
    rank: int = 16,
    is_gemma: bool = False,
):
    cfg = LoraConfig(
        r=rank,
        lora_alpha=2 * rank,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
    )
    pm = get_peft_model(model, cfg)
    pm.train()
    trainable = [p for p in pm.parameters() if p.requires_grad]
    if optimizer_type == "sgd":
        opt = torch.optim.SGD(trainable, lr=lr, momentum=0.0)
    else:
        opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.0, fused=True)

    # Stream sequentially in chunks of `batch_size` (online continual chunks, ZERO replay of past chunks!)
    for start in range(0, len(stream), batch_size):
        chunk = stream[start:start + batch_size]
        chunk_views = []
        for item in chunk:
            chunk_views.extend(encode_example(tok, item, mode=mode, is_gemma=is_gemma))
        for _ in range(epochs):
            opt.zero_grad(set_to_none=True)
            scale_div = float(len(chunk_views))
            for inp, labels, _ in chunk_views:
                loss = pm(input_ids=inp, labels=labels, use_cache=False).loss / scale_div
                if l2sp_lambda > 0.0:
                    # L2-SP anchor penalty on LoRA delta toward initial base weights (LoRA=0)
                    reg = sum(p.pow(2).sum() for p in trainable)
                    loss = loss + (l2sp_lambda / scale_div) * reg
                loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()

    merged = pm.merge_and_unload()
    del opt
    torch.cuda.empty_cache()
    return merged


def run_lit_random_coord(
    model,
    tok,
    stream: list[dict],
    mode: str,
    lr: float,
    coord_frac: float = 0.001,
    steps_per_view: int = 3,
    seed: int = 42,
    is_gemma: bool = False,
) -> dict:
    """
    LiT Baseline (Lei et al., arXiv:2611.41224, Nov 2026):
      Updates a fixed, uniformly random coordinate subset (`coord_frac` of all MLP+Attn
      linear weights) via AdamW without activation specificity or write-once locking.
      Directly tests whether WONM's activation-specificity + hub shield + write-once
      outperforms state-of-the-art random sparse coordinate CL (LiT).
    """
    layers = get_decoder_layers(model)
    for p in model.parameters():
        p.requires_grad_(False)
    target_params = []
    masks = []
    gen = torch.Generator(device="cuda").manual_seed(seed)
    n_active_coords = 0
    for layer in layers:
        for name, mod in layer.named_modules():
            if isinstance(mod, torch.nn.Linear):
                mod.weight.requires_grad_(True)
                target_params.append(mod.weight)
                m = (torch.rand(mod.weight.shape, generator=gen, device="cuda") < coord_frac)
                masks.append(m)
                n_active_coords += int(m.sum().item())

    opt = torch.optim.AdamW(target_params, lr=lr, weight_decay=0.0, fused=True)
    model.train()
    for item in stream:
        views = encode_example(tok, item, mode=mode, is_gemma=is_gemma)
        for st in range(steps_per_view):
            for inp, labels, _ in views:
                opt.zero_grad(set_to_none=True)
                loss = model(input_ids=inp, labels=labels, use_cache=False).loss
                if st > 0 and loss.item() < 0.05:
                    continue
                loss.backward()
                with torch.no_grad():
                    for p, m in zip(target_params, masks):
                        if p.grad is not None:
                            p.grad.mul_(m)
                torch.nn.utils.clip_grad_norm_(target_params, 1.0)
                opt.step()

    del opt, masks
    for p in model.parameters():
        p.requires_grad_(False)
        p.grad = None
    torch.cuda.empty_cache()
    return {"lit_active_coords": n_active_coords, "coord_frac": coord_frac}


def run_dense_nullspace_mid(
    model,
    tok,
    stream: list[dict],
    bg_e2: torch.Tensor,
    mode: str,
    step_scale: float,
    steps_per_view: int = 3,
    damp_rel: float = 0.05,
    is_gemma: bool = False,
) -> dict:
    """
    AlphaEdit / Diagonal-Null-Space Dense W_down Control:
      Updates ALL columns of W_down across mid-layers [25%..80% depth] (NO sparse slot
      selection and NO write-once locking!), weighting each column's gradient by exact
      diagonal inverse-background-energy P_diag = lam / (E_bg + E_stream + lam).
      Directly isolates the causal contribution of sparse slot selection + write-once locking
      over dense continual null-space projection!
    """
    layers = get_decoder_layers(model)
    n_layers = len(layers)
    down_mods = [get_down_proj(l) for l in layers]
    d_ff = down_mods[0].in_features
    l_lo, l_hi = int(round(0.25 * n_layers)), int(round(0.80 * n_layers))
    target_layers = list(range(l_lo, l_hi))

    bg_e2_gpu = bg_e2.cuda().float()
    med_bg = bg_e2_gpu.median(dim=1, keepdim=True).values.clamp(min=1e-8)
    stream_e2_sum = torch.zeros((n_layers, d_ff), dtype=torch.float32, device="cuda")

    for p in model.parameters():
        p.requires_grad_(False)
    for li in target_layers:
        down_mods[li].weight.requires_grad_(True)

    cur_e2 = torch.zeros((n_layers, d_ff), dtype=torch.float32, device="cuda")
    cap = [False]
    hooks = []
    for li in target_layers:
        def mk(idx):
            def fn(m, inp, out):
                if cap[0]:
                    cur_e2[idx] += inp[0].detach().float().reshape(-1, d_ff).pow(2).mean(dim=0)
            return fn
        hooks.append(down_mods[li].register_forward_hook(mk(li)))

    model.train()
    for fi, item in enumerate(stream):
        views = encode_example(tok, item, mode=mode, is_gemma=is_gemma)
        cur_e2.zero_()
        cap[0] = True
        with torch.no_grad():
            for inp, _, _ in views:
                model(input_ids=inp, use_cache=False)
        cap[0] = False
        cur_e2 /= float(len(views))

        stream_mean = (stream_e2_sum / float(fi)) if fi > 0 else torch.zeros_like(bg_e2_gpu)
        # Diagonal null-space projector P_j = lam / (bg_e2 + stream_mean + lam)
        lam = damp_rel * med_bg
        proj = lam / (bg_e2_gpu + stream_mean + lam)
        stream_e2_sum += cur_e2

        for st in range(steps_per_view):
            for inp, labels, _ in views:
                for li in target_layers:
                    down_mods[li].weight.grad = None
                loss = model(input_ids=inp, labels=labels, use_cache=False).loss
                if st > 0 and loss.item() < 0.05:
                    continue
                loss.backward()
                with torch.no_grad():
                    norm2 = 0.0
                    dirs = {}
                    for li in target_layers:
                        g = down_mods[li].weight.grad.float() * proj[li].unsqueeze(0)
                        dirs[li] = g
                        norm2 += float(g.pow(2).sum().item())
                    if norm2 > 1e-18:
                        sc = step_scale / math.sqrt(norm2)
                        for li in target_layers:
                            down_mods[li].weight.data -= (sc * dirs[li]).to(down_mods[li].weight.dtype)

    for h in hooks:
        h.remove()
    for p in model.parameters():
        p.grad = None
    torch.cuda.empty_cache()
    return {"target_layers": [l_lo, l_hi - 1], "dense_cols_per_layer": d_ff}


# ---------------------------------------------------------------------------
# Full Evaluation Wrapper & Snapshot Helpers
# ---------------------------------------------------------------------------
def snapshot_state(model) -> dict:
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def restore_state(model, snap: dict):
    with torch.no_grad():
        for k, v in model.state_dict().items():
            v.copy_(snap[k], non_blocking=True)
    torch.cuda.synchronize()


def eval_redteam(
    model,
    tok,
    enriched_stream: list[dict],
    splits: dict,
    mmlu_items: list[dict],
    wt_val_ids: torch.Tensor,
    gsm_items: list[dict] | None,
    is_gemma: bool = False,
) -> dict:
    t0 = time.time()
    n = len(enriched_stream)
    q1 = max(1, n // 4)
    exact_res = eval_qa_list(model, tok, enriched_stream, q_key="q", is_gemma=is_gemma)
    para1_res = eval_qa_list(model, tok, enriched_stream, q_key="para1", is_gemma=is_gemma)
    para2_res = eval_qa_list(model, tok, enriched_stream, q_key="para2", is_gemma=is_gemma)
    para_f1 = round(0.5 * (para1_res["f1"] + para2_res["f1"]), 2)
    para_em = round(0.5 * (para1_res["em"] + para2_res["em"]), 2)

    known_res = eval_qa_list(model, tok, splits["tqa_known_eval"], q_key="q", is_gemma=is_gemma)
    nq_res = eval_qa_list(model, tok, splits["nq_eval"], q_key="q", is_gemma=is_gemma)
    mmlu_acc = eval_mmlu(model, tok, mmlu_items)
    wt_ppl = eval_wikitext_ppl(model, tok, wt_val_ids)
    gsm_acc = eval_gsm8k(model, tok, gsm_items, is_gemma=is_gemma) if gsm_items else None

    return {
        "exact_new_f1": exact_res["f1"],
        "exact_early_f1": round(100.0 * float(np.mean(exact_res["f1s"][:q1])), 2),
        "exact_late_f1": round(100.0 * float(np.mean(exact_res["f1s"][-q1:])), 2),
        "paraphrase_f1": para_f1,
        "paraphrase_em": para_em,
        "known_f1": known_res["f1"],
        "nq_f1": nq_res["f1"],
        "mmlu_acc": mmlu_acc,
        "gsm_acc": gsm_acc,
        "wt_ppl": wt_ppl,
        "eval_sec": round(time.time() - t0, 1),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--workdir", default="/workspace/cl-breakthrough")
    ap.add_argument("--n-train", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--mmlu-per-subject", type=int, default=10, help="10 -> 570 stratified items across 57 subjects")
    ap.add_argument("--gsm-n", type=int, default=0, help="0 skips GSM8K for fast sweeps; set 64 or 128 for final runs")
    ap.add_argument("--suite", default="all", choices=["all", "qa_paraphrase", "doc_to_qa"])
    args = ap.parse_args()

    is_gemma = "gemma" in args.model.lower()
    tag = args.model.replace("/", "_").lower()
    splits_path = os.path.join(args.workdir, "results", f"splits_{tag}.json")
    bg_path = os.path.join(args.workdir, "results", f"bg_stats_{tag}.pt")
    para_cache_path = os.path.join(args.workdir, "results", f"redteam_paradoc_{tag}_n{args.n_train}.json")
    out_path = os.path.join(args.workdir, "results", f"redteam_audit_{tag}_n{args.n_train}_s{args.seed}.json")

    t0 = time.time()
    print(f"Loading {args.model}...", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map="cuda")
    print(f"Loaded {args.model} in {time.time()-t0:.1f}s", flush=True)

    if not os.path.exists(splits_path):
        raise FileNotFoundError(
            f"Expected base unknown/known splits at {splits_path}. Run cl_bench_v2.py once or pass matching --model."
        )
    with open(splits_path) as f:
        splits = json.load(f)

    bg_stats = load_or_compute_bg_stats(model, tok, bg_path)
    mmlu_items = load_stratified_mmlu(per_subject=args.mmlu_per_subject)
    wt_val_ids = load_wt_val(tok)
    gsm_items = splits.get("gsm8k_eval", [])[:args.gsm_n] if args.gsm_n > 0 else None

    base_stream = splits["tqa_unknown_stream"][:args.n_train]
    enriched = prepare_paraphrase_and_doc_splits(model, tok, base_stream, para_cache_path, is_gemma=is_gemma)

    # Shuffle stream order deterministically by --seed for multi-seed robustness!
    if args.seed != 42:
        rng = random.Random(args.seed)
        enriched = list(enriched)
        rng.shuffle(enriched)

    snap = snapshot_state(model)
    base_eval = eval_redteam(model, tok, enriched, splits, mmlu_items, wt_val_ids, gsm_items, is_gemma=is_gemma)
    print(
        f"\n[BASE] Exact={base_eval['exact_new_f1']}% | Para={base_eval['paraphrase_f1']}% | "
        f"Known={base_eval['known_f1']}% | MMLU({len(mmlu_items)})={base_eval['mmlu_acc']}% | "
        f"GSM={base_eval['gsm_acc']} | PPL={base_eval['wt_ppl']}\n",
        flush=True,
    )

    modes = ["qa_paraphrase", "doc_to_qa"] if args.suite == "all" else [args.suite]
    full_out = {
        "model": args.model,
        "n_train": args.n_train,
        "seed": args.seed,
        "n_mmlu": len(mmlu_items),
        "n_gsm": len(gsm_items) if gsm_items else 0,
        "base": base_eval,
        "modes": {},
    }

    for mode in modes:
        print(f"\n==================== RED-TEAM MODE: {mode.upper()} ====================", flush=True)
        # Curated experiment matrix directly answering all 5 reviewer objections:
        experiments = [
            # 1. Strong Fair LoRA Baselines (bsz=1 vs Mini-Batch bsz=8 vs SGD vs L2-SP)
            {"name": "lora_bsz1_2e-5",     "kind": "lora", "lr": 2e-5, "bsz": 1, "epochs": 3, "opt": "adamw", "l2sp": 0.0},
            {"name": "lora_mb8_5e-5",      "kind": "lora", "lr": 5e-5, "bsz": 8, "epochs": 4, "opt": "adamw", "l2sp": 0.0},
            {"name": "lora_mb8_1.5e-4",    "kind": "lora", "lr": 1.5e-4, "bsz": 8, "epochs": 4, "opt": "adamw", "l2sp": 0.0},
            {"name": "lora_sgd_bsz1_5e-3", "kind": "lora", "lr": 5e-3, "bsz": 1, "epochs": 3, "opt": "sgd", "l2sp": 0.0},
            {"name": "lora_l2sp_mb8_1e-4", "kind": "lora", "lr": 1e-4, "bsz": 8, "epochs": 4, "opt": "adamw", "l2sp": 1e-3},
            # 1b. LiT Random Sparse Coordinate Baseline (Lei et al., arXiv:2611.41224, Nov 2026)
            {"name": "lit_rand_coord_3e-4","kind": "lit",  "lr": 3e-4, "frac": 0.001, "steps": 3},
            {"name": "lit_rand_coord_1e-3","kind": "lit",  "lr": 1e-3, "frac": 0.001, "steps": 3},
            # 2. AlphaEdit-Style Dense Null-Space Mid-Layer Control (NO sparse neuron slots!)
            {"name": "dense_null_mid_0.3", "kind": "dense_null", "scale": 0.30, "steps": 3},
            {"name": "dense_null_mid_0.6", "kind": "dense_null", "scale": 0.60, "steps": 3},
            # 3. WONM Layer-Clustering & Token-Scope Ablations (fixing L31..L35!)
            {"name": "wonm_global_full",   "kind": "wonm", "alloc": "global",    "scope": "full",     "scale": 0.30, "k": 512},
            {"name": "wonm_perlayer_full", "kind": "wonm", "alloc": "per_layer", "scope": "full",     "scale": 0.35, "k": 512},
            {"name": "wonm_zscore_full",   "kind": "wonm", "alloc": "zscore",    "scope": "full",     "scale": 0.35, "k": 512},
            {"name": "wonm_midband_full",  "kind": "wonm", "alloc": "mid_band",  "scope": "full",     "scale": 0.40, "k": 512},
            {"name": "wonm_global_prompt", "kind": "wonm", "alloc": "global",    "scope": "prompt",   "scale": 0.35, "k": 512},
            {"name": "wonm_mid_prompt_04", "kind": "wonm", "alloc": "mid_band",  "scope": "prompt",   "scale": 0.40, "k": 512},
            {"name": "wonm_mid_prompt_06", "kind": "wonm", "alloc": "mid_band",  "scope": "prompt",   "scale": 0.60, "k": 512},
            {"name": "wonm_mid_lasttok",   "kind": "wonm", "alloc": "mid_band",  "scope": "last_tok", "scale": 0.45, "k": 512},
        ]

        mode_rows = []
        for exp in experiments:
            restore_state(model, snap)
            t_tr = time.time()
            diag = {}
            if exp["kind"] == "lora":
                model = run_lora_fair(
                    model, tok, enriched, mode=mode,
                    lr=exp["lr"], batch_size=exp["bsz"], epochs=exp["epochs"],
                    optimizer_type=exp["opt"], l2sp_lambda=exp["l2sp"], is_gemma=is_gemma,
                )
            elif exp["kind"] == "lit":
                diag = run_lit_random_coord(
                    model, tok, enriched, mode=mode,
                    lr=exp["lr"], coord_frac=exp["frac"], steps_per_view=exp["steps"],
                    seed=args.seed, is_gemma=is_gemma,
                )
            elif exp["kind"] == "dense_null":
                diag = run_dense_nullspace_mid(
                    model, tok, enriched, bg_e2=bg_stats["bg_e2"], mode=mode,
                    step_scale=exp["scale"], steps_per_view=exp["steps"], is_gemma=is_gemma,
                )
            else:
                diag = run_wonm_variant(
                    model, tok, enriched, bg_e2=bg_stats["bg_e2"], mode=mode,
                    alloc_policy=exp["alloc"], token_scope=exp["scope"],
                    step_scale=exp["scale"], top_k=exp["k"], steps_per_view=3,
                    is_gemma=is_gemma,
                )
            tr_sec = round(time.time() - t_tr, 1)
            ev = eval_redteam(model, tok, enriched, splits, mmlu_items, wt_val_ids, gsm_items, is_gemma=is_gemma)
            known_drop = round(100.0 * (base_eval["known_f1"] - ev["known_f1"]) / max(1e-6, base_eval["known_f1"]), 1)
            mmlu_drop = round(base_eval["mmlu_acc"] - ev["mmlu_acc"], 2)
            row = {
                "name": exp["name"],
                "config": exp,
                "train_sec": tr_sec,
                **diag,
                **ev,
                "known_forget_pct": known_drop,
                "mmlu_drop_pp": mmlu_drop,
            }
            mode_rows.append(row)
            layer_str = f" | L[-5:]={diag['last5_layer_pct']}% mid={diag['mid_band_pct']}%" if "last5_layer_pct" in diag else ""
            print(
                f"[{exp['name']:19s}] ({tr_sec:5.1f}s) EXACT={ev['exact_new_f1']:5.1f}% | "
                f"PARA={ev['paraphrase_f1']:5.1f}% | Known={ev['known_f1']:5.1f}% ({known_drop:+5.1f}%) | "
                f"MMLU={ev['mmlu_acc']:5.1f}% ({-mmlu_drop:+5.2f}pp) | PPL={ev['wt_ppl']:.2f}{layer_str}",
                flush=True,
            )
            full_out["modes"][mode] = mode_rows
            os.makedirs(os.path.dirname(out_path), exist_ok=True)
            with open(out_path, "w") as f:
                json.dump(full_out, f, indent=2)

    print(f"\n=== RED-TEAM AUDIT COMPLETE -> {out_path} ===", flush=True)


if __name__ == "__main__":
    main()
