#!/usr/bin/env python3
"""
3-Seed Statistical Rigor Benchmark for WONM v2 (`wonm_multiseed_v2.py`)
=======================================================================

Runs 3 independent stream-order permutations (`--seeds 42,43,44`) on any stock
HuggingFace CausalLM (e.g., `Qwen/Qwen3-4B`, `HuggingFaceTB/SmolLM2-1.7B-Instruct`)
with N=100 strictly-unknown TriviaQA facts and zero replay, reporting `mean +/- std`
across:
  - New Recall: Overall Exact F1, Early-25 F1, Late-25 F1
  - Same-Domain Forgetting: Known-150 F1 & % drop
  - General Intelligence: Stratified MMLU-570 (10 items x 57 subjects)
  - Exact Distribution Drift: Full-vocabulary `KL(p_base || p_post)` on WikiText-103 + PPL

Upgrades over v1 (`wonm_multiseed_eval.py`):
  1. Faithful AdamW LiT (`Lei et al., arXiv:2611.41224`) across ALL transformer
     `nn.Linear` modules (attention + MLP), matching `wonm_redteam_audit.py` via
     mathematically exact sparse-indexed FP32 AdamW + post-accumulate-grad hooks
     (<150 MB optimizer overhead, safe on 12 GB GPUs such as RTX 3060).
  2. Uses `DenseWONM` from `wonm.py` with FP32 sparse-delta accumulation,
     weight-RMS-relative trust-region scaling (`scale_by_weight_rms=True`),
     per-layer RMS budgeting (`per_layer_norm=True`), and logs `early_25_f1` and
     `late_25_f1` per seed and in the multi-seed summary.
  3. Seeds `torch` RNG before `get_peft_model` for deterministic LoRA init,
     preserves `use_kernels=False` fallback for Windows PyTorch + transformers 5.x,
     and uses `Salesforce/wikitext` directly.

Quick local CPU verification (zero downloads, zero GPU):
  python3 wonm_multiseed_v2.py --cpu-check

Full 3-seed GPU run:
  python3 wonm_multiseed_v2.py --model Qwen/Qwen3-4B --workdir . --seeds 42,43,44
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import string
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Import DenseWONM and WONMConfig from repository root wonm.py
_SCRIPT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPT_DIR.parent if (_SCRIPT_DIR.parent / "wonm.py").exists() else _SCRIPT_DIR
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from wonm import DenseWONM, WONMConfig, _get_decoder_layers, _get_down_proj  # noqa: E402


# ---------------------------------------------------------------------------
# Normalization, Prompts, and QA Encoding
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


def apply_chat(tok, msgs: list[dict[str, str]]) -> str:
    if hasattr(tok, "apply_chat_template") and getattr(tok, "chat_template", None):
        try:
            return tok.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    user_txt = "\n".join(m["content"] for m in msgs if m["role"] == "user")
    return f"Question: {user_txt}\nAnswer:"


def make_qa_prompt(tok, question: str) -> str:
    msgs = [
        {"role": "system", "content": "Answer the question with only the short factual answer, nothing else."},
        {"role": "user", "content": question.strip()},
    ]
    return apply_chat(tok, msgs)


def make_mmlu_prompt(tok, item: dict[str, Any]) -> str:
    letters = ["A", "B", "C", "D"]
    choices = "\n".join(f"{l}. {c}" for l, c in zip(letters, item["choices"]))
    q = (
        f"Question ({item['subject'].replace('_', ' ')}):\n"
        f"{item['question']}\n{choices}\n"
        "Answer with only the letter (A, B, C, or D)."
    )
    return apply_chat(tok, [{"role": "user", "content": q}])


def compute_prompt_prefix_len(tok) -> int:
    """Exact token index where the user question starts inside make_qa_prompt()."""
    a_ids = tok(make_qa_prompt(tok, "ALPHA_PROBE_1"), add_special_tokens=False).input_ids
    b_ids = tok(make_qa_prompt(tok, "BETA_PROBE_2"), add_special_tokens=False).input_ids
    n = 0
    for x, y in zip(a_ids, b_ids):
        if x == y:
            n += 1
        else:
            break
    return n


def encode_qa_pair(
    tok,
    q: str,
    a: str,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    p_txt = make_qa_prompt(tok, q)
    full_txt = p_txt + a.strip() + (tok.eos_token or "")
    p_ids = tok(p_txt, add_special_tokens=False).input_ids
    f_ids = tok(full_txt, add_special_tokens=False).input_ids
    inp = torch.tensor([f_ids], dtype=torch.long, device=device)
    labels = inp.clone()
    p_len = min(len(p_ids), max(0, len(f_ids) - 1))
    labels[:, :p_len] = -100
    return inp, labels, p_len


def load_causal_lm(model_name: str, dtype: torch.dtype, device_map: str = "cuda"):
    """Compatible across transformers 4.48+ and 5.x (disables custom kernels on Windows without triton)."""
    from transformers import AutoModelForCausalLM

    last_err: Optional[Exception] = None
    for kwargs in (
        {"torch_dtype": dtype, "device_map": device_map, "use_kernels": False},
        {"dtype": dtype, "device_map": device_map, "use_kernels": False},
        {"torch_dtype": dtype, "device_map": device_map},
        {"dtype": dtype, "device_map": device_map},
    ):
        try:
            return AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
        except TypeError as exc:
            last_err = exc
    raise last_err if last_err is not None else RuntimeError(f"Failed to load model: {model_name}")


# ---------------------------------------------------------------------------
# State Snapshots and Batched Evaluation Helpers
# ---------------------------------------------------------------------------
def snapshot_state(model: nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def restore_state(model: nn.Module, snap: dict[str, torch.Tensor]) -> None:
    with torch.no_grad():
        for k, v in model.state_dict().items():
            v.copy_(snap[k], non_blocking=v.is_cuda)
    if torch.cuda.is_available() and next(model.parameters()).is_cuda:
        torch.cuda.synchronize()


@torch.no_grad()
def batched_generate(
    model: nn.Module,
    tok,
    prompts: list[str],
    max_new_tokens: int = 20,
    bsz: int = 24,
) -> list[str]:
    model.eval()
    device = next(model.parameters()).device
    orig_side = tok.padding_side
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    preds: list[str] = []
    for i in range(0, len(prompts), bsz):
        chunk = prompts[i : i + bsz]
        enc = tok(chunk, return_tensors="pt", padding=True, truncation=True, max_length=1024).to(device)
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


def summarize_qa_scores(f1s: list[float], ems: list[float]) -> dict[str, Any]:
    """Compute overall F1/EM plus Early-25 and Late-25 F1 (scales cleanly for smaller streams)."""
    n = len(f1s)
    if n == 0:
        return {"f1": 0.0, "em": 0.0, "early_25_f1": 0.0, "late_25_f1": 0.0, "f1s": []}
    q = min(25, max(1, n // 4))
    return {
        "f1": round(100.0 * float(np.mean(f1s)), 2),
        "em": round(100.0 * float(np.mean(ems)), 2),
        "early_25_f1": round(100.0 * float(np.mean(f1s[:q])), 2),
        "late_25_f1": round(100.0 * float(np.mean(f1s[-q:])), 2),
        "f1s": f1s,
    }


@torch.no_grad()
def eval_qa_detailed(
    model: nn.Module,
    tok,
    items: list[dict[str, Any]],
    q_key: str = "q",
    bsz: int = 16,
) -> dict[str, Any]:
    prompts = [make_qa_prompt(tok, x[q_key]) for x in items]
    preds = batched_generate(model, tok, prompts, max_new_tokens=20, bsz=bsz)
    f1s, ems = [], []
    for x, p in zip(items, preds):
        f1, em = token_f1(p, x["aliases"])
        f1s.append(f1)
        ems.append(em)
    res = summarize_qa_scores(f1s, ems)
    res["preds"] = preds
    return res


@torch.no_grad()
def eval_mmlu(model: nn.Module, tok, items: list[dict[str, Any]], bsz: int = 8) -> float:
    model.eval()
    device = next(model.parameters()).device
    orig_side = tok.padding_side
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    letter_ids = [tok.encode(l, add_special_tokens=False)[0] for l in ("A", "B", "C", "D")]
    letter_t = torch.tensor(letter_ids, dtype=torch.long, device=device)
    prompts = [make_mmlu_prompt(tok, x) for x in items]
    correct = 0
    for i in range(0, len(prompts), bsz):
        chunk = prompts[i : i + bsz]
        enc = tok(chunk, return_tensors="pt", padding=True, truncation=True, max_length=1024).to(device)
        logits = model(**enc, use_cache=False).logits[:, -1, :]
        preds = logits.index_select(1, letter_t).argmax(dim=-1).cpu().tolist()
        for p, x in zip(preds, items[i : i + bsz]):
            if p == x["answer"]:
                correct += 1
    tok.padding_side = orig_side
    return round(100.0 * correct / max(1, len(items)), 2)


@torch.no_grad()
def cache_base_wt_logprobs(
    model: nn.Module,
    wt_val_ids: torch.Tensor,
    kl_chunks: int = 12,
    bsz: int = 2,
) -> list[torch.Tensor]:
    """Caches exact full-vocab base log_softmax [bsz, T-1, V] in float16 on CPU for exact KL."""
    model.eval()
    device = next(model.parameters()).device
    sub = wt_val_ids[:kl_chunks]
    cache: list[torch.Tensor] = []
    for i in range(0, sub.shape[0], bsz):
        b = sub[i : i + bsz].to(device)
        logits = model(input_ids=b, use_cache=False).logits[:, :-1, :].float()
        lp = F.log_softmax(logits, dim=-1).to(torch.float16).cpu()
        cache.append(lp)
    return cache


@torch.no_grad()
def eval_wt_ppl_and_kl(
    model: nn.Module,
    wt_val_ids: torch.Tensor,
    base_lp_cache: list[torch.Tensor],
    bsz: int = 2,
) -> tuple[float, float]:
    model.eval()
    device = next(model.parameters()).device
    loss_sum, n_tok = 0.0, 0
    kl_sum, kl_tok = 0.0, 0
    for ci, i in enumerate(range(0, wt_val_ids.shape[0], bsz)):
        b = wt_val_ids[i : i + bsz].to(device)
        out = model(input_ids=b, labels=b, use_cache=False)
        nt = b.shape[0] * (b.shape[1] - 1)
        loss_sum += float(out.loss.item()) * nt
        n_tok += nt
        if ci < len(base_lp_cache):
            log_q = F.log_softmax(out.logits[:, :-1, :].float(), dim=-1)
            log_p = base_lp_cache[ci].to(device).float()
            p = log_p.exp()
            kl = (p * (log_p - log_q)).sum(dim=-1).clamp(min=0.0)
            kl_sum += float(kl.sum().item())
            kl_tok += int(kl.numel())
    ppl = round(float(math.exp(min(20.0, loss_sum / max(1, n_tok)))), 3)
    kl_mean = round(kl_sum / max(1, kl_tok), 5)
    return ppl, kl_mean


# ---------------------------------------------------------------------------
# Dataset Loaders (Salesforce/wikitext + cais/mmlu + TriviaQA)
# ---------------------------------------------------------------------------
def load_stratified_mmlu(per_subject: int = 10) -> list[dict[str, Any]]:
    from datasets import load_dataset

    ds = load_dataset("cais/mmlu", "all", split="test")
    by_subj: dict[str, list[dict[str, Any]]] = {}
    for row in ds:
        s = row["subject"]
        lst = by_subj.setdefault(s, [])
        if len(lst) < per_subject:
            lst.append(
                {
                    "subject": s,
                    "question": row["question"],
                    "choices": list(row["choices"]),
                    "answer": int(row["answer"]),
                }
            )
    out: list[dict[str, Any]] = []
    for s in sorted(by_subj.keys()):
        out.extend(by_subj[s])
    return out


def load_wt_val(tok, n_chunks: int = 32, seqlen: int = 128) -> torch.Tensor:
    from datasets import load_dataset

    wt = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="validation")
    txt = "\n".join([r["text"] for r in wt if len(r["text"].strip()) > 60])
    ids = tok(txt, return_tensors="pt", add_special_tokens=False).input_ids[0]
    return ids[: n_chunks * seqlen].view(n_chunks, seqlen)


@torch.no_grad()
def compute_bg_stats(
    model: nn.Module,
    tok,
    cache_path: str,
    bg_chunks: int = 64,
    bg_seqlen: int = 128,
) -> dict[str, Any]:
    if os.path.exists(cache_path):
        return torch.load(cache_path, map_location="cpu", weights_only=True)
    from datasets import load_dataset

    print(f"Computing Salesforce/wikitext background SwiGLU energy ({bg_chunks}x{bg_seqlen} tokens)...", flush=True)
    t0 = time.time()
    device = next(model.parameters()).device
    layers = _get_decoder_layers(model)
    n_layers = len(layers)
    d_ff = _get_down_proj(layers[0]).in_features
    wt = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train[:4000]")
    txt = "\n".join([r["text"] for r in wt if len(r["text"].strip()) > 60])
    ids = tok(txt, return_tensors="pt", add_special_tokens=False).input_ids[0]
    ids = ids[: bg_chunks * bg_seqlen].view(bg_chunks, bg_seqlen)

    e2_sum = torch.zeros((n_layers, d_ff), dtype=torch.float64, device=device)
    n_tok = 0
    hooks = []
    for li, layer in enumerate(layers):
        def mk(idx: int):
            def fn(_m, inp, _out):
                a = inp[0].detach().float().reshape(-1, d_ff)
                e2_sum[idx] += a.pow(2).sum(dim=0).double()
            return fn
        hooks.append(_get_down_proj(layer).register_forward_hook(mk(li)))

    was_training = model.training
    model.eval()
    try:
        for i in range(0, bg_chunks, 2):
            b = ids[i : i + 2].to(device)
            n_tok += b.numel()
            model(input_ids=b, use_cache=False)
    finally:
        for h in hooks:
            h.remove()
        model.train(was_training)

    stats = {"bg_e2": (e2_sum / max(1, n_tok)).float().cpu(), "n_tok": n_tok}
    os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
    torch.save(stats, cache_path)
    print(f"Saved bg_stats in {time.time() - t0:.1f}s -> {cache_path}", flush=True)
    return stats


@torch.no_grad()
def prepare_tqa_100(model: nn.Module, tok, cache_path: str, n_unknown: int = 100) -> dict[str, Any]:
    if os.path.exists(cache_path):
        with open(cache_path) as f:
            d = json.load(f)
        if len(d.get("unknown", [])) >= n_unknown:
            return d
    from datasets import load_dataset

    print(f"Preparing N={n_unknown} strictly-unknown + 150 known TriviaQA split...", flush=True)
    raw = load_dataset("mandarjoshi/trivia_qa", "rc.nocontext", split="validation[:3000]")
    cand = []
    for row in raw:
        q = row["question"].strip()
        a = row["answer"]["value"].strip()
        aliases = list(dict.fromkeys([a] + list(row["answer"].get("aliases", []))))
        if q and a and 2 <= len(a) <= 60:
            cand.append({"q": q, "a": a, "aliases": aliases})
    preds = batched_generate(model, tok, [make_qa_prompt(tok, x["q"]) for x in cand], max_new_tokens=20, bsz=24)
    unknown, known = [], []
    for x, p in zip(cand, preds):
        f1, _ = token_f1(p, x["aliases"])
        if f1 == 0.0 and len(unknown) < n_unknown:
            unknown.append(x)
        elif f1 >= 0.8 and len(known) < 150:
            known.append(x)
        if len(unknown) >= n_unknown and len(known) >= 150:
            break
    out = {"unknown": unknown, "known": known}
    os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
    with open(cache_path, "w") as f:
        json.dump(out, f, indent=2)
    return out


# ---------------------------------------------------------------------------
# Method 1: WONM v2 and Ablations via DenseWONM (FP32 Sparse-Delta + w_scale)
# ---------------------------------------------------------------------------
class _RandomSlotDenseWONM(DenseWONM):
    """DenseWONM ablation with uniformly random unlocked slot selection (isolating activation routing)."""

    def __init__(self, model: nn.Module, config: WONMConfig, seed: int = 42):
        super().__init__(model, config)
        self._rng = torch.Generator(device=self.device).manual_seed(seed)

    def _select_slots(self, cur_e2: torch.Tensor) -> dict[int, torch.Tensor]:
        total_slots = self.n_layers * self.d_ff
        k_req = min(max(0, int(self.cfg.top_k)), total_slots)
        if k_req == 0:
            return {}
        locked = self.hub_shield | (self.usage_count >= self.cfg.c_max)
        rand_scores = torch.rand((self.n_layers, self.d_ff), generator=self._rng, device=self.device)
        sc = rand_scores.masked_fill(locked, -1.0)
        by_layer: dict[int, list[int]] = {}
        if self.cfg.alloc_policy in ("per_layer", "mid_band"):
            n_act = len(self.active_layers)
            per_l = k_req // n_act
            rem = k_req - per_l * n_act
            for idx_a, li in enumerate(self.active_layers):
                k_l = per_l + (1 if idx_a < rem else 0)
                if k_l <= 0:
                    continue
                vals, cols = torch.topk(sc[li], min(k_l, self.d_ff))
                chosen = [c for v, c in zip(vals.cpu().tolist(), cols.cpu().tolist()) if v > 0.0]
                if chosen:
                    by_layer[li] = chosen
        else:
            vals, flat_idx = torch.topk(sc.reshape(-1), k_req)
            for v, fi in zip(vals.cpu().tolist(), flat_idx.cpu().tolist()):
                if v > 0.0:
                    by_layer.setdefault(fi // self.d_ff, []).append(fi % self.d_ff)
        return {
            li: torch.tensor(cols, dtype=torch.long, device=self.device)
            for li, cols in by_layer.items()
        }


def run_wonm_qa(
    model: nn.Module,
    tok,
    stream: list[dict[str, Any]],
    bg_e2: torch.Tensor,
    method: str,
    top_k: int,
    scale: float,
    c_max: int,
    alloc: str = "global",
    max_lr: float = 0.75,
    seed: int = 42,
    per_layer_norm: bool = True,
    scale_by_weight_rms: bool = True,
) -> dict[str, Any]:
    """Run WONM v2 (or static_idf / sparse_rand_wo ablation) via DenseWONM."""
    device = next(model.parameters()).device
    use_shield = method.startswith("wonm")
    eff_beta = 0.0 if method == "static_idf" else 2.0
    cfg = WONMConfig(
        top_k=top_k,
        step_scale=scale,
        max_lr=max_lr,
        per_layer_norm=per_layer_norm,
        steps_per_example=3,
        stop_loss=0.05,
        c_max=c_max,
        bg_protect_quantile=0.85 if use_shield else 1.0,
        beta_stream=eff_beta,
        gamma_floor=0.01,
        alloc_policy=alloc,
        token_scope="full",
        scale_by_weight_rms=scale_by_weight_rms,
        ref_weight_rms=0.025,
    )
    ctrl = _RandomSlotDenseWONM(model, cfg, seed=seed) if method == "sparse_rand_wo" else DenseWONM(model, cfg)
    ctrl.set_background_energy(bg_e2)

    prompt_prefix = compute_prompt_prefix_len(tok)
    for item in stream:
        inp, labels, p_end = encode_qa_pair(tok, item["q"], item["a"], device=device)
        p_start = min(prompt_prefix, max(0, inp.shape[1] - 2))
        ctrl.learn_example(inp, labels, prompt_start=p_start, prompt_end=p_end)

    diag = {
        "unique_slots": int((ctrl.usage_count > 0).sum().item()),
        "max_slot_hits": int(ctrl.usage_count.max().item()),
        "mean_w_rms": round(float(ctrl.mean_w_rms), 6),
        "w_scale": round(float(ctrl.w_scale), 4),
    }
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return diag


# ---------------------------------------------------------------------------
# Method 2: Seeded LoRA Baseline (Deterministic PEFT Init)
# ---------------------------------------------------------------------------
def run_lora_qa(
    model: nn.Module,
    tok,
    stream: list[dict[str, Any]],
    lr: float,
    bsz: int,
    epochs: int,
    seed: int = 42,
):
    from peft import LoraConfig, get_peft_model

    device = next(model.parameters()).device
    was_training = model.training
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
    )
    pm = get_peft_model(model, cfg)
    pm.train()
    tr = [p for p in pm.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(tr, lr=lr, weight_decay=0.0)
    try:
        for start in range(0, len(stream), bsz):
            chunk = [encode_qa_pair(tok, x["q"], x["a"], device=device) for x in stream[start : start + bsz]]
            for ep in range(epochs):
                opt.zero_grad(set_to_none=True)
                avg_l = 0.0
                for inp, labels, _ in chunk:
                    loss = pm(input_ids=inp, labels=labels, use_cache=False).loss / float(len(chunk))
                    lv = float(loss.item())
                    if not math.isfinite(lv):
                        avg_l = float("nan")
                        break
                    avg_l += lv
                    loss.backward()
                if not math.isfinite(avg_l):
                    break
                torch.nn.utils.clip_grad_norm_(tr, 1.0)
                opt.step()
                if ep > 0 and avg_l < 0.05:
                    break
        merged = pm.merge_and_unload()
        merged.train(was_training)
    finally:
        del opt
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return merged


# ---------------------------------------------------------------------------
# Method 3: Faithful AdamW LiT Across ALL Transformer nn.Linear Modules
# ---------------------------------------------------------------------------
def run_lit_qa(
    model: nn.Module,
    tok,
    stream: list[dict[str, Any]],
    lr: float = 3e-4,
    coord_frac: float = 0.001,
    steps_per_example: int = 3,
    seed: int = 42,
    encoded_stream: Optional[list[tuple[torch.Tensor, torch.Tensor, int]]] = None,
) -> dict[str, Any]:
    """
    Faithful LiT Random Sparse Coordinate Baseline (Lei et al., arXiv:2611.41224):
      Updates a fixed, uniformly random coordinate subset (`coord_frac` across ALL
      transformer `nn.Linear` modules: attention + MLP) via exact AdamW
      (`beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.0`) with global
      `clip_grad_norm_(1.0)`, matching `wonm_redteam_audit.py`.

      Uses `register_post_accumulate_grad_hook` and 1D sparse FP32 optimizer states
      only on active coordinates, giving mathematically exact AdamW equivalence at
      <150 MB VRAM overhead (runs cleanly on 12 GB GPUs such as RTX 3060).
    """
    device = next(model.parameters()).device
    was_training = model.training
    layers = _get_decoder_layers(model)

    for p in model.parameters():
        p.requires_grad_(False)

    gen = torch.Generator(device=device).manual_seed(seed)
    entries: list[dict[str, Any]] = []
    handles = []
    n_active_coords = 0
    n_linear_modules = 0

    for layer in layers:
        for _name, mod in layer.named_modules():
            if isinstance(mod, nn.Linear):
                n_linear_modules += 1
                m = torch.rand(mod.weight.shape, generator=gen, device=device) < coord_frac
                idx = m.reshape(-1).nonzero(as_tuple=False).squeeze(-1)
                if idx.numel() == 0:
                    continue
                mod.weight.requires_grad_(True)
                w0 = mod.weight.detach().reshape(-1).index_select(0, idx).float().clone()
                g_buf = torch.zeros_like(w0)
                entries.append(
                    {
                        "param": mod.weight,
                        "idx": idx,
                        "w0": w0,
                        "delta": torch.zeros_like(w0),
                        "m": torch.zeros_like(w0),
                        "v": torch.zeros_like(w0),
                        "g": g_buf,
                    }
                )
                n_active_coords += int(idx.numel())

                def make_hook(idx_t: torch.Tensor, grad_buf: torch.Tensor):
                    def _hook(p: torch.Tensor) -> None:
                        if p.grad is not None:
                            grad_buf.add_(p.grad.detach().reshape(-1).index_select(0, idx_t).float())
                            p.grad = None
                    return _hook

                handles.append(mod.weight.register_post_accumulate_grad_hook(make_hook(idx, g_buf)))

    beta1, beta2, eps = 0.9, 0.999, 1e-8
    step_t = 0
    model.train()
    try:
        seq = (
            encoded_stream
            if encoded_stream is not None
            else [encode_qa_pair(tok, item["q"], item["a"], device=device) for item in stream]
        )
        for inp, labels, _ in seq:
            inp_d, lbl_d = inp.to(device), labels.to(device)
            for st in range(steps_per_example):
                for e in entries:
                    e["g"].zero_()
                loss = model(input_ids=inp_d, labels=lbl_d, use_cache=False).loss
                lv = float(loss.item())
                if not math.isfinite(lv):
                    break
                if st > 0 and lv < 0.05:
                    break
                loss.backward()
                if not entries:
                    continue
                with torch.no_grad():
                    sq_norm = 0.0
                    finite_ok = True
                    for e in entries:
                        if not torch.isfinite(e["g"]).all():
                            finite_ok = False
                            break
                        sq_norm += float(e["g"].pow(2).sum().item())
                    if not finite_ok or not math.isfinite(sq_norm):
                        continue
                    gnorm = math.sqrt(sq_norm)
                    clip_coef = min(1.0, 1.0 / (gnorm + 1e-6))
                    step_t += 1
                    bc1 = 1.0 - (beta1 ** step_t)
                    bc2 = 1.0 - (beta2 ** step_t)
                    step_size = lr / bc1
                    sqrt_bc2 = math.sqrt(bc2)
                    for e in entries:
                        g = e["g"] * clip_coef
                        e["m"].mul_(beta1).add_(g, alpha=1.0 - beta1)
                        e["v"].mul_(beta2).addcmul_(g, g, value=1.0 - beta2)
                        denom = (e["v"].sqrt() / sqrt_bc2).add_(eps)
                        e["delta"].addcdiv_(e["m"], denom, value=-step_size)
                        w_flat = e["param"].data.reshape(-1)
                        w_flat.index_copy_(0, e["idx"], (e["w0"] + e["delta"]).to(e["param"].dtype))
    finally:
        for h in handles:
            h.remove()
        entries.clear()
        for p in model.parameters():
            p.requires_grad_(False)
            p.grad = None
        model.train(was_training)
        if device.type == "cuda":
            torch.cuda.empty_cache()

    return {
        "lit_active_coords": n_active_coords,
        "lit_linear_modules": n_linear_modules,
        "coord_frac": coord_frac,
    }


# ---------------------------------------------------------------------------
# Fast Self-Contained CPU Verification (--cpu-check)
# ---------------------------------------------------------------------------
def run_cpu_check() -> int:
    """Verify faithful AdamW LiT equivalence, DenseWONM BF16 high-RMS progress, and Early/Late-25 metrics on CPU."""
    import types

    class _Attn(nn.Module):
        def __init__(self, d: int):
            super().__init__()
            self.q_proj = nn.Linear(d, d, bias=False)
            self.k_proj = nn.Linear(d, d, bias=False)
            self.v_proj = nn.Linear(d, d, bias=False)
            self.o_proj = nn.Linear(d, d, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            q, k, v = self.q_proj(x), self.k_proj(x), self.v_proj(x)
            y = F.scaled_dot_product_attention(q.unsqueeze(1), k.unsqueeze(1), v.unsqueeze(1), is_causal=True).squeeze(1)
            return self.o_proj(y)

    class _MLP(nn.Module):
        def __init__(self, d: int, d_ff: int):
            super().__init__()
            self.gate_proj = nn.Linear(d, d_ff, bias=False)
            self.up_proj = nn.Linear(d, d_ff, bias=False)
            self.down_proj = nn.Linear(d_ff, d, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))

    class _Layer(nn.Module):
        def __init__(self, d: int, d_ff: int):
            super().__init__()
            self.norm1 = nn.RMSNorm(d)
            self.attn = _Attn(d)
            self.norm2 = nn.RMSNorm(d)
            self.mlp = _MLP(d, d_ff)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x = x + self.attn(self.norm1(x))
            return x + self.mlp(self.norm2(x))

    class _TinyLM(nn.Module):
        def __init__(self, vocab: int = 64, d: int = 16, d_ff: int = 32, n_layers: int = 3):
            super().__init__()
            self.model = nn.Module()
            self.model.embed_tokens = nn.Embedding(vocab, d)
            self.model.layers = nn.ModuleList([_Layer(d, d_ff) for _ in range(n_layers)])
            self.lm_head = nn.Linear(d, vocab, bias=False)

        def forward(self, input_ids: torch.Tensor, labels: Optional[torch.Tensor] = None, use_cache: bool = False):
            h = self.model.embed_tokens(input_ids)
            for layer in self.model.layers:
                h = layer(h)
            logits = self.lm_head(h)
            loss = None
            if labels is not None:
                loss = F.cross_entropy(
                    logits[:, :-1, :].reshape(-1, logits.size(-1)),
                    labels[:, 1:].reshape(-1),
                    ignore_index=-100,
                )
            return types.SimpleNamespace(logits=logits, loss=loss)

    # 1. Exact mathematical equivalence: sparse-indexed AdamW LiT vs dense masked torch.optim.AdamW
    torch.manual_seed(77)
    m_sparse = _TinyLM()
    m_dense = _TinyLM()
    m_dense.load_state_dict(m_sparse.state_dict())

    encoded = []
    for _ in range(3):
        inp = torch.randint(0, 64, (1, 10))
        lbl = inp.clone()
        lbl[:, :5] = -100
        encoded.append((inp, lbl, 5))

    lit_diag = run_lit_qa(m_sparse, None, [], lr=5e-3, coord_frac=0.15, steps_per_example=3, seed=42, encoded_stream=encoded)
    assert lit_diag["lit_linear_modules"] == 3 * 7, f"Expected 21 nn.Linear modules, got {lit_diag['lit_linear_modules']}"
    assert lit_diag["lit_active_coords"] > 0

    # Dense reference matching wonm_redteam_audit.py verbatim
    for p in m_dense.parameters():
        p.requires_grad_(False)
    gen_ref = torch.Generator(device="cpu").manual_seed(42)
    ref_params, ref_masks = [], []
    for layer in _get_decoder_layers(m_dense):
        for _, mod in layer.named_modules():
            if isinstance(mod, nn.Linear):
                mod.weight.requires_grad_(True)
                ref_params.append(mod.weight)
                ref_masks.append(torch.rand(mod.weight.shape, generator=gen_ref, device="cpu") < 0.15)
    opt_ref = torch.optim.AdamW(ref_params, lr=5e-3, weight_decay=0.0)
    m_dense.train()
    for inp, lbl, _ in encoded:
        for st in range(3):
            opt_ref.zero_grad(set_to_none=True)
            loss = m_dense(input_ids=inp, labels=lbl, use_cache=False).loss
            if st > 0 and float(loss.item()) < 0.05:
                break
            loss.backward()
            with torch.no_grad():
                for p, mask in zip(ref_params, ref_masks):
                    if p.grad is not None:
                        p.grad.mul_(mask)
            torch.nn.utils.clip_grad_norm_(ref_params, 1.0)
            opt_ref.step()

    max_lit_diff = max(
        float((p1 - p2).abs().max().item())
        for p1, p2 in zip(m_sparse.state_dict().values(), m_dense.state_dict().values())
    )
    assert max_lit_diff < 1e-6, f"Sparse-indexed AdamW LiT diverged from dense AdamW: max_diff={max_lit_diff}"

    # 2. DenseWONM + _RandomSlotDenseWONM on high-RMS BF16 model (zero underflow + bitwise restore)
    torch.manual_seed(88)
    m_bf16 = _TinyLM(vocab=64, d=16, d_ff=32, n_layers=4)
    with torch.no_grad():
        for layer in m_bf16.model.layers:
            w = layer.mlp.down_proj.weight
            w.mul_(0.12 / max(float(w.float().pow(2).mean().sqrt().item()), 1e-8))
    m_bf16 = m_bf16.to(torch.bfloat16)
    snap = snapshot_state(m_bf16)

    for variant in ("wonm_perlayer", "static_idf", "sparse_rand_wo"):
        restore_state(m_bf16, snap)
        cfg = WONMConfig(
            top_k=12,
            step_scale=0.30,
            max_lr=0.75,
            per_layer_norm=True,
            steps_per_example=4,
            c_max=999 if variant == "static_idf" else 1,
            bg_protect_quantile=0.85 if variant == "wonm_perlayer" else 1.0,
            beta_stream=0.0 if variant == "static_idf" else 2.0,
            alloc_policy="per_layer" if variant == "wonm_perlayer" else "global",
            scale_by_weight_rms=True,
            ref_weight_rms=0.025,
        )
        ctrl = _RandomSlotDenseWONM(m_bf16, cfg, seed=42) if variant == "sparse_rand_wo" else DenseWONM(m_bf16, cfg)
        ctrl.calibrate_background([torch.randint(0, 64, (2, 10)) for _ in range(3)])
        assert abs(ctrl.w_scale - (0.12 / 0.025)) < 0.25
        inp, lbl, p_end = encoded[0]
        info = ctrl.learn_example(inp, lbl, prompt_start=0, prompt_end=p_end)
        assert info["n_claimed"] == 12
        assert info["loss_after"] < info["loss_before"], f"{variant} failed BF16 progress: {info}"
        ctrl.restore_original_weights()
        for name, param in m_bf16.state_dict().items():
            assert torch.equal(param, snap[name]), f"Bitwise undo failed for {variant} on {name}"

    # 3. Early-25 / Late-25 summary metric check on N=100 scores
    fake_f1s = [1.0] * 25 + [0.5] * 50 + [0.2] * 25
    fake_ems = [1.0] * 25 + [0.0] * 75
    s100 = summarize_qa_scores(fake_f1s, fake_ems)
    assert s100["early_25_f1"] == 100.0
    assert s100["late_25_f1"] == 20.0
    assert s100["f1"] == 55.0

    print(
        f"[PASS] CPU check verified:\n"
        f"  1. Faithful AdamW LiT across all {lit_diag['lit_linear_modules']} transformer nn.Linear modules "
        f"(max diff vs dense AdamW = {max_lit_diff:.2e} < 1e-6)\n"
        f"  2. DenseWONM (wonm_perlayer, static_idf, sparse_rand_wo) on high-RMS BF16 "
        f"(w_scale ~= 4.8, zero underflow, bitwise restore exact)\n"
        f"  3. Early-25 / Late-25 recall summary (Early-25={s100['early_25_f1']}%, Late-25={s100['late_25_f1']}%)"
    )
    return 0


# ---------------------------------------------------------------------------
# Main 3-Seed Benchmark Suite
# ---------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cpu-check", action="store_true", help="Run fast CPU verification of LiT, DenseWONM, and metrics")
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--workdir", default=str(_REPO_ROOT))
    ap.add_argument("--seeds", default="42,43,44")
    ap.add_argument("--n-unknown", type=int, default=100)
    ap.add_argument("--out", default="", help="Optional explicit output JSON path")
    args = ap.parse_args()

    if args.cpu_check:
        return run_cpu_check()

    from transformers import AutoTokenizer

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    tag = args.model.replace("/", "_").lower()
    res_dir = os.path.join(args.workdir, "results")
    os.makedirs(res_dir, exist_ok=True)
    bg_path = os.path.join(res_dir, f"bg_docbt_{tag}.pt")
    split_path = os.path.join(res_dir, f"tqa{args.n_unknown}_ms_{tag}.json")
    out_path = args.out if args.out else os.path.join(res_dir, f"multiseed_v2_3x_{tag}.json")

    print(f"Loading {args.model} for 3-seed v2 statistical suite ({seeds})...", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    model = load_causal_lm(args.model, dtype=torch.bfloat16, device_map="cuda")

    bg_stats = compute_bg_stats(model, tok, bg_path, bg_chunks=64, bg_seqlen=128)
    tqa = prepare_tqa_100(model, tok, split_path, n_unknown=args.n_unknown)
    mmlu_items = load_stratified_mmlu(per_subject=10)
    wt_val_ids = load_wt_val(tok, n_chunks=32, seqlen=128)
    base_lp_cache = cache_base_wt_logprobs(model, wt_val_ids, kl_chunks=12, bsz=2)
    snap = snapshot_state(model)

    base_known = eval_qa_detailed(model, tok, tqa["known"], q_key="q")["f1"]
    base_mmlu = eval_mmlu(model, tok, mmlu_items)
    base_ppl, base_kl = eval_wt_ppl_and_kl(model, wt_val_ids, base_lp_cache, bsz=2)
    print(f"[BASE] Known={base_known}% | MMLU-570={base_mmlu}% | PPL={base_ppl} | KL={base_kl}\n", flush=True)

    methods = [
        ("lora_bsz1_2e-5",      "lora", {"lr": 2e-5, "bsz": 1, "epochs": 3}),
        ("lora_mb8_1e-4",       "lora", {"lr": 1e-4, "bsz": 8, "epochs": 4}),
        ("lit_rand_coord_3e-4", "lit",  {"lr": 3e-4, "frac": 0.001, "steps": 3}),
        ("lit_rand_coord_1e-3", "lit",  {"lr": 1e-3, "frac": 0.001, "steps": 3}),
        ("sparse_rand_wo",      "wonm", {"m": "sparse_rand_wo", "k": 512, "s": 0.35, "c": 1, "alloc": "global"}),
        ("static_idf",          "wonm", {"m": "static_idf",     "k": 512, "s": 0.30, "c": 999, "alloc": "global"}),
        ("wonm_global_k256",    "wonm", {"m": "wonm",           "k": 256, "s": 0.30, "c": 1, "alloc": "global"}),
        ("wonm_global_k512",    "wonm", {"m": "wonm",           "k": 512, "s": 0.30, "c": 1, "alloc": "global"}),
        ("wonm_perlayer_k512",  "wonm", {"m": "wonm",           "k": 512, "s": 0.35, "c": 1, "alloc": "per_layer"}),
    ]

    out: dict[str, Any] = {
        "model": args.model,
        "version": "multiseed_v2",
        "seeds": seeds,
        "n_unknown": args.n_unknown,
        "n_mmlu": len(mmlu_items),
        "base": {"known": base_known, "mmlu": base_mmlu, "ppl": base_ppl, "kl": base_kl},
        "per_seed": {},
        "summary": {},
    }

    summary_keys = (
        "new_f1",
        "early_25_f1",
        "late_25_f1",
        "known_f1",
        "known_forget_pct",
        "mmlu_acc",
        "wt_ppl",
        "wt_kl",
    )

    for name, kind, kw in methods:
        seed_rows = []
        for s in seeds:
            stream = list(tqa["unknown"][: args.n_unknown])
            random.Random(s).shuffle(stream)
            restore_state(model, snap)
            t0 = time.time()
            diag: dict[str, Any] = {}
            if kind == "lora":
                model = run_lora_qa(model, tok, stream, lr=kw["lr"], bsz=kw["bsz"], epochs=kw["epochs"], seed=s)
            elif kind == "lit":
                diag = run_lit_qa(
                    model,
                    tok,
                    stream,
                    lr=kw["lr"],
                    coord_frac=kw["frac"],
                    steps_per_example=kw["steps"],
                    seed=s,
                )
            else:
                diag = run_wonm_qa(
                    model,
                    tok,
                    stream,
                    bg_stats["bg_e2"],
                    kw["m"],
                    kw["k"],
                    kw["s"],
                    kw["c"],
                    alloc=kw["alloc"],
                    seed=s,
                )
            tr_s = round(time.time() - t0, 1)
            new_res = eval_qa_detailed(model, tok, stream, q_key="q")
            kn = eval_qa_detailed(model, tok, tqa["known"], q_key="q")["f1"]
            mmlu = eval_mmlu(model, tok, mmlu_items)
            ppl, kl = eval_wt_ppl_and_kl(model, wt_val_ids, base_lp_cache, bsz=2)
            kn_drop = round(100.0 * (base_known - kn) / max(1e-6, base_known), 2)
            row = {
                "seed": s,
                "train_sec": tr_s,
                "new_f1": new_res["f1"],
                "early_25_f1": new_res["early_25_f1"],
                "late_25_f1": new_res["late_25_f1"],
                "known_f1": kn,
                "known_forget_pct": kn_drop,
                "mmlu_acc": mmlu,
                "wt_ppl": ppl,
                "wt_kl": kl,
                **diag,
            }
            seed_rows.append(row)
            print(
                f"  [{name:19s} s={s}] ({tr_s:4.1f}s) NEW={row['new_f1']:5.1f}% "
                f"(E25={row['early_25_f1']:5.1f}% L25={row['late_25_f1']:5.1f}%) | "
                f"Known={kn:5.1f}% ({kn_drop:+5.1f}%) | MMLU570={mmlu:5.1f}% | PPL={ppl:.2f} | KL={kl:.5f}",
                flush=True,
            )

        out["per_seed"][name] = seed_rows
        summ = {}
        for k in summary_keys:
            vals = [r[k] for r in seed_rows]
            summ[k] = {
                "mean": round(float(np.mean(vals)), 4),
                "std": round(float(np.std(vals, ddof=1) if len(vals) > 1 else 0.0), 4),
            }
        out["summary"][name] = summ
        print(
            f"=> SUMMARY [{name:19s}] NEW={summ['new_f1']['mean']:.1f}+/-{summ['new_f1']['std']:.1f}% "
            f"(E25={summ['early_25_f1']['mean']:.1f}+/-{summ['early_25_f1']['std']:.1f}% "
            f"L25={summ['late_25_f1']['mean']:.1f}+/-{summ['late_25_f1']['std']:.1f}%) | "
            f"Forget={summ['known_forget_pct']['mean']:.1f}+/-{summ['known_forget_pct']['std']:.1f}% | "
            f"MMLU570={summ['mmlu_acc']['mean']:.1f}+/-{summ['mmlu_acc']['std']:.1f}% | "
            f"KL={summ['wt_kl']['mean']:.5f}+/-{summ['wt_kl']['std']:.5f}\n",
            flush=True,
        )
        with open(out_path, "w") as f:
            json.dump(out, f, indent=2)

    print(f"=== 3-SEED STATISTICAL SUITE (v2) COMPLETE -> {out_path} ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
