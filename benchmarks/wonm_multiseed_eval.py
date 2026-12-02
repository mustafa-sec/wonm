#!/usr/bin/env python3
"""
3-Seed Statistical Rigor Benchmark for WONM (`wonm_multiseed_eval.py`)
======================================================================

Runs 3 independent stream-order permutations (`--seeds 42,43,44`) on `Qwen/Qwen3-4B`
(N=100 strictly-unknown TriviaQA facts, zero replay) and computes exact `mean ± std`
across:
  - New Recall (Exact F1, Early-25, Late-25)
  - Same-Domain Forgetting (Known-150 F1 & % drop)
  - General Intelligence (MMLU-570: 10 stratified items x 57 subjects)
  - Exact Distribution Drift (`KL(p_base || p_post)` on WikiText-103 + PPL)

Baselines vs WONM:
  - `lora_bsz1_2e-5`
  - `lora_mb8_1e-4`
  - `lit_rand_coord` (Lei et al., arXiv:2611.41224)
  - `sparse_rand_wo`
  - `static_idf` (SMF-style static background IDF)
  - `wonm_global_k256` (clipped trust-region, c=1)
  - `wonm_global_k512` (clipped trust-region, c=1)
  - `wonm_perlayer_k512` (layer-balanced, clipped trust-region, c=1)

Designed for 12 GB GPUs (RTX 3060) or DGX Spark with zero OOM risk.
"""
from pathlib import Path
import argparse
import json
import math
import os
import random
import time

import numpy as np
import torch
from datasets import load_dataset
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from wonm_doc_breakthrough import (
    batched_generate,
    cache_base_wt_logprobs,
    compute_bg_stats,
    encode_qa_pair,
    eval_mmlu,
    eval_qa_list,
    eval_wt_ppl_and_kl,
    get_decoder_layers,
    get_down_proj,
    load_stratified_mmlu,
    load_wt_val,
    make_qa_prompt,
    nonzero_layer_median,
    restore_state,
    snapshot_state,
    token_f1,
)


@torch.no_grad()
def prepare_tqa_100(model, tok, cache_path: str, n_unknown: int = 100) -> dict:
    if os.path.exists(cache_path):
        with open(cache_path) as f:
            d = json.load(f)
        if len(d.get("unknown", [])) >= n_unknown:
            return d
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
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    with open(cache_path, "w") as f:
        json.dump(out, f, indent=2)
    return out


def run_wonm_qa(
    model, tok, stream: list[dict], bg_e2: torch.Tensor,
    method: str, top_k: int, scale: float, c_max: int,
    alloc: str = "global", max_lr: float = 0.8, seed: int = 42,
):
    layers = get_decoder_layers(model)
    n_layers = len(layers)
    down_mods = [get_down_proj(l) for l in layers]
    down_params = [m.weight for m in down_mods]
    d_ff = down_mods[0].in_features

    for p in model.parameters():
        p.requires_grad_(False)
    for p in down_params:
        p.requires_grad_(True)

    bg_e2_gpu = bg_e2.cuda().float()
    med_bg = nonzero_layer_median(bg_e2_gpu)
    use_shield = method.startswith("wonm")
    hub_shield = (bg_e2_gpu > torch.quantile(bg_e2_gpu, 0.85, dim=1, keepdim=True)) if use_shield else torch.zeros_like(bg_e2_gpu, dtype=torch.bool)
    stream_e2_sum = torch.zeros((n_layers, d_ff), dtype=torch.float32, device="cuda")
    usage = torch.zeros((n_layers, d_ff), dtype=torch.int32, device="cuda")
    cur_e2 = torch.zeros((n_layers, d_ff), dtype=torch.float32, device="cuda")
    cap = [False]
    cur_s = [0]

    hooks = []
    for li, mod in enumerate(down_mods):
        def mk(idx):
            def fn(_m, inp, _out):
                if cap[0]:
                    cur_e2[idx] = inp[0][:, cur_s[0]:, :].detach().float().reshape(-1, d_ff).pow(2).mean(dim=0)
            return fn
        hooks.append(mod.register_forward_hook(mk(li)))

    sys_skip = max(0, len(tok(make_qa_prompt(tok, ""), add_special_tokens=False).input_ids) - 10)
    rng = torch.Generator(device="cuda").manual_seed(seed)
    model.train()

    for fi, item in enumerate(stream):
        inp, labels, _ = encode_qa_pair(tok, item["q"], item["a"])
        cur_s[0] = min(sys_skip, max(0, inp.shape[1] - 4))
        eff_beta = 0.0 if method == "static_idf" else 2.0
        stream_mean = (stream_e2_sum / float(fi)) if fi > 0 else torch.zeros_like(bg_e2_gpu)
        base_denom = bg_e2_gpu + eff_beta * stream_mean + 0.01 * med_bg
        locked = hub_shield | (usage >= c_max)

        for p in down_params:
            p.grad = None
        cap[0] = True
        loss = model(input_ids=inp, labels=labels, use_cache=False).loss
        cap[0] = False
        loss.backward()

        if method == "sparse_rand_wo":
            sc = torch.rand((n_layers, d_ff), generator=rng, device="cuda").masked_fill(locked, -1.0)
        else:
            sc = (cur_e2 / base_denom).masked_fill(locked, -1.0)

        by_layer_t = {}
        if alloc == "per_layer":
            per_l = max(1, top_k // n_layers)
            rem = top_k - per_l * n_layers
            for li in range(n_layers):
                kl = per_l + (1 if li < rem else 0)
                vals, cols = torch.topk(sc[li], min(kl, d_ff))
                valid = vals > 0.0
                if valid.any():
                    by_layer_t[li] = cols[valid]
                    usage[li, cols[valid]] += 1
        else:
            vals, flat_idx = torch.topk(sc.reshape(-1), top_k)
            tmp = {}
            for v, f_i in zip(vals.cpu().tolist(), flat_idx.cpu().tolist()):
                if v > 0.0:
                    tmp.setdefault(f_i // d_ff, []).append(f_i % d_ff)
            for li, cols in tmp.items():
                ct = torch.tensor(cols, dtype=torch.long, device="cuda")
                by_layer_t[li] = ct
                usage[li, ct] += 1

        stream_e2_sum += cur_e2
        for st in range(1, 4):
            if st > 1:
                if float(loss.item()) < 0.05:
                    break
                for p in down_params:
                    p.grad = None
                loss = model(input_ids=inp, labels=labels, use_cache=False).loss
                if float(loss.item()) < 0.05:
                    break
                loss.backward()
            with torch.no_grad():
                norm2 = sum(float(down_params[li].grad[:, cols].float().pow(2).sum().item()) for li, cols in by_layer_t.items())
                gn = math.sqrt(norm2)
                if gn > 1e-12:
                    step = min(max_lr, scale / gn)
                    for li, cols in by_layer_t.items():
                        down_params[li].data[:, cols] -= (step * down_params[li].grad[:, cols].float()).to(down_params[li].dtype)

    for h in hooks:
        h.remove()
    for p in model.parameters():
        p.grad = None
    torch.cuda.empty_cache()


def run_lora_qa(model, tok, stream: list[dict], lr: float, bsz: int, epochs: int):
    cfg = LoraConfig(
        r=16, lora_alpha=32,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.0, bias="none", task_type="CAUSAL_LM",
    )
    pm = get_peft_model(model, cfg)
    pm.train()
    tr = [p for p in pm.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(tr, lr=lr, weight_decay=0.0)
    for start in range(0, len(stream), bsz):
        chunk = [encode_qa_pair(tok, x["q"], x["a"]) for x in stream[start:start + bsz]]
        for ep in range(epochs):
            opt.zero_grad(set_to_none=True)
            avg_l = 0.0
            for inp, labels, _ in chunk:
                loss = pm(input_ids=inp, labels=labels, use_cache=False).loss / float(len(chunk))
                avg_l += float(loss.item())
                loss.backward()
            torch.nn.utils.clip_grad_norm_(tr, 1.0)
            opt.step()
            if ep > 0 and avg_l < 0.05:
                break
    merged = pm.merge_and_unload()
    del opt
    torch.cuda.empty_cache()
    return merged


def run_lit_qa(model, tok, stream: list[dict], lr: float = 5e-4, coord_frac: float = 0.001, seed: int = 42):
    """Memory-lean LiT random sparse coordinate baseline on down_proj/MLP (fits 12 GB VRAM cleanly)."""
    layers = get_decoder_layers(model)
    for p in model.parameters():
        p.requires_grad_(False)
    down_params = [get_down_proj(l).weight for l in layers]
    gen = torch.Generator(device="cuda").manual_seed(seed)
    masks = []
    for p in down_params:
        p.requires_grad_(True)
        masks.append(torch.rand(p.shape, generator=gen, device="cuda") < coord_frac)
    opt = torch.optim.SGD(down_params, lr=lr, momentum=0.0)
    model.train()
    for item in stream:
        inp, labels, _ = encode_qa_pair(tok, item["q"], item["a"])
        for st in range(3):
            opt.zero_grad(set_to_none=True)
            loss = model(input_ids=inp, labels=labels, use_cache=False).loss
            if st > 0 and float(loss.item()) < 0.05:
                break
            loss.backward()
            with torch.no_grad():
                for p, m in zip(down_params, masks):
                    if p.grad is not None:
                        p.grad.mul_(m)
            torch.nn.utils.clip_grad_norm_(down_params, 1.0)
            opt.step()
    del opt, masks
    for p in model.parameters():
        p.requires_grad_(False)
        p.grad = None
    torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--workdir", default=str(Path(__file__).resolve().parent.parent))
    ap.add_argument("--seeds", default="42,43,44")
    args = ap.parse_args()

    seeds = [int(s) for s in args.seeds.split(",")]
    tag = args.model.replace("/", "_").lower()
    res_dir = os.path.join(args.workdir, "results")
    os.makedirs(res_dir, exist_ok=True)
    bg_path = os.path.join(res_dir, f"bg_docbt_{tag}.pt")
    split_path = os.path.join(res_dir, f"tqa100_ms_{tag}.json")
    out_path = os.path.join(res_dir, f"multiseed_3x_{tag}.json")

    print(f"Loading {args.model} for 3-seed statistical suite ({seeds})...", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model)
    try:
        model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map="cuda", use_kernels=False)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map="cuda")

    bg_stats = compute_bg_stats(model, tok, bg_path, bg_chunks=64, bg_seqlen=128)
    tqa = prepare_tqa_100(model, tok, split_path, n_unknown=100)
    mmlu_items = load_stratified_mmlu(per_subject=10)  # 570 items!
    wt_val_ids = load_wt_val(tok, n_chunks=32, seqlen=128)
    base_lp_cache = cache_base_wt_logprobs(model, wt_val_ids, kl_chunks=12, bsz=2)
    snap = snapshot_state(model)

    base_known = eval_qa_list(model, tok, tqa["known"], q_key="q")["f1"]
    base_mmlu = eval_mmlu(model, tok, mmlu_items)
    base_ppl, base_kl = eval_wt_ppl_and_kl(model, wt_val_ids, base_lp_cache, bsz=2)
    print(f"[BASE] Known={base_known}% | MMLU-570={base_mmlu}% | PPL={base_ppl} | KL={base_kl}\n", flush=True)

    methods = [
        ("lora_bsz1_2e-5",     "lora", {"lr": 2e-5, "bsz": 1, "epochs": 3}),
        ("lora_mb8_1e-4",      "lora", {"lr": 1e-4, "bsz": 8, "epochs": 4}),
        ("lit_rand_sgd_0.05",  "lit",  {"lr": 0.05, "frac": 0.002}),
        ("sparse_rand_wo",     "wonm", {"m": "sparse_rand_wo", "k": 512, "s": 0.35, "c": 1, "alloc": "global"}),
        ("static_idf",         "wonm", {"m": "static_idf",     "k": 512, "s": 0.30, "c": 999, "alloc": "global"}),
        ("wonm_global_k256",   "wonm", {"m": "wonm",           "k": 256, "s": 0.30, "c": 1, "alloc": "global"}),
        ("wonm_global_k512",   "wonm", {"m": "wonm",           "k": 512, "s": 0.30, "c": 1, "alloc": "global"}),
        ("wonm_perlayer_k512", "wonm", {"m": "wonm",           "k": 512, "s": 0.35, "c": 1, "alloc": "per_layer"}),
    ]

    out = {"model": args.model, "seeds": seeds, "n_mmlu": len(mmlu_items), "base": {"known": base_known, "mmlu": base_mmlu, "ppl": base_ppl, "kl": base_kl}, "per_seed": {}, "summary": {}}

    for name, kind, kw in methods:
        seed_rows = []
        for s in seeds:
            stream = list(tqa["unknown"][:100])
            random.Random(s).shuffle(stream)
            restore_state(model, snap)
            t0 = time.time()
            if kind == "lora":
                model = run_lora_qa(model, tok, stream, lr=kw["lr"], bsz=kw["bsz"], epochs=kw["epochs"])
            elif kind == "lit":
                run_lit_qa(model, tok, stream, lr=kw["lr"], coord_frac=kw["frac"], seed=s)
            else:
                run_wonm_qa(model, tok, stream, bg_stats["bg_e2"], kw["m"], kw["k"], kw["s"], kw["c"], alloc=kw["alloc"], seed=s)
            tr_s = round(time.time() - t0, 1)
            new_res = eval_qa_list(model, tok, stream, q_key="q")
            kn = eval_qa_list(model, tok, tqa["known"], q_key="q")["f1"]
            mmlu = eval_mmlu(model, tok, mmlu_items)
            ppl, kl = eval_wt_ppl_and_kl(model, wt_val_ids, base_lp_cache, bsz=2)
            kn_drop = round(100.0 * (base_known - kn) / max(1e-6, base_known), 2)
            row = {"seed": s, "train_sec": tr_s, "new_f1": new_res["f1"], "known_f1": kn, "known_forget_pct": kn_drop, "mmlu_acc": mmlu, "wt_ppl": ppl, "wt_kl": kl}
            seed_rows.append(row)
            print(f"  [{name:18s} s={s}] ({tr_s:4.1f}s) NEW={row['new_f1']:5.1f}% | Known={kn:5.1f}% ({kn_drop:+5.1f}%) | MMLU570={mmlu:5.1f}% | PPL={ppl:.2f} | KL={kl:.5f}", flush=True)

        out["per_seed"][name] = seed_rows
        summ = {}
        for k in ("new_f1", "known_f1", "known_forget_pct", "mmlu_acc", "wt_ppl", "wt_kl"):
            vals = [r[k] for r in seed_rows]
            summ[k] = {"mean": round(float(np.mean(vals)), 4), "std": round(float(np.std(vals, ddof=1) if len(vals) > 1 else 0.0), 4)}
        out["summary"][name] = summ
        print(
            f"=> SUMMARY [{name:18s}] NEW={summ['new_f1']['mean']:.1f}±{summ['new_f1']['std']:.1f}% | "
            f"Forget={summ['known_forget_pct']['mean']:.1f}±{summ['known_forget_pct']['std']:.1f}% | "
            f"MMLU570={summ['mmlu_acc']['mean']:.1f}±{summ['mmlu_acc']['std']:.1f}% | "
            f"KL={summ['wt_kl']['mean']:.5f}±{summ['wt_kl']['std']:.5f}\n",
            flush=True,
        )
        with open(out_path, "w") as f:
            json.dump(out, f, indent=2)

    print(f"=== 3-SEED STATISTICAL SUITE COMPLETE -> {out_path} ===", flush=True)


if __name__ == "__main__":
    main()
