#!/usr/bin/env python3
"""
Probe #1: Does a standard pretrained SwiGLU LLM (Qwen3-4B / Qwen3-8B / MoE)
natively function as a Sparse Key-Value Memory Bank?

Measures:
  1. Per-layer SwiGLU activation sparsity & background energy E_bg[l, j] on WikiText-103.
  2. Background residual covariance C_bg[l] effective rank / null-space capacity.
  3. Per-fact Energy-TF-IDF Specificity: Spec(l, j) = E_fact / (E_bg + eps)
     across 20 distinct TriviaQA facts:
       - Top-k specificity ratios (how much higher does a neuron fire on the new fact vs bg?)
       - Plasticity-to-Forgetting energy ratio (new-fact energy share vs bg energy share!)
       - Pairwise Jaccard overlap between top-k neurons of DIFFERENT facts!
       - Layer-wise concentration of the most fact-specific neurons.
"""
from pathlib import Path
import os, json, time, math, argparse
import torch
import numpy as np
from transformers import AutoTokenizer, AutoModelForCausalLM
from datasets import load_dataset


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--bg-chunks", type=int, default=128)
    ap.add_argument("--bg-seqlen", type=int, default=256)
    ap.add_argument("--n-facts", type=int, default=20)
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent.parent / "results" / "probe_swiglu_qwen3_4b.json"))
    args = ap.parse_args()

    t0 = time.time()
    print(f"Loading {args.model}...")
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map="cuda"
    )
    model.eval()

    n_layers = len(model.model.layers)
    d_model = model.config.hidden_size
    d_ff = model.config.intermediate_size
    print(f"Loaded in {time.time()-t0:.1f}s: L={n_layers}, d={d_model}, d_ff={d_ff}, total_slots={n_layers*d_ff:,}")

    # Load background corpus (WikiText-103 train)
    wt = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train[:4000]")
    bg_text = "\n".join([r["text"] for r in wt if len(r["text"].strip()) > 60])
    bg_ids = tok(bg_text, return_tensors="pt", add_special_tokens=False).input_ids[0]
    n_tok_need = args.bg_chunks * args.bg_seqlen
    bg_ids = bg_ids[:n_tok_need].view(args.bg_chunks, args.bg_seqlen)
    print(f"Background corpus: {bg_ids.shape[0]} chunks x {bg_ids.shape[1]} = {bg_ids.numel():,} tokens")

    # Accumulators
    bg_e2 = torch.zeros((n_layers, d_ff), dtype=torch.float64, device="cuda")
    bg_abs = torch.zeros((n_layers, d_ff), dtype=torch.float64, device="cuda")
    bg_act_frac = torch.zeros((n_layers, d_ff), dtype=torch.float64, device="cuda")
    bg_rms_sum = torch.zeros(n_layers, dtype=torch.float64, device="cuda")
    bg_cov = [torch.zeros((d_model, d_model), dtype=torch.float64, device="cuda") for _ in range(n_layers)]
    bg_n_tok = 0

    mode = ["bg"]
    cur_e2 = None
    cur_n = [0]

    hooks = []
    for li, layer in enumerate(model.model.layers):
        def make_down_hook(idx):
            def fn(mod, inp, out):
                a = inp[0].detach().float()  # [B, T, d_ff]
                a2 = a.reshape(-1, d_ff)
                if mode[0] == "bg":
                    sq = a2.pow(2)
                    bg_e2[idx] += sq.sum(dim=0).double()
                    bg_abs[idx] += a2.abs().sum(dim=0).double()
                    # Per-token RMS threshold for "actively firing"
                    rms = sq.mean(dim=-1, keepdim=True).sqrt()
                    bg_rms_sum[idx] += rms.sum().double()
                    bg_act_frac[idx] += (a2.abs() > 0.5 * rms).float().sum(dim=0).double()
                else:
                    cur_e2[idx] += a2.pow(2).sum(dim=0).double()
            return fn

        def make_gate_hook(idx):
            def fn(mod, inp, out):
                if mode[0] == "bg":
                    x = inp[0].detach().float().reshape(-1, d_model)
                    bg_cov[idx] += (x.T @ x).double()
            return fn

        hooks.append(layer.mlp.down_proj.register_forward_hook(make_down_hook(li)))
        hooks.append(layer.mlp.gate_proj.register_forward_hook(make_gate_hook(li)))

    # 1. Background pass
    t1 = time.time()
    bsz = 8
    with torch.no_grad():
        for i in range(0, args.bg_chunks, bsz):
            batch = bg_ids[i:i+bsz].cuda()
            model(input_ids=batch, use_cache=False)
            bg_n_tok += batch.numel()
    bg_e2 /= bg_n_tok
    bg_abs /= bg_n_tok
    bg_act_frac /= bg_n_tok
    bg_rms = (bg_rms_sum / bg_n_tok).cpu().numpy()
    print(f"Background pass done in {time.time()-t1:.1f}s ({bg_n_tok:,} tokens)")

    # Analyze covariance effective rank / null-space dimensions
    cov_stats = []
    for li in range(n_layers):
        C = (bg_cov[li] / bg_n_tok).cpu()
        evals = torch.linalg.eigvalsh(C).flip(0).clamp(min=0)
        tot = evals.sum().item() + 1e-12
        csum = torch.cumsum(evals, dim=0) / tot
        r95 = int((csum < 0.95).sum().item()) + 1
        r99 = int((csum < 0.99).sum().item()) + 1
        r999 = int((csum < 0.999).sum().item()) + 1
        # Effective rank (exp of entropy)
        p = (evals / tot).clamp(min=1e-15)
        erank = float(torch.exp(-(p * p.log()).sum()).item())
        cov_stats.append({
            "layer": li,
            "erank": round(erank, 1),
            "r95": r95,
            "r99": r99,
            "r999": r999,
            "null_pct_99": round(100.0 * (d_model - r99) / d_model, 1),
            "null_pct_999": round(100.0 * (d_model - r999) / d_model, 1),
            "bg_act_frac_mean": round(float(bg_act_frac[li].mean().item()), 4),
            "bg_e2_p10": float(torch.quantile(bg_e2[li].float(), 0.10).item()),
            "bg_e2_p50": float(torch.quantile(bg_e2[li].float(), 0.50).item()),
            "bg_e2_p99": float(torch.quantile(bg_e2[li].float(), 0.99).item()),
        })
    print(f"Cov stats L0={cov_stats[0]} | L18={cov_stats[n_layers//2]} | L{n_layers-1}={cov_stats[-1]}")

    # Free cov memory
    del bg_cov
    torch.cuda.empty_cache()

    # 2. Per-fact Specificity Probe on TriviaQA
    tqa = load_dataset("mandarjoshi/trivia_qa", "rc.nocontext", split=f"validation[:{args.n_facts}]")
    mode[0] = "fact"
    eps = 1e-6

    # Compute per-layer normalized background energy for fair cross-layer comparison
    # Also compute global specificity: E_fact / (E_bg + eps * median_E_bg)
    med_bg = bg_e2.median(dim=1, keepdim=True).values
    denom = bg_e2 + 0.01 * med_bg

    top_sets = {k: [] for k in [256, 1024, 4096]}
    fact_summaries = []
    layer_top1024_counts = np.zeros(n_layers, dtype=np.int64)

    for fi, row in enumerate(tqa):
        q = row["question"].strip()
        a = row["answer"]["value"].strip()
        text = f"Question: {q}\nAnswer: {a}"
        ids = tok(text, return_tensors="pt").input_ids.cuda()
        cur_e2 = torch.zeros((n_layers, d_ff), dtype=torch.float64, device="cuda")
        with torch.no_grad():
            model(input_ids=ids, use_cache=False)
        cur_e2 /= ids.numel()

        spec = (cur_e2 / denom).float()  # [L, d_ff]
        flat_spec = spec.reshape(-1)
        flat_fact_e = cur_e2.float().reshape(-1)
        flat_bg_e = bg_e2.float().reshape(-1)
        tot_fact_e = flat_fact_e.sum().item() + 1e-12
        tot_bg_e = flat_bg_e.sum().item() + 1e-12

        fsum = {"idx": fi, "n_tok": int(ids.numel()), "q": q[:80], "a": a[:40]}
        for k in [256, 1024, 4096]:
            vals, idxs = torch.topk(flat_spec, k)
            fact_share = flat_fact_e[idxs].sum().item() / tot_fact_e
            bg_share = flat_bg_e[idxs].sum().item() / tot_bg_e
            fsum[f"top{k}"] = {
                "min_spec": round(float(vals[-1].item()), 2),
                "med_spec": round(float(vals[k//2].item()), 2),
                "max_spec": round(float(vals[0].item()), 2),
                "fact_e_pct": round(100.0 * fact_share, 3),
                "bg_e_pct": round(100.0 * bg_share, 4),
                "selectivity_x": round(fact_share / (bg_share + 1e-12), 1),
            }
            top_sets[k].append(set(idxs.cpu().tolist()))
            if k == 1024:
                layers_hit = (idxs // d_ff).cpu().numpy()
                for lh in layers_hit:
                    layer_top1024_counts[lh] += 1
        fact_summaries.append(fsum)

    for h in hooks:
        h.remove()

    # Pairwise Jaccard overlap across distinct facts
    overlap_stats = {}
    for k in [256, 1024, 4096]:
        jacs = []
        for i in range(len(top_sets[k])):
            for j in range(i + 1, len(top_sets[k])):
                inter = len(top_sets[k][i] & top_sets[k][j])
                union = len(top_sets[k][i] | top_sets[k][j])
                jacs.append(inter / union)
        overlap_stats[f"top{k}"] = {
            "mean_jaccard_pct": round(100.0 * float(np.mean(jacs)), 3),
            "max_jaccard_pct": round(100.0 * float(np.max(jacs)), 3),
            "mean_fact_e_pct": round(float(np.mean([f[f"top{k}"]["fact_e_pct"] for f in fact_summaries])), 3),
            "mean_bg_e_pct": round(float(np.mean([f[f"top{k}"]["bg_e_pct"] for f in fact_summaries])), 4),
            "mean_selectivity_x": round(float(np.mean([f[f"top{k}"]["selectivity_x"] for f in fact_summaries])), 1),
            "mean_med_spec": round(float(np.mean([f[f"top{k}"]["med_spec"] for f in fact_summaries])), 1),
        }

    out = {
        "model": args.model,
        "n_layers": n_layers,
        "d_model": d_model,
        "d_ff": d_ff,
        "total_slots": n_layers * d_ff,
        "bg_tokens": bg_n_tok,
        "overlap_and_selectivity": overlap_stats,
        "layer_top1024_counts": layer_top1024_counts.tolist(),
        "cov_stats": cov_stats,
        "sample_facts": fact_summaries[:5],
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)

    print("\n=== SUMMARY: NATIVE SWIGLU SPARSE MEMORY PHYSICS ===")
    for k, st in overlap_stats.items():
        print(f"  {k}: med_spec={st['mean_med_spec']}x | fact_energy={st['mean_fact_e_pct']}% vs bg_energy={st['mean_bg_e_pct']}% (selectivity={st['mean_selectivity_x']}x) | inter-fact Jaccard={st['mean_jaccard_pct']}%")
    print("Layer top-1024 counts:", layer_top1024_counts.tolist())
    print(f"Saved -> {args.out}")


if __name__ == "__main__":
    main()
