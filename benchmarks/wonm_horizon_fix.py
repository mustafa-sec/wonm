#!/usr/bin/env python3
"""
WONM Algorithmic Upgrade & 1,000-Fact Cliff-Elimination Benchmark (wonm_horizon_fix.py)

Tests the exact algorithmic fixes diagnosed from the t=500 -> t=1,000 cliff on Qwen3-4B
(complementary to `verify_capacity_law_1000.py`, using the exact same cached 1,000-fact split):

  1. Clipped Trust-Region Sparse SGD:
       Replaces unbounded `scale / gnorm` (which amplifies near-zero gradients on dormant/low-act
       slots into full-size norm explosions as slots saturate) with:
           sc = min(max_lr, scale / (gnorm + 1e-12))
       and per-layer Frobenius-norm budgeting so early layers cannot blow up downstream activations.

  2. Soft Capacity Rollover (`usage_decay` instead of forced dead-neuron writes):
       Hard `c_max=1` at 86% fill forces late facts onto dormant neurons (`a_j ~ 0`).
       Soft reuse damping `score / (1 + alpha * usage)^2` with a minimum activation gate keeps
       strictly disjoint slots while capacity is abundant, and gracefully reuses high-affinity
       active slots rather than blasting dead neurons once saturated.

  3. Layer-Balanced (`per_layer` / `mid_band`) + Prompt-Only Key Selection at t=1,000:
       Eliminates the L31..L35 exhaustion bottleneck and locks onto question/prompt keys rather
       than answer-surface neurons.

Zero conflict with active scripts; writes to `results/v6_horizon_fix_<tag>.json`.
"""
from pathlib import Path
import argparse
import json
import math
import os
import time

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from cl_bench_v2 import (
    encode_fact_example,
    load_stratified_mmlu,
    load_wt_val,
    make_qa_prompt,
    restore_state,
    snapshot_state,
)
from scale_1000_qwen3_4b import eval_checkpoint


def nonzero_layer_median(bg_e2: torch.Tensor) -> torch.Tensor:
    """Compute per-layer median over strictly positive entries (safe for sparse models)."""
    L = bg_e2.shape[0]
    meds = []
    for li in range(L):
        row = bg_e2[li].reshape(-1)
        pos = row[row > 0]
        if pos.numel() > 0:
            meds.append(pos.median().clamp(min=1e-8))
        else:
            meds.append(torch.tensor(1e-6, device=bg_e2.device, dtype=bg_e2.dtype))
    return torch.stack(meds).view(L, 1)


def select_slots_v2(
    cur_e2: torch.Tensor,
    bg_e2: torch.Tensor,
    stream_mean: torch.Tensor,
    med_bg: torch.Tensor,
    hub_shield: torch.Tensor,
    usage_count: torch.Tensor,
    top_k: int,
    c_max: int,
    alloc_policy: str = "global",
    beta_stream: float = 2.0,
    soft_alpha: float = 0.0,
    min_act_rel: float = 0.0,
    mid_band_range: tuple[float, float] = (0.25, 0.80),
) -> dict[int, torch.Tensor]:
    """
    Upgraded slot selector supporting:
      - hard write-once (`soft_alpha == 0`, `usage_count >= c_max`)
      - soft capacity rollover (`soft_alpha > 0`, damping by `1 / (1 + soft_alpha * usage)^2`)
      - minimum activation gate (`cur_e2 >= min_act_rel * med_bg` with fallback)
      - layer-allocation policies: 'global', 'per_layer', 'mid_band', 'zscore'
    """
    n_layers, d_ff = cur_e2.shape
    base_denom = bg_e2 + beta_stream * stream_mean + 0.01 * med_bg
    raw_scores = cur_e2 / base_denom

    if soft_alpha > 0.0:
        # Soft exponential/quadratic collision damping — preserves near-write-once when
        # abundant slots exist, but avoids blasting completely dead (a_j ~ 0) neurons at >80% fill!
        usage_pen = (1.0 + soft_alpha * usage_count.float()).pow(2)
        raw_scores = raw_scores / usage_pen
        locked = hub_shield | (usage_count >= c_max)
    else:
        locked = hub_shield | (usage_count >= c_max)

    if min_act_rel > 0.0:
        dead_mask = cur_e2 < (min_act_rel * med_bg)
        # Only apply dead_mask where enough live unlocked slots remain
        live_avail = (~locked) & (~dead_mask)
        if int(live_avail.sum().item()) >= top_k:
            locked = locked | dead_mask

    l_lo = int(round(mid_band_range[0] * n_layers))
    l_hi = max(l_lo + 1, int(round(mid_band_range[1] * n_layers)))
    active_layers = list(range(l_lo, l_hi)) if alloc_policy == "mid_band" else list(range(n_layers))

    by_layer_t: dict[int, torch.Tensor] = {}
    if alloc_policy in ("per_layer", "mid_band"):
        per_l = max(1, top_k // len(active_layers))
        rem = top_k - per_l * len(active_layers)
        for idx_a, li in enumerate(active_layers):
            k_l = per_l + (1 if idx_a < rem else 0)
            sc_l = raw_scores[li].masked_fill(locked[li], -1.0)
            _, cols = torch.topk(sc_l, min(k_l, d_ff))
            # Filter out any masked (-1.0) slots if a layer is 100% exhausted
            valid = sc_l[cols] > 0.0
            if valid.any():
                by_layer_t[li] = cols[valid]
    elif alloc_policy == "zscore":
        log_s = torch.log(raw_scores.clamp(min=1e-12))
        mu = log_s.mean(dim=1, keepdim=True)
        sd = log_s.std(dim=1, keepdim=True).clamp(min=1e-6)
        z = ((log_s - mu) / sd).masked_fill(locked, -1e9)
        _, flat_idx = torch.topk(z.reshape(-1), top_k)
        tmp: dict[int, list[int]] = {}
        for fi in flat_idx.cpu().tolist():
            li, ci = fi // d_ff, fi % d_ff
            if not bool(locked[li, ci].item()):
                tmp.setdefault(li, []).append(ci)
        by_layer_t = {li: torch.tensor(cols, dtype=torch.long, device=cur_e2.device) for li, cols in tmp.items()}
    else:
        sc = raw_scores.masked_fill(locked, -1.0)
        _, flat_idx = torch.topk(sc.reshape(-1), top_k)
        tmp = {}
        for fi in flat_idx.cpu().tolist():
            li, ci = fi // d_ff, fi % d_ff
            if float(sc[li, ci].item()) > 0.0:
                tmp.setdefault(li, []).append(ci)
        by_layer_t = {li: torch.tensor(cols, dtype=torch.long, device=cur_e2.device) for li, cols in tmp.items()}

    return by_layer_t


def apply_clipped_sparse_step(
    down_params: list[torch.nn.Parameter],
    by_layer_t: dict[int, torch.Tensor],
    step_scale: float,
    max_lr: float = 1.0,
    per_layer_norm: bool = False,
    layer_w_rms: list[float] | None = None,
) -> dict[str, float]:
    """
    Clipped Trust-Region Sparse SGD:
      - Never amplifies tiny dead-neuron gradients beyond `max_lr`!
      - Optional `per_layer_norm` prevents early layers from receiving disproportionate
        logit-amplified jumps when late layers fill up.
    """
    if not by_layer_t:
        return {"gnorm": 0.0, "eff_scale": 0.0, "clipped": 0.0}

    with torch.no_grad():
        if per_layer_norm:
            n_active_l = len(by_layer_t)
            per_l_budget = step_scale / math.sqrt(max(1, n_active_l))
            tot_norm2 = 0.0
            clipped_any = 0.0
            for li, cols in by_layer_t.items():
                g = down_params[li].grad[:, cols].float()
                gn = float(g.pow(2).sum().item())
                tot_norm2 += gn
                gn_sqrt = math.sqrt(gn)
                if gn_sqrt <= 1e-12:
                    continue
                # Scale budget gently by layer's weight RMS ratio if provided
                l_bud = per_l_budget * (layer_w_rms[li] if layer_w_rms is not None else 1.0)
                raw_sc = l_bud / gn_sqrt
                sc = min(max_lr, raw_sc)
                if raw_sc > max_lr:
                    clipped_any = 1.0
                down_params[li].data[:, cols] -= (sc * g).to(down_params[li].dtype)
            return {"gnorm": math.sqrt(tot_norm2), "eff_scale": per_l_budget, "clipped": clipped_any}
        else:
            norm2 = sum(
                float(down_params[li].grad[:, cols].float().pow(2).sum().item())
                for li, cols in by_layer_t.items()
            )
            gnorm = math.sqrt(norm2)
            if gnorm <= 1e-12:
                return {"gnorm": 0.0, "eff_scale": 0.0, "clipped": 1.0}
            raw_sc = step_scale / gnorm
            sc = min(max_lr, raw_sc)
            clipped = 1.0 if raw_sc > max_lr else 0.0
            for li, cols in by_layer_t.items():
                g = down_params[li].grad[:, cols].float()
                down_params[li].data[:, cols] -= (sc * g).to(down_params[li].dtype)
            return {"gnorm": gnorm, "eff_scale": sc * gnorm, "clipped": clipped}


def run_trajectory(
    model,
    tok,
    s1000: list[dict],
    splits: dict,
    bg_e2_gpu: torch.Tensor,
    med_bg: torch.Tensor,
    hub_shield: torch.Tensor,
    mmlu_items: list[dict],
    wt_val_ids: torch.Tensor,
    base_eval: dict,
    qa_sys_skip: int,
    cfg: dict,
    checkpoints: list[int],
) -> dict:
    n_layers = len(model.model.layers)
    d_ff = model.config.intermediate_size
    n_unshielded = int((~hub_shield).sum().item())

    for p in model.parameters():
        p.requires_grad_(False)
    down_params = [layer.mlp.down_proj.weight for layer in model.model.layers]
    for p in down_params:
        p.requires_grad_(True)

    # Relative layer weight RMS (normalized to mean 1.0) so per-layer norm respects natural layer scale
    raw_rms = [float(p.detach().float().pow(2).mean().sqrt().item()) for p in down_params]
    mean_rms = sum(raw_rms) / max(1, len(raw_rms))
    layer_w_rms = [r / max(1e-8, mean_rms) for r in raw_rms]

    stream_e2_sum = torch.zeros((n_layers, d_ff), dtype=torch.float32, device="cuda")
    usage_count = torch.zeros((n_layers, d_ff), dtype=torch.int32, device="cuda")
    cur_e2 = torch.zeros((n_layers, d_ff), dtype=torch.float32, device="cuda")
    cap_state = {"on": False, "start": 0, "end": None}

    hooks = []
    for li, layer in enumerate(model.model.layers):
        def mk(idx):
            def fn(mod, inp, out):
                if cap_state["on"]:
                    s, e = cap_state["start"], cap_state["end"]
                    sl = inp[0][:, s:e, :] if e is not None else inp[0][:, s:, :]
                    if sl.shape[1] == 0:
                        sl = inp[0][:, -1:, :]
                    cur_e2[idx] = sl.detach().float().reshape(-1, d_ff).pow(2).mean(dim=0)
            return fn
        hooks.append(layer.mlp.down_proj.register_forward_hook(mk(li)))

    t_start = time.time()
    n_clipped = 0
    layer_hits = np.zeros(n_layers, dtype=np.int64)
    traj = {"config": cfg, "points": []}
    print(f"\n--- Horizon Fix Trajectory: {cfg['name']} {cfg} ---", flush=True)

    model.train()
    for idx, item in enumerate(s1000, 1):
        inp, labels, p_len = encode_fact_example(tok, item, "qa_chat")
        s0 = min(qa_sys_skip, max(0, inp.shape[1] - 4))
        e0 = max(s0 + 1, p_len) if cfg["token_scope"] == "prompt" else None

        stream_mean = (stream_e2_sum / float(idx - 1)) if idx > 1 else torch.zeros_like(bg_e2_gpu)

        for p in down_params:
            p.grad = None
        cap_state["on"], cap_state["start"], cap_state["end"] = True, s0, e0
        loss = model(input_ids=inp, labels=labels, use_cache=False).loss
        cap_state["on"] = False
        loss.backward()

        by_layer_t = select_slots_v2(
            cur_e2=cur_e2,
            bg_e2=bg_e2_gpu,
            stream_mean=stream_mean,
            med_bg=med_bg,
            hub_shield=hub_shield,
            usage_count=usage_count,
            top_k=cfg["top_k"],
            c_max=cfg["c_max"],
            alloc_policy=cfg["alloc_policy"],
            soft_alpha=cfg["soft_alpha"],
            min_act_rel=cfg["min_act_rel"],
        )
        stream_e2_sum += cur_e2
        for li, cols in by_layer_t.items():
            usage_count[li, cols] += 1
            layer_hits[li] += int(cols.numel())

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
            step_info = apply_clipped_sparse_step(
                down_params=down_params,
                by_layer_t=by_layer_t,
                step_scale=cfg["scale"],
                max_lr=cfg["max_lr"],
                per_layer_norm=cfg["per_layer_norm"],
                layer_w_rms=layer_w_rms if cfg["per_layer_norm"] else None,
            )
            if step_info["clipped"] > 0:
                n_clipped += 1

        if idx in checkpoints:
            ev = eval_checkpoint(model, tok, s1000[:idx], splits, mmlu_items, wt_val_ids, do_gsm=(idx == 1000))
            k_drop = round(100.0 * (base_eval["known_f1"] - ev["known_f1"]) / max(1e-6, base_eval["known_f1"]), 1)
            ev["known_forget_pct"] = k_drop
            ev["mmlu_drop_pp"] = round(base_eval["mmlu_acc"] - ev["mmlu_acc"], 2)
            ev["unique_slots"] = int((usage_count > 0).sum().item())
            ev["unique_fill_pct"] = round(100.0 * ev["unique_slots"] / max(1, n_unshielded), 1)
            ev["max_slot_hits"] = int(usage_count.max().item())
            ev["n_clipped_steps"] = n_clipped
            ev["last5_layer_pct"] = round(100.0 * float(layer_hits[-5:].sum()) / max(1, int(layer_hits.sum())), 1)
            ev["elapsed_sec"] = round(time.time() - t_start, 1)
            traj["points"].append(ev)
            print(
                f"  [t={idx:4d} uniq={ev['unique_fill_pct']:4.1f}% maxH={ev['max_slot_hits']} L[-5:]={ev['last5_layer_pct']:4.1f}% clip={n_clipped}] "
                f"({ev['elapsed_sec']:5.1f}s) NEW={ev['new_f1']:5.1f}% (E100={ev['early100_f1']:4.1f} L100={ev['late100_f1']:4.1f}) | "
                f"Known={ev['known_f1']:5.1f}% ({k_drop:+5.1f}%) | MMLU={ev['mmlu_acc']:5.1f}% | GSM={ev['gsm_acc']} | PPL={ev['wt_ppl']:.2f}",
                flush=True,
            )
            model.train()

    for h in hooks:
        h.remove()
    for p in model.parameters():
        p.grad = None
    torch.cuda.empty_cache()
    return traj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--workdir", default=str(Path(__file__).resolve().parent.parent))
    args = ap.parse_args()

    tag = args.model.replace("/", "_").lower()
    splits_path = os.path.join(args.workdir, "results", f"splits_{tag}.json")
    splits_1000_path = os.path.join(args.workdir, "results", f"splits_1000_{tag}.json")
    bg_path = os.path.join(args.workdir, "results", f"bg_stats_{tag}.pt")
    out_path = os.path.join(args.workdir, "results", f"v6_horizon_fix_{tag}.json")

    t0 = time.time()
    print(f"Loading {args.model}...", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map="cuda")
    print(f"Loaded in {time.time()-t0:.1f}s", flush=True)

    with open(splits_path) as f:
        splits = json.load(f)
    with open(splits_1000_path) as f:
        s1000 = json.load(f)["tqa_unknown_1000"]
    bg_stats = torch.load(bg_path, map_location="cpu", weights_only=True)
    mmlu_items = load_stratified_mmlu(per_subject=5)
    wt_val_ids = load_wt_val(tok)
    snap = snapshot_state(model)

    bg_e2_gpu = bg_stats["bg_e2"].cuda().float()
    med_bg = nonzero_layer_median(bg_e2_gpu)
    hub_shield = bg_e2_gpu > torch.quantile(bg_e2_gpu, 0.85, dim=1, keepdim=True)
    sys_prefix_ids = tok(make_qa_prompt(tok, ""), add_special_tokens=False).input_ids
    qa_sys_skip = max(0, len(sys_prefix_ids) - 12)

    base_eval = eval_checkpoint(model, tok, s1000[:100], splits, mmlu_items, wt_val_ids, do_gsm=True)
    print(
        f"\n[BASE] Known={base_eval['known_f1']}% | NQ={base_eval['nq_f1']}% | "
        f"MMLU={base_eval['mmlu_acc']}% | GSM512={base_eval['gsm_acc']}% | PPL={base_eval['wt_ppl']}",
        flush=True,
    )

    checkpoints = [100, 250, 500, 750, 1000]
    configs = [
        # 1. Exact k=256, c=1 regime that collapsed to 14-35% — testing clipped trust-region + live-slot gate!
        {
            "name": "clipped_global_k256_c1",
            "top_k": 256, "c_max": 1, "scale": 0.30, "max_lr": 0.75,
            "alloc_policy": "global", "token_scope": "full",
            "soft_alpha": 0.0, "min_act_rel": 0.05, "per_layer_norm": True,
        },
        # 2. Soft capacity rollover at k=256 (graceful active-slot sharing instead of writing dead neurons!)
        {
            "name": "softdecay_perlayer_k256",
            "top_k": 256, "c_max": 8, "scale": 0.30, "max_lr": 0.75,
            "alloc_policy": "per_layer", "token_scope": "full",
            "soft_alpha": 10.0, "min_act_rel": 0.05, "per_layer_norm": True,
        },
        # 3. Layer-balanced full-depth write-once k=128 + clipped per-layer norm (even 43% fill across ALL layers!)
        {
            "name": "perlayer_clipped_k128_c1",
            "top_k": 128, "c_max": 1, "scale": 0.30, "max_lr": 0.75,
            "alloc_policy": "per_layer", "token_scope": "full",
            "soft_alpha": 0.0, "min_act_rel": 0.02, "per_layer_norm": True,
        },
        # 4. Mid-band factual-recall layers (L9..L28) + prompt-only key selection at t=1,000!
        {
            "name": "midband_prompt_k128_c2",
            "top_k": 128, "c_max": 2, "scale": 0.35, "max_lr": 0.75,
            "alloc_policy": "mid_band", "token_scope": "prompt",
            "soft_alpha": 8.0, "min_act_rel": 0.02, "per_layer_norm": True,
        },
    ]

    res = {"model": args.model, "base": base_eval, "checkpoints": checkpoints, "trajectories": []}
    for cfg in configs:
        restore_state(model, snap)
        traj = run_trajectory(
            model, tok, s1000, splits, bg_e2_gpu, med_bg, hub_shield,
            mmlu_items, wt_val_ids, base_eval, qa_sys_skip, cfg, checkpoints,
        )
        res["trajectories"].append(traj)
        with open(out_path, "w") as f:
            json.dump(res, f, indent=2)

    print(f"\n=== HORIZON FIX SUITE COMPLETE -> {out_path} ===", flush=True)


if __name__ == "__main__":
    main()
