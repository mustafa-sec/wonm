#!/usr/bin/env python3
"""
WONM Continual Learning Suite v3: Write-Once Native Activation Memory (WONM-Act)
Maps the complete Pareto frontier & causal ablations of Activation-Specificity
Native Sparse Neuron Memory Finetuning, PLUS Cross-Format (Declarative -> Chat QA)
generalization proof!
"""
from pathlib import Path
import os, re, sys, json, time, math, string, argparse
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

from cl_bench_v2 import (
    make_qa_prompt, make_gsm8k_prompt, make_mmlu_prompt,
    batched_generate, eval_mmlu, eval_qa_set, eval_wikitext_ppl,
    load_stratified_mmlu, load_wt_val, encode_fact_example,
    run_full_ft, run_lora, build_null_projectors,
    snapshot_state, restore_state, extract_gsm8k_num,
)


def eval_suite(model, tok, splits: dict, mmlu_items: list[dict], wt_val_ids: torch.Tensor, n_train: int) -> dict:
    t0 = time.time()
    stream = splits["tqa_unknown_stream"][:n_train]
    q1 = max(1, n_train // 4)
    new_res = eval_qa_set(model, tok, stream)
    nq_res = eval_qa_set(model, tok, splits["nq_eval"])
    known_res = eval_qa_set(model, tok, splits["tqa_known_eval"])
    mmlu_acc = eval_mmlu(model, tok, mmlu_items)
    wt_ppl = eval_wikitext_ppl(model, tok, wt_val_ids)
    return {
        "new_f1": new_res["f1"],
        "new_em": new_res["em"],
        "new_early_f1": round(100.0 * float(np.mean(new_res["f1s"][:q1])), 2),
        "new_late_f1": round(100.0 * float(np.mean(new_res["f1s"][-q1:])), 2),
        "known_f1": known_res["f1"],
        "nq_f1": nq_res["f1"],
        "mmlu_acc": mmlu_acc,
        "wt_ppl": wt_ppl,
        "eval_sec": round(time.time() - t0, 1),
    }


def run_wonm_act(
    model,
    tok,
    stream: list[dict],
    bg_e2: torch.Tensor,
    bg_cov: torch.Tensor,
    method: str,
    step_scale: float,
    steps_per_fact: int,
    top_k: int,
    train_mode: str,
    c_max: int = 1,
    bg_protect_quantile: float = 0.85,
    beta_stream: float = 2.0,
    gamma_floor: float = 0.01,
    precond_pow: float = 0.0,
    lam_rel: float = 0.01,
    key_ratio: float = 0.15,
    stop_loss: float = 0.05,
):
    """
    Methods:
      - sparse_rand_wo_sgd   : Random Write-Once (C_max=1) W_down + Trust-Region SGD (control)
      - wonm_act_sgd         : Online-IDF Activation Specificity + Write-Once Lock + Hub Shield + Trust-Region SGD
      - wonm_act_precond_sgd : Same + Energy-Inverse Preconditioning (precond_pow=0.5)
      - wonm_act_adam        : Same + Local Per-Fact Adam (zero cross-fact momentum)
      - wonm_act_nullkey_sgd : Same + Background Null-Space Key-Locked gate/up
      - wonm_act_nocorpus    : ZERO external corpus! Pure Online Stream-IDF + Write-Once Lock + Trust-Region SGD
      - wonm_static_sgd      : Ablation: Static WikiText-only IDF (beta_stream=0, c_max=999)
    """
    n_layers = len(model.model.layers)
    d_ff = model.config.intermediate_size
    use_bg_corpus = method not in ("wonm_act_nocorpus", "sparse_rand_wo_sgd")
    bg_e2_gpu = bg_e2.cuda().float() if use_bg_corpus else torch.zeros((n_layers, d_ff), dtype=torch.float32, device="cuda")
    med_bg = bg_e2_gpu.median(dim=1, keepdim=True).values.clamp(min=1e-8) if use_bg_corpus else torch.full((n_layers, 1), 1e-4, device="cuda")

    if use_bg_corpus and bg_protect_quantile < 1.0:
        q_thresh = torch.quantile(bg_e2_gpu, bg_protect_quantile, dim=1, keepdim=True)
        hub_shield = (bg_e2_gpu > q_thresh)
    else:
        hub_shield = torch.zeros((n_layers, d_ff), dtype=torch.bool, device="cuda")

    stream_e2_sum = torch.zeros((n_layers, d_ff), dtype=torch.float32, device="cuda")
    usage_count = torch.zeros((n_layers, d_ff), dtype=torch.int32, device="cuda")

    update_keys = (method == "wonm_act_nullkey_sgd")
    use_adam = (method == "wonm_act_adam")
    eff_precond = 0.5 if method == "wonm_act_precond_sgd" else precond_pow
    eff_beta = 0.0 if method == "wonm_static_sgd" else beta_stream
    P_null = build_null_projectors(bg_cov, lam_rel=lam_rel) if update_keys else None

    for p in model.parameters():
        p.requires_grad_(False)
    down_params, gate_params, up_params = [], [], []
    for layer in model.model.layers:
        layer.mlp.down_proj.weight.requires_grad_(True)
        down_params.append(layer.mlp.down_proj.weight)
        if update_keys:
            layer.mlp.gate_proj.weight.requires_grad_(True)
            layer.mlp.up_proj.weight.requires_grad_(True)
            gate_params.append(layer.mlp.gate_proj.weight)
            up_params.append(layer.mlp.up_proj.weight)

    cur_e2 = torch.zeros((n_layers, d_ff), dtype=torch.float32, device="cuda")
    capture_e2 = [False]
    cur_start_tok = [0]
    hooks = []
    for li, layer in enumerate(model.model.layers):
        def mk_hook(idx):
            def fn(mod, inp, out):
                if capture_e2[0]:
                    s = cur_start_tok[0]
                    a = inp[0][:, s:, :].detach().float().reshape(-1, d_ff)
                    cur_e2[idx] = a.pow(2).mean(dim=0)
            return fn
        hooks.append(layer.mlp.down_proj.register_forward_hook(mk_hook(li)))

    if train_mode == "qa_chat":
        sys_prefix_ids = tok(make_qa_prompt(tok, ""), add_special_tokens=False).input_ids
        qa_sys_skip = max(0, len(sys_prefix_ids) - 12)
    else:
        qa_sys_skip = 0

    rng = torch.Generator(device="cuda").manual_seed(42)
    model.train()
    l0_sum, l1_sum = 0.0, 0.0
    total_unique_slots = set()
    layer_hits = np.zeros(n_layers, dtype=np.int64)

    for fi, item in enumerate(stream):
        inp, labels, _ = encode_fact_example(tok, item, train_mode)
        cur_start_tok[0] = min(qa_sys_skip, max(0, inp.shape[1] - 4))

        if fi > 0:
            stream_mean = stream_e2_sum / float(fi)
            med_cur = stream_mean.median(dim=1, keepdim=True).values.clamp(min=1e-8) if not use_bg_corpus else med_bg
        else:
            stream_mean = torch.zeros_like(bg_e2_gpu)
            med_cur = med_bg

        base_denom = bg_e2_gpu + eff_beta * stream_mean + gamma_floor * med_cur
        locked_mask = hub_shield | (usage_count >= c_max)

        # Forward + backward pass 1 (simultaneously captures cur_e2!)
        for p in down_params:
            p.grad = None
        if update_keys:
            for p in gate_params + up_params:
                p.grad = None

        capture_e2[0] = True
        loss = model(input_ids=inp, labels=labels, use_cache=False).loss
        capture_e2[0] = False
        l0_sum += loss.item()
        loss.backward()

        # Select top_k unlocked neurons by Activation Specificity (or random control)
        if method == "sparse_rand_wo_sgd":
            scores = torch.rand((n_layers, d_ff), generator=rng, device="cuda")
        else:
            scores = cur_e2 / base_denom
        scores.masked_fill_(locked_mask, -1.0)
        _, flat_idx = torch.topk(scores.reshape(-1), top_k)

        # Update online stream energy & LOCK claimed slots
        stream_e2_sum += cur_e2
        sel_layers = (flat_idx // d_ff).cpu().tolist()
        sel_cols = (flat_idx % d_ff).cpu().tolist()
        by_layer = {}
        for li, col in zip(sel_layers, sel_cols):
            by_layer.setdefault(li, []).append(col)
            layer_hits[li] += 1
        by_layer_t = {li: torch.tensor(cols, dtype=torch.long, device="cuda") for li, cols in by_layer.items()}
        for li, cols in by_layer_t.items():
            usage_count[li, cols] += 1
        total_unique_slots.update(flat_idx.cpu().tolist())

        precond = {}
        if eff_precond > 0.0:
            raw_w = []
            for li, cols in by_layer_t.items():
                w = base_denom[li, cols].pow(-eff_precond)
                precond[li] = w
                raw_w.append(w)
            mw = torch.cat(raw_w).mean().clamp(min=1e-12)
            for li in precond:
                precond[li] = (precond[li] / mw).clamp(min=0.2, max=5.0)

        if use_adam:
            m_v = {li: torch.zeros((down_params[li].shape[0], len(cols)), dtype=torch.float32, device="cuda") for li, cols in by_layer_t.items()}
            v_v = {li: torch.zeros_like(m_v[li]) for li in by_layer_t}
            b1, b2, aeps = 0.9, 0.999, 1e-8

        for st in range(1, steps_per_fact + 1):
            if st > 1:
                if loss.item() < stop_loss:
                    break
                for p in down_params:
                    p.grad = None
                if update_keys:
                    for p in gate_params + up_params:
                        p.grad = None
                loss = model(input_ids=inp, labels=labels, use_cache=False).loss
                if loss.item() < stop_loss:
                    break
                loss.backward()

            with torch.no_grad():
                if use_adam:
                    bc1 = 1.0 - b1 ** st
                    bc2 = 1.0 - b2 ** st
                    for li, cols in by_layer_t.items():
                        gv = down_params[li].grad[:, cols].float()
                        m_v[li].mul_(b1).add_(gv, alpha=1.0 - b1)
                        v_v[li].mul_(b2).addcmul_(gv, gv, value=1.0 - b2)
                        step_v = (m_v[li] / bc1) / ((v_v[li] / bc2).sqrt() + aeps)
                        down_params[li].data[:, cols] -= (step_scale * step_v).to(down_params[li].dtype)
                else:
                    dirs_v = {}
                    norm2_v = 0.0
                    for li, cols in by_layer_t.items():
                        gv = down_params[li].grad[:, cols].float()
                        if li in precond:
                            gv = gv * precond[li].unsqueeze(0)
                        dirs_v[li] = gv
                        norm2_v += float(gv.pow(2).sum().item())
                    gnorm_v = math.sqrt(norm2_v) + 1e-12
                    scale_v = step_scale / gnorm_v
                    for li, cols in by_layer_t.items():
                        down_params[li].data[:, cols] -= (scale_v * dirs_v[li]).to(down_params[li].dtype)

                    if update_keys:
                        dirs_g, dirs_u = {}, {}
                        norm2_k = 0.0
                        for li, cols in by_layer_t.items():
                            P = P_null[li].float()
                            gg = gate_params[li].grad[cols, :].float() @ P
                            gu = up_params[li].grad[cols, :].float() @ P
                            dirs_g[li] = gg
                            dirs_u[li] = gu
                            norm2_k += float(gg.pow(2).sum().item() + gu.pow(2).sum().item())
                        gnorm_k = math.sqrt(norm2_k) + 1e-12
                        scale_k = (step_scale * key_ratio) / gnorm_k
                        for li, cols in by_layer_t.items():
                            gate_params[li].data[cols, :] -= (scale_k * dirs_g[li]).to(gate_params[li].dtype)
                            up_params[li].data[cols, :] -= (scale_k * dirs_u[li]).to(up_params[li].dtype)

        with torch.no_grad():
            l1_sum += model(input_ids=inp, labels=labels, use_cache=False).loss.item()

    for h in hooks:
        h.remove()
    if P_null is not None:
        del P_null
    for p in model.parameters():
        p.grad = None
    torch.cuda.empty_cache()

    return {
        "loss_before": round(l0_sum / len(stream), 3),
        "loss_after": round(l1_sum / len(stream), 3),
        "unique_slots": len(total_unique_slots),
        "max_slot_hits": int(usage_count.max().item()),
        "top_layers": np.argsort(-layer_hits)[:5].tolist(),
    }


def run_experiment_block(model, tok, snap, splits, bg_stats, mmlu_items, wt_val_ids, base_eval, n_train, steps_per_fact, train_mode, runs, out_path):
    stream = splits["tqa_unknown_stream"][:n_train]
    results = {
        "n_train": n_train,
        "steps_per_fact": steps_per_fact,
        "train_mode": train_mode,
        "base": base_eval,
        "runs": [],
    }
    print(f"\n================ {train_mode.upper()} (N={n_train}, steps={steps_per_fact}) ================", flush=True)
    for method, scale, tk, cmax, bgq in runs:
        restore_state(model, snap)
        t_tr = time.time()
        if method == "full_ft":
            l0, l1 = run_full_ft(model, tok, stream, lr=scale, steps_per_fact=steps_per_fact, train_mode=train_mode)
            diag = {"loss_before": l0, "loss_after": l1}
        elif method == "lora":
            model, l0, l1 = run_lora(model, tok, stream, lr=scale, steps_per_fact=steps_per_fact, train_mode=train_mode)
            diag = {"loss_before": l0, "loss_after": l1}
        else:
            diag = run_wonm_act(
                model, tok, stream,
                bg_e2=bg_stats["bg_e2"],
                bg_cov=bg_stats["bg_cov"],
                method=method,
                step_scale=scale,
                steps_per_fact=steps_per_fact,
                top_k=tk,
                train_mode=train_mode,
                c_max=cmax,
                bg_protect_quantile=bgq,
            )
        tr_sec = round(time.time() - t_tr, 1)
        ev = eval_suite(model, tok, splits, mmlu_items, wt_val_ids, n_train)

        known_drop = round(100.0 * (base_eval["known_f1"] - ev["known_f1"]) / max(1e-6, base_eval["known_f1"]), 1)
        mmlu_drop = round(base_eval["mmlu_acc"] - ev["mmlu_acc"], 2)
        nq_drop = round(100.0 * (base_eval["nq_f1"] - ev["nq_f1"]) / max(1e-6, base_eval["nq_f1"]), 1)

        row = {
            "method": method, "scale": scale, "top_k": tk, "c_max": cmax, "bg_q": bgq,
            "train_sec": tr_sec, **diag, **ev,
            "known_forget_pct": known_drop, "mmlu_drop_pp": mmlu_drop, "nq_forget_pct": nq_drop,
        }
        results["runs"].append(row)
        print(
            f"[{method:20s} s={scale:<6.2g} k={tk:4d} c={cmax:<3d} q={bgq:.2f}] ({tr_sec:4.1f}s) L:{diag['loss_before']:.2f}->{diag['loss_after']:.2f} | "
            f"NEW={ev['new_f1']:5.1f}% (E={ev['new_early_f1']:4.1f} L={ev['new_late_f1']:4.1f}) | "
            f"Known={ev['known_f1']:5.1f}% ({known_drop:+5.1f}%) | "
            f"MMLU={ev['mmlu_acc']:5.1f}% ({-mmlu_drop:+5.2f}pp) | "
            f"NQ={ev['nq_f1']:5.1f}% | PPL={ev['wt_ppl']:.2f} maxH={diag.get('max_slot_hits','-')}",
            flush=True,
        )
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(out_path, "w") as f:
            json.dump(results, f, indent=2)
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--workdir", default=str(Path(__file__).resolve().parent.parent))
    ap.add_argument("--n-train", type=int, default=100)
    ap.add_argument("--steps-per-fact", type=int, default=3)
    args = ap.parse_args()

    tag = args.model.replace("/", "_").lower()
    splits_path = os.path.join(args.workdir, "results", f"splits_{tag}.json")
    bg_path = os.path.join(args.workdir, "results", f"bg_stats_{tag}.pt")

    t0 = time.time()
    print(f"Loading {args.model}...")
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map="cuda")
    print(f"Loaded in {time.time()-t0:.1f}s")

    with open(splits_path) as f:
        splits = json.load(f)
    bg_stats = torch.load(bg_path, map_location="cpu", weights_only=True)
    mmlu_items = load_stratified_mmlu(per_subject=5)
    wt_val_ids = load_wt_val(tok)
    snap = snapshot_state(model)

    base_eval = eval_suite(model, tok, splits, mmlu_items, wt_val_ids, args.n_train)
    print(
        f"\n[BASE] NEW={base_eval['new_f1']:5.1f}% | Known={base_eval['known_f1']:5.1f}% | "
        f"NQ={base_eval['nq_f1']:5.1f}% | MMLU={base_eval['mmlu_acc']:5.1f}% | PPL={base_eval['wt_ppl']:.2f}",
        flush=True,
    )

    # Block 1: WONM-Act Pareto & Complete Causal Ablations (qa_chat, N=100)
    runs_qa = [
        # Matched Random Write-Once controls
        ("sparse_rand_wo_sgd", 0.35, 1024, 1, 1.0),
        ("sparse_rand_wo_sgd", 0.50, 1024, 1, 1.0),
        # Static WikiText-only IDF ablation (no online stream-IDF, no write-once lock)
        ("wonm_static_sgd", 0.35, 1024, 999, 1.0),
        ("wonm_static_sgd", 0.50, 1024, 999, 1.0),
        # OUR STAR: WONM-Act-SGD Pareto curve across step scale s!
        ("wonm_act_sgd", 0.15, 1024, 1, 0.85),
        ("wonm_act_sgd", 0.25, 1024, 1, 0.85),
        ("wonm_act_sgd", 0.35, 1024, 1, 0.85),
        ("wonm_act_sgd", 0.50, 1024, 1, 0.85),
        ("wonm_act_sgd", 0.70, 1024, 1, 0.85),
        # Sparsity sweep k=256, 512 & tighter hub shield q=0.50
        ("wonm_act_sgd", 0.25, 512, 1, 0.85),
        ("wonm_act_sgd", 0.40, 512, 1, 0.85),
        ("wonm_act_sgd", 0.35, 256, 1, 0.85),
        ("wonm_act_sgd", 0.40, 512, 1, 0.50),
        # Algorithmic variants: Preconditioned, Adam, +NullKey, Zero-External-Corpus!
        ("wonm_act_precond_sgd", 0.35, 1024, 1, 0.85),
        ("wonm_act_adam", 8e-4, 1024, 1, 0.85),
        ("wonm_act_nullkey_sgd", 0.35, 1024, 1, 0.85),
        ("wonm_act_nocorpus", 0.35, 1024, 1, 1.0),
    ]
    run_experiment_block(
        model, tok, snap, splits, bg_stats, mmlu_items, wt_val_ids, base_eval,
        args.n_train, args.steps_per_fact, "qa_chat", runs_qa,
        os.path.join(args.workdir, "results", f"v3_wonm_act_qa_{tag}.json"),
    )

    # Block 2: CROSS-FORMAT GENERALIZATION (Train ONLY on plain declarative sentences -> Test on unseen Chat QA!)
    runs_cross = [
        ("full_ft", 5e-6, 0, 0, 1.0),
        ("full_ft", 1.5e-5, 0, 0, 1.0),
        ("lora", 2e-5, 0, 0, 1.0),
        ("lora", 5e-5, 0, 0, 1.0),
        ("lora", 1e-4, 0, 0, 1.0),
        ("sparse_rand_wo_sgd", 0.50, 1024, 1, 1.0),
        ("wonm_act_sgd", 0.25, 1024, 1, 0.85),
        ("wonm_act_sgd", 0.40, 1024, 1, 0.85),
        ("wonm_act_sgd", 0.60, 1024, 1, 0.85),
        ("wonm_act_sgd", 0.40, 512, 1, 0.85),
        ("wonm_act_nullkey_sgd", 0.40, 1024, 1, 0.85),
    ]
    run_experiment_block(
        model, tok, snap, splits, bg_stats, mmlu_items, wt_val_ids, base_eval,
        args.n_train, args.steps_per_fact, "declarative", runs_cross,
        os.path.join(args.workdir, "results", f"v3_crossformat_{tag}.json"),
    )
    print("\n=== ALL V3 EXPERIMENTS COMPLETE ===")


if __name__ == "__main__":
    main()
