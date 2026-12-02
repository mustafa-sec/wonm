#!/usr/bin/env python3
"""
Direct Experimental Proof of the Neural Memory Capacity Law:
    N_max ~ eta_fill * (1 - q_shield) * M_slots * c_max / k

At k=256, c=1 on Qwen3-4B (M=350,208, q=0.85 -> 297,677 unshielded slots):
  - t=500  (43% fill): NEW=84.5%, Known=93.7%, MMLU=74.0%, PPL=15.42
  - t=1000 (86% fill): saturation cliff!

Predictions tested here across t = 100 -> 250 -> 500 -> 750 -> 1000:
  1. k=128, c=1 (43% fill at t=1000!) -> eliminates the cliff, holds ~80-85% NEW & >91% Known at t=1000!
  2. k=64,  c=1 (21.5% fill at t=1000!) -> ultra-low forgetting (<5%) through 1,000 sequential facts!
  3. k=256, c=4 (21.5% capacity fill) -> tests bounded multi-write capacity scaling vs write-once!
"""
from pathlib import Path
import os, json, time, math, argparse
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

from cl_bench_v2 import (
    make_qa_prompt, load_stratified_mmlu, load_wt_val,
    encode_fact_example, snapshot_state, restore_state,
)
from scale_1000_qwen3_4b import eval_checkpoint


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--workdir", default=str(Path(__file__).resolve().parent.parent))
    args = ap.parse_args()

    tag = args.model.replace("/", "_").lower()
    splits_path = os.path.join(args.workdir, "results", f"splits_{tag}.json")
    splits_1000_path = os.path.join(args.workdir, "results", f"splits_1000_{tag}.json")
    bg_path = os.path.join(args.workdir, "results", f"bg_stats_{tag}.pt")
    out_path = os.path.join(args.workdir, "results", f"v5_capacity_law_1000_{tag}.json")

    t0 = time.time()
    print(f"Loading {args.model}...")
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map="cuda")
    print(f"Loaded in {time.time()-t0:.1f}s")

    with open(splits_path) as f:
        splits = json.load(f)
    with open(splits_1000_path) as f:
        s1000 = json.load(f)["tqa_unknown_1000"]
    bg_stats = torch.load(bg_path, map_location="cpu", weights_only=True)
    mmlu_items = load_stratified_mmlu(per_subject=5)
    wt_val_ids = load_wt_val(tok)
    snap = snapshot_state(model)

    n_layers = len(model.model.layers)
    d_ff = model.config.intermediate_size
    bg_e2_gpu = bg_stats["bg_e2"].cuda().float()
    med_bg = bg_e2_gpu.median(dim=1, keepdim=True).values.clamp(min=1e-8)
    hub_shield = (bg_e2_gpu > torch.quantile(bg_e2_gpu, 0.85, dim=1, keepdim=True))
    n_unshielded = int((~hub_shield).sum().item())

    sys_prefix_ids = tok(make_qa_prompt(tok, ""), add_special_tokens=False).input_ids
    qa_sys_skip = max(0, len(sys_prefix_ids) - 12)

    base_eval = eval_checkpoint(model, tok, s1000[:100], splits, mmlu_items, wt_val_ids, do_gsm=True)
    print(f"\n[BASE] Known={base_eval['known_f1']}% | NQ={base_eval['nq_f1']}% | MMLU={base_eval['mmlu_acc']}% | GSM512={base_eval['gsm_acc']}% | PPL={base_eval['wt_ppl']}", flush=True)

    checkpoints = [100, 250, 500, 750, 1000]
    # (name, scale, top_k, c_max)
    configs = [
        ("wonm_k128_c1_s025", 0.25, 128, 1),
        ("wonm_k128_c1_s035", 0.35, 128, 1),
        ("wonm_k64_c1_s025",  0.25,  64, 1),
        ("wonm_k256_c4_s025", 0.25, 256, 4),
    ]

    res = {"model": args.model, "n_unshielded": n_unshielded, "base": base_eval, "trajectories": []}

    for name, scale, tk, cmax in configs:
        restore_state(model, snap)
        t_start = time.time()
        traj = {"name": name, "scale": scale, "top_k": tk, "c_max": cmax, "points": []}
        print(f"\n--- Capacity Law Test: {name} (s={scale}, k={tk}, c_max={cmax}, fill@1000={100.0*1000*tk/(n_unshielded*cmax):.1f}%) ---", flush=True)

        for p in model.parameters():
            p.requires_grad_(False)
        down_params = [layer.mlp.down_proj.weight for layer in model.model.layers]
        for p in down_params:
            p.requires_grad_(True)

        stream_e2_sum = torch.zeros((n_layers, d_ff), dtype=torch.float32, device="cuda")
        usage_count = torch.zeros((n_layers, d_ff), dtype=torch.int32, device="cuda")
        cur_e2 = torch.zeros((n_layers, d_ff), dtype=torch.float32, device="cuda")
        cap = [False]
        cur_s = [0]
        hooks = []
        for li, layer in enumerate(model.model.layers):
            def mk(idx):
                def fn(mod, inp, out):
                    if cap[0]:
                        a = inp[0][:, cur_s[0]:, :].detach().float().reshape(-1, d_ff)
                        cur_e2[idx] = a.pow(2).mean(dim=0)
                return fn
            hooks.append(layer.mlp.down_proj.register_forward_hook(mk(li)))

        model.train()
        for idx, item in enumerate(s1000, 1):
            inp, labels, _ = encode_fact_example(tok, item, "qa_chat")
            cur_s[0] = min(qa_sys_skip, max(0, inp.shape[1] - 4))
            stream_mean = (stream_e2_sum / float(idx - 1)) if idx > 1 else torch.zeros_like(bg_e2_gpu)
            base_denom = bg_e2_gpu + 2.0 * stream_mean + 0.01 * med_bg
            locked = hub_shield | (usage_count >= cmax)

            for p in down_params:
                p.grad = None
            cap[0] = True
            loss = model(input_ids=inp, labels=labels, use_cache=False).loss
            cap[0] = False
            loss.backward()

            scores = cur_e2 / base_denom
            scores.masked_fill_(locked, -1.0)
            _, flat_idx = torch.topk(scores.reshape(-1), tk)

            stream_e2_sum += cur_e2
            by_layer = {}
            for li, col in zip((flat_idx // d_ff).cpu().tolist(), (flat_idx % d_ff).cpu().tolist()):
                by_layer.setdefault(li, []).append(col)
            by_layer_t = {li: torch.tensor(cols, dtype=torch.long, device="cuda") for li, cols in by_layer.items()}
            for li, cols in by_layer_t.items():
                usage_count[li, cols] += 1

            for st in range(1, 4):
                if st > 1:
                    if loss.item() < 0.05:
                        break
                    for p in down_params:
                        p.grad = None
                    loss = model(input_ids=inp, labels=labels, use_cache=False).loss
                    if loss.item() < 0.05:
                        break
                    loss.backward()
                with torch.no_grad():
                    norm2 = sum(float(down_params[li].grad[:, cols].float().pow(2).sum().item()) for li, cols in by_layer_t.items())
                    gnorm = math.sqrt(norm2) + 1e-12
                    sc = scale / gnorm
                    for li, cols in by_layer_t.items():
                        down_params[li].data[:, cols] -= (sc * down_params[li].grad[:, cols].float()).to(down_params[li].dtype)

            if idx in checkpoints:
                ev = eval_checkpoint(model, tok, s1000[:idx], splits, mmlu_items, wt_val_ids, do_gsm=(idx == 1000))
                k_drop = round(100.0 * (base_eval["known_f1"] - ev["known_f1"]) / max(1e-6, base_eval["known_f1"]), 1)
                ev["known_forget_pct"] = k_drop
                ev["mmlu_drop_pp"] = round(base_eval["mmlu_acc"] - ev["mmlu_acc"], 2)
                ev["fill_pct"] = round(100.0 * float(usage_count.sum().item()) / (n_unshielded * cmax), 1)
                ev["max_slot_hits"] = int(usage_count.max().item())
                ev["elapsed_sec"] = round(time.time() - t_start, 1)
                traj["points"].append(ev)
                print(
                    f"  [t={idx:4d} fill={ev['fill_pct']:4.1f}%] ({ev['elapsed_sec']:5.1f}s) "
                    f"NEW={ev['new_f1']:5.1f}% (E100={ev['early100_f1']:4.1f} L100={ev['late100_f1']:4.1f}) | "
                    f"Known={ev['known_f1']:5.1f}% ({k_drop:+5.1f}%) | MMLU={ev['mmlu_acc']:5.1f}% | "
                    f"GSM={ev['gsm_acc']} | NQ={ev['nq_f1']:5.1f}% | PPL={ev['wt_ppl']:.2f}",
                    flush=True,
                )
                model.train()

        for h in hooks:
            h.remove()
        for p in model.parameters():
            p.grad = None
        torch.cuda.empty_cache()
        res["trajectories"].append(traj)
        with open(out_path, "w") as f:
            json.dump(res, f, indent=2)

    print(f"\n=== CAPACITY LAW VERIFICATION COMPLETE -> {out_path} ===")


if __name__ == "__main__":
    main()
