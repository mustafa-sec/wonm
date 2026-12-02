#!/usr/bin/env python3
"""
Stage 1:
  Part A: Multi-View Declarative Cross-Format Generalization (N=100 unknown facts)
          Trains ONLY on 4 diverse plain declarative sentences per fact (ZERO chat
          template tokens!), tests on completely unseen Chat QA prompts!
  Part B: Meta-SMF-Scale 1,000-Fact Sequential Horizon Curve (N = 100 -> 250 -> 500 -> 1000)
          Streams 1,000 strictly-unknown TriviaQA facts sequentially with ZERO replay!
          Evaluates at checkpoints t = 100, 250, 500, 1000 on:
            - Cumulative NEW F1 (Early-100 / Mid / Recent retention)
            - TriviaQA-Known (200), NaturalQuestions (300), MMLU-285, WikiText PPL
            - Clean zero-truncation GSM8K (max_new_tokens=512, N=64) at t=0 and t=1000!
"""
from pathlib import Path
import os, re, sys, json, time, math, argparse
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from datasets import load_dataset
from peft import LoraConfig, get_peft_model

from cl_bench_v2 import (
    token_f1, extract_gsm8k_num,
    make_qa_prompt, make_gsm8k_prompt,
    batched_generate, eval_mmlu, eval_qa_set, eval_wikitext_ppl,
    load_stratified_mmlu, load_wt_val, encode_fact_example,
    snapshot_state, restore_state,
)


@torch.no_grad()
def eval_gsm8k_512(model, tok, items: list[dict], bsz: int = 64) -> float:
    """Zero-truncation GSM8K eval (max_new_tokens=512)."""
    prompts = [make_gsm8k_prompt(tok, x["q"]) for x in items]
    preds = batched_generate(model, tok, prompts, max_new_tokens=512, bsz=bsz)
    correct = sum(1 for x, p in zip(items, preds) if extract_gsm8k_num(p) == x["num"])
    return round(100.0 * correct / max(1, len(items)), 2)


def make_declarative_views(item: dict) -> list[tuple[str, str]]:
    """
    4 distinct natural declarative/encyclopedic phrasings (ZERO chat-template tokens!).
    Returns list of (prefix, target) pairs so loss is applied on the factual answer span.
    """
    q = item["q"].strip()
    a = item["a"].strip()
    return [
        (f"Encyclopedia note: Regarding the question \"{q}\", the factual answer is ", f"{a}."),
        (f"Reference record — {q} Correct factual answer: ", f"{a}."),
        (f"Verified fact: When asked \"{q}\", the right answer is ", f"{a}."),
        (f"Knowledge base entry. Query: {q} Verified fact: ", f"{a}."),
    ]


def encode_prefix_target(tok, prefix: str, target: str):
    p_ids = tok(prefix, add_special_tokens=False).input_ids
    f_ids = tok(prefix + target, add_special_tokens=False).input_ids
    inp = torch.tensor([f_ids], device="cuda")
    labels = inp.clone()
    labels[:, :len(p_ids)] = -100
    return inp, labels


def prepare_1000_unknown(model, tok, splits_1000_path: str, base_splits: dict):
    if os.path.exists(splits_1000_path):
        with open(splits_1000_path) as f:
            return json.load(f)
    print("Scanning TriviaQA validation for 1,000 strictly-unknown facts (base F1 == 0.0)...", flush=True)
    t0 = time.time()
    tqa_raw = load_dataset("mandarjoshi/trivia_qa", "rc.nocontext", split="validation[:5500]")
    known_qs = set(x["q"] for x in base_splits["tqa_known_eval"])
    items = []
    for row in tqa_raw:
        q = row["question"].strip()
        a = row["answer"]["value"].strip()
        aliases = list(dict.fromkeys([a] + list(row["answer"].get("aliases", []))))
        if q and a and len(a) < 80 and q not in known_qs:
            items.append({"q": q, "a": a, "aliases": aliases})

    prompts = [make_qa_prompt(tok, x["q"]) for x in items]
    preds = batched_generate(model, tok, prompts, max_new_tokens=20, bsz=128)
    unknown = []
    for x, p in zip(items, preds):
        f1, _ = token_f1(p, x["aliases"])
        if f1 == 0.0:
            unknown.append(x)
            if len(unknown) >= 1000:
                break
    print(f"Found {len(unknown)} strict-unknown TriviaQA facts in {time.time()-t0:.1f}s!", flush=True)
    data = {"tqa_unknown_1000": unknown}
    with open(splits_1000_path, "w") as f:
        json.dump(data, f)
    return data


def eval_checkpoint(model, tok, stream_so_far: list[dict], splits: dict, mmlu_items: list[dict], wt_val_ids: torch.Tensor, do_gsm: bool = False) -> dict:
    t0 = time.time()
    n = len(stream_so_far)
    # Evaluate full cumulative stream (or stratified sample of 200 if n > 250 + first 100 + last 100!)
    if n <= 250:
        res_all = eval_qa_set(model, tok, stream_so_far, bsz=128)
        new_f1 = res_all["f1"]
        early_f1 = round(100.0 * float(np.mean(res_all["f1s"][:min(100, n // 4 if n < 100 else 100)])), 2)
        late_f1 = round(100.0 * float(np.mean(res_all["f1s"][-min(100, n // 4 if n < 100 else 100):])), 2)
    else:
        # Evaluate ALL n facts cleanly (bsz=128 -> 1000 QA evals takes only ~12 seconds!)
        res_all = eval_qa_set(model, tok, stream_so_far, bsz=128)
        new_f1 = res_all["f1"]
        early_f1 = round(100.0 * float(np.mean(res_all["f1s"][:100])), 2)
        mid_s = n // 2 - 50
        mid_f1 = round(100.0 * float(np.mean(res_all["f1s"][mid_s:mid_s+100])), 2)
        late_f1 = round(100.0 * float(np.mean(res_all["f1s"][-100:])), 2)

    known_res = eval_qa_set(model, tok, splits["tqa_known_eval"], bsz=128)
    nq_res = eval_qa_set(model, tok, splits["nq_eval"], bsz=128)
    mmlu_acc = eval_mmlu(model, tok, mmlu_items, bsz=32)
    wt_ppl = eval_wikitext_ppl(model, tok, wt_val_ids, bsz=8)
    gsm_acc = eval_gsm8k_512(model, tok, splits["gsm8k_eval"][:64], bsz=64) if do_gsm else None

    out = {
        "n_seen": n,
        "new_f1": new_f1,
        "early100_f1": early_f1,
        "late100_f1": late_f1,
        "known_f1": known_res["f1"],
        "nq_f1": nq_res["f1"],
        "mmlu_acc": mmlu_acc,
        "wt_ppl": wt_ppl,
        "gsm_acc": gsm_acc,
        "eval_sec": round(time.time() - t0, 1),
    }
    if n > 250:
        out["mid100_f1"] = mid_f1
    return out


# -----------------------------
# Part A: Multi-View Declarative Cross-Format Transfer (N=100)
# -----------------------------
def run_multiview_declarative(model, tok, snap, splits, bg_stats, mmlu_items, wt_val_ids, base_eval, out_path):
    print("\n================ PART A: MULTI-VIEW DECLARATIVE -> UNSEEN CHAT QA (N=100) ================", flush=True)
    stream = splits["tqa_unknown_stream"][:100]
    n_layers = len(model.model.layers)
    d_ff = model.config.intermediate_size
    bg_e2_gpu = bg_stats["bg_e2"].cuda().float()
    med_bg = bg_e2_gpu.median(dim=1, keepdim=True).values.clamp(min=1e-8)
    q_thresh = torch.quantile(bg_e2_gpu, 0.85, dim=1, keepdim=True)
    hub_shield = (bg_e2_gpu > q_thresh)

    configs = [
        ("full_ft", 5e-6, 0, 0),
        ("full_ft", 1.5e-5, 0, 0),
        ("lora", 2e-5, 0, 0),
        ("lora", 5e-5, 0, 0),
        ("lora", 1e-4, 0, 0),
        ("sparse_rand_wo", 0.45, 1024, 1),
        ("wonm_act", 0.30, 1024, 1),
        ("wonm_act", 0.45, 1024, 1),
        ("wonm_act", 0.45, 512, 1),
        ("wonm_act", 0.65, 512, 1),
    ]
    res = {"base": base_eval, "runs": []}

    for method, scale, tk, cmax in configs:
        restore_state(model, snap)
        t0 = time.time()
        if method == "full_ft":
            model.train()
            for p in model.parameters():
                p.requires_grad_(True)
            opt = torch.optim.AdamW(model.parameters(), lr=scale, weight_decay=0.0, fused=True)
            for item in stream:
                for p_str, t_str in make_declarative_views(item):
                    inp, labels = encode_prefix_target(tok, p_str, t_str)
                    opt.zero_grad(set_to_none=True)
                    model(input_ids=inp, labels=labels, use_cache=False).loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
            del opt
        elif method == "lora":
            cfg = LoraConfig(
                r=16, lora_alpha=32,
                target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
                lora_dropout=0.0, bias="none", task_type="CAUSAL_LM",
            )
            pm = get_peft_model(model, cfg)
            pm.train()
            tr = [p for p in pm.parameters() if p.requires_grad]
            opt = torch.optim.AdamW(tr, lr=scale, weight_decay=0.0, fused=True)
            for item in stream:
                for p_str, t_str in make_declarative_views(item):
                    inp, labels = encode_prefix_target(tok, p_str, t_str)
                    opt.zero_grad(set_to_none=True)
                    pm(input_ids=inp, labels=labels, use_cache=False).loss.backward()
                    torch.nn.utils.clip_grad_norm_(tr, 1.0)
                    opt.step()
            model = pm.merge_and_unload()
            del opt
        else:
            for p in model.parameters():
                p.requires_grad_(False)
            down_params = [layer.mlp.down_proj.weight for layer in model.model.layers]
            for p in down_params:
                p.requires_grad_(True)
            stream_e2_sum = torch.zeros((n_layers, d_ff), dtype=torch.float32, device="cuda")
            usage_count = torch.zeros((n_layers, d_ff), dtype=torch.int32, device="cuda")
            cur_e2 = torch.zeros((n_layers, d_ff), dtype=torch.float32, device="cuda")
            cap = [False]
            hooks = []
            for li, layer in enumerate(model.model.layers):
                def mk(idx):
                    def fn(mod, inp, out):
                        if cap[0]:
                            a = inp[0].detach().float().reshape(-1, d_ff)
                            cur_e2[idx] += a.pow(2).mean(dim=0)
                    return fn
                hooks.append(layer.mlp.down_proj.register_forward_hook(mk(li)))
            rng = torch.Generator(device="cuda").manual_seed(42)
            model.train()

            for fi, item in enumerate(stream):
                views = [encode_prefix_target(tok, ps, ts) for ps, ts in make_declarative_views(item)]
                # Aggregate activation energy across all 4 declarative views of this fact!
                cur_e2.zero_()
                cap[0] = True
                with torch.no_grad():
                    for inp, _ in views:
                        model(input_ids=inp, use_cache=False)
                cap[0] = False
                cur_e2 /= float(len(views))

                stream_mean = (stream_e2_sum / float(fi)) if fi > 0 else torch.zeros_like(bg_e2_gpu)
                base_denom = bg_e2_gpu + 2.0 * stream_mean + 0.01 * med_bg
                locked = (hub_shield if method != "sparse_rand_wo" else torch.zeros_like(hub_shield)) | (usage_count >= cmax)
                scores = torch.rand((n_layers, d_ff), generator=rng, device="cuda") if method == "sparse_rand_wo" else (cur_e2 / base_denom)
                scores.masked_fill_(locked, -1.0)
                _, flat_idx = torch.topk(scores.reshape(-1), tk)

                stream_e2_sum += cur_e2
                by_layer = {}
                for li, col in zip((flat_idx // d_ff).cpu().tolist(), (flat_idx % d_ff).cpu().tolist()):
                    by_layer.setdefault(li, []).append(col)
                by_layer_t = {li: torch.tensor(cols, dtype=torch.long, device="cuda") for li, cols in by_layer.items()}
                for li, cols in by_layer_t.items():
                    usage_count[li, cols] += 1

                # 1 gradient step per declarative view (4 steps total = matched with Full-FT & LoRA!)
                for inp, labels in views:
                    for p in down_params:
                        p.grad = None
                    loss = model(input_ids=inp, labels=labels, use_cache=False).loss
                    if loss.item() < 0.05:
                        continue
                    loss.backward()
                    with torch.no_grad():
                        norm2 = sum(float(down_params[li].grad[:, cols].float().pow(2).sum().item()) for li, cols in by_layer_t.items())
                        gnorm = math.sqrt(norm2) + 1e-12
                        sc = scale / gnorm
                        for li, cols in by_layer_t.items():
                            down_params[li].data[:, cols] -= (sc * down_params[li].grad[:, cols].float()).to(down_params[li].dtype)

            for h in hooks:
                h.remove()
            for p in model.parameters():
                p.grad = None
        torch.cuda.empty_cache()
        tr_sec = round(time.time() - t0, 1)

        ev = eval_checkpoint(model, tok, stream, splits, mmlu_items, wt_val_ids, do_gsm=False)
        known_drop = round(100.0 * (base_eval["known_f1"] - ev["known_f1"]) / max(1e-6, base_eval["known_f1"]), 1)
        mmlu_drop = round(base_eval["mmlu_acc"] - ev["mmlu_acc"], 2)
        row = {"method": method, "scale": scale, "top_k": tk, "train_sec": tr_sec, **ev, "known_forget_pct": known_drop, "mmlu_drop_pp": mmlu_drop}
        res["runs"].append(row)
        print(
            f"[MV-DECL {method:14s} s={scale:<6.2g} k={tk:4d}] ({tr_sec:5.1f}s) "
            f"X-FMT NEW={ev['new_f1']:5.1f}% (E={ev['early100_f1']:4.1f} L={ev['late100_f1']:4.1f}) | "
            f"Known={ev['known_f1']:5.1f}% ({known_drop:+5.1f}%) | MMLU={ev['mmlu_acc']:5.1f}% ({-mmlu_drop:+5.2f}pp) | "
            f"NQ={ev['nq_f1']:5.1f}% | PPL={ev['wt_ppl']:.2f}",
            flush=True,
        )
        with open(out_path, "w") as f:
            json.dump(res, f, indent=2)
    return model


# -----------------------------
# Part B: 1,000-Fact Sequential Horizon Curve (ZERO REPLAY!)
# -----------------------------
def run_horizon_1000(model, tok, snap, stream_1000, splits, bg_stats, mmlu_items, wt_val_ids, base_eval, out_path):
    print("\n================ PART B: 1,000-FACT SEQUENTIAL HORIZON (ZERO REPLAY!) ================", flush=True)
    checkpoints = [100, 250, 500, 1000]
    n_layers = len(model.model.layers)
    d_ff = model.config.intermediate_size
    bg_e2_gpu = bg_stats["bg_e2"].cuda().float()
    med_bg = bg_e2_gpu.median(dim=1, keepdim=True).values.clamp(min=1e-8)
    q_thresh = torch.quantile(bg_e2_gpu, 0.85, dim=1, keepdim=True)
    hub_shield = (bg_e2_gpu > q_thresh)

    sys_prefix_ids = tok(make_qa_prompt(tok, ""), add_special_tokens=False).input_ids
    qa_sys_skip = max(0, len(sys_prefix_ids) - 12)

    # Methods to trace cleanly across t = 100 -> 250 -> 500 -> 1000!
    configs = [
        ("lora", 2e-5, 0, 0),
        ("lora", 5e-5, 0, 0),
        ("static_idf", 0.25, 256, 999),
        ("sparse_rand_wo", 0.35, 256, 1),
        ("wonm_c1", 0.25, 256, 1),
        ("wonm_c1", 0.35, 256, 1),
        ("wonm_c2", 0.25, 512, 2),
        ("full_ft", 5e-6, 0, 0),
    ]

    res = {"base": base_eval, "checkpoints": checkpoints, "trajectories": []}

    for method, scale, tk, cmax in configs:
        restore_state(model, snap)
        t_start = time.time()
        traj = {"method": method, "scale": scale, "top_k": tk, "c_max": cmax, "points": []}
        print(f"\n--- Trajectory: {method} (s={scale}, k={tk}, c_max={cmax}) ---", flush=True)

        if method == "full_ft":
            model.train()
            for p in model.parameters():
                p.requires_grad_(True)
            opt = torch.optim.AdamW(model.parameters(), lr=scale, weight_decay=0.0, fused=True)
            for idx, item in enumerate(stream_1000, 1):
                inp, labels, _ = encode_fact_example(tok, item, "qa_chat")
                for _ in range(3):
                    opt.zero_grad(set_to_none=True)
                    model(input_ids=inp, labels=labels, use_cache=False).loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                if idx in checkpoints:
                    ev = eval_checkpoint(model, tok, stream_1000[:idx], splits, mmlu_items, wt_val_ids, do_gsm=(idx == 1000))
                    k_drop = round(100.0 * (base_eval["known_f1"] - ev["known_f1"]) / max(1e-6, base_eval["known_f1"]), 1)
                    ev["known_forget_pct"] = k_drop
                    ev["mmlu_drop_pp"] = round(base_eval["mmlu_acc"] - ev["mmlu_acc"], 2)
                    ev["elapsed_sec"] = round(time.time() - t_start, 1)
                    traj["points"].append(ev)
                    print(f"  [t={idx:4d}] ({ev['elapsed_sec']:5.1f}s) NEW={ev['new_f1']:5.1f}% (E100={ev['early100_f1']:4.1f} L100={ev['late100_f1']:4.1f}) | Known={ev['known_f1']:5.1f}% ({k_drop:+5.1f}%) | MMLU={ev['mmlu_acc']:5.1f}% | GSM={ev['gsm_acc']} | NQ={ev['nq_f1']:5.1f}% | PPL={ev['wt_ppl']:.2f}", flush=True)
                    model.train()
            del opt
        elif method == "lora":
            cfg = LoraConfig(
                r=16, lora_alpha=32,
                target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
                lora_dropout=0.0, bias="none", task_type="CAUSAL_LM",
            )
            pm = get_peft_model(model, cfg)
            pm.train()
            tr = [p for p in pm.parameters() if p.requires_grad]
            opt = torch.optim.AdamW(tr, lr=scale, weight_decay=0.0, fused=True)
            for idx, item in enumerate(stream_1000, 1):
                inp, labels, _ = encode_fact_example(tok, item, "qa_chat")
                for _ in range(3):
                    opt.zero_grad(set_to_none=True)
                    pm(input_ids=inp, labels=labels, use_cache=False).loss.backward()
                    torch.nn.utils.clip_grad_norm_(tr, 1.0)
                    opt.step()
                if idx in checkpoints:
                    ev = eval_checkpoint(pm, tok, stream_1000[:idx], splits, mmlu_items, wt_val_ids, do_gsm=(idx == 1000))
                    k_drop = round(100.0 * (base_eval["known_f1"] - ev["known_f1"]) / max(1e-6, base_eval["known_f1"]), 1)
                    ev["known_forget_pct"] = k_drop
                    ev["mmlu_drop_pp"] = round(base_eval["mmlu_acc"] - ev["mmlu_acc"], 2)
                    ev["elapsed_sec"] = round(time.time() - t_start, 1)
                    traj["points"].append(ev)
                    print(f"  [t={idx:4d}] ({ev['elapsed_sec']:5.1f}s) NEW={ev['new_f1']:5.1f}% (E100={ev['early100_f1']:4.1f} L100={ev['late100_f1']:4.1f}) | Known={ev['known_f1']:5.1f}% ({k_drop:+5.1f}%) | MMLU={ev['mmlu_acc']:5.1f}% | GSM={ev['gsm_acc']} | NQ={ev['nq_f1']:5.1f}% | PPL={ev['wt_ppl']:.2f}", flush=True)
                    pm.train()
            model = pm.merge_and_unload()
            del opt
        else:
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
            rng = torch.Generator(device="cuda").manual_seed(42)
            model.train()

            for idx, item in enumerate(stream_1000, 1):
                inp, labels, _ = encode_fact_example(tok, item, "qa_chat")
                cur_s[0] = min(qa_sys_skip, max(0, inp.shape[1] - 4))
                eff_beta = 0.0 if method == "static_idf" else 2.0
                stream_mean = (stream_e2_sum / float(idx - 1)) if idx > 1 else torch.zeros_like(bg_e2_gpu)
                base_denom = bg_e2_gpu + eff_beta * stream_mean + 0.01 * med_bg
                use_shield = method.startswith("wonm")
                locked = (hub_shield if use_shield else torch.zeros_like(hub_shield)) | (usage_count >= cmax)

                for p in down_params:
                    p.grad = None
                cap[0] = True
                loss = model(input_ids=inp, labels=labels, use_cache=False).loss
                cap[0] = False
                loss.backward()

                scores = torch.rand((n_layers, d_ff), generator=rng, device="cuda") if method == "sparse_rand_wo" else (cur_e2 / base_denom)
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
                    ev = eval_checkpoint(model, tok, stream_1000[:idx], splits, mmlu_items, wt_val_ids, do_gsm=(idx == 1000))
                    k_drop = round(100.0 * (base_eval["known_f1"] - ev["known_f1"]) / max(1e-6, base_eval["known_f1"]), 1)
                    ev["known_forget_pct"] = k_drop
                    ev["mmlu_drop_pp"] = round(base_eval["mmlu_acc"] - ev["mmlu_acc"], 2)
                    ev["max_slot_hits"] = int(usage_count.max().item())
                    ev["elapsed_sec"] = round(time.time() - t_start, 1)
                    traj["points"].append(ev)
                    print(f"  [t={idx:4d}] ({ev['elapsed_sec']:5.1f}s) NEW={ev['new_f1']:5.1f}% (E100={ev['early100_f1']:4.1f} L100={ev['late100_f1']:4.1f}) | Known={ev['known_f1']:5.1f}% ({k_drop:+5.1f}%) | MMLU={ev['mmlu_acc']:5.1f}% | GSM={ev['gsm_acc']} | NQ={ev['nq_f1']:5.1f}% | PPL={ev['wt_ppl']:.2f} maxH={ev['max_slot_hits']}", flush=True)
                    model.train()

            for h in hooks:
                h.remove()
            for p in model.parameters():
                p.grad = None

        torch.cuda.empty_cache()
        res["trajectories"].append(traj)
        with open(out_path, "w") as f:
            json.dump(res, f, indent=2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--workdir", default=str(Path(__file__).resolve().parent.parent))
    args = ap.parse_args()

    tag = args.model.replace("/", "_").lower()
    splits_path = os.path.join(args.workdir, "results", f"splits_{tag}.json")
    splits_1000_path = os.path.join(args.workdir, "results", f"splits_1000_{tag}.json")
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

    s1000 = prepare_1000_unknown(model, tok, splits_1000_path, splits)["tqa_unknown_1000"]
    snap = snapshot_state(model)

    base_eval = eval_checkpoint(model, tok, s1000[:100], splits, mmlu_items, wt_val_ids, do_gsm=True)
    print(f"\n[BASE] Known={base_eval['known_f1']}% | NQ={base_eval['nq_f1']}% | MMLU={base_eval['mmlu_acc']}% | GSM512={base_eval['gsm_acc']}% | PPL={base_eval['wt_ppl']}", flush=True)

    # Part A: Multi-View Declarative Cross-Format Generalization
    model = run_multiview_declarative(
        model, tok, snap, splits, bg_stats, mmlu_items, wt_val_ids, base_eval,
        os.path.join(args.workdir, "results", f"v4_multiview_decl_{tag}.json"),
    )

    # Part B: 1,000-Fact Sequential Horizon Curve
    run_horizon_1000(
        model, tok, snap, s1000, splits, bg_stats, mmlu_items, wt_val_ids, base_eval,
        os.path.join(args.workdir, "results", f"v4_horizon1000_{tag}.json"),
    )
    print("\n=== STAGE 1 (MULTI-VIEW + 1000-FACT HORIZON) COMPLETE ===")


if __name__ == "__main__":
    main()
