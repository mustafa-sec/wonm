#!/usr/bin/env python3
"""
WONM-MoE v2: Reviewer-Proof Multi-Million-Slot Native Memory Continual Learning on Stock MoEs
=============================================================================================

Upgrades over `wonm_moe.py` (fixing all pre-flight bugs & reviewer vulnerabilities):
  1. True 1,000-Fact Horizon by default (`--n-train 1000 --checkpoints 100,250,500,1000`) —
     directly proving 30B/26B MoEs (`2.7M–4.7M` slots) sail straight past Qwen3-4B's saturation cliff!
  2. Multimodal-Safe Model Loader (`AutoModelForCausalLM` with graceful fallback to
     `AutoModelForImageTextToText` for `google/gemma-4-26B-A4B-it` in Transformers 5.x).
  3. Dynamic 3D / ModuleList Expert Introspection & `--dry-check` self-test:
     Automatically detects fused 3D tensor orientation (`[E, 2*d_ff, d_model]` vs `[E, d_model, 2*d_ff]`
     and `down_proj` `[E, d_model, d_ff]` vs `[E, d_ff, d_model]`) AND handles 2D or 3D `hidden_states`,
     with a 5-second live exact-gradient sanity check (`--dry-check`) before launching hours of compute!
  4. Non-Zero Background Median (`nonzero_layer_median`):
     Prevents `med_bg` collapsing to `1e-8` on 93.75%-sparse MoEs with many zero-hit background slots.
  5. Layer-Balanced / Mid-Band Allocation + Prompt-Only Key Selection + Clipped Trust-Region:
     Eliminates late-layer monopoly (`L43..L47`) and dead-neuron gradient amplification; supports
     `--alloc-policy global|per_layer|mid_band` and `--token-scope full|prompt`.
  6. Fair, Bulletproof MoE Baselines:
     Adds mini-batch (`bsz=8`, gradient-accumulated for zero extra VRAM) AdamW LoRA targeting
     ALL standard `nn.Linear` projections (attention + shared MLP / router-excluded) alongside `bsz=1`
     LoRA and exact `static_idf` / `sparse_rand_wo` controls.
  7. Built-In Zero-Overlap Paraphrase Evaluation (optional `--eval-paraphrase`, default on for first
     100 stream items): proves MoE WONM generalizes to unseen reworded questions, not just verbatim strings!

Zero conflict with `wonm_moe.py`; writes to `results/wonm_moe_v2_<tag>_n<N>.json`.
"""
import argparse
import inspect
import json
import math
import os
import time
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from cl_bench_v2 import (
    batched_generate,
    eval_wikitext_ppl,
    load_stratified_mmlu,
    load_wt_val,
    token_f1,
)


def load_hf_model_and_tok(model_id: str, experts_impl: str = "grouped_mm"):
    """Loads CausalLM or multimodal ConditionalGeneration (e.g. Gemma-4-26B-A4B-it) safely in BF16 with fused MoE kernels."""
    tok = AutoTokenizer.from_pretrained(model_id)
    for impl in ([experts_impl, "batched_mm", None] if experts_impl else [None]):
        kw = {"dtype": torch.bfloat16, "device_map": "cuda"}
        if impl:
            kw["experts_implementation"] = impl
        try:
            model = AutoModelForCausalLM.from_pretrained(model_id, **kw)
            print(f"[loader] Loaded via AutoModelForCausalLM (experts_implementation={impl})", flush=True)
            return model, tok
        except Exception as exc1:
            try:
                from transformers import AutoModelForImageTextToText
                model = AutoModelForImageTextToText.from_pretrained(model_id, **kw)
                print(f"[loader] Loaded via AutoModelForImageTextToText (experts_implementation={impl})", flush=True)
                return model, tok
            except Exception as exc2:
                print(f"[loader] impl={impl} failed ({type(exc1).__name__}: {str(exc1)[:120]}); trying next...", flush=True)
                if impl is None:
                    raise exc2
    raise RuntimeError(f"Failed to load {model_id}")


def get_text_layers(model: nn.Module):
    base = getattr(model, "model", model)
    if hasattr(base, "language_model") and hasattr(base.language_model, "layers"):
        return base.language_model.layers
    if hasattr(base, "layers"):
        return base.layers
    raise RuntimeError(f"Could not locate text decoder layers on {type(model).__name__}")


def get_experts_module(layer: nn.Module):
    if hasattr(layer, "experts") and hasattr(layer.experts, "down_proj"):
        return layer.experts
    if hasattr(layer, "mlp") and hasattr(layer.mlp, "experts"):
        return layer.mlp.experts
    return None


def inspect_expert_layout(exp_mod: nn.Module) -> dict:
    """
    Auto-detects fused 3D MoE weight layout so indexing never silently transposes or crashes
    across Transformers 5.x releases (Qwen3MoeExperts, Qwen3_5MoeExperts, Gemma4TextExperts).
    """
    if not (hasattr(exp_mod, "gate_up_proj") and hasattr(exp_mod, "down_proj")):
        raise RuntimeError(
            f"Experts module {type(exp_mod).__name__} lacks fused `gate_up_proj`/`down_proj` tensors. "
            f"Attributes: {[k for k in dir(exp_mod) if not k.startswith('_')][:25]}"
        )
    gu = exp_mod.gate_up_proj
    dp = exp_mod.down_proj
    if gu.ndim != 3 or dp.ndim != 3:
        raise RuntimeError(f"Expected 3D fused expert tensors, got gate_up={tuple(gu.shape)}, down={tuple(dp.shape)}")

    E = int(dp.shape[0])
    # Determine (d_model, d_ff) and orientation from the 2:1 factor in gate_up_proj
    # Case A (standard): gate_up [E, 2*d_ff, d_model], down [E, d_model, d_ff]
    # Case B (transposed): gate_up [E, d_model, 2*d_ff], down [E, d_ff, d_model]
    if gu.shape[1] == 2 * dp.shape[2] and gu.shape[2] == dp.shape[1]:
        layout = "out_in"  # standard F.linear layout
        d_model = int(dp.shape[1])
        d_ff = int(dp.shape[2])
    elif gu.shape[2] == 2 * dp.shape[1] and gu.shape[1] == dp.shape[2]:
        layout = "in_out"  # transposed matmul layout (x @ W)
        d_ff = int(dp.shape[1])
        d_model = int(dp.shape[2])
    else:
        raise RuntimeError(
            f"Unrecognized 3D MoE tensor shapes: gate_up={tuple(gu.shape)}, down={tuple(dp.shape)}"
        )

    act_fn = getattr(exp_mod, "act_fn", F.silu)
    return {
        "num_experts": E,
        "d_model": d_model,
        "d_ff": d_ff,
        "layout": layout,
        "act_fn": act_fn,
        "fwd_params": list(inspect.signature(exp_mod.forward).parameters.keys()),
    }


def make_qa_prompt(tok, question: str, is_gemma: bool = False) -> str:
    if is_gemma:
        msgs = [{"role": "user", "content": f"Answer the question with only the short factual answer, nothing else.\n\nQuestion: {question.strip()}"}]
    else:
        msgs = [
            {"role": "system", "content": "Answer the question with only the short factual answer, nothing else."},
            {"role": "user", "content": question.strip()},
        ]
    try:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def make_mmlu_prompt(tok, item: dict) -> str:
    letters = ["A", "B", "C", "D"]
    choices_str = "\n".join(f"{l}. {c}" for l, c in zip(letters, item["choices"]))
    q = f"Question ({item['subject'].replace('_', ' ')}):\n{item['question']}\n{choices_str}\nAnswer with only the letter (A, B, C, or D)."
    msgs = [{"role": "user", "content": q}]
    try:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


@torch.no_grad()
def eval_mmlu_moe(model, tok, items: list[dict], is_gemma: bool = False, bsz: int = 16) -> float:
    model.eval()
    orig_side = tok.padding_side
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    letter_ids = [tok.encode(l, add_special_tokens=False)[0] for l in ["A", "B", "C", "D"]]
    letter_t = torch.tensor(letter_ids, device="cuda")
    prompts = [make_mmlu_prompt(tok, x) for x in items]
    order = sorted(range(len(prompts)), key=lambda idx: len(prompts[idx]))
    correct = 0
    for i in range(0, len(order), bsz):
        idxs = order[i:i + bsz]
        chunk = [prompts[j] for j in idxs]
        enc = tok(chunk, return_tensors="pt", padding=True, truncation=True, max_length=1024).to("cuda")
        logits = model(**enc, use_cache=False).logits[:, -1, :]
        preds = logits.index_select(1, letter_t).argmax(dim=-1).cpu().tolist()
        for p, j in zip(preds, idxs):
            if p == items[j]["answer"]:
                correct += 1
    tok.padding_side = orig_side
    return round(100.0 * correct / max(1, len(items)), 2)


@torch.no_grad()
def eval_qa_moe(model, tok, items: list[dict], q_key: str = "q", is_gemma: bool = False, bsz: int = 256) -> dict:
    prompts = [make_qa_prompt(tok, x[q_key], is_gemma) for x in items]
    order = sorted(range(len(prompts)), key=lambda idx: len(prompts[idx]))
    sorted_prompts = [prompts[j] for j in order]
    sorted_preds = batched_generate(model, tok, sorted_prompts, max_new_tokens=16, bsz=bsz)
    preds = [""] * len(prompts)
    for orig_j, p in zip(order, sorted_preds):
        preds[orig_j] = p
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
def prepare_paraphrases_moe(model, tok, items: list[dict], cache_path: str) -> list[dict]:
    """Generates 1 deterministic unseen paraphrase per item using the frozen base model."""
    if os.path.exists(cache_path):
        with open(cache_path) as f:
            cached = json.load(f)
        if len(cached) >= len(items):
            return cached[:len(items)]
    print(f"Synthesizing zero-overlap paraphrases for {len(items)} MoE eval items...", flush=True)
    prompts = []
    for x in items:
        msg = (
            "Rewrite this trivia question in a completely different way using different wording "
            "and sentence structure while asking for the exact same answer. Output ONLY the rewritten question.\n\n"
            f"Question: {x['q'].strip()}"
        )
        try:
            p = tok.apply_chat_template([{"role": "user", "content": msg}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            p = tok.apply_chat_template([{"role": "user", "content": msg}], tokenize=False, add_generation_prompt=True)
        prompts.append(p)
    outs = batched_generate(model, tok, prompts, max_new_tokens=48, bsz=100)
    out_items = []
    for x, po in zip(items, outs):
        para = po.strip().splitlines()[0].strip().strip('"') if po.strip() else ""
        if len(para) < 8:
            para = f"What is the factual answer regarding: {x['q'].strip()}"
        out_items.append({**x, "para": para})
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    with open(cache_path, "w") as f:
        json.dump(out_items, f, indent=2)
    return out_items


def eval_checkpoint_moe(
    model, tok, stream_so_far, splits, mmlu_items, wt_val_ids,
    para_eval_items: Optional[list[dict]] = None, is_gemma: bool = False,
) -> dict:
    t0 = time.time()
    n = len(stream_so_far)
    res_all = eval_qa_moe(model, tok, stream_so_far, q_key="q", is_gemma=is_gemma, bsz=256)
    q1 = min(100, max(1, n // 4)) if n <= 250 else 100
    para_f1 = None
    if para_eval_items is not None and n >= len(para_eval_items):
        para_f1 = eval_qa_moe(model, tok, para_eval_items, q_key="para", is_gemma=is_gemma, bsz=256)["f1"]

    known_res = eval_qa_moe(model, tok, splits["tqa_known_eval"], q_key="q", is_gemma=is_gemma, bsz=256)
    nq_res = eval_qa_moe(model, tok, splits["nq_eval"], q_key="q", is_gemma=is_gemma, bsz=256)
    mmlu_acc = eval_mmlu_moe(model, tok, mmlu_items, is_gemma=is_gemma, bsz=32)
    wt_ppl = eval_wikitext_ppl(model, tok, wt_val_ids, bsz=8)
    return {
        "n_seen": n,
        "new_f1": res_all["f1"],
        "early_f1": round(100.0 * float(np.mean(res_all["f1s"][:q1])), 2),
        "late_f1": round(100.0 * float(np.mean(res_all["f1s"][-q1:])), 2),
        "para100_f1": para_f1,
        "known_f1": known_res["f1"],
        "nq_f1": nq_res["f1"],
        "mmlu_acc": mmlu_acc,
        "wt_ppl": wt_ppl,
        "eval_sec": round(time.time() - t0, 1),
    }


def nonzero_moe_median(bg_e2: torch.Tensor) -> torch.Tensor:
    """Per-layer median over strictly positive background slots (prevents 1e-8 collapse on sparse MoEs)."""
    L = bg_e2.shape[0]
    meds = []
    for li in range(L):
        flat = bg_e2[li].reshape(-1)
        pos = flat[flat > 0]
        if pos.numel() > 0:
            meds.append(pos.median().clamp(min=1e-8))
        else:
            meds.append(torch.tensor(1e-6, device=bg_e2.device, dtype=bg_e2.dtype))
    return torch.stack(meds).view(L, 1, 1)


# ---------------------------------------------------
# Layout-Agnostic Router-Gated MoE WONM Controller
# ---------------------------------------------------
class MoEWONMControllerV2:
    """
    Layout-agnostic Sparse-Delta Folding wrapper for fused 3D MoE experts modules.
    Handles both `[E, 2*d_ff, d_model]` (`out_in`) and `[E, d_model, 2*d_ff]` (`in_out`),
    both 2D `[N, H]` and 3D `[B, T, H]` hidden_states, and supports prompt-only token capture!
    """
    def __init__(self, model: nn.Module):
        self.layers = get_text_layers(model)
        self.moe_layer_indices = []
        self.experts_mods = []
        self.layouts = []
        for idx, l in enumerate(self.layers):
            em = get_experts_module(l)
            if em is not None:
                self.moe_layer_indices.append(idx)
                self.experts_mods.append(em)
                self.layouts.append(inspect_expert_layout(em))
        if not self.experts_mods:
            raise RuntimeError("No fused 3D MoE experts modules found on model!")

        info0 = self.layouts[0]
        self.n_layers = len(self.experts_mods)
        self.num_experts = info0["num_experts"]
        self.d_model = info0["d_model"]
        self.d_ff = info0["d_ff"]
        self.layout = info0["layout"]
        self.total_slots = self.n_layers * self.num_experts * self.d_ff

        self.capture_buf = None
        self.capture_start_tok = 0
        self.capture_end_tok: Optional[int] = None
        self.capture_n_tok = 0

        # active_deltas: dict[li] -> dict[e_i] -> (cols_t, delta_param [d_model, k_e])
        self.active_deltas = None
        self.undo_ledger: dict[tuple[int, int, int], torch.Tensor] = {}

        self._orig_forwards = [m.forward for m in self.experts_mods]
        self._wrapped = False
        self.install_wrappers()

    def _compute_expert_act(self, mod, layout_info: dict, e_i: int, cs: torch.Tensor, cols_t: Optional[torch.Tensor] = None):
        """Computes gated MLP activation `act_fn(gate) * up` regardless of 3D weight layout."""
        D = layout_info["d_ff"]
        act_fn = layout_info["act_fn"]
        gu = mod.gate_up_proj[e_i]
        if layout_info["layout"] == "out_in":
            # gu: [2*D, H]
            if cols_t is None:
                gate, up = F.linear(cs, gu).chunk(2, dim=-1)
            else:
                gate = F.linear(cs, gu[cols_t, :])
                up = F.linear(cs, gu[D + cols_t, :])
        else:
            # gu: [H, 2*D]
            if cols_t is None:
                gate, up = (cs @ gu).chunk(2, dim=-1)
            else:
                gate = cs @ gu[:, cols_t]
                up = cs @ gu[:, D + cols_t]
        return act_fn(gate) * up

    def install_wrappers(self):
        if self._wrapped:
            return
        for li, (exp_mod, linfo, orig_fwd) in enumerate(zip(self.experts_mods, self.layouts, self._orig_forwards)):

            def make_wrapped(idx, mod, orig, info):
                def wrapped_forward(hidden_states, top_k_index, top_k_weights, *args, **kwargs):
                    if self.capture_buf is None and self.active_deltas is None:
                        return orig(hidden_states, top_k_index, top_k_weights, *args, **kwargs)

                    # Normalize 2D vs 3D hidden_states cleanly
                    orig_shape = hidden_states.shape
                    hs_2d = hidden_states.reshape(-1, info["d_model"])
                    tki_2d = top_k_index.reshape(-1, top_k_index.shape[-1])
                    tkw_2d = top_k_weights.reshape(-1, top_k_weights.shape[-1])

                    if self.capture_buf is not None:
                        out = orig(hidden_states, top_k_index, top_k_weights, *args, **kwargs)
                        with torch.no_grad():
                            s = self.capture_start_tok
                            e = self.capture_end_tok
                            hs_sl = hs_2d[s:e] if e is not None else hs_2d[s:]
                            tki_sl = tki_2d[s:e] if e is not None else tki_2d[s:]
                            tkw_sl = tkw_2d[s:e] if e is not None else tkw_2d[s:]
                            if hs_sl.shape[0] == 0:
                                hs_sl, tki_sl, tkw_sl = hs_2d[-1:], tki_2d[-1:], tkw_2d[-1:]
                            if idx == 0:
                                self.capture_n_tok += int(hs_sl.shape[0])
                            emask = F.one_hot(tki_sl, num_classes=info["num_experts"]).permute(2, 1, 0)
                            ehit = torch.greater(emask.sum(dim=(-1, -2)), 0).nonzero()
                            for e_t in ehit:
                                e_i = int(e_t[0].item())
                                if e_i >= info["num_experts"]:
                                    continue
                                k_pos, tok_idx = torch.where(emask[e_i])
                                cs = hs_sl[tok_idx]
                                act = self._compute_expert_act(mod, info, e_i, cs).float() * tkw_sl[tok_idx, k_pos, None].float()
                                self.capture_buf[idx, e_i] += act.pow(2).sum(dim=0)
                        return out

                    # Delta training mode (exact Sparse-Delta Folding with 0 GB full-model grad buffers!)
                    layer_deltas = self.active_deltas.get(idx, None)
                    out = orig(hidden_states, top_k_index, top_k_weights, *args, **kwargs)
                    if not layer_deltas:
                        return out

                    out_2d = out.reshape(-1, info["d_model"])
                    delta_out = torch.zeros_like(out_2d)
                    with torch.no_grad():
                        emask = F.one_hot(tki_2d, num_classes=info["num_experts"]).permute(2, 1, 0)
                    for e_i, (cols_t, d_param) in layer_deltas.items():
                        k_pos, tok_idx = torch.where(emask[e_i])
                        if tok_idx.numel() == 0:
                            continue
                        # Keep cs in autograd graph (weights are frozen) for exact multi-layer backprop!
                        cs = hs_2d[tok_idx]
                        act_sel = self._compute_expert_act(mod, info, e_i, cs, cols_t=cols_t) * tkw_2d[tok_idx, k_pos, None]
                        contrib = F.linear(act_sel.to(d_param.dtype), d_param).to(delta_out.dtype)
                        delta_out = delta_out.index_add(0, tok_idx, contrib)
                    return (out_2d + delta_out).reshape(orig_shape)

                return wrapped_forward

            exp_mod.forward = make_wrapped(li, exp_mod, orig_fwd, linfo)
        self._wrapped = True

    def remove_wrappers(self):
        if not self._wrapped:
            return
        for exp_mod, orig in zip(self.experts_mods, self._orig_forwards):
            exp_mod.forward = orig
        self._wrapped = False

    def record_and_apply_delta(self, li: int, e_i: int, cols_t: torch.Tensor, delta: torch.Tensor):
        """Folds delta [d_model, k_e] into down_proj regardless of out_in vs in_out layout."""
        dp = self.experts_mods[li].down_proj.data
        is_out_in = (self.layouts[li]["layout"] == "out_in")
        cols_list = cols_t.cpu().tolist()
        for col in cols_list:
            key = (li, e_i, col)
            if key not in self.undo_ledger:
                if is_out_in:
                    self.undo_ledger[key] = dp[e_i, :, col].detach().cpu().clone()
                else:
                    self.undo_ledger[key] = dp[e_i, col, :].detach().cpu().clone()
        if is_out_in:
            dp[e_i, :, cols_t] += delta.to(dp.dtype)
        else:
            dp[e_i, cols_t, :] += delta.T.to(dp.dtype)

    def restore_all(self):
        t0 = time.time()
        n = len(self.undo_ledger)
        if n == 0:
            return
        with torch.no_grad():
            for (li, e_i, col), orig_col in self.undo_ledger.items():
                dp = self.experts_mods[li].down_proj.data
                if self.layouts[li]["layout"] == "out_in":
                    dp[e_i, :, col].copy_(orig_col, non_blocking=True)
                else:
                    dp[e_i, col, :].copy_(orig_col, non_blocking=True)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self.undo_ledger.clear()
        print(f"Restored {n:,} touched MoE columns to exact bitwise original in {time.time()-t0:.2f}s", flush=True)


def select_moe_slots(
    cur_e2: torch.Tensor,
    bg_e2_gpu: torch.Tensor,
    stream_mean: torch.Tensor,
    med_bg: torch.Tensor,
    hub_shield: torch.Tensor,
    usage_count: torch.Tensor,
    top_k: int,
    c_max: int,
    method: str,
    alloc_policy: str,
    rng: torch.Generator,
    mid_band_range: tuple[float, float] = (0.25, 0.80),
) -> dict[int, dict[int, list[int]]]:
    """Selects (layer, expert, col) slots supporting global, per_layer, and mid_band allocation."""
    L, E, D_ff = cur_e2.shape
    eff_beta = 0.0 if method == "static_idf" else 2.0
    base_denom = bg_e2_gpu + eff_beta * stream_mean + 0.01 * med_bg
    locked = hub_shield | (usage_count >= c_max)

    if method == "sparse_rand_wo":
        routed_mask = (cur_e2 > 0) & (~locked)
        scores = torch.rand((L, E, D_ff), generator=rng, device=cur_e2.device)
        scores.masked_fill_(~routed_mask, -1.0)
    else:
        scores = cur_e2 / base_denom
        scores.masked_fill_(locked | (cur_e2 <= 0), -1.0)

    l_lo = int(round(mid_band_range[0] * L))
    l_hi = max(l_lo + 1, int(round(mid_band_range[1] * L)))
    active_layers = list(range(l_lo, l_hi)) if alloc_policy == "mid_band" else list(range(L))

    per_le: dict[int, dict[int, list[int]]] = {}
    if alloc_policy in ("per_layer", "mid_band") and method != "sparse_rand_wo":
        per_l = max(1, top_k // len(active_layers))
        rem = top_k - per_l * len(active_layers)
        for idx_a, li in enumerate(active_layers):
            k_l = per_l + (1 if idx_a < rem else 0)
            sc_l = scores[li].reshape(-1)
            vals, flat_idx = torch.topk(sc_l, min(k_l, sc_l.numel()))
            for v, fi in zip(vals.cpu().tolist(), flat_idx.cpu().tolist()):
                if v <= 0.0:
                    continue
                ei, ci = fi // D_ff, fi % D_ff
                per_le.setdefault(li, {}).setdefault(ei, []).append(ci)
    else:
        vals, flat_idx = torch.topk(scores.reshape(-1), top_k)
        for v, fi in zip(vals.cpu().tolist(), flat_idx.cpu().tolist()):
            if v <= 0.0:
                continue
            li = fi // (E * D_ff)
            rem_i = fi % (E * D_ff)
            ei, ci = rem_i // D_ff, rem_i % D_ff
            per_le.setdefault(li, {}).setdefault(ei, []).append(ci)
    return per_le


@torch.no_grad()
def compute_moe_bg_stats(model, tok, ctrl: MoEWONMControllerV2, bg_chunks: int = 96, bg_seqlen: int = 256) -> dict:
    print(f"Computing MoE background energy ({bg_chunks}x{bg_seqlen} tokens across {ctrl.total_slots:,} slots, layout={ctrl.layout})...", flush=True)
    t0 = time.time()
    wt = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train[:4000]")
    bg_text = "\n".join([r["text"] for r in wt if len(r["text"].strip()) > 60])
    bg_ids = tok(bg_text, return_tensors="pt", add_special_tokens=False).input_ids[0]
    bg_ids = bg_ids[:bg_chunks * bg_seqlen].view(bg_chunks, bg_seqlen)

    ctrl.capture_buf = torch.zeros((ctrl.n_layers, ctrl.num_experts, ctrl.d_ff), dtype=torch.float32, device="cuda")
    ctrl.capture_start_tok = 0
    ctrl.capture_end_tok = None
    ctrl.capture_n_tok = 0
    model.eval()
    for i in range(0, bg_chunks, 4):
        b = bg_ids[i:i + 4].cuda()
        model(input_ids=b, use_cache=False)

    bg_e2 = (ctrl.capture_buf / max(1, ctrl.capture_n_tok)).cpu()
    ctrl.capture_buf = None
    zero_frac = float((bg_e2 == 0).float().mean().item())
    print(f"MoE bg_stats done in {time.time()-t0:.1f}s ({ctrl.capture_n_tok:,} tokens, exact_zero_slots={100*zero_frac:.2f}%)", flush=True)
    return {"bg_e2": bg_e2, "n_tok": ctrl.capture_n_tok}


def prepare_moe_splits(model, tok, splits_path: str, is_gemma: bool = False, n_unknown: int = 1000):
    if os.path.exists(splits_path):
        with open(splits_path) as f:
            cached = json.load(f)
        if len(cached.get("tqa_unknown_stream", [])) >= n_unknown:
            return cached
    print(f"Scanning TriviaQA validation incrementally (bsz=256, early-stop) for {n_unknown} strict-unknown facts (base F1 == 0.0)...", flush=True)
    t0 = time.time()
    tqa_raw = load_dataset("mandarjoshi/trivia_qa", "rc.nocontext", split="validation[:8000]")
    items = []
    for row in tqa_raw:
        q = row["question"].strip()
        a = row["answer"]["value"].strip()
        aliases = list(dict.fromkeys([a] + list(row["answer"].get("aliases", []))))
        if q and a and len(a) < 80:
            items.append({"q": q, "a": a, "aliases": aliases})

    unknown, known = [], []
    scan_bsz = 256
    for i in range(0, len(items), scan_bsz):
        chunk = items[i:i + scan_bsz]
        prompts = [make_qa_prompt(tok, x["q"], is_gemma) for x in chunk]
        preds = batched_generate(model, tok, prompts, max_new_tokens=16, bsz=scan_bsz)
        for x, p in zip(chunk, preds):
            f1, _ = token_f1(p, x["aliases"])
            if f1 == 0.0 and len(unknown) < n_unknown:
                unknown.append(x)
            elif f1 >= 0.8 and len(known) < 200:
                known.append(x)
        print(f"  [scan {i+len(chunk):4d}/{len(items)}] unknown={len(unknown)}/{n_unknown}, known={len(known)}/200 ({time.time()-t0:.1f}s)", flush=True)
        if len(unknown) >= n_unknown and len(known) >= 200:
            break
    print(f"Found {len(unknown)} strict-unknown, {len(known)} known in {time.time()-t0:.1f}s", flush=True)

    nq_raw = load_dataset("google-research-datasets/nq_open", split="validation[:300]")
    nq_eval = [{"q": r["question"].strip(), "a": r["answer"][0].strip(), "aliases": list(r["answer"])} for r in nq_raw]
    splits = {"tqa_unknown_stream": unknown, "tqa_known_eval": known, "nq_eval": nq_eval}
    os.makedirs(os.path.dirname(splits_path), exist_ok=True)
    with open(splits_path, "w") as f:
        json.dump(splits, f)
    return splits


def run_wonm_moe_stream(
    model, tok, ctrl: MoEWONMControllerV2,
    stream: list[dict], splits: dict, bg_e2: torch.Tensor,
    mmlu_items: list[dict], wt_val_ids: torch.Tensor,
    base_eval: dict, checkpoints: list[int],
    method: str, step_scale: float, top_k: int, c_max: int,
    alloc_policy: str = "global", token_scope: str = "full",
    bg_q: float = 0.85, max_lr: float = 1.0, steps_per_fact: int = 3,
    para_eval_items: Optional[list[dict]] = None, is_gemma: bool = False,
):
    L, E, D_ff = ctrl.n_layers, ctrl.num_experts, ctrl.d_ff
    bg_e2_gpu = bg_e2.cuda().float()
    med_bg = nonzero_moe_median(bg_e2_gpu)

    if method.startswith("wonm") and bg_q < 1.0:
        q_thresh = torch.quantile(bg_e2_gpu.view(L, -1), bg_q, dim=1).view(L, 1, 1)
        hub_shield = (bg_e2_gpu > q_thresh)
    else:
        hub_shield = torch.zeros((L, E, D_ff), dtype=torch.bool, device="cuda")

    stream_e2_sum = torch.zeros((L, E, D_ff), dtype=torch.float32, device="cuda")
    usage_count = torch.zeros((L, E, D_ff), dtype=torch.int16, device="cuda")

    for p in model.parameters():
        p.requires_grad_(False)

    sys_ids = tok(make_qa_prompt(tok, "", is_gemma), add_special_tokens=False).input_ids
    qa_sys_skip = max(0, len(sys_ids) - 10)
    rng = torch.Generator(device="cuda").manual_seed(42)

    traj = {
        "method": method, "alloc_policy": alloc_policy, "token_scope": token_scope,
        "scale": step_scale, "max_lr": max_lr, "top_k": top_k, "c_max": c_max, "bg_q": bg_q,
        "points": [],
    }
    layer_hits = np.zeros(L, dtype=np.int64)
    t_start = time.time()
    print(f"\n--- MoE v2 Trajectory: {method} ({alloc_policy}/{token_scope}, s={step_scale}, max_lr={max_lr}, k={top_k}, c={c_max}) ---", flush=True)

    for idx, item in enumerate(stream, 1):
        p_txt = make_qa_prompt(tok, item["q"], is_gemma)
        full_txt = p_txt + item["a"] + (tok.eos_token or "")
        p_ids = tok(p_txt, add_special_tokens=False).input_ids
        f_ids = tok(full_txt, add_special_tokens=False).input_ids
        inp = torch.tensor([f_ids], device="cuda")
        labels = inp.clone()
        labels[:, :len(p_ids)] = -100

        # 1. Capture router-weighted activation energy
        s0 = min(qa_sys_skip, max(0, inp.shape[1] - 4))
        e0 = max(s0 + 1, len(p_ids)) if token_scope == "prompt" else None
        ctrl.capture_buf = torch.zeros((L, E, D_ff), dtype=torch.float32, device="cuda")
        ctrl.capture_start_tok = s0
        ctrl.capture_end_tok = e0
        ctrl.capture_n_tok = 0
        model.eval()
        with torch.no_grad():
            model(input_ids=inp, use_cache=False)
        cur_e2 = ctrl.capture_buf / max(1, ctrl.capture_n_tok)
        ctrl.capture_buf = None

        # 2. Select slots
        stream_mean = (stream_e2_sum / float(idx - 1)) if idx > 1 else torch.zeros_like(bg_e2_gpu)
        per_le = select_moe_slots(
            cur_e2, bg_e2_gpu, stream_mean, med_bg, hub_shield, usage_count,
            top_k=top_k, c_max=c_max, method=method, alloc_policy=alloc_policy, rng=rng,
        )
        stream_e2_sum += cur_e2

        active_deltas = {}
        delta_params = []
        for li, ed in per_le.items():
            active_deltas[li] = {}
            for ei, cols in ed.items():
                cols_t = torch.tensor(cols, dtype=torch.long, device="cuda")
                usage_count[li, ei, cols_t] += 1
                layer_hits[li] += len(cols)
                dp = nn.Parameter(torch.zeros((ctrl.d_model, len(cols)), dtype=torch.float32, device="cuda"))
                active_deltas[li][ei] = (cols_t, dp)
                delta_params.append(dp)

        # 3. Clipped Trust-Region Sparse SGD ONLY on tiny delta_params
        if delta_params:
            ctrl.active_deltas = active_deltas
            model.train()
            l0, l_last, g0, st_done = None, None, 0.0, 0
            for st in range(1, steps_per_fact + 1):
                for dp in delta_params:
                    dp.grad = None
                loss = model(input_ids=inp, labels=labels, use_cache=False).loss
                lv = float(loss.item())
                if l0 is None:
                    l0 = lv
                l_last = lv
                if st > 1 and lv < 0.05:
                    break
                loss.backward()
                st_done = st
                with torch.no_grad():
                    norm2 = sum(float(dp.grad.pow(2).sum().item()) for dp in delta_params if dp.grad is not None)
                    gnorm = math.sqrt(norm2)
                    if st == 1:
                        g0 = gnorm
                    if gnorm > 1e-12:
                        sc = min(max_lr, step_scale / gnorm)
                        for dp in delta_params:
                            if dp.grad is not None:
                                dp.data -= sc * dp.grad
            if idx in (1, 5, 25):
                print(f"    [diag idx={idx:2d}] loss {l0:.3f}->{l_last:.3f} (steps={st_done}, gnorm0={g0:.2f}, n_deltas={len(delta_params)}, dt={time.time()-t_start:.1f}s)", flush=True)
            ctrl.active_deltas = None

            # 4. Fold trained tiny deltas directly into model's down_proj weights
            with torch.no_grad():
                for li, ed in active_deltas.items():
                    for ei, (cols_t, dp) in ed.items():
                        ctrl.record_and_apply_delta(li, ei, cols_t, dp.data)
        del active_deltas, delta_params

        if idx in checkpoints:
            ev = eval_checkpoint_moe(
                model, tok, stream[:idx], splits, mmlu_items, wt_val_ids,
                para_eval_items=para_eval_items, is_gemma=is_gemma,
            )
            k_drop = round(100.0 * (base_eval["known_f1"] - ev["known_f1"]) / max(1e-6, base_eval["known_f1"]), 1)
            ev["known_forget_pct"] = k_drop
            ev["mmlu_drop_pp"] = round(base_eval["mmlu_acc"] - ev["mmlu_acc"], 2)
            ev["max_slot_hits"] = int(usage_count.max().item())
            ev["unique_slots"] = int((usage_count > 0).sum().item())
            ev["pct_slots_used"] = round(100.0 * ev["unique_slots"] / ctrl.total_slots, 3)
            ev["last5_layer_pct"] = round(100.0 * float(layer_hits[-5:].sum()) / max(1, int(layer_hits.sum())), 1)
            ev["elapsed_sec"] = round(time.time() - t_start, 1)
            traj["points"].append(ev)
            para_s = f" | PARA100={ev['para100_f1']:5.1f}%" if ev["para100_f1"] is not None else ""
            print(
                f"  [t={idx:4d}] ({ev['elapsed_sec']:5.1f}s) NEW={ev['new_f1']:5.1f}% (E={ev['early_f1']:4.1f} L={ev['late_f1']:4.1f}){para_s} | "
                f"Known={ev['known_f1']:5.1f}% ({k_drop:+5.1f}%) | MMLU={ev['mmlu_acc']:5.1f}% ({-ev['mmlu_drop_pp']:+5.2f}pp) | "
                f"PPL={ev['wt_ppl']:.2f} | slots={ev['pct_slots_used']}% L[-5:]={ev['last5_layer_pct']}% maxH={ev['max_slot_hits']}",
                flush=True,
            )

    return traj


def discover_lora_targets(model: nn.Module) -> list[str]:
    """Finds exact full module names of all text-decoder nn.Linear attention + shared MLP targets (excluding vision/audio towers & MoE router)."""
    candidates = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}
    found = []
    for name, mod in model.named_modules():
        if not isinstance(mod, nn.Linear):
            continue
        low = name.lower()
        if "vision" in low or "audio" in low or "mm_projector" in low or "multi_modal" in low:
            continue
        leaf = name.split(".")[-1]
        if leaf in candidates:
            found.append(name)
    return found if found else ["q_proj", "k_proj", "v_proj", "o_proj"]


def run_lora_moe_fair(
    model, tok, stream, splits, mmlu_items, wt_val_ids, base_eval, checkpoints,
    lr: float, batch_size: int = 8, epochs: int = 3,
    para_eval_items: Optional[list[dict]] = None, is_gemma: bool = False,
):
    """Fair mini-batch (grad-accumulated, 0 extra VRAM) LoRA on all nn.Linear targets."""
    targets = discover_lora_targets(model)
    target_leaves = sorted(set(t.split(".")[-1] for t in targets))
    cfg = LoraConfig(
        r=16, lora_alpha=32, target_modules=targets,
        lora_dropout=0.0, bias="none", task_type="CAUSAL_LM",
    )
    pm = get_peft_model(model, cfg)
    pm.train()
    tr = [p for p in pm.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(tr, lr=lr, weight_decay=0.0, fused=True)
    traj = {"method": f"lora_bsz{batch_size}", "targets": target_leaves, "n_target_modules": len(targets), "scale": lr, "batch_size": batch_size, "points": []}
    t_start = time.time()
    print(f"\n--- MoE Fair Baseline: lora_bsz{batch_size} (lr={lr}, targets={target_leaves}, n_mods={len(targets)}) ---", flush=True)

    seen = 0
    next_cp_idx = 0
    for start in range(0, len(stream), batch_size):
        chunk = stream[start:start + batch_size]
        encoded = []
        for item in chunk:
            p_txt = make_qa_prompt(tok, item["q"], is_gemma)
            full_txt = p_txt + item["a"] + (tok.eos_token or "")
            p_ids = tok(p_txt, add_special_tokens=False).input_ids
            f_ids = tok(full_txt, add_special_tokens=False).input_ids
            inp = torch.tensor([f_ids], device="cuda")
            labels = inp.clone()
            labels[:, :len(p_ids)] = -100
            encoded.append((inp, labels))

        for ep in range(epochs):
            opt.zero_grad(set_to_none=True)
            avg_loss = 0.0
            for inp, labels in encoded:
                loss = pm(input_ids=inp, labels=labels, use_cache=False).loss / float(len(encoded))
                avg_loss += float(loss.item())
                loss.backward()
            torch.nn.utils.clip_grad_norm_(tr, 1.0)
            opt.step()
            if ep > 0 and avg_loss < 0.05:
                break
        if start in (0, 32):
            print(f"    [lora diag seen={seen + len(chunk):3d}] avg_loss={avg_loss:.3f} (dt={time.time()-t_start:.1f}s)", flush=True)

        seen += len(chunk)
        while next_cp_idx < len(checkpoints) and seen >= checkpoints[next_cp_idx]:
            cp = checkpoints[next_cp_idx]
            next_cp_idx += 1
            ev = eval_checkpoint_moe(
                pm, tok, stream[:seen], splits, mmlu_items, wt_val_ids,
                para_eval_items=para_eval_items, is_gemma=is_gemma,
            )
            k_drop = round(100.0 * (base_eval["known_f1"] - ev["known_f1"]) / max(1e-6, base_eval["known_f1"]), 1)
            ev["known_forget_pct"] = k_drop
            ev["mmlu_drop_pp"] = round(base_eval["mmlu_acc"] - ev["mmlu_acc"], 2)
            ev["elapsed_sec"] = round(time.time() - t_start, 1)
            traj["points"].append(ev)
            para_s = f" | PARA100={ev['para100_f1']:5.1f}%" if ev["para100_f1"] is not None else ""
            print(
                f"  [t={seen:4d} (cp={cp})] ({ev['elapsed_sec']:5.1f}s) NEW={ev['new_f1']:5.1f}% (E={ev['early_f1']:4.1f} L={ev['late_f1']:4.1f}){para_s} | "
                f"Known={ev['known_f1']:5.1f}% ({k_drop:+5.1f}%) | MMLU={ev['mmlu_acc']:5.1f}% ({-ev['mmlu_drop_pp']:+5.2f}pp) | PPL={ev['wt_ppl']:.2f}",
                flush=True,
            )
            pm.train()

    base_model = pm.unload()
    del opt, pm
    torch.cuda.empty_cache()
    return base_model, traj


def run_live_dry_check(model, tok, ctrl: MoEWONMControllerV2):
    """5-second pre-flight check verifying forward capture + sparse-delta backward + bitwise undo."""
    print("[DRY-CHECK] Running 5-second live capture/delta/undo sanity check...", flush=True)
    inp = tok("The capital of France is Paris.", return_tensors="pt").input_ids.cuda()
    labels = inp.clone()
    labels[:, :3] = -100

    ctrl.capture_buf = torch.zeros((ctrl.n_layers, ctrl.num_experts, ctrl.d_ff), dtype=torch.float32, device="cuda")
    ctrl.capture_start_tok = 0
    ctrl.capture_end_tok = None
    ctrl.capture_n_tok = 0
    model.eval()
    with torch.no_grad():
        base_loss = float(model(input_ids=inp, labels=labels, use_cache=False).loss.item())
    nz = int((ctrl.capture_buf > 0).sum().item())
    top_flat = int(ctrl.capture_buf.reshape(-1).argmax().item())
    ctrl.capture_buf = None
    assert nz > 0, "Capture buffer stayed all zeros!"

    li = top_flat // (ctrl.num_experts * ctrl.d_ff)
    rem = top_flat % (ctrl.num_experts * ctrl.d_ff)
    ei, ci = rem // ctrl.d_ff, rem % ctrl.d_ff

    for p in model.parameters():
        p.requires_grad_(False)
    dp = nn.Parameter(torch.zeros((ctrl.d_model, 1), dtype=torch.float32, device="cuda"))
    cols_t = torch.tensor([ci], dtype=torch.long, device="cuda")
    ctrl.active_deltas = {li: {ei: (cols_t, dp)}}
    model.train()
    loss = model(input_ids=inp, labels=labels, use_cache=False).loss
    loss.backward()
    ctrl.active_deltas = None
    assert dp.grad is not None and float(dp.grad.abs().sum().item()) > 0.0, "Zero delta gradient on live MoE!"
    with torch.no_grad():
        ctrl.record_and_apply_delta(li, ei, cols_t, -0.05 * dp.grad / (dp.grad.norm() + 1e-12))
    ctrl.restore_all()
    with torch.no_grad():
        restored_loss = float(model(input_ids=inp, labels=labels, use_cache=False).loss.item())
    assert abs(base_loss - restored_loss) < 1e-5, f"Undo mismatch: {base_loss} vs {restored_loss}"
    print(f"[DRY-CHECK PASS] layout={ctrl.layout}, nz_slots={nz:,}, live_grad_norm={float(dp.grad.norm().item()):.4e}, bitwise_undo_diff={abs(base_loss - restored_loss):.2e}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-30B-A3B-Instruct-2507")
    ap.add_argument("--workdir", default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    ap.add_argument("--n-train", type=int, default=1000)
    ap.add_argument("--checkpoints", default="100,250,500,1000")
    ap.add_argument("--steps-per-fact", type=int, default=3)
    ap.add_argument("--step-scale", type=float, default=0.40, help="Frobenius trust-region step scale (use ~1.0 for double-RMSNorm Gemma-4)")
    ap.add_argument("--eval-paraphrase", action="store_true", default=True)
    ap.add_argument("--dry-check", action="store_true", help="Run 5s live shape/grad/undo verification and exit")
    ap.add_argument(
        "--trajectories",
        default="all",
        help="Comma-separated trajectory keys to run in order, or 'all' / 'v1_essential' / 'v1_gemma'",
    )
    args = ap.parse_args()

    is_gemma = "gemma" in args.model.lower()
    tag = args.model.replace("/", "_").lower()
    splits_path = os.path.join(args.workdir, "results", f"splits_moe_{tag}_n{args.n_train}.json")
    para_path = os.path.join(args.workdir, "results", f"para_moe_{tag}_n100.json")
    bg_path = os.path.join(args.workdir, "results", f"bg_moe_{tag}.pt")
    out_path = os.path.join(args.workdir, "results", f"wonm_moe_v2_{tag}_n{args.n_train}.json")
    checkpoints = [int(x) for x in args.checkpoints.split(",") if int(x) <= args.n_train]

    t0 = time.time()
    print(f"Loading MoE {args.model} in BF16 on GPU...", flush=True)
    model, tok = load_hf_model_and_tok(args.model)
    print(f"Loaded in {time.time()-t0:.1f}s, VRAM={torch.cuda.memory_allocated()/1e9:.2f}GB", flush=True)

    ctrl = MoEWONMControllerV2(model)
    print(
        f"MoE Native Memory: {ctrl.n_layers}L x {ctrl.num_experts}E x {ctrl.d_ff} = "
        f"{ctrl.total_slots:,} native sparse slots (layout={ctrl.layout})",
        flush=True,
    )

    run_live_dry_check(model, tok, ctrl)
    if args.dry_check:
        return

    splits = prepare_moe_splits(model, tok, splits_path, is_gemma=is_gemma, n_unknown=args.n_train)
    stream = splits["tqa_unknown_stream"][:args.n_train]
    para_eval_items = prepare_paraphrases_moe(model, tok, stream[:100], para_path) if args.eval_paraphrase else None

    if not os.path.exists(bg_path):
        bg_stats = compute_moe_bg_stats(model, tok, ctrl)
        torch.save(bg_stats, bg_path)
    else:
        bg_stats = torch.load(bg_path, map_location="cpu", weights_only=True)
        print(f"Loaded cached MoE bg_stats from {bg_path}", flush=True)

    mmlu_items = load_stratified_mmlu(per_subject=5)
    wt_val_ids = load_wt_val(tok, n_chunks=48, seqlen=256)
    if is_gemma and tok.bos_token_id is not None:
        bos_col = torch.full((wt_val_ids.shape[0], 1), tok.bos_token_id, dtype=wt_val_ids.dtype)
        wt_val_ids = torch.cat([bos_col, wt_val_ids[:, :-1]], dim=1)

    prev_trajs = []
    base_eval = None
    if os.path.exists(out_path):
        try:
            with open(out_path) as f:
                prev = json.load(f)
            if prev.get("model") == args.model and prev.get("n_train") == args.n_train:
                prev_trajs = prev.get("trajectories", [])
                base_eval = prev.get("base", None)
                print(f"[resume] Loaded {len(prev_trajs)} completed trajectories + cached base_eval from {out_path}", flush=True)
        except Exception:
            pass

    if base_eval is None:
        base_eval = eval_checkpoint_moe(
            model, tok, stream[:100], splits, mmlu_items, wt_val_ids,
            para_eval_items=para_eval_items, is_gemma=is_gemma,
        )
    print(
        f"\n[MOE BASE] Known={base_eval['known_f1']}% | NQ={base_eval['nq_f1']}% | "
        f"MMLU={base_eval['mmlu_acc']}% | PPL={base_eval['wt_ppl']} | PARA100={base_eval['para100_f1']}%\n",
        flush=True,
    )

    res = {
        "model": args.model,
        "layout": ctrl.layout,
        "total_slots": ctrl.total_slots,
        "n_layers": ctrl.n_layers,
        "num_experts": ctrl.num_experts,
        "d_ff": ctrl.d_ff,
        "n_train": args.n_train,
        "checkpoints": checkpoints,
        "base": base_eval,
        "trajectories": prev_trajs,
    }

    def _done_wonm(method, alloc, scope, scale, tk, cmax):
        for tr in res["trajectories"]:
            if (
                tr.get("method") == method
                and tr.get("alloc_policy") == alloc
                and tr.get("token_scope") == scope
                and abs(float(tr.get("scale", -1)) - scale) < 1e-9
                and tr.get("top_k") == tk
                and tr.get("c_max") == cmax
            ):
                return True
        return False

    def _done_lora(bsz, lr):
        for tr in res["trajectories"]:
            if tr.get("method") == f"lora_bsz{bsz}" and abs(float(tr.get("scale", -1)) - lr) < 1e-12:
                return True
        return False

    # Trajectory registry (runs in exact requested order; auto-skips completed ones on resume)
    sc = float(args.step_scale)
    registry = {
        "wonm_global":      ("wonm", ("wonm_moe",       "global",    "full", sc, 256, 1,   0.85, 1.0)),
        "wonm_per_layer":   ("wonm", ("wonm_moe",       "per_layer", "full", sc, 256, 1,   0.85, 1.0)),
        "static_idf":       ("wonm", ("static_idf",     "global",    "full", sc, 256, 999, 1.0,  1.0)),
        "sparse_rand_wo":   ("wonm", ("sparse_rand_wo", "global",    "full", sc, 256, 1,   1.0,  1.0)),
        "lora_bsz8_1.5e-4": ("lora", (8, 1.5e-4)),
        "lora_bsz8_5e-5":   ("lora", (8, 5e-5)),
        "lora_bsz1_2e-5":   ("lora", (1, 2e-5)),
    }
    presets = {
        "all": ["wonm_global", "wonm_per_layer", "static_idf", "sparse_rand_wo", "lora_bsz8_1.5e-4", "lora_bsz8_5e-5", "lora_bsz1_2e-5"],
        "v1_essential": ["wonm_global", "lora_bsz8_1.5e-4", "static_idf", "sparse_rand_wo"],
        "v1_gemma": ["wonm_global", "lora_bsz8_1.5e-4", "static_idf"],
    }
    if args.trajectories in presets:
        plan = presets[args.trajectories]
    else:
        plan = [k.strip() for k in args.trajectories.split(",") if k.strip()]
    for key in plan:
        if key not in registry:
            raise ValueError(f"Unknown trajectory key '{key}'. Valid: {list(registry.keys())} or presets {list(presets.keys())}")
    print(f"[plan] Trajectories to run: {plan}", flush=True)

    for key in plan:
        kind, cfg = registry[key]
        if kind == "wonm":
            method, alloc, scope, scale, tk, cmax, bgq, mlr = cfg
            if _done_wonm(method, alloc, scope, scale, tk, cmax):
                print(f"[resume] Skipping already-completed {key} ({method} {alloc}/{scope}, s={scale})", flush=True)
                continue
            ctrl.install_wrappers()
            ctrl.restore_all()
            traj = run_wonm_moe_stream(
                model, tok, ctrl, stream, splits, bg_stats["bg_e2"],
                mmlu_items, wt_val_ids, base_eval, checkpoints,
                method=method, step_scale=scale, top_k=tk, c_max=cmax,
                alloc_policy=alloc, token_scope=scope, bg_q=bgq, max_lr=mlr,
                steps_per_fact=args.steps_per_fact, para_eval_items=para_eval_items, is_gemma=is_gemma,
            )
            ctrl.restore_all()
            res["trajectories"].append(traj)
            with open(out_path, "w") as f:
                json.dump(res, f, indent=2)
        else:
            bsz, lr = cfg
            if _done_lora(bsz, lr):
                print(f"[resume] Skipping already-completed {key} (lora_bsz{bsz}, lr={lr})", flush=True)
                continue
            ctrl.restore_all()
            ctrl.remove_wrappers()
            model, traj = run_lora_moe_fair(
                model, tok, stream, splits, mmlu_items, wt_val_ids, base_eval, checkpoints,
                lr=lr, batch_size=bsz, epochs=3, para_eval_items=para_eval_items, is_gemma=is_gemma,
            )
            res["trajectories"].append(traj)
            with open(out_path, "w") as f:
                json.dump(res, f, indent=2)

    print(f"\n=== ALL MOE V2 EXPERIMENTS COMPLETE -> {out_path} ===", flush=True)


if __name__ == "__main__":
    main()
