#!/usr/bin/env python3
"""
WONM 60-Second Standalone Demo: Zero-Forgetting Continual Learning + Bitwise Undo.

Demonstrates Write-Once Native Memory (WONM v2) directly inside existing W_down columns
of any standard pretrained SwiGLU/GeGLU CausalLM with zero custom memory layers,
zero extra inference parameters, and zero data replay.

Usage:
  # Fast local CPU smoke test (zero downloads, zero GPU, ~2 seconds):
  python demo_wonm.py --cpu-smoke

  # 1-command GPU demo on any stock HuggingFace model (~45-60 seconds on 1 GPU):
  python demo_wonm.py --model Qwen/Qwen3-4B
  python demo_wonm.py --model Qwen/Qwen3-1.7B
  python demo_wonm.py --model HuggingFaceTB/SmolLM2-1.7B-Instruct
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

# Ensure local wonm.py is importable whether installed via pip or run from repo root
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from wonm import DenseWONM, WONMConfig  # noqa: E402


# ---------------------------------------------------------------------------
# Built-in Zero-Download Demo Data (General Calibration + Known + Novel Facts)
# ---------------------------------------------------------------------------
CALIBRATION_PASSAGES = [
    "Photosynthesis converts sunlight, water, and carbon dioxide into glucose and oxygen inside plant chloroplasts.",
    "The Pacific Ocean is the largest and deepest oceanic division on Earth, spanning from the Arctic to the Southern Ocean.",
    "In computer science, a hash table maps keys to values using a hash function to compute an index into an array of buckets.",
    "The Renaissance began in fourteenth-century Florence and transformed European painting, sculpture, architecture, and science.",
    "Plate tectonics explains how Earth's lithosphere is divided into rigid plates that drift slowly over the asthenosphere.",
    "Vaccines train the adaptive immune system to recognize pathogens by presenting harmless antigens before exposure.",
    "In thermodynamics, entropy measures the number of microscopic configurations consistent with a macroscopic state.",
    "The Amazon River basin holds the largest rainforest on Earth and discharges more freshwater than any other river system.",
    "Modern compilers translate high-level source code through lexical analysis, parsing, intermediate representation, and code generation.",
    "Sound waves travel faster through solids and liquids than through air because denser media transmit vibrations more rapidly.",
    "Astronomers measure stellar distances using trigonometric parallax, standard candles such as Cepheid variables, and redshift.",
    "Supply and demand determine equilibrium prices in competitive markets by balancing marginal production cost with consumer willingness to pay.",
]

KNOWN_PROBES = [
    ("What is the capital of France?", "Paris"),
    ("Who wrote the play Hamlet?", "Shakespeare"),
    ("What is the chemical symbol for gold?", "Au"),
    ("Which planet is closest to the Sun?", "Mercury"),
    ("What is the largest mammal on Earth?", "blue whale"),
    ("In which city is the Colosseum located?", "Rome"),
]

# Strictly synthetic fictional facts (guaranteed zero pretraining overlap)
NOVEL_FACTS = [
    ("Where is the flagship observatory of Vaeloria located?", "Mount Cinder"),
    ("Who was the inaugural director of the Solara Quantum Archive?", "Dr. Helena Kestner"),
    ("What mineral powers the geothermal turbines of Port Halcyon?", "Caelite"),
    ("Which river flows beneath the Glass Bridge of Oakhaven?", "The Veridian River"),
    ("What year was the Charter of Thalassia signed?", "2041"),
]


# ---------------------------------------------------------------------------
# Compact Real Transformer for --cpu-smoke (Causal Attention + SwiGLU MLP)
# ---------------------------------------------------------------------------
class _TinyCausalAttn(nn.Module):
    def __init__(self, d_model: int, n_heads: int = 4):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, c = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.o_proj(y.transpose(1, 2).contiguous().view(b, t, c))


class _TinySwiGLUMLP(nn.Module):
    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.gate_proj = nn.Linear(d_model, d_ff, bias=False)
        self.up_proj = nn.Linear(d_model, d_ff, bias=False)
        self.down_proj = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class _TinyDecoderLayer(nn.Module):
    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.norm1 = nn.RMSNorm(d_model)
        self.attn = _TinyCausalAttn(d_model)
        self.norm2 = nn.RMSNorm(d_model)
        self.mlp = _TinySwiGLUMLP(d_model, d_ff)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))


class TinySwiGLULM(nn.Module):
    """Minimal HF-compatible SwiGLU Transformer for CPU verification."""

    def __init__(self, vocab: int = 128, d_model: int = 64, d_ff: int = 192, n_layers: int = 6):
        super().__init__()
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(vocab, d_model)
        self.model.layers = nn.ModuleList([_TinyDecoderLayer(d_model, d_ff) for _ in range(n_layers)])
        self.model.norm = nn.RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab, bias=False)

    def forward(
        self,
        input_ids: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        use_cache: bool = False,
    ):
        h = self.model.embed_tokens(input_ids)
        for layer in self.model.layers:
            h = layer(h)
        logits = self.lm_head(self.model.norm(h))
        loss = None
        if labels is not None:
            loss = F.cross_entropy(
                logits[:, :-1, :].reshape(-1, logits.size(-1)),
                labels[:, 1:].reshape(-1),
                ignore_index=-100,
            )
        return type("CausalLMOutput", (), {"logits": logits, "loss": loss})()


# ---------------------------------------------------------------------------
# Shared Helpers
# ---------------------------------------------------------------------------
@torch.no_grad()
def exact_kl_divergence(
    model: nn.Module,
    probe_ids: torch.Tensor,
    base_logp_cpu: torch.Tensor,
) -> float:
    """Compute exact full-vocabulary KL(p_base || p_post) over probe_ids."""
    model.eval()
    logits = model(input_ids=probe_ids, use_cache=False).logits[:, :-1, :].float().cpu()
    post_logp = F.log_softmax(logits, dim=-1)
    kl = (base_logp_cpu.exp() * (base_logp_cpu - post_logp)).sum(dim=-1).mean().item()
    return float(max(0.0, kl))


def banner(title: str) -> None:
    print(f"\n{'=' * 74}\n{title}\n{'=' * 74}")


# ---------------------------------------------------------------------------
# Mode 1: Fast Local CPU Smoke Test (--cpu-smoke)
# ---------------------------------------------------------------------------
def run_cpu_smoke(args: argparse.Namespace) -> int:
    t0 = time.perf_counter()
    torch.manual_seed(42)

    banner("WONM v2 CPU SMOKE DEMO (Zero Downloads, Zero GPU, Full Pipeline)")
    model = TinySwiGLULM(vocab=128, d_model=64, d_ff=192, n_layers=6)
    model.eval()
    orig_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    total_slots = 6 * 192
    cfg = WONMConfig(
        top_k=args.top_k if args.top_k is not None else 24,
        step_scale=args.step_scale if args.step_scale is not None else 1.2,
        max_lr=args.max_lr if args.max_lr is not None else 3.0,
        per_layer_norm=True,
        steps_per_example=args.steps if args.steps is not None else 5,
        c_max=1,
        bg_protect_quantile=0.85,
        alloc_policy="per_layer",
    )
    ctrl = DenseWONM(model, cfg)

    # 1. Background calibration + held-out probe
    bg_batches = [torch.randint(0, 64, (4, 16)) for _ in range(8)]
    ctrl.calibrate_background(bg_batches)
    n_shielded = int(ctrl.hub_shield.sum().item())
    print(
        f"[1/5] Background calibrated: {total_slots} SwiGLU slots "
        f"({n_shielded} hub-shielded at q={cfg.bg_protect_quantile:.2f})"
    )

    known_probe = torch.randint(0, 64, (2, 16))
    with torch.no_grad():
        base_logits = model(input_ids=known_probe, use_cache=False).logits.clone()
        base_logp = F.log_softmax(base_logits[:, :-1, :].float(), dim=-1).cpu()

    # 2. Construct 6 novel synthetic facts with disjoint high-ID keys & target tokens
    facts = []
    for i in range(6):
        prompt = torch.tensor([[64 + i * 4, 65 + i * 4, 66 + i * 4, 67 + i * 4, 100 + i]], dtype=torch.long)
        answer = torch.tensor([[110 + i * 2, 111 + i * 2]], dtype=torch.long)
        full = torch.cat([prompt, answer], dim=1)
        lbl = full.clone()
        lbl[:, : prompt.size(1)] = -100
        facts.append((full, lbl, prompt.size(1)))

    @torch.no_grad()
    def eval_facts() -> tuple[float, float]:
        model.eval()
        losses, exact_toks, tot_toks = [], 0, 0
        for full, lbl, p_len in facts:
            out = model(input_ids=full, labels=lbl, use_cache=False)
            losses.append(float(out.loss.item()))
            preds = out.logits[:, p_len - 1 : -1, :].argmax(dim=-1)
            gold = full[:, p_len:]
            exact_toks += int((preds == gold).sum().item())
            tot_toks += int(gold.numel())
        return sum(losses) / len(losses), 100.0 * exact_toks / tot_toks

    pre_loss, pre_acc = eval_facts()
    print(f"[2/5] BEFORE WONM : Novel-Fact Loss = {pre_loss:.3f}, Target Exact Acc = {pre_acc:5.1f}%")

    # 3. Stream 6 novel facts sequentially with ZERO replay
    print(f"[3/5] Streaming {len(facts)} novel facts (top_k={cfg.top_k}, c_max={cfg.c_max}, policy={cfg.alloc_policy}):")
    for idx, (full, lbl, p_len) in enumerate(facts, 1):
        info = ctrl.learn_example(full, lbl, prompt_start=0, prompt_end=p_len)
        print(
            f"      Fact {idx}/{len(facts)}: loss {info['loss_before']:.3f} -> {info['loss_after']:.3f} "
            f"| claimed={info['n_claimed']} slots | clipped={info['n_clipped']}"
        )
    model.eval()

    # 4. Evaluate post-WONM plasticity, stability, and hard isolation invariants
    post_loss, post_acc = eval_facts()
    kl_post = exact_kl_divergence(model, known_probe, base_logp)
    unique_slots = int((ctrl.usage_count > 0).sum().item())
    max_hits = int(ctrl.usage_count.max().item())
    hub_violations = int((ctrl.hub_shield & (ctrl.usage_count > 0)).sum().item())

    frozen_drift = 0.0
    for name, param in model.state_dict().items():
        if "down_proj.weight" not in name:
            frozen_drift = max(frozen_drift, float((param - orig_state[name]).abs().max().item()))

    print(
        f"[4/5] AFTER WONM  : Novel-Fact Loss = {post_loss:.3f}, Target Exact Acc = {post_acc:5.1f}% "
        f"| Held-out Exact KL = {kl_post:.5f}"
    )
    print(
        f"      Invariants  : unique_slots={unique_slots}/{total_slots} "
        f"({100.0 * unique_slots / total_slots:.1f}%), max_hits={max_hits}, "
        f"hub_violations={hub_violations}, non_W_down_drift={frozen_drift:.1e}"
    )

    # 5. Exact bitwise rollback
    n_restored = ctrl.restore_original_weights()
    model.eval()
    max_w_diff = max(float((p - orig_state[n]).abs().max().item()) for n, p in model.state_dict().items())
    exact_equal = all(torch.equal(p, orig_state[n]) for n, p in model.state_dict().items())
    with torch.no_grad():
        undo_logits = model(input_ids=known_probe, use_cache=False).logits
    max_logit_diff = float((undo_logits - base_logits).abs().max().item())
    undo_loss, undo_acc = eval_facts()

    print(
        f"[5/5] BITWISE UNDO: restored {n_restored} W_down columns | "
        f"max|dW|={max_w_diff:.1e}, torch.equal={exact_equal}, max|dLogits|={max_logit_diff:.1e}"
    )
    print(f"      Post-Undo   : Novel-Fact Loss = {undo_loss:.3f}, Target Exact Acc = {undo_acc:5.1f}%")

    # Strict assertions
    assert post_loss < pre_loss * 0.5, f"Expected >=50% loss reduction, got {pre_loss:.3f} -> {post_loss:.3f}"
    assert post_acc > pre_acc, f"Expected target accuracy jump, got {pre_acc:.1f}% -> {post_acc:.1f}%"
    assert max_hits == 1, f"Write-once lock violated: max_hits={max_hits}"
    assert hub_violations == 0, f"Hub shield violated: {hub_violations}"
    assert frozen_drift == 0.0, f"Non-W_down parameters mutated: {frozen_drift}"
    assert exact_equal and max_logit_diff == 0.0, "Bitwise undo failed!"

    elapsed = time.perf_counter() - t0
    banner(f"CPU SMOKE PASS in {elapsed:.2f}s (Novel Acc {pre_acc:.0f}% -> {post_acc:.0f}% -> {undo_acc:.0f}% after undo)")
    return 0


# ---------------------------------------------------------------------------
# Mode 2: 1-Command GPU Demo on Stock HuggingFace Models
# ---------------------------------------------------------------------------
def _format_prompt(tok, question: str) -> str:
    sys_msg = "Answer the question concisely with only the direct factual answer."
    msgs = [
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": question},
    ]
    if hasattr(tok, "apply_chat_template") and getattr(tok, "chat_template", None):
        try:
            return tok.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    return f"Question: {question}\nAnswer:"


def _encode_qa(tok, question: str, answer: str) -> tuple[torch.Tensor, torch.Tensor, int]:
    prompt_str = _format_prompt(tok, question)
    eos = tok.eos_token or ""
    full_str = prompt_str + answer + eos
    prompt_ids = tok(prompt_str, return_tensors="pt", add_special_tokens=False).input_ids
    full_ids = tok(full_str, return_tensors="pt", add_special_tokens=False).input_ids
    p_len = min(prompt_ids.size(1), full_ids.size(1) - 1)
    labels = full_ids.clone()
    labels[:, :p_len] = -100
    return full_ids, labels, p_len


@torch.no_grad()
def _ask(model, tok, question: str, device: torch.device, max_new_tokens: int = 20) -> str:
    model.eval()
    prompt_str = _format_prompt(tok, question)
    inp = tok(prompt_str, return_tensors="pt", add_special_tokens=False).to(device)
    out = model.generate(
        **inp,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=tok.eos_token_id,
    )
    gen = out[0, inp.input_ids.size(1) :]
    text = tok.decode(gen, skip_special_tokens=True).strip() if gen.numel() else ""
    return text.splitlines()[0].strip() if text else ""


def _answer_match(pred: str, gold: str) -> bool:
    return gold.lower() in pred.lower()


def run_hf_demo(args: argparse.Namespace) -> int:
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        print("Error: GPU/HF mode requires `transformers` (`uv pip install -e '.[bench]'`).", file=sys.stderr)
        print(f"Details: {exc}", file=sys.stderr)
        return 1

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    if device.type == "cuda":
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    elif device.type == "mps":
        dtype = torch.bfloat16
    else:
        dtype = torch.float32

    t0 = time.perf_counter()
    banner(f"WONM v2 LIVE DEMO | Model: {args.model} | Device: {device} ({dtype})")

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    # Compatible across transformers 4.48+ and 5.x (prefer dtype; disable custom kernels without triton)
    model = None
    last_err: Optional[Exception] = None
    for load_kwargs in (
        {"dtype": dtype, "use_kernels": False},
        {"torch_dtype": dtype, "use_kernels": False},
        {"dtype": dtype},
        {"torch_dtype": dtype},
    ):
        try:
            model = AutoModelForCausalLM.from_pretrained(args.model, **load_kwargs).to(device)
            break
        except TypeError as exc:
            last_err = exc
    if model is None:
        raise last_err if last_err is not None else RuntimeError(f"Failed to load model: {args.model}")
    model.eval()

    cfg = WONMConfig(
        top_k=args.top_k if args.top_k is not None else 256,
        step_scale=args.step_scale if args.step_scale is not None else 0.35,
        max_lr=args.max_lr if args.max_lr is not None else 0.75,
        per_layer_norm=False,
        steps_per_example=args.steps if args.steps is not None else 6,
        stop_loss=0.05,
        c_max=1,
        bg_protect_quantile=0.85,
        alloc_policy="global",
    )
    ctrl = DenseWONM(model, cfg)
    total_slots = ctrl.n_layers * ctrl.d_ff

    # 1. Fast built-in background calibration (zero external dataset download)
    t_cal = time.perf_counter()
    cal_batches = [
        tok(p, return_tensors="pt", truncation=True, max_length=128).input_ids
        for p in CALIBRATION_PASSAGES[:-1]
    ]
    ctrl.calibrate_background(cal_batches)
    print(
        f"[1/5] Calibrated {total_slots:,} native W_down slots across {ctrl.n_layers} layers "
        f"in {time.perf_counter() - t_cal:.1f}s (hub-shielded {int(ctrl.hub_shield.sum().item()):,})"
    )

    # Snapshot held-out general-English logits for exact full-vocabulary KL + bitwise undo check
    kl_probe = tok(CALIBRATION_PASSAGES[-1], return_tensors="pt", truncation=True, max_length=128).input_ids.to(device)
    with torch.no_grad():
        base_probe_logits = model(input_ids=kl_probe, use_cache=False).logits.detach().cpu()
        base_logp_cpu = F.log_softmax(base_probe_logits[:, :-1, :].float(), dim=-1)

    # 2. Baseline evaluation BEFORE WONM
    def eval_suite(label: str) -> tuple[int, int]:
        k_ok = 0
        n_ok = 0
        print(f"\n  [{label}] Known Facts (Retention Check):")
        for q, gold in KNOWN_PROBES:
            pred = _ask(model, tok, q, device)
            ok = _answer_match(pred, gold)
            k_ok += int(ok)
            print(f"    {'PASS' if ok else 'MISS'} | Q: {q:<42s} | Pred: {pred[:34]!r}")
        print(f"\n  [{label}] Strictly Novel Facts (Plasticity Check):")
        for q, gold in NOVEL_FACTS:
            pred = _ask(model, tok, q, device)
            ok = _answer_match(pred, gold)
            n_ok += int(ok)
            print(f"    {'PASS' if ok else 'MISS'} | Q: {q:<52s} | Pred: {pred[:30]!r} (gold: {gold})")
        return k_ok, n_ok

    print("\n[2/5] Evaluating base model BEFORE WONM...")
    pre_known, pre_novel = eval_suite("BEFORE WONM")

    # 3. Sequential write-once continual learning (ZERO replay, ZERO extra params)
    t_learn = time.perf_counter()
    print(f"\n[3/5] Streaming {len(NOVEL_FACTS)} novel facts sequentially (k={cfg.top_k}, c_max=1, 0 replay):")
    for idx, (q, ans) in enumerate(NOVEL_FACTS, 1):
        inp, lbl, p_len = _encode_qa(tok, q, ans)
        info = ctrl.learn_example(inp, lbl, prompt_start=0, prompt_end=p_len)
        print(
            f"    Fact {idx}/{len(NOVEL_FACTS)}: loss {info['loss_before']:.3f} -> {info['loss_after']:.3f} "
            f"| claimed={info['n_claimed']} ({100.0 * info['n_claimed'] / total_slots:.3f}% of model)"
        )
    model.eval()
    learn_sec = time.perf_counter() - t_learn

    # 4. Evaluate AFTER WONM
    print(f"\n[4/5] Evaluating model AFTER WONM ({learn_sec:.1f}s learn time, max_hits={int(ctrl.usage_count.max().item())}):")
    post_known, post_novel = eval_suite("AFTER WONM")
    kl_post = exact_kl_divergence(model, kl_probe, base_logp_cpu)

    # 5. Exact Bitwise Undo
    n_restored = ctrl.restore_original_weights()
    model.eval()
    with torch.no_grad():
        undo_probe_logits = model(input_ids=kl_probe, use_cache=False).logits.detach().cpu()
    max_logit_diff = float((undo_probe_logits - base_probe_logits).abs().max().item())
    undo_known, undo_novel = eval_suite("AFTER BITWISE UNDO")

    total_sec = time.perf_counter() - t0
    banner("WONM 60-SECOND DEMO SUMMARY")
    print(f"  Model                  : {args.model} ({total_slots:,} native W_down slots)")
    print(f"  Slots Modified / Fact  : {cfg.top_k} ({100.0 * cfg.top_k / total_slots:.3f}% of FFN slots, write-once c_max=1)")
    print(f"  BEFORE WONM            : Known {pre_known}/{len(KNOWN_PROBES)} | Novel {pre_novel}/{len(NOVEL_FACTS)}")
    print(f"  AFTER WONM             : Known {post_known}/{len(KNOWN_PROBES)} | Novel {post_novel}/{len(NOVEL_FACTS)} | Exact WT-style KL = {kl_post:.6f}")
    print(f"  AFTER BITWISE UNDO     : Known {undo_known}/{len(KNOWN_PROBES)} | Novel {undo_novel}/{len(NOVEL_FACTS)} | Restored {n_restored} cols | max|dLogits| = {max_logit_diff:.1e}")
    print(f"  Total Wall Time        : {total_sec:.1f}s (learning phase: {learn_sec:.1f}s)")
    return 0


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="WONM v2 60-Second Live Continual Learning + Bitwise Undo Demo.")
    ap.add_argument("--cpu-smoke", action="store_true", help="Run fast zero-download CPU verification on TinySwiGLULM")
    ap.add_argument("--model", default="Qwen/Qwen3-4B", help="Stock HuggingFace model ID for GPU/live mode")
    ap.add_argument("--device", default="auto", help="Target device: auto | cuda | mps | cpu")
    ap.add_argument("--top-k", type=int, default=None, help="Slots claimed per fact (default: 24 cpu-smoke, 128 HF)")
    ap.add_argument("--step-scale", type=float, default=None, help="Trust-region step scale eta")
    ap.add_argument("--max-lr", type=float, default=None, help="Clipped trust-region LR cap (default: 3.0 cpu-smoke, 0.75 HF)")
    ap.add_argument("--steps", type=int, default=None, help="Max sparse SGD steps per example (default: 5 cpu-smoke, 3 HF)")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    if args.cpu_smoke:
        return run_cpu_smoke(args)
    return run_hf_demo(args)


if __name__ == "__main__":
    sys.exit(main())
