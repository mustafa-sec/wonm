"""
WONM (v2): Write-Once Native Memory for Zero-Forgetting Continual Learning in Standard LLMs & MoEs.

Drop-in PyTorch library requiring:
  - ZERO custom memory layers (works natively on stock Qwen, Llama, Gemma, Mistral, DeepSeek)
  - ZERO extra inference parameters (folds sparse updates directly into existing W_down columns)
  - ZERO data replay (maintains only lightweight O(N_slots) online energy & usage state)
  - ZERO full-model gradient buffers for MoEs (via exact multi-layer Sparse-Delta Folding)

v2 Algorithmic Upgrades:
  - `nonzero_layer_median` / `nonzero_moe_median`: sparse/ReLU^2/MoE-safe background energy floor
  - `max_lr` clipped trust-region step: min(max_lr, scale / gnorm) preventing saturation amplification
  - `per_layer_norm`: per-layer weight-RMS-scaled Frobenius budgeting across depth
  - `soft_alpha` rollover + `min_act_rel` dead-neuron gate: graceful capacity rollover above 80% fill
  - `surprise_gate` (SG-WONM): ReLU(nll_t - median(nll)) token weighting for raw-document learning
  - `learn_views` (SC-WONM): multi-view consolidation folded into one shared write-once slot bundle
  - `MoEWONM`: layout-agnostic (`out_in` & `in_out`, 2D & 3D) fused-3D MoE continual learning controller
  - `export_deltas` / `save_deltas` / `load_deltas`: lightweight sparse checkpoint serialization

Author: Mustafa Ahmed (Independent Researcher)
"""
from __future__ import annotations

import inspect
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


__all__ = [
    "WONMConfig",
    "DenseWONM",
    "MoEWONM",
    "SparseDeltaMoEWrapper",
    "inspect_expert_layout",
    "nonzero_layer_median",
    "nonzero_moe_median",
    "compute_surprise_weighted_loss",
]


@dataclass
class WONMConfig:
    """Configuration for Write-Once Native Memory (v2) continual updates."""

    top_k: int = 256                   # Neurons claimed per fact/example (0.01% - 0.3% of model)
    step_scale: float = 0.30           # Trust-region Frobenius step norm per update step
    max_lr: float = 0.75               # Clipped trust-region LR cap: min(max_lr, scale / gnorm)
    per_layer_norm: bool = True        # Weight-RMS-scaled per-layer Frobenius budgeting
    steps_per_example: int = 3         # Max sparse SGD steps per example (or per view in learn_views)
    stop_loss: float = 0.05            # Early-stop threshold once example is learned
    c_max: int = 1                     # Write-once lock: max times a slot may be claimed (1 = write-once)
    bg_protect_quantile: float = 0.85  # Hub shield: lock top (1 - q) highest background-energy neurons/layer
    beta_stream: float = 2.0           # Online stream-IDF weight (prevents same-domain template collisions)
    gamma_floor: float = 0.01          # Denominator stability floor relative to per-layer nonzero median energy
    soft_alpha: float = 0.0            # Soft rollover damping 1 / (1 + soft_alpha * usage)^2 (0 = strict write-once)
    min_act_rel: float = 0.0           # Dead-neuron activation floor relative to nonzero layer median (e.g., 0.02-0.05)
    alloc_policy: str = "per_layer"    # 'per_layer' | 'global' | 'mid_band' | 'zscore'
    mid_band_range: tuple[float, float] = (0.25, 0.80)  # Fractional layer depth for 'mid_band'
    token_scope: str = "full"          # 'full' | 'prompt' (use only prompt tokens for key selection)
    surprise_gate: bool = False        # SG-WONM: ReLU(nll_t - median(nll)) token-weighted loss for raw documents
    scale_by_weight_rms: bool = True   # Scale trust-region step and max_lr by mean(W_down RMS) / ref_weight_rms
    ref_weight_rms: float = 0.025      # Canonical reference W_down RMS (e.g., Qwen3-4B ~= 0.025 -> w_scale ~= 1.0)


def nonzero_layer_median(bg_e2: torch.Tensor, min_val: float = 1e-8, fallback: float = 1e-6) -> torch.Tensor:
    """
    Compute per-layer median strictly over positive activation-energy entries.
    Prevents zero-floor collapse on hard-sparse architectures (fine-grained MoEs, ReLU^2, TopK).
    Supports both 2D `[L, d_ff]` (dense) and 3D `[L, E, d_ff]` (MoE) tensors.
    """
    n_layers = bg_e2.shape[0]
    meds = []
    for li in range(n_layers):
        row = bg_e2[li].reshape(-1)
        pos = row[row > 0]
        if pos.numel() > 0:
            meds.append(pos.median().clamp(min=min_val))
        else:
            meds.append(torch.tensor(fallback, device=bg_e2.device, dtype=bg_e2.dtype))
    out_shape = (n_layers,) + (1,) * (bg_e2.ndim - 1)
    return torch.stack(meds).view(out_shape)


def nonzero_moe_median(bg_e2: torch.Tensor, min_val: float = 1e-8, fallback: float = 1e-6) -> torch.Tensor:
    """Alias for `nonzero_layer_median` on 3D `[L, E, d_ff]` MoE activation-energy tensors."""
    return nonzero_layer_median(bg_e2, min_val=min_val, fallback=fallback)


def compute_surprise_weighted_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    base_nll: Optional[torch.Tensor] = None,
    floor_weight: float = 0.05,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Surprise-Gated Causal LM Loss (SG-WONM):
      Weights each valid token's cross-entropy by ReLU(nll_base(t) - median(nll_base)) + floor_weight,
      focusing sparse updates onto surprising/unknown factual tokens inside raw unstructured prose
      without needing QA templates or (subject, relation, object) extraction.

    Returns `(weighted_loss, per_token_nll_detached)`.
    """
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].contiguous()
    valid = shift_labels != -100
    if not valid.any():
        zero = logits.sum() * 0.0
        return zero, torch.zeros_like(shift_labels, dtype=torch.float32)

    per_tok = F.cross_entropy(
        shift_logits.view(-1, shift_logits.size(-1)),
        shift_labels.view(-1),
        ignore_index=-100,
        reduction="none",
    ).view_as(shift_labels)

    ref_nll = per_tok.detach() if base_nll is None else base_nll
    v_nll = ref_nll[valid]
    med = v_nll.median()
    w = (ref_nll - med).clamp(min=0.0) + floor_weight
    w = w * valid.float()
    loss = (per_tok * w).sum() / w.sum().clamp(min=1e-6)
    return loss, per_tok.detach()


def _get_decoder_layers(model: nn.Module) -> nn.ModuleList:
    base = getattr(model, "model", model)
    if hasattr(base, "language_model") and hasattr(base.language_model, "layers"):
        return base.language_model.layers
    if hasattr(base, "layers"):
        return base.layers
    raise ValueError(f"Could not locate decoder layers on {type(model).__name__}")


def _get_down_proj(layer: nn.Module) -> nn.Module:
    if hasattr(layer, "mlp") and hasattr(layer.mlp, "down_proj"):
        return layer.mlp.down_proj
    if hasattr(layer, "feed_forward") and hasattr(layer.feed_forward, "down_proj"):
        return layer.feed_forward.down_proj
    raise ValueError(f"Could not locate dense down_proj on {type(layer).__name__}")


def _get_experts_mod(layer: nn.Module) -> Optional[nn.Module]:
    if hasattr(layer, "experts") and hasattr(layer.experts, "down_proj"):
        return layer.experts
    if hasattr(layer, "mlp") and hasattr(layer.mlp, "experts") and hasattr(layer.mlp.experts, "down_proj"):
        return layer.mlp.experts
    return None


def inspect_expert_layout(exp_mod: nn.Module) -> dict[str, Any]:
    """
    Auto-detect fused 3D MoE weight layout so indexing never silently transposes or crashes
    across Transformers releases (`Qwen3MoeExperts`, `Gemma4TextExperts`, etc.).

    Supports:
      - `out_in`: `gate_up_proj [E, 2*d_ff, d_model]`, `down_proj [E, d_model, d_ff]`
      - `in_out`: `gate_up_proj [E, d_model, 2*d_ff]`, `down_proj [E, d_ff, d_model]`
    """
    if not (hasattr(exp_mod, "gate_up_proj") and hasattr(exp_mod, "down_proj")):
        raise RuntimeError(
            f"Experts module {type(exp_mod).__name__} lacks fused `gate_up_proj`/`down_proj` tensors."
        )
    gu = exp_mod.gate_up_proj
    dp = exp_mod.down_proj
    if gu.ndim != 3 or dp.ndim != 3:
        raise RuntimeError(f"Expected 3D fused expert tensors, got gate_up={tuple(gu.shape)}, down={tuple(dp.shape)}")

    num_experts = int(dp.shape[0])
    if gu.shape[1] == 2 * dp.shape[2] and gu.shape[2] == dp.shape[1]:
        layout = "out_in"
        d_model = int(dp.shape[1])
        d_ff = int(dp.shape[2])
    elif gu.shape[2] == 2 * dp.shape[1] and gu.shape[1] == dp.shape[2]:
        layout = "in_out"
        d_ff = int(dp.shape[1])
        d_model = int(dp.shape[2])
    else:
        raise RuntimeError(
            f"Unrecognized 3D MoE tensor shapes: gate_up={tuple(gu.shape)}, down={tuple(dp.shape)}"
        )

    act_fn = getattr(exp_mod, "act_fn", F.silu)
    sig = inspect.signature(exp_mod.forward)
    return {
        "num_experts": num_experts,
        "d_model": d_model,
        "d_ff": d_ff,
        "layout": layout,
        "act_fn": act_fn,
        "fwd_params": list(sig.parameters.keys()),
        "fwd_sig": sig,
    }


def _extract_moe_forward_tensors(
    sig: inspect.Signature,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Kwarg-safe and argument-order-safe extractor for `(hidden_states, top_k_index, top_k_weights)`.
    Handles standard `(hs, top_k_index, top_k_weights)`, swapped `(hs, top_k_weights, top_k_index)`,
    and keyword-only calls cleanly.
    """
    bound = sig.bind_partial(*args, **kwargs)
    bound.apply_defaults()
    named = list(bound.arguments.items())

    hidden_states: Optional[torch.Tensor] = None
    top_k_index: Optional[torch.Tensor] = None
    top_k_weights: Optional[torch.Tensor] = None
    leftovers: list[tuple[str, torch.Tensor]] = []

    for name, val in named:
        if not torch.is_tensor(val):
            continue
        lname = name.lower()
        if hidden_states is None and ("hidden" in lname or lname in ("x", "hs", "inputs")):
            hidden_states = val
        elif top_k_index is None and ("index" in lname or "indices" in lname or "selected" in lname or not val.is_floating_point()):
            top_k_index = val
        elif top_k_weights is None and ("weight" in lname or "score" in lname or "gate" in lname):
            top_k_weights = val
        else:
            leftovers.append((lname, val))

    # Positional fallback for minimal custom forward signatures like forward(a, b, c)
    for _lname, val in leftovers:
        if hidden_states is None:
            hidden_states = val
        elif top_k_index is None and not val.is_floating_point():
            top_k_index = val
        elif top_k_weights is None:
            top_k_weights = val
        elif top_k_index is None:
            top_k_index = val

    if hidden_states is None or top_k_index is None or top_k_weights is None:
        raise TypeError(
            f"Could not extract (hidden_states, top_k_index, top_k_weights) from forward args "
            f"{[k for k, _ in named]}"
        )
    return hidden_states, top_k_index, top_k_weights


def _compute_expert_act(
    mod: nn.Module,
    layout_info: dict[str, Any],
    e_i: int,
    cs: torch.Tensor,
    cols_t: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Compute gated expert activation `act_fn(gate) * up` for both `out_in` and `in_out` layouts."""
    d_ff = layout_info["d_ff"]
    act_fn = layout_info["act_fn"]
    gu = mod.gate_up_proj[e_i]
    if layout_info["layout"] == "out_in":
        if cols_t is None:
            gate, up = F.linear(cs, gu).chunk(2, dim=-1)
        else:
            gate = F.linear(cs, gu[cols_t, :])
            up = F.linear(cs, gu[d_ff + cols_t, :])
    else:
        if cols_t is None:
            gate, up = (cs @ gu).chunk(2, dim=-1)
        else:
            gate = cs @ gu[:, cols_t]
            up = cs @ gu[:, d_ff + cols_t]
    return act_fn(gate) * up


class DenseWONM:
    """
    Write-Once Native Memory (v2) controller for any standard dense CausalLM
    (SwiGLU / GeGLU / ReLU^2 MLPs with `down_proj` Linear layers).
    """

    def __init__(self, model: nn.Module, config: Optional[WONMConfig] = None):
        self.model = model
        self.cfg = config or WONMConfig()
        self.layers = _get_decoder_layers(model)
        self.down_mods = [_get_down_proj(l) for l in self.layers]
        self.n_layers = len(self.down_mods)
        self.d_ff = self.down_mods[0].in_features
        self.d_model = self.down_mods[0].out_features
        self.device = self.down_mods[0].weight.device

        l_lo = int(round(self.cfg.mid_band_range[0] * self.n_layers))
        l_hi = max(l_lo + 1, int(round(self.cfg.mid_band_range[1] * self.n_layers)))
        self.active_layers = (
            list(range(l_lo, l_hi)) if self.cfg.alloc_policy == "mid_band" else list(range(self.n_layers))
        )

        # Weight-RMS statistics: mean W_down RMS, mean-normalized per-layer RMS, and global scale multiplier
        raw_rms = [
            float(m.weight.detach().float().pow(2).mean().sqrt().clamp(min=1e-6).item())
            for m in self.down_mods
        ]
        self.mean_w_rms = sum(raw_rms) / max(1, len(raw_rms))
        self.layer_w_rms = [r / max(1e-8, self.mean_w_rms) for r in raw_rms]
        self.w_scale = (
            (self.mean_w_rms / max(1e-8, float(self.cfg.ref_weight_rms)))
            if self.cfg.scale_by_weight_rms
            else 1.0
        )

        # Lightweight online memory state (~1.4 MB per 350K slots)
        self.bg_e2 = torch.zeros((self.n_layers, self.d_ff), dtype=torch.float32, device=self.device)
        self.hub_shield = torch.zeros((self.n_layers, self.d_ff), dtype=torch.bool, device=self.device)
        self.med_bg = torch.full((self.n_layers, 1), 1e-4, dtype=torch.float32, device=self.device)
        self.stream_e2_sum = torch.zeros((self.n_layers, self.d_ff), dtype=torch.float32, device=self.device)
        self.usage_count = torch.zeros((self.n_layers, self.d_ff), dtype=torch.int32, device=self.device)
        self.n_seen = 0
        self.n_clipped_steps = 0

        # Exact bitwise undo ledger: (layer_idx, col_idx) -> original cpu column tensor
        self._undo_ledger: dict[tuple[int, int], torch.Tensor] = {}

    @torch.no_grad()
    def calibrate_background(self, batches: Iterable[torch.Tensor]) -> torch.Tensor:
        """Estimate per-neuron background activation energy E[a_j^2] on a small general corpus."""
        e2_sum = torch.zeros((self.n_layers, self.d_ff), dtype=torch.float64, device=self.device)
        n_tok = 0
        hooks = []
        for li, mod in enumerate(self.down_mods):
            def mk(idx: int):
                def fn(_m, inp, _out):
                    a = inp[0].detach().float().reshape(-1, self.d_ff)
                    e2_sum[idx] += a.pow(2).sum(dim=0).double()
                return fn
            hooks.append(mod.register_forward_hook(mk(li)))

        was_training = self.model.training
        self.model.eval()
        try:
            for input_ids in batches:
                x = input_ids.to(self.device)
                n_tok += x.numel()
                self.model(input_ids=x, use_cache=False)
        finally:
            for h in hooks:
                h.remove()
            self.model.train(was_training)

        self.set_background_energy((e2_sum / max(1, n_tok)).float())
        return self.bg_e2

    def set_background_energy(self, bg_e2: torch.Tensor) -> None:
        self.bg_e2 = bg_e2.to(device=self.device, dtype=torch.float32)
        self.med_bg = nonzero_layer_median(self.bg_e2)
        if self.cfg.bg_protect_quantile < 1.0:
            q_thresh = torch.quantile(self.bg_e2, self.cfg.bg_protect_quantile, dim=1, keepdim=True)
            self.hub_shield = self.bg_e2 > q_thresh
        else:
            self.hub_shield.zero_()

    def _select_slots(self, cur_e2: torch.Tensor) -> dict[int, torch.Tensor]:
        total_slots = self.n_layers * self.d_ff
        k_req = min(max(0, int(self.cfg.top_k)), total_slots)
        if k_req == 0:
            return {}

        stream_mean = (self.stream_e2_sum / float(self.n_seen)) if self.n_seen > 0 else torch.zeros_like(self.bg_e2)
        base_denom = self.bg_e2 + self.cfg.beta_stream * stream_mean + self.cfg.gamma_floor * self.med_bg
        raw_scores = cur_e2 / base_denom

        # Soft capacity rollover: gracefully damp reused slots instead of blasting dead neurons
        if self.cfg.soft_alpha > 0.0:
            usage_pen = (1.0 + self.cfg.soft_alpha * self.usage_count.float()).pow(2)
            raw_scores = raw_scores / usage_pen

        locked = self.hub_shield | (self.usage_count >= self.cfg.c_max)

        # Dead-neuron activation gate (only when sufficient live unlocked slots remain)
        if self.cfg.min_act_rel > 0.0:
            dead_mask = cur_e2 < (self.cfg.min_act_rel * self.med_bg)
            live_avail = (~locked) & (~dead_mask)
            if int(live_avail.sum().item()) >= k_req:
                locked = locked | dead_mask

        by_layer: dict[int, torch.Tensor] = {}
        if self.cfg.alloc_policy in ("per_layer", "mid_band"):
            n_act = len(self.active_layers)
            per_l = k_req // n_act
            rem = k_req - per_l * n_act
            if per_l == 0:
                # Budget smaller than active layer count: select the top `rem` active layers by peak score
                layer_peaks = []
                for li in self.active_layers:
                    sc_l = raw_scores[li].masked_fill(locked[li], -1.0)
                    peak_val, peak_col = sc_l.max(dim=0)
                    if float(peak_val.item()) > 0.0:
                        layer_peaks.append((float(peak_val.item()), li, int(peak_col.item())))
                layer_peaks.sort(key=lambda t: t[0], reverse=True)
                for _val, li, col in layer_peaks[:rem]:
                    by_layer[li] = torch.tensor([col], dtype=torch.long, device=self.device)
            else:
                for idx_a, li in enumerate(self.active_layers):
                    k_l = per_l + (1 if idx_a < rem else 0)
                    sc_l = raw_scores[li].masked_fill(locked[li], -1.0)
                    _, cols = torch.topk(sc_l, min(k_l, self.d_ff))
                    valid = sc_l[cols] > 0.0
                    if valid.any():
                        by_layer[li] = cols[valid]
        elif self.cfg.alloc_policy == "zscore":
            log_s = torch.log(raw_scores.clamp(min=1e-12))
            z = (log_s - log_s.mean(dim=1, keepdim=True)) / log_s.std(dim=1, keepdim=True).clamp(min=1e-6)
            invalid = locked | (raw_scores <= 0.0)
            z = z.masked_fill(invalid, -1e9)
            _, flat_idx = torch.topk(z.reshape(-1), k_req)
            tmp: dict[int, list[int]] = {}
            for fi in flat_idx.cpu().tolist():
                li, ci = fi // self.d_ff, fi % self.d_ff
                if not bool(invalid[li, ci].item()):
                    tmp.setdefault(li, []).append(ci)
            by_layer = {li: torch.tensor(cols, dtype=torch.long, device=self.device) for li, cols in tmp.items()}
        else:
            sc = raw_scores.masked_fill(locked, -1.0)
            _, flat_idx = torch.topk(sc.reshape(-1), k_req)
            tmp = {}
            for fi in flat_idx.cpu().tolist():
                li, ci = fi // self.d_ff, fi % self.d_ff
                if float(sc[li, ci].item()) > 0.0:
                    tmp.setdefault(li, []).append(ci)
            by_layer = {li: torch.tensor(cols, dtype=torch.long, device=self.device) for li, cols in tmp.items()}
        return by_layer

    def _forward_loss(
        self,
        input_ids: torch.Tensor,
        labels: torch.Tensor,
        base_nll: Optional[torch.Tensor] = None,
        use_surprise: Optional[bool] = None,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        sg = self.cfg.surprise_gate if use_surprise is None else use_surprise
        if sg:
            out = self.model(input_ids=input_ids, use_cache=False)
            loss, cur_nll = compute_surprise_weighted_loss(out.logits, labels, base_nll=base_nll)
            return loss, cur_nll
        out = self.model(input_ids=input_ids, labels=labels, use_cache=False)
        return out.loss, None

    @torch.no_grad()
    def _apply_sparse_step(
        self,
        down_params: list[nn.Parameter],
        by_layer: dict[int, torch.Tensor],
        orig_fp32: Optional[dict[int, torch.Tensor]] = None,
        delta_fp32: Optional[dict[int, torch.Tensor]] = None,
    ) -> dict[str, float]:
        """Clipped Trust-Region Sparse SGD (global or per-layer RMS-scaled) with FP32 sparse accumulation."""
        if not by_layer:
            return {"gnorm": 0.0, "clipped": 0.0}

        eff_step_scale = self.cfg.step_scale * self.w_scale
        eff_max_lr = self.cfg.max_lr * self.w_scale

        if self.cfg.per_layer_norm:
            n_active_l = len(by_layer)
            per_l_budget = eff_step_scale / math.sqrt(max(1, n_active_l))
            tot_norm2 = 0.0
            clipped_any = 0.0
            for li, cols in by_layer.items():
                grad_full = down_params[li].grad
                if grad_full is None:
                    continue
                g = grad_full[:, cols].float()
                if not torch.isfinite(g).all():
                    continue
                gn = float(g.pow(2).sum().item())
                gn_sqrt = math.sqrt(gn) if math.isfinite(gn) and gn >= 0.0 else float("nan")
                if not math.isfinite(gn_sqrt) or gn_sqrt <= 1e-12:
                    continue
                tot_norm2 += gn
                l_bud = per_l_budget * self.layer_w_rms[li]
                raw_sc = l_bud / gn_sqrt
                sc = min(eff_max_lr, raw_sc)
                if raw_sc > eff_max_lr:
                    clipped_any = 1.0
                if orig_fp32 is not None and delta_fp32 is not None:
                    delta_fp32[li] -= sc * g
                    down_params[li].data[:, cols] = (orig_fp32[li] + delta_fp32[li]).to(down_params[li].dtype)
                else:
                    down_params[li].data[:, cols] = (
                        down_params[li].data[:, cols].float() - sc * g
                    ).to(down_params[li].dtype)
            if clipped_any > 0.0:
                self.n_clipped_steps += 1
            return {"gnorm": math.sqrt(tot_norm2), "clipped": clipped_any}

        norm2 = 0.0
        for li, cols in by_layer.items():
            grad_full = down_params[li].grad
            if grad_full is None:
                continue
            g = grad_full[:, cols].float()
            if not torch.isfinite(g).all():
                return {"gnorm": 0.0, "clipped": 1.0}
            norm2 += float(g.pow(2).sum().item())
        gnorm = math.sqrt(norm2) if math.isfinite(norm2) and norm2 >= 0.0 else float("nan")
        if not math.isfinite(gnorm) or gnorm <= 1e-12:
            return {"gnorm": 0.0, "clipped": 1.0}
        raw_sc = eff_step_scale / gnorm
        sc = min(eff_max_lr, raw_sc)
        clipped = 1.0 if raw_sc > eff_max_lr else 0.0
        if clipped > 0.0:
            self.n_clipped_steps += 1
        for li, cols in by_layer.items():
            grad_full = down_params[li].grad
            if grad_full is None:
                continue
            g = grad_full[:, cols].float()
            if orig_fp32 is not None and delta_fp32 is not None:
                delta_fp32[li] -= sc * g
                down_params[li].data[:, cols] = (orig_fp32[li] + delta_fp32[li]).to(down_params[li].dtype)
            else:
                down_params[li].data[:, cols] = (
                    down_params[li].data[:, cols].float() - sc * g
                ).to(down_params[li].dtype)
        return {"gnorm": gnorm, "clipped": clipped}

    def _record_and_lock(
        self,
        down_params: list[nn.Parameter],
        cur_e2: torch.Tensor,
        by_layer: dict[int, torch.Tensor],
    ) -> None:
        self.stream_e2_sum += cur_e2
        self.n_seen += 1
        for li, cols in by_layer.items():
            self.usage_count[li, cols] += 1
            w = down_params[li].data
            for c in cols.cpu().tolist():
                if (li, c) not in self._undo_ledger:
                    self._undo_ledger[(li, c)] = w[:, c].detach().cpu().clone()

    def learn_example(
        self,
        input_ids: torch.Tensor,
        labels: torch.Tensor,
        prompt_start: int = 0,
        prompt_end: Optional[int] = None,
    ) -> dict[str, float]:
        """Sequentially teach one example by claiming & updating <= top_k unlocked W_down columns."""
        input_ids = input_ids.to(self.device)
        labels = labels.to(self.device)
        was_training = self.model.training
        down_params = [m.weight for m in self.down_mods]
        hooks = []

        try:
            for p in self.model.parameters():
                p.requires_grad_(False)
            for p in down_params:
                p.requires_grad_(True)

            # 1. Capture activation energy cur_e2 and base loss/NLL in eval() mode (dropout-free)
            cur_e2 = torch.zeros((self.n_layers, self.d_ff), dtype=torch.float32, device=self.device)
            s0 = min(prompt_start, max(0, input_ids.shape[1] - 1))
            e0 = prompt_end if (self.cfg.token_scope == "prompt" and prompt_end is not None) else None

            for li, mod in enumerate(self.down_mods):
                def mk(idx: int):
                    def fn(_m, inp, _out):
                        sl = inp[0][:, s0:e0, :] if e0 is not None else inp[0][:, s0:, :]
                        if sl.shape[1] == 0:
                            sl = inp[0][:, -1:, :]
                        cur_e2[idx] = sl.detach().float().reshape(-1, self.d_ff).pow(2).mean(dim=0)
                    return fn
                hooks.append(mod.register_forward_hook(mk(li)))

            self.model.eval()
            with torch.no_grad():
                loss_init, base_nll = self._forward_loss(input_ids, labels, base_nll=None)
                loss_before = float(loss_init.item())
            for h in hooks:
                h.remove()
            hooks.clear()

            # Guard against all-masked (-100) or non-finite loss BEFORE locking any write-once slots
            if not math.isfinite(loss_before):
                return {
                    "loss_before": loss_before,
                    "loss_after": loss_before,
                    "n_claimed": 0,
                    "n_clipped": 0,
                }

            # 2. Claim top_k unlocked slots, snapshot originals for undo, and lock claimed slots
            by_layer = self._select_slots(cur_e2)
            self._record_and_lock(down_params, cur_e2, by_layer)

            # Accumulate multi-step sparse updates in FP32 to prevent BF16/FP16 sub-ULP underflow
            orig_fp32 = {
                li: down_params[li].data[:, cols].detach().float().clone()
                for li, cols in by_layer.items()
            }
            delta_fp32 = {li: torch.zeros_like(buf) for li, buf in orig_fp32.items()}

            # 3. Take Clipped Trust-Region Sparse SGD steps ONLY on claimed columns
            self.model.train()
            clipped_count = 0
            for st in range(1, self.cfg.steps_per_example + 1):
                for p in down_params:
                    p.grad = None
                loss, _ = self._forward_loss(input_ids, labels, base_nll=base_nll)
                loss_val = float(loss.item())
                if not math.isfinite(loss_val):
                    break
                if st > 1 and loss_val < self.cfg.stop_loss:
                    break
                loss.backward()
                step_info = self._apply_sparse_step(
                    down_params, by_layer, orig_fp32=orig_fp32, delta_fp32=delta_fp32
                )
                clipped_count += int(step_info["clipped"])

            self.model.eval()
            with torch.no_grad():
                loss_after = float(self._forward_loss(input_ids, labels, base_nll=base_nll)[0].item())

            return {
                "loss_before": loss_before,
                "loss_after": loss_after,
                "n_claimed": sum(len(c) for c in by_layer.values()),
                "n_clipped": clipped_count,
            }
        finally:
            for h in hooks:
                h.remove()
            for p in down_params:
                p.grad = None
            self.model.train(was_training)

    def learn_views(
        self,
        views: Sequence[tuple],
        per_view_steps: bool = True,
    ) -> dict[str, float]:
        """
        Multi-view consolidation (SC-WONM):
        Given multiple views `(input_ids, labels, prompt_start, prompt_end[, is_raw])` of the
        same document/fact, averages activation energies to claim ONE shared write-once slot
        bundle and optimizes all views into that single bundle with clipped trust-region sparse SGD.

        When `cfg.surprise_gate=True`, surprise weighting is applied only to raw views
        (`is_raw=True`, or all views if every view omitted `is_raw` and none are QA-masked).
        Setting `per_view_steps=True` (default) matches the per-view step schedule used in the paper.
        """
        if not views:
            return {"loss_before": 0.0, "loss_after": 0.0, "n_claimed": 0, "n_clipped": 0}

        norm_views: list[tuple[torch.Tensor, torch.Tensor, int, Optional[int], bool]] = []
        for v in views:
            if len(v) == 5:
                inp, lbl, ps, pe, is_raw = v
                norm_views.append((inp, lbl, ps, pe, bool(is_raw)))
            elif len(v) == 4:
                inp, lbl, ps, pe = v
                norm_views.append((inp, lbl, ps, pe, False))
            else:
                raise ValueError(f"Expected 4-tuple or 5-tuple view, got length {len(v)}")

        was_training = self.model.training
        down_params = [m.weight for m in self.down_mods]
        hooks = []

        try:
            for p in self.model.parameters():
                p.requires_grad_(False)
            for p in down_params:
                p.requires_grad_(True)

            # 1. Capture averaged activation energy across all views in eval() mode (no grad)
            cur_e2_sum = torch.zeros((self.n_layers, self.d_ff), dtype=torch.float32, device=self.device)
            cap_state: dict[str, Optional[int]] = {"s0": 0, "e0": None}
            cur_tmp = torch.zeros((self.n_layers, self.d_ff), dtype=torch.float32, device=self.device)

            for li, mod in enumerate(self.down_mods):
                def mk(idx: int):
                    def fn(_m, inp, _out):
                        s0 = int(cap_state["s0"] or 0)
                        e0 = cap_state["e0"]
                        sl = inp[0][:, s0:e0, :] if e0 is not None else inp[0][:, s0:, :]
                        if sl.shape[1] == 0:
                            sl = inp[0][:, -1:, :]
                        cur_tmp[idx] = sl.detach().float().reshape(-1, self.d_ff).pow(2).mean(dim=0)
                    return fn
                hooks.append(mod.register_forward_hook(mk(li)))

            self.model.eval()
            base_nlls: list[Optional[torch.Tensor]] = []
            losses_before: list[float] = []
            with torch.no_grad():
                for inp, lbl, p_start, p_end, is_raw in norm_views:
                    cur_tmp.zero_()
                    inp_d, lbl_d = inp.to(self.device), lbl.to(self.device)
                    cap_state["s0"] = min(p_start, max(0, inp_d.shape[1] - 1))
                    cap_state["e0"] = (
                        p_end if (self.cfg.token_scope == "prompt" and p_end is not None and not is_raw) else None
                    )
                    use_sg = bool(self.cfg.surprise_gate and is_raw)
                    loss_v, nll_v = self._forward_loss(inp_d, lbl_d, base_nll=None, use_surprise=use_sg)
                    cur_e2_sum += cur_tmp
                    base_nlls.append(nll_v)
                    losses_before.append(float(loss_v.item()))
            for h in hooks:
                h.remove()
            hooks.clear()

            if not any(math.isfinite(x) for x in losses_before):
                avg_b = sum(losses_before) / len(losses_before)
                return {"loss_before": avg_b, "loss_after": avg_b, "n_claimed": 0, "n_clipped": 0}

            cur_e2 = cur_e2_sum / float(len(norm_views))
            by_layer = self._select_slots(cur_e2)
            self._record_and_lock(down_params, cur_e2, by_layer)

            # Accumulate multi-view sparse updates in FP32 to prevent BF16/FP16 sub-ULP underflow
            orig_fp32 = {
                li: down_params[li].data[:, cols].detach().float().clone()
                for li, cols in by_layer.items()
            }
            delta_fp32 = {li: torch.zeros_like(buf) for li, buf in orig_fp32.items()}

            # 2. Optimize all views into the shared slot bundle
            self.model.train()
            clipped_count = 0
            if per_view_steps:
                for st in range(1, self.cfg.steps_per_example + 1):
                    for (inp, lbl, _, _, is_raw), bnll in zip(norm_views, base_nlls):
                        for p in down_params:
                            p.grad = None
                        inp_d, lbl_d = inp.to(self.device), lbl.to(self.device)
                        use_sg = bool(self.cfg.surprise_gate and is_raw)
                        loss_v, _ = self._forward_loss(inp_d, lbl_d, base_nll=bnll, use_surprise=use_sg)
                        lv = float(loss_v.item())
                        if not math.isfinite(lv):
                            continue
                        if st > 1 and lv < self.cfg.stop_loss:
                            continue
                        loss_v.backward()
                        step_info = self._apply_sparse_step(
                            down_params, by_layer, orig_fp32=orig_fp32, delta_fp32=delta_fp32
                        )
                        clipped_count += int(step_info["clipped"])
            else:
                for st in range(1, self.cfg.steps_per_example + 1):
                    # Check early-stop BEFORE backward when st > 1
                    if st > 1:
                        with torch.no_grad():
                            chk_losses = []
                            for (inp, lbl, _, _, is_raw), bnll in zip(norm_views, base_nlls):
                                use_sg = bool(self.cfg.surprise_gate and is_raw)
                                lv_t, _ = self._forward_loss(
                                    inp.to(self.device), lbl.to(self.device), base_nll=bnll, use_surprise=use_sg
                                )
                                chk_losses.append(float(lv_t.item()))
                            if all(math.isfinite(x) for x in chk_losses) and (sum(chk_losses) / len(chk_losses)) < self.cfg.stop_loss:
                                break
                    for p in down_params:
                        p.grad = None
                    valid_views = 0
                    for (inp, lbl, _, _, is_raw), bnll in zip(norm_views, base_nlls):
                        inp_d, lbl_d = inp.to(self.device), lbl.to(self.device)
                        use_sg = bool(self.cfg.surprise_gate and is_raw)
                        loss_v, _ = self._forward_loss(inp_d, lbl_d, base_nll=bnll, use_surprise=use_sg)
                        if not math.isfinite(float(loss_v.item())):
                            continue
                        (loss_v / float(len(norm_views))).backward()
                        valid_views += 1
                    if valid_views == 0:
                        break
                    step_info = self._apply_sparse_step(
                        down_params, by_layer, orig_fp32=orig_fp32, delta_fp32=delta_fp32
                    )
                    clipped_count += int(step_info["clipped"])

            self.model.eval()
            losses_after = []
            with torch.no_grad():
                for (inp, lbl, _, _, is_raw), bnll in zip(norm_views, base_nlls):
                    use_sg = bool(self.cfg.surprise_gate and is_raw)
                    loss_v, _ = self._forward_loss(
                        inp.to(self.device), lbl.to(self.device), base_nll=bnll, use_surprise=use_sg
                    )
                    losses_after.append(float(loss_v.item()))

            return {
                "loss_before": sum(losses_before) / len(losses_before),
                "loss_after": sum(losses_after) / len(losses_after),
                "n_claimed": sum(len(c) for c in by_layer.values()),
                "n_clipped": clipped_count,
            }
        finally:
            for h in hooks:
                h.remove()
            for p in down_params:
                p.grad = None
            self.model.train(was_training)

    @torch.no_grad()
    def export_deltas(self) -> dict[str, Any]:
        """Export sparse modified W_down column deltas and lightweight controller state to CPU."""
        by_layer: dict[int, list[int]] = {}
        for li, col in self._undo_ledger:
            by_layer.setdefault(li, []).append(col)

        deltas: dict[int, dict[str, torch.Tensor]] = {}
        for li, cols in sorted(by_layer.items()):
            cols_sorted = sorted(cols)
            cols_t = torch.tensor(cols_sorted, dtype=torch.long)
            w_cur = self.down_mods[li].weight.data[:, cols_sorted].detach().cpu().float()
            w_orig = torch.stack([self._undo_ledger[(li, c)].float() for c in cols_sorted], dim=1)
            deltas[li] = {
                "cols": cols_t,
                "delta": (w_cur - w_orig).contiguous(),
            }

        return {
            "format": "wonm_dense_deltas_v2",
            "n_layers": self.n_layers,
            "d_model": self.d_model,
            "d_ff": self.d_ff,
            "deltas": deltas,
            "state": {
                "bg_e2": self.bg_e2.detach().cpu().clone(),
                "stream_e2_sum": self.stream_e2_sum.detach().cpu().clone(),
                "usage_count": self.usage_count.detach().cpu().clone(),
                "n_seen": int(self.n_seen),
                "n_clipped_steps": int(self.n_clipped_steps),
            },
        }

    @torch.no_grad()
    def save_deltas(self, path: Union[str, Path]) -> Path:
        """Persist sparse modified column deltas and online state to disk."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.export_deltas(), out_path)
        return out_path

    @torch.no_grad()
    def apply_deltas(self, payload: dict[str, Any], replace: bool = True) -> int:
        """Apply a sparse delta payload exported by `export_deltas()` onto this model."""
        if payload.get("format") != "wonm_dense_deltas_v2":
            raise ValueError(f"Unsupported dense delta payload format: {payload.get('format')}")
        if (payload["n_layers"], payload["d_model"], payload["d_ff"]) != (self.n_layers, self.d_model, self.d_ff):
            raise ValueError("Delta checkpoint dimensions do not match target model.")

        if replace and self._undo_ledger:
            self.restore_original_weights()

        n_applied = 0
        for li_raw, entry in payload["deltas"].items():
            li = int(li_raw)
            cols_t = entry["cols"].to(dtype=torch.long)
            delta = entry["delta"].to(device=self.device, dtype=torch.float32)
            w = self.down_mods[li].weight.data
            cols_list = cols_t.tolist()
            for c in cols_list:
                if (li, c) not in self._undo_ledger:
                    self._undo_ledger[(li, c)] = w[:, c].detach().cpu().clone()
            cols_dev = cols_t.to(device=self.device)
            updated = (w[:, cols_dev].float() + delta).to(w.dtype)
            w[:, cols_dev] = updated
            n_applied += len(cols_list)

        state = payload.get("state", {})
        if "bg_e2" in state and float(state["bg_e2"].abs().sum().item()) > 0.0:
            self.set_background_energy(state["bg_e2"])
        if "stream_e2_sum" in state:
            self.stream_e2_sum.copy_(state["stream_e2_sum"].to(device=self.device, dtype=torch.float32))
        if "usage_count" in state:
            self.usage_count.copy_(state["usage_count"].to(device=self.device, dtype=torch.int32))
        self.n_seen = int(state.get("n_seen", self.n_seen))
        self.n_clipped_steps = int(state.get("n_clipped_steps", self.n_clipped_steps))
        return n_applied

    @torch.no_grad()
    def load_deltas(self, path: Union[str, Path], replace: bool = True) -> int:
        """Load sparse deltas saved by `save_deltas()` and apply them to this model."""
        payload = torch.load(Path(path), map_location="cpu", weights_only=True)
        return self.apply_deltas(payload, replace=replace)

    @torch.no_grad()
    def restore_original_weights(self) -> int:
        """Exact bitwise rollback of every modified W_down column."""
        n = len(self._undo_ledger)
        for (li, col), orig in self._undo_ledger.items():
            self.down_mods[li].weight.data[:, col].copy_(orig.to(self.device))
        self._undo_ledger.clear()
        self.stream_e2_sum.zero_()
        self.usage_count.zero_()
        self.n_seen = 0
        self.n_clipped_steps = 0
        return n


class SparseDeltaMoEWrapper:
    """
    Zero-Gradient-Buffer Sparse-Delta Folding wrapper for fused 3D MoE experts modules.

    Supports both `out_in` (`gate_up_proj [E, 2*d_ff, d_model]`, `down_proj [E, d_model, d_ff]`)
    and `in_out` (`gate_up_proj [E, d_model, 2*d_ff]`, `down_proj [E, d_ff, d_model]`) layouts,
    both 2D `[N, H]` and 3D `[B, T, H]` hidden_states, and exact multi-layer backpropagation
    while keeping all base MoE weights frozen (`requires_grad=False`).
    """

    def __init__(self, experts_mod: nn.Module):
        self.mod = experts_mod
        self.orig_forward = experts_mod.forward
        self.layout_info = inspect_expert_layout(experts_mod)
        self.active_deltas: Optional[dict[int, tuple[torch.Tensor, nn.Parameter]]] = None
        self._installed = False

    def install(self) -> None:
        if self._installed:
            return
        mod = self.mod
        orig = self.orig_forward
        info = self.layout_info
        sig = info["fwd_sig"]

        def wrapped(*args, **kwargs):
            out = orig(*args, **kwargs)
            if not self.active_deltas:
                return out

            hidden_states, top_k_index, top_k_weights = _extract_moe_forward_tensors(sig, args, kwargs)
            orig_shape = out.shape
            hs_2d = hidden_states.reshape(-1, info["d_model"])
            tki_2d = top_k_index.reshape(-1, top_k_index.shape[-1])
            tkw_2d = top_k_weights.reshape(-1, top_k_weights.shape[-1])
            out_2d = out.reshape(-1, info["d_model"])

            delta_out = torch.zeros_like(out_2d)
            with torch.no_grad():
                emask = F.one_hot(tki_2d.long(), num_classes=info["num_experts"]).permute(2, 1, 0)

            for e_i, (cols_t, d_param) in self.active_deltas.items():
                k_pos, tok_idx = torch.where(emask[e_i])
                if tok_idx.numel() == 0:
                    continue
                # Keep cs and top_k_weights in autograd graph (weights stay frozen) for exact multi-layer backprop!
                cs = hs_2d[tok_idx]
                act_sel = _compute_expert_act(mod, info, e_i, cs, cols_t=cols_t) * tkw_2d[tok_idx, k_pos, None]
                contrib = F.linear(act_sel.to(d_param.dtype), d_param).to(delta_out.dtype)
                delta_out = delta_out.index_add(0, tok_idx, contrib)

            return (out_2d + delta_out).reshape(orig_shape)

        mod.forward = wrapped
        self._installed = True

    def uninstall(self) -> None:
        if self._installed:
            self.mod.forward = self.orig_forward
            self._installed = False
            self.active_deltas = None


class MoEWONM:
    """
    Layout-agnostic Write-Once Native Memory (v2) controller for fused 3D MoE models.

    Automatically detects `out_in` vs `in_out` 3D weight layouts, handles 2D `[N, H]` and
    3D `[B, T, H]` hidden_states, computes exact multi-layer sparse gradients with zero
    full-model gradient buffers, folds trained deltas in-place into `down_proj`, supports
    exact bitwise rollback, and serializes sparse delta checkpoints.
    """

    def __init__(self, model: nn.Module, config: Optional[WONMConfig] = None):
        self.model = model
        self.cfg = config or WONMConfig()
        self.layers = _get_decoder_layers(model)

        self.moe_layer_indices: list[int] = []
        self.experts_mods: list[nn.Module] = []
        self.layouts: list[dict[str, Any]] = []
        for idx, layer in enumerate(self.layers):
            em = _get_experts_mod(layer)
            if em is not None:
                self.moe_layer_indices.append(idx)
                self.experts_mods.append(em)
                self.layouts.append(inspect_expert_layout(em))
        if not self.experts_mods:
            raise ValueError(f"No fused 3D MoE experts modules found on {type(model).__name__}")

        info0 = self.layouts[0]
        self.n_layers = len(self.experts_mods)
        self.num_experts = info0["num_experts"]
        self.d_model = info0["d_model"]
        self.d_ff = info0["d_ff"]
        self.layout = info0["layout"]
        self.total_slots = self.n_layers * self.num_experts * self.d_ff
        self.device = self.experts_mods[0].down_proj.device

        l_lo = int(round(self.cfg.mid_band_range[0] * self.n_layers))
        l_hi = max(l_lo + 1, int(round(self.cfg.mid_band_range[1] * self.n_layers)))
        self.active_layers = (
            list(range(l_lo, l_hi)) if self.cfg.alloc_policy == "mid_band" else list(range(self.n_layers))
        )

        # Relative per-layer weight RMS (mean-normalized to 1.0)
        raw_rms = [float(em.down_proj.detach().float().pow(2).mean().sqrt().item()) for em in self.experts_mods]
        mean_rms = sum(raw_rms) / max(1, len(raw_rms))
        self.layer_w_rms = [r / max(1e-8, mean_rms) for r in raw_rms]

        # Lightweight online memory state
        self.bg_e2 = torch.zeros((self.n_layers, self.num_experts, self.d_ff), dtype=torch.float32, device=self.device)
        self.hub_shield = torch.zeros((self.n_layers, self.num_experts, self.d_ff), dtype=torch.bool, device=self.device)
        self.med_bg = torch.full((self.n_layers, 1, 1), 1e-4, dtype=torch.float32, device=self.device)
        self.stream_e2_sum = torch.zeros((self.n_layers, self.num_experts, self.d_ff), dtype=torch.float32, device=self.device)
        self.usage_count = torch.zeros((self.n_layers, self.num_experts, self.d_ff), dtype=torch.int32, device=self.device)
        self.n_seen = 0
        self.n_clipped_steps = 0

        # Capture and sparse-delta injection state
        self.capture_buf: Optional[torch.Tensor] = None
        self.capture_start_tok: int = 0
        self.capture_end_tok: Optional[int] = None
        self.capture_n_tok: int = 0
        self.active_deltas: Optional[dict[int, dict[int, tuple[torch.Tensor, nn.Parameter]]]] = None

        # Exact bitwise undo ledger: (layer_idx, expert_idx, col_idx) -> original cpu vector [d_model]
        self._undo_ledger: dict[tuple[int, int, int], torch.Tensor] = {}

        self._orig_forwards: list[Any] = []
        self._installed = False
        self._install_wrappers()

    def _install_wrappers(self) -> None:
        if self._installed:
            return
        self._orig_forwards = []
        for li, (exp_mod, linfo) in enumerate(zip(self.experts_mods, self.layouts)):
            orig_fwd = exp_mod.forward
            self._orig_forwards.append(orig_fwd)
            sig = linfo["fwd_sig"]

            def make_wrapped(idx: int, mod: nn.Module, orig: Any, info: dict[str, Any], fwd_sig: inspect.Signature):
                def wrapped_forward(*args, **kwargs):
                    if self.capture_buf is None and self.active_deltas is None:
                        return orig(*args, **kwargs)

                    hidden_states, top_k_index, top_k_weights = _extract_moe_forward_tensors(fwd_sig, args, kwargs)
                    hs_2d = hidden_states.reshape(-1, info["d_model"])
                    tki_2d = top_k_index.reshape(-1, top_k_index.shape[-1])
                    tkw_2d = top_k_weights.reshape(-1, top_k_weights.shape[-1])

                    out = orig(*args, **kwargs)
                    orig_shape = out.shape

                    if self.capture_buf is not None:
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
                            emask = F.one_hot(tki_sl.long(), num_classes=info["num_experts"]).permute(2, 1, 0)
                            ehit = torch.greater(emask.sum(dim=(-1, -2)), 0).nonzero()
                            for e_t in ehit:
                                e_i = int(e_t[0].item())
                                if e_i >= info["num_experts"]:
                                    continue
                                k_pos, tok_idx = torch.where(emask[e_i])
                                cs = hs_sl[tok_idx]
                                act = _compute_expert_act(mod, info, e_i, cs).float() * tkw_sl[tok_idx, k_pos, None].float()
                                self.capture_buf[idx, e_i] += act.pow(2).sum(dim=0)
                        return out

                    layer_deltas = self.active_deltas.get(idx, None) if self.active_deltas is not None else None
                    if not layer_deltas:
                        return out

                    out_2d = out.reshape(-1, info["d_model"])
                    delta_out = torch.zeros_like(out_2d)
                    with torch.no_grad():
                        emask = F.one_hot(tki_2d.long(), num_classes=info["num_experts"]).permute(2, 1, 0)
                    for e_i, (cols_t, d_param) in layer_deltas.items():
                        k_pos, tok_idx = torch.where(emask[e_i])
                        if tok_idx.numel() == 0:
                            continue
                        cs = hs_2d[tok_idx]
                        act_sel = _compute_expert_act(mod, info, e_i, cs, cols_t=cols_t) * tkw_2d[tok_idx, k_pos, None]
                        contrib = F.linear(act_sel.to(d_param.dtype), d_param).to(delta_out.dtype)
                        delta_out = delta_out.index_add(0, tok_idx, contrib)
                    return (out_2d + delta_out).reshape(orig_shape)

                return wrapped_forward

            exp_mod.forward = make_wrapped(li, exp_mod, orig_fwd, linfo, sig)
        self._installed = True

    def remove_wrappers(self) -> None:
        if not self._installed:
            return
        for exp_mod, orig in zip(self.experts_mods, self._orig_forwards):
            exp_mod.forward = orig
        self._installed = False
        self.capture_buf = None
        self.active_deltas = None

    def set_background_energy(self, bg_e2: torch.Tensor) -> None:
        self.bg_e2 = bg_e2.to(device=self.device, dtype=torch.float32)
        self.med_bg = nonzero_moe_median(self.bg_e2)
        if self.cfg.bg_protect_quantile < 1.0:
            q_thresh = torch.quantile(self.bg_e2.view(self.n_layers, -1), self.cfg.bg_protect_quantile, dim=1)
            self.hub_shield = self.bg_e2 > q_thresh.view(self.n_layers, 1, 1)
        else:
            self.hub_shield.zero_()

    @torch.no_grad()
    def calibrate_background(self, batches: Iterable[torch.Tensor]) -> torch.Tensor:
        """Estimate router-weighted background energy E[a_tilde_{l,e,j}^2] on a small corpus."""
        was_training = self.model.training
        self.capture_buf = torch.zeros((self.n_layers, self.num_experts, self.d_ff), dtype=torch.float32, device=self.device)
        self.capture_start_tok = 0
        self.capture_end_tok = None
        self.capture_n_tok = 0
        self.model.eval()
        try:
            for input_ids in batches:
                x = input_ids.to(self.device)
                self.model(input_ids=x, use_cache=False)
            bg_e2 = self.capture_buf / max(1, self.capture_n_tok)
        finally:
            self.capture_buf = None
            self.model.train(was_training)
        self.set_background_energy(bg_e2)
        return self.bg_e2

    def _select_slots(self, cur_e2: torch.Tensor) -> dict[int, dict[int, torch.Tensor]]:
        k_req = min(max(0, int(self.cfg.top_k)), self.total_slots)
        if k_req == 0:
            return {}

        stream_mean = (self.stream_e2_sum / float(self.n_seen)) if self.n_seen > 0 else torch.zeros_like(self.bg_e2)
        base_denom = self.bg_e2 + self.cfg.beta_stream * stream_mean + self.cfg.gamma_floor * self.med_bg
        raw_scores = cur_e2 / base_denom

        if self.cfg.soft_alpha > 0.0:
            usage_pen = (1.0 + self.cfg.soft_alpha * self.usage_count.float()).pow(2)
            raw_scores = raw_scores / usage_pen

        locked = self.hub_shield | (self.usage_count >= self.cfg.c_max) | (cur_e2 <= 0.0)
        if self.cfg.min_act_rel > 0.0:
            dead_mask = cur_e2 < (self.cfg.min_act_rel * self.med_bg)
            live_avail = (~locked) & (~dead_mask)
            if int(live_avail.sum().item()) >= k_req:
                locked = locked | dead_mask

        per_le_lists: dict[int, dict[int, list[int]]] = {}
        ed_size = self.num_experts * self.d_ff

        if self.cfg.alloc_policy in ("per_layer", "mid_band"):
            n_act = len(self.active_layers)
            per_l = k_req // n_act
            rem = k_req - per_l * n_act
            if per_l == 0:
                layer_peaks = []
                for li in self.active_layers:
                    sc_l = raw_scores[li].masked_fill(locked[li], -1.0).reshape(-1)
                    peak_val, peak_fi = sc_l.max(dim=0)
                    if float(peak_val.item()) > 0.0:
                        fi = int(peak_fi.item())
                        layer_peaks.append((float(peak_val.item()), li, fi // self.d_ff, fi % self.d_ff))
                layer_peaks.sort(key=lambda t: t[0], reverse=True)
                for _val, li, ei, ci in layer_peaks[:rem]:
                    per_le_lists.setdefault(li, {}).setdefault(ei, []).append(ci)
            else:
                for idx_a, li in enumerate(self.active_layers):
                    k_l = per_l + (1 if idx_a < rem else 0)
                    sc_l = raw_scores[li].masked_fill(locked[li], -1.0).reshape(-1)
                    vals, flat_idx = torch.topk(sc_l, min(k_l, ed_size))
                    for v, fi in zip(vals.cpu().tolist(), flat_idx.cpu().tolist()):
                        if v > 0.0:
                            per_le_lists.setdefault(li, {}).setdefault(fi // self.d_ff, []).append(fi % self.d_ff)
        else:
            sc = raw_scores.masked_fill(locked, -1.0).reshape(-1)
            vals, flat_idx = torch.topk(sc, k_req)
            for v, fi in zip(vals.cpu().tolist(), flat_idx.cpu().tolist()):
                if v <= 0.0:
                    continue
                li = fi // ed_size
                rem_i = fi % ed_size
                per_le_lists.setdefault(li, {}).setdefault(rem_i // self.d_ff, []).append(rem_i % self.d_ff)

        return {
            li: {
                ei: torch.tensor(cols, dtype=torch.long, device=self.device)
                for ei, cols in ed.items()
            }
            for li, ed in per_le_lists.items()
        }

    @torch.no_grad()
    def record_and_apply_delta(self, li: int, e_i: int, cols_t: torch.Tensor, delta: torch.Tensor) -> None:
        """Fold delta `[d_model, k_e]` into `down_proj` regardless of `out_in` vs `in_out` layout."""
        dp = self.experts_mods[li].down_proj.data
        is_out_in = self.layouts[li]["layout"] == "out_in"
        cols_list = cols_t.cpu().tolist()
        for col in cols_list:
            key = (li, e_i, col)
            if key not in self._undo_ledger:
                if is_out_in:
                    self._undo_ledger[key] = dp[e_i, :, col].detach().cpu().clone()
                else:
                    self._undo_ledger[key] = dp[e_i, col, :].detach().cpu().clone()
        cols_dev = cols_t.to(device=dp.device)
        if is_out_in:
            dp[e_i, :, cols_dev] = (dp[e_i, :, cols_dev].float() + delta.to(device=dp.device, dtype=torch.float32)).to(dp.dtype)
        else:
            dp[e_i, cols_dev, :] = (dp[e_i, cols_dev, :].float() + delta.T.to(device=dp.device, dtype=torch.float32)).to(dp.dtype)

    @torch.no_grad()
    def _apply_delta_step(
        self,
        active_deltas: dict[int, dict[int, tuple[torch.Tensor, nn.Parameter]]],
    ) -> dict[str, float]:
        if not active_deltas:
            return {"gnorm": 0.0, "clipped": 0.0}

        if self.cfg.per_layer_norm:
            n_active_l = len(active_deltas)
            per_l_budget = self.cfg.step_scale / math.sqrt(max(1, n_active_l))
            tot_norm2 = 0.0
            clipped_any = 0.0
            for li, ed in active_deltas.items():
                layer_params = [dp for _, dp in ed.values() if dp.grad is not None]
                if not layer_params:
                    continue
                if not all(torch.isfinite(dp.grad).all() for dp in layer_params):
                    continue
                gn = sum(float(dp.grad.float().pow(2).sum().item()) for dp in layer_params)
                gn_sqrt = math.sqrt(gn) if math.isfinite(gn) and gn >= 0.0 else float("nan")
                if not math.isfinite(gn_sqrt) or gn_sqrt <= 1e-12:
                    continue
                tot_norm2 += gn
                l_bud = per_l_budget * self.layer_w_rms[li]
                raw_sc = l_bud / gn_sqrt
                sc = min(self.cfg.max_lr, raw_sc)
                if raw_sc > self.cfg.max_lr:
                    clipped_any = 1.0
                for dp in layer_params:
                    dp.data -= sc * dp.grad.float()
            if clipped_any > 0.0:
                self.n_clipped_steps += 1
            return {"gnorm": math.sqrt(tot_norm2), "clipped": clipped_any}

        all_params = [dp for ed in active_deltas.values() for _, dp in ed.values() if dp.grad is not None]
        if not all_params or not all(torch.isfinite(dp.grad).all() for dp in all_params):
            return {"gnorm": 0.0, "clipped": 1.0}
        norm2 = sum(float(dp.grad.float().pow(2).sum().item()) for dp in all_params)
        gnorm = math.sqrt(norm2) if math.isfinite(norm2) and norm2 >= 0.0 else float("nan")
        if not math.isfinite(gnorm) or gnorm <= 1e-12:
            return {"gnorm": 0.0, "clipped": 1.0}
        raw_sc = self.cfg.step_scale / gnorm
        sc = min(self.cfg.max_lr, raw_sc)
        clipped = 1.0 if raw_sc > self.cfg.max_lr else 0.0
        if clipped > 0.0:
            self.n_clipped_steps += 1
        for dp in all_params:
            dp.data -= sc * dp.grad.float()
        return {"gnorm": gnorm, "clipped": clipped}

    def learn_example(
        self,
        input_ids: torch.Tensor,
        labels: torch.Tensor,
        prompt_start: int = 0,
        prompt_end: Optional[int] = None,
    ) -> dict[str, float]:
        """Sequentially teach one example via exact zero-gradient-buffer MoE Sparse-Delta Folding."""
        input_ids = input_ids.to(self.device)
        labels = labels.to(self.device)
        was_training = self.model.training

        try:
            for p in self.model.parameters():
                p.requires_grad_(False)

            s0 = min(prompt_start, max(0, input_ids.shape[1] - 1))
            e0 = prompt_end if (self.cfg.token_scope == "prompt" and prompt_end is not None) else None

            self.capture_buf = torch.zeros(
                (self.n_layers, self.num_experts, self.d_ff), dtype=torch.float32, device=self.device
            )
            self.capture_start_tok = s0
            self.capture_end_tok = e0
            self.capture_n_tok = 0
            self.model.eval()
            with torch.no_grad():
                if self.cfg.surprise_gate:
                    out_init = self.model(input_ids=input_ids, use_cache=False)
                    loss_init, base_nll = compute_surprise_weighted_loss(out_init.logits, labels, base_nll=None)
                else:
                    loss_init = self.model(input_ids=input_ids, labels=labels, use_cache=False).loss
                    base_nll = None
                loss_before = float(loss_init.item())
            cur_e2 = self.capture_buf / max(1, self.capture_n_tok)
            self.capture_buf = None

            if not math.isfinite(loss_before):
                return {"loss_before": loss_before, "loss_after": loss_before, "n_claimed": 0, "n_clipped": 0}

            per_le = self._select_slots(cur_e2)
            self.stream_e2_sum += cur_e2
            self.n_seen += 1

            active_deltas: dict[int, dict[int, tuple[torch.Tensor, nn.Parameter]]] = {}
            delta_params: list[nn.Parameter] = []
            n_claimed = 0
            for li, ed in per_le.items():
                active_deltas[li] = {}
                for ei, cols_t in ed.items():
                    self.usage_count[li, ei, cols_t] += 1
                    dp = nn.Parameter(torch.zeros((self.d_model, len(cols_t)), dtype=torch.float32, device=self.device))
                    active_deltas[li][ei] = (cols_t, dp)
                    delta_params.append(dp)
                    n_claimed += len(cols_t)

            clipped_count = 0
            if delta_params:
                self.active_deltas = active_deltas
                self.model.train()
                for st in range(1, self.cfg.steps_per_example + 1):
                    for dp in delta_params:
                        dp.grad = None
                    if self.cfg.surprise_gate:
                        out = self.model(input_ids=input_ids, use_cache=False)
                        loss, _ = compute_surprise_weighted_loss(out.logits, labels, base_nll=base_nll)
                    else:
                        loss = self.model(input_ids=input_ids, labels=labels, use_cache=False).loss
                    lv = float(loss.item())
                    if not math.isfinite(lv):
                        break
                    if st > 1 and lv < self.cfg.stop_loss:
                        break
                    loss.backward()
                    step_info = self._apply_delta_step(active_deltas)
                    clipped_count += int(step_info["clipped"])
                self.active_deltas = None

                with torch.no_grad():
                    for li, ed in active_deltas.items():
                        for ei, (cols_t, dp) in ed.items():
                            self.record_and_apply_delta(li, ei, cols_t, dp.data)

            self.model.eval()
            with torch.no_grad():
                if self.cfg.surprise_gate:
                    out_after = self.model(input_ids=input_ids, use_cache=False)
                    loss_after = float(compute_surprise_weighted_loss(out_after.logits, labels, base_nll=base_nll)[0].item())
                else:
                    loss_after = float(self.model(input_ids=input_ids, labels=labels, use_cache=False).loss.item())

            return {
                "loss_before": loss_before,
                "loss_after": loss_after,
                "n_claimed": n_claimed,
                "n_clipped": clipped_count,
            }
        finally:
            self.capture_buf = None
            self.active_deltas = None
            self.model.train(was_training)

    @torch.no_grad()
    def export_deltas(self) -> dict[str, Any]:
        """Export sparse modified MoE `(layer, expert, col)` deltas and online state to CPU."""
        by_le: dict[int, dict[int, list[int]]] = {}
        for li, ei, col in self._undo_ledger:
            by_le.setdefault(li, {}).setdefault(ei, []).append(col)

        deltas: dict[int, dict[int, dict[str, torch.Tensor]]] = {}
        for li, ed in sorted(by_le.items()):
            deltas[li] = {}
            dp = self.experts_mods[li].down_proj.data
            is_out_in = self.layouts[li]["layout"] == "out_in"
            for ei, cols in sorted(ed.items()):
                cols_sorted = sorted(cols)
                cols_t = torch.tensor(cols_sorted, dtype=torch.long)
                if is_out_in:
                    w_cur = dp[ei, :, cols_sorted].detach().cpu().float()
                else:
                    w_cur = dp[ei, cols_sorted, :].T.detach().cpu().float()
                w_orig = torch.stack([self._undo_ledger[(li, ei, c)].float() for c in cols_sorted], dim=1)
                deltas[li][ei] = {
                    "cols": cols_t,
                    "delta": (w_cur - w_orig).contiguous(),
                }

        return {
            "format": "wonm_moe_deltas_v2",
            "n_layers": self.n_layers,
            "num_experts": self.num_experts,
            "d_model": self.d_model,
            "d_ff": self.d_ff,
            "deltas": deltas,
            "state": {
                "bg_e2": self.bg_e2.detach().cpu().clone(),
                "stream_e2_sum": self.stream_e2_sum.detach().cpu().clone(),
                "usage_count": self.usage_count.detach().cpu().clone(),
                "n_seen": int(self.n_seen),
                "n_clipped_steps": int(self.n_clipped_steps),
            },
        }

    @torch.no_grad()
    def save_deltas(self, path: Union[str, Path]) -> Path:
        """Persist sparse modified MoE deltas and online state to disk."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.export_deltas(), out_path)
        return out_path

    @torch.no_grad()
    def apply_deltas(self, payload: dict[str, Any], replace: bool = True) -> int:
        """Apply a sparse MoE delta payload exported by `export_deltas()` onto this model."""
        if payload.get("format") != "wonm_moe_deltas_v2":
            raise ValueError(f"Unsupported MoE delta payload format: {payload.get('format')}")
        if (payload["n_layers"], payload["num_experts"], payload["d_model"], payload["d_ff"]) != (
            self.n_layers,
            self.num_experts,
            self.d_model,
            self.d_ff,
        ):
            raise ValueError("MoE delta checkpoint dimensions do not match target model.")

        if replace and self._undo_ledger:
            self.restore_original_weights()

        n_applied = 0
        for li_raw, ed in payload["deltas"].items():
            li = int(li_raw)
            for ei_raw, entry in ed.items():
                ei = int(ei_raw)
                cols_t = entry["cols"].to(dtype=torch.long)
                delta = entry["delta"].to(device=self.device, dtype=torch.float32)
                self.record_and_apply_delta(li, ei, cols_t, delta)
                n_applied += int(cols_t.numel())

        state = payload.get("state", {})
        if "bg_e2" in state and float(state["bg_e2"].abs().sum().item()) > 0.0:
            self.set_background_energy(state["bg_e2"])
        if "stream_e2_sum" in state:
            self.stream_e2_sum.copy_(state["stream_e2_sum"].to(device=self.device, dtype=torch.float32))
        if "usage_count" in state:
            self.usage_count.copy_(state["usage_count"].to(device=self.device, dtype=torch.int32))
        self.n_seen = int(state.get("n_seen", self.n_seen))
        self.n_clipped_steps = int(state.get("n_clipped_steps", self.n_clipped_steps))
        return n_applied

    @torch.no_grad()
    def load_deltas(self, path: Union[str, Path], replace: bool = True) -> int:
        """Load sparse MoE deltas saved by `save_deltas()` and apply them to this model."""
        payload = torch.load(Path(path), map_location="cpu", weights_only=True)
        return self.apply_deltas(payload, replace=replace)

    @torch.no_grad()
    def restore_original_weights(self) -> int:
        """Exact bitwise rollback of every modified MoE down_proj column."""
        n = len(self._undo_ledger)
        for (li, e_i, col), orig_col in self._undo_ledger.items():
            dp = self.experts_mods[li].down_proj.data
            if self.layouts[li]["layout"] == "out_in":
                dp[e_i, :, col].copy_(orig_col.to(dp.device))
            else:
                dp[e_i, col, :].copy_(orig_col.to(dp.device))
        self._undo_ledger.clear()
        self.stream_e2_sum.zero_()
        self.usage_count.zero_()
        self.n_seen = 0
        self.n_clipped_steps = 0
        return n

    def restore_all(self) -> int:
        """Alias for `restore_original_weights()`."""
        return self.restore_original_weights()
