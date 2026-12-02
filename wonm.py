"""
WONM (v2): Write-Once Native Memory for Zero-Forgetting Continual Learning in Standard LLMs & MoEs.

Drop-in PyTorch wrapper requiring:
  - ZERO custom memory layers (works natively on stock Qwen, Llama, Gemma, Mistral, DeepSeek, Ergo)
  - ZERO extra inference parameters (folds sparse updates directly into existing W_down columns)
  - ZERO data replay (maintains only a lightweight O(N_slots) online energy & usage vector)
  - ZERO full-model gradient buffers for MoEs (via Sparse-Delta Folding)

v2 Algorithmic Upgrades:
  - `nonzero_layer_median`: sparse/ReLU^2/MoE-safe background energy floor (never collapses to 0)
  - `max_lr` clipped trust-region step: min(max_lr, scale / (gnorm + 1e-12)) preventing saturation noise amplification
  - `per_layer_norm`: per-layer weight-RMS-scaled Frobenius budgeting across depth
  - `soft_alpha` rollover + `min_act_rel` dead-neuron gate: graceful capacity rollover above 80% fill
  - `surprise_gate` (SG-WONM): ReLU(nll_t - median(nll)) token weighting for raw-document continual learning
  - `learn_views` (SC-WONM): multi-view consolidation folded into a single write-once slot bundle

Author: Mustafa Ahmed (Independent Researcher)
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class WONMConfig:
    """Configuration for Write-Once Native Memory (v2) continual updates."""
    top_k: int = 256                  # Neurons claimed per fact/example (0.01% - 0.3% of model)
    step_scale: float = 0.30          # Trust-region Frobenius step norm per update step
    max_lr: float = 0.75              # Clipped trust-region LR cap: min(max_lr, scale / gnorm)
    per_layer_norm: bool = True       # Weight-RMS-scaled per-layer Frobenius budgeting
    steps_per_example: int = 3        # Max sparse SGD steps per example
    stop_loss: float = 0.05           # Early-stop threshold once example is learned
    c_max: int = 1                    # Write-once lock: max times a slot may be claimed (1 = write-once)
    bg_protect_quantile: float = 0.85 # Hub shield: lock top (1 - q) highest background-energy neurons/layer
    beta_stream: float = 2.0          # Online stream-IDF weight (prevents same-domain template collisions)
    gamma_floor: float = 0.01         # Denominator stability floor relative to per-layer nonzero median energy
    soft_alpha: float = 0.0           # Soft rollover damping 1 / (1 + soft_alpha * usage)^2 (0 = strict write-once)
    min_act_rel: float = 0.0          # Dead-neuron activation floor relative to nonzero layer median (e.g., 0.02-0.05)
    alloc_policy: str = "per_layer"   # 'per_layer' | 'global' | 'mid_band' | 'zscore'
    mid_band_range: tuple[float, float] = (0.25, 0.80)  # Fractional layer depth for 'mid_band'
    token_scope: str = "full"         # 'full' | 'prompt' (use only prompt tokens for key selection)
    surprise_gate: bool = False       # SG-WONM: ReLU(nll_t - median(nll)) token-weighted loss for raw documents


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

        # Relative per-layer weight RMS (mean-normalized to 1.0) for per_layer_norm budgeting
        raw_rms = [float(m.weight.detach().float().pow(2).mean().sqrt().item()) for m in self.down_mods]
        mean_rms = sum(raw_rms) / max(1, len(raw_rms))
        self.layer_w_rms = [r / max(1e-8, mean_rms) for r in raw_rms]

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
            if was_training:
                self.model.train()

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
            if int(live_avail.sum().item()) >= self.cfg.top_k:
                locked = locked | dead_mask

        by_layer: dict[int, torch.Tensor] = {}
        if self.cfg.alloc_policy in ("per_layer", "mid_band"):
            per_l = max(1, self.cfg.top_k // len(self.active_layers))
            rem = self.cfg.top_k - per_l * len(self.active_layers)
            for idx_a, li in enumerate(self.active_layers):
                k_l = per_l + (1 if idx_a < rem else 0)
                sc_l = raw_scores[li].masked_fill(locked[li], -1.0)
                _, cols = torch.topk(sc_l, min(k_l, self.d_ff))
                valid = sc_l[cols] > 0.0
                if valid.any():
                    by_layer[li] = cols[valid]
        elif self.cfg.alloc_policy == "zscore":
            log_s = torch.log(raw_scores.clamp(min=1e-12))
            z = ((log_s - log_s.mean(dim=1, keepdim=True)) / log_s.std(dim=1, keepdim=True).clamp(min=1e-6))
            z = z.masked_fill(locked, -1e9)
            _, flat_idx = torch.topk(z.reshape(-1), self.cfg.top_k)
            tmp: dict[int, list[int]] = {}
            for fi in flat_idx.cpu().tolist():
                li, ci = fi // self.d_ff, fi % self.d_ff
                if not bool(locked[li, ci].item()):
                    tmp.setdefault(li, []).append(ci)
            by_layer = {li: torch.tensor(cols, dtype=torch.long, device=self.device) for li, cols in tmp.items()}
        else:
            sc = raw_scores.masked_fill(locked, -1.0)
            _, flat_idx = torch.topk(sc.reshape(-1), self.cfg.top_k)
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
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        if self.cfg.surprise_gate:
            out = self.model(input_ids=input_ids, use_cache=False)
            loss, cur_nll = compute_surprise_weighted_loss(out.logits, labels, base_nll=base_nll)
            return loss, cur_nll
        out = self.model(input_ids=input_ids, labels=labels, use_cache=False)
        return out.loss, None

    @torch.no_grad()
    def _apply_sparse_step(self, down_params: list[nn.Parameter], by_layer: dict[int, torch.Tensor]) -> dict[str, float]:
        """Clipped Trust-Region Sparse SGD (global or per-layer RMS-scaled)."""
        if not by_layer:
            return {"gnorm": 0.0, "clipped": 0.0}

        if self.cfg.per_layer_norm:
            n_active_l = len(by_layer)
            per_l_budget = self.cfg.step_scale / math.sqrt(max(1, n_active_l))
            tot_norm2 = 0.0
            clipped_any = 0.0
            for li, cols in by_layer.items():
                g = down_params[li].grad[:, cols].float()
                gn = float(g.pow(2).sum().item())
                tot_norm2 += gn
                gn_sqrt = math.sqrt(gn)
                if gn_sqrt <= 1e-12:
                    continue
                l_bud = per_l_budget * self.layer_w_rms[li]
                raw_sc = l_bud / gn_sqrt
                sc = min(self.cfg.max_lr, raw_sc)
                if raw_sc > self.cfg.max_lr:
                    clipped_any = 1.0
                down_params[li].data[:, cols] -= (sc * g).to(down_params[li].dtype)
            if clipped_any > 0.0:
                self.n_clipped_steps += 1
            return {"gnorm": math.sqrt(tot_norm2), "clipped": clipped_any}

        norm2 = sum(
            float(down_params[li].grad[:, cols].float().pow(2).sum().item())
            for li, cols in by_layer.items()
        )
        gnorm = math.sqrt(norm2)
        if gnorm <= 1e-12:
            return {"gnorm": 0.0, "clipped": 1.0}
        raw_sc = self.cfg.step_scale / gnorm
        sc = min(self.cfg.max_lr, raw_sc)
        clipped = 1.0 if raw_sc > self.cfg.max_lr else 0.0
        if clipped > 0.0:
            self.n_clipped_steps += 1
        for li, cols in by_layer.items():
            g = down_params[li].grad[:, cols].float()
            down_params[li].data[:, cols] -= (sc * g).to(down_params[li].dtype)
        return {"gnorm": gnorm, "clipped": clipped}

    def _record_and_lock(self, down_params: list[nn.Parameter], cur_e2: torch.Tensor, by_layer: dict[int, torch.Tensor]) -> None:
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

        for p in self.model.parameters():
            p.requires_grad_(False)
        down_params = [m.weight for m in self.down_mods]
        for p in down_params:
            p.requires_grad_(True)

        # 1. Capture activation energy cur_e2 on this example
        cur_e2 = torch.zeros((self.n_layers, self.d_ff), dtype=torch.float32, device=self.device)
        s0 = min(prompt_start, max(0, input_ids.shape[1] - 1))
        e0 = prompt_end if (self.cfg.token_scope == "prompt" and prompt_end is not None) else None

        hooks = []
        for li, mod in enumerate(self.down_mods):
            def mk(idx: int):
                def fn(_m, inp, _out):
                    sl = inp[0][:, s0:e0, :] if e0 is not None else inp[0][:, s0:, :]
                    if sl.shape[1] == 0:
                        sl = inp[0][:, -1:, :]
                    cur_e2[idx] = sl.detach().float().reshape(-1, self.d_ff).pow(2).mean(dim=0)
                return fn
            hooks.append(mod.register_forward_hook(mk(li)))

        self.model.train()
        for p in down_params:
            p.grad = None
        loss, base_nll = self._forward_loss(input_ids, labels, base_nll=None)
        loss_before = float(loss.item())
        for h in hooks:
            h.remove()
        loss.backward()

        # 2. Claim top_k unlocked slots, snapshot originals for undo, and lock claimed slots
        by_layer = self._select_slots(cur_e2)
        self._record_and_lock(down_params, cur_e2, by_layer)

        # 3. Take Clipped Trust-Region Sparse SGD steps ONLY on claimed columns
        clipped_count = 0
        for st in range(1, self.cfg.steps_per_example + 1):
            if st > 1:
                if float(loss.item()) < self.cfg.stop_loss:
                    break
                for p in down_params:
                    p.grad = None
                loss, _ = self._forward_loss(input_ids, labels, base_nll=base_nll)
                if float(loss.item()) < self.cfg.stop_loss:
                    break
                loss.backward()

            step_info = self._apply_sparse_step(down_params, by_layer)
            clipped_count += int(step_info["clipped"])

        with torch.no_grad():
            loss_after = float(self._forward_loss(input_ids, labels, base_nll=base_nll)[0].item())
        for p in down_params:
            p.grad = None

        return {
            "loss_before": loss_before,
            "loss_after": loss_after,
            "n_claimed": sum(len(c) for c in by_layer.values()),
            "n_clipped": clipped_count,
        }

    def learn_views(
        self,
        views: Sequence[tuple[torch.Tensor, torch.Tensor, int, Optional[int]]],
    ) -> dict[str, float]:
        """
        Multi-view consolidation (SC-WONM):
        Given multiple views `(input_ids, labels, prompt_start, prompt_end)` of the same document/fact,
        averages activation energies to claim ONE shared write-once slot bundle and optimizes all views
        into that single bundle with clipped trust-region sparse SGD.
        """
        if not views:
            return {"loss_before": 0.0, "loss_after": 0.0, "n_claimed": 0, "n_clipped": 0}

        for p in self.model.parameters():
            p.requires_grad_(False)
        down_params = [m.weight for m in self.down_mods]
        for p in down_params:
            p.requires_grad_(True)

        # 1. Capture averaged activation energy across all views (no grad)
        cur_e2_sum = torch.zeros((self.n_layers, self.d_ff), dtype=torch.float32, device=self.device)
        cap_state = {"s0": 0, "e0": None}
        cur_tmp = torch.zeros((self.n_layers, self.d_ff), dtype=torch.float32, device=self.device)

        hooks = []
        for li, mod in enumerate(self.down_mods):
            def mk(idx: int):
                def fn(_m, inp, _out):
                    s0, e0 = cap_state["s0"], cap_state["e0"]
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
            for inp, lbl, p_start, p_end in views:
                inp_d, lbl_d = inp.to(self.device), lbl.to(self.device)
                cap_state["s0"] = min(p_start, max(0, inp_d.shape[1] - 1))
                cap_state["e0"] = p_end if (self.cfg.token_scope == "prompt" and p_end is not None) else None
                loss_v, nll_v = self._forward_loss(inp_d, lbl_d, base_nll=None)
                cur_e2_sum += cur_tmp
                base_nlls.append(nll_v)
                losses_before.append(float(loss_v.item()))
        for h in hooks:
            h.remove()

        cur_e2 = cur_e2_sum / float(len(views))
        by_layer = self._select_slots(cur_e2)
        self._record_and_lock(down_params, cur_e2, by_layer)

        # 2. Optimize all views into the shared slot bundle
        self.model.train()
        clipped_count = 0
        for st in range(1, self.cfg.steps_per_example + 1):
            for p in down_params:
                p.grad = None
            step_losses = []
            for (inp, lbl, _, _), bnll in zip(views, base_nlls):
                inp_d, lbl_d = inp.to(self.device), lbl.to(self.device)
                loss_v, _ = self._forward_loss(inp_d, lbl_d, base_nll=bnll)
                (loss_v / float(len(views))).backward()
                step_losses.append(float(loss_v.item()))
            if st > 1 and (sum(step_losses) / len(step_losses)) < self.cfg.stop_loss:
                break
            step_info = self._apply_sparse_step(down_params, by_layer)
            clipped_count += int(step_info["clipped"])

        losses_after = []
        with torch.no_grad():
            for (inp, lbl, _, _), bnll in zip(views, base_nlls):
                loss_v, _ = self._forward_loss(inp.to(self.device), lbl.to(self.device), base_nll=bnll)
                losses_after.append(float(loss_v.item()))
        for p in down_params:
            p.grad = None

        return {
            "loss_before": sum(losses_before) / len(losses_before),
            "loss_after": sum(losses_after) / len(losses_after),
            "n_claimed": sum(len(c) for c in by_layer.values()),
            "n_clipped": clipped_count,
        }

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
    Zero-Gradient-Buffer Sparse-Delta Folding helper for fused 3D MoE experts modules
    (`gate_up_proj [E, 2*d_ff, d_model]`, `down_proj [E, d_model, d_ff]`).

    Allows exact autograd on k selected (layer, expert, neuron) slots while keeping all
    50-70+ GB of MoE weights frozen (`requires_grad=False`, 0 GB full-model grad buffers).
    """

    def __init__(self, experts_mod: nn.Module):
        self.mod = experts_mod
        self.orig_forward = experts_mod.forward
        self.active_deltas: Optional[dict[int, tuple[torch.Tensor, nn.Parameter]]] = None
        self._installed = False

    def install(self) -> None:
        if self._installed:
            return
        mod = self.mod
        orig = self.orig_forward

        def wrapped(hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor):
            out = orig(hidden_states, top_k_index, top_k_weights)
            if not self.active_deltas:
                return out
            delta_out = torch.zeros_like(out)
            with torch.no_grad():
                emask = F.one_hot(top_k_index, num_classes=mod.num_experts).permute(2, 1, 0)
            for e_i, (cols_t, d_param) in self.active_deltas.items():
                k_pos, tok_idx = torch.where(emask[e_i])
                if tok_idx.numel() == 0:
                    continue
                with torch.no_grad():
                    cs = hidden_states[tok_idx]
                    g_w = mod.gate_up_proj[e_i, cols_t, :]
                    u_w = mod.gate_up_proj[e_i, mod.intermediate_dim + cols_t, :]
                    act_sel = (mod.act_fn(F.linear(cs, g_w)) * F.linear(cs, u_w)) * top_k_weights[tok_idx, k_pos, None]
                contrib = F.linear(act_sel.to(d_param.dtype), d_param).to(delta_out.dtype)
                delta_out = delta_out.index_add(0, tok_idx, contrib)
            return out + delta_out

        mod.forward = wrapped
        self._installed = True

    def uninstall(self) -> None:
        if self._installed:
            self.mod.forward = self.orig_forward
            self._installed = False
            self.active_deltas = None
