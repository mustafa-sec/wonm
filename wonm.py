"""
WONM: Write-Once Native Memory for Zero-Forgetting Continual Learning in Standard LLMs & MoEs.

Drop-in PyTorch wrapper requiring:
  - ZERO custom memory layers (works natively on stock Qwen, Llama, Gemma, Mistral, DeepSeek, Ergo)
  - ZERO extra inference parameters (folds sparse updates directly into existing W_down columns)
  - ZERO data replay (maintains only a lightweight O(N_slots) online energy & usage vector)
  - ZERO full-model gradient buffers for MoEs (via Sparse-Delta Folding)

Author: Mustafa Ahmed (Independent Researcher)
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Iterable, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class WONMConfig:
    """Configuration for Write-Once Native Memory continual updates."""
    top_k: int = 512                  # Neurons claimed per fact/example (0.01% - 0.3% of model)
    step_scale: float = 0.30          # Trust-region Frobenius step norm per update step
    steps_per_example: int = 3        # Max sparse SGD steps per example
    stop_loss: float = 0.05           # Early-stop threshold once example is learned
    c_max: int = 1                    # Write-once lock: max times a slot may be claimed (1 = write-once)
    bg_protect_quantile: float = 0.85 # Hub shield: lock top (1 - q) highest background-energy neurons/layer
    beta_stream: float = 2.0          # Online stream-IDF weight (prevents same-domain template collisions)
    gamma_floor: float = 0.01         # Denominator stability floor relative to per-layer median background energy
    alloc_policy: str = "global"      # 'global' | 'per_layer' | 'zscore' | 'mid_band'
    mid_band_range: tuple[float, float] = (0.25, 0.80)  # Fractional layer depth for 'mid_band'
    token_scope: str = "full"         # 'full' | 'prompt' (use only prompt tokens for key selection)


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
    Write-Once Native Memory controller for any standard dense CausalLM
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

        # Lightweight online memory state (~1.4 MB per 350K slots)
        self.bg_e2 = torch.zeros((self.n_layers, self.d_ff), dtype=torch.float32, device=self.device)
        self.hub_shield = torch.zeros((self.n_layers, self.d_ff), dtype=torch.bool, device=self.device)
        self.med_bg = torch.full((self.n_layers, 1), 1e-4, dtype=torch.float32, device=self.device)
        self.stream_e2_sum = torch.zeros((self.n_layers, self.d_ff), dtype=torch.float32, device=self.device)
        self.usage_count = torch.zeros((self.n_layers, self.d_ff), dtype=torch.int32, device=self.device)
        self.n_seen = 0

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
        self.med_bg = self.bg_e2.median(dim=1, keepdim=True).values.clamp(min=1e-8)
        if self.cfg.bg_protect_quantile < 1.0:
            q_thresh = torch.quantile(self.bg_e2, self.cfg.bg_protect_quantile, dim=1, keepdim=True)
            self.hub_shield = self.bg_e2 > q_thresh
        else:
            self.hub_shield.zero_()

    def _select_slots(self, cur_e2: torch.Tensor) -> dict[int, torch.Tensor]:
        stream_mean = (self.stream_e2_sum / float(self.n_seen)) if self.n_seen > 0 else torch.zeros_like(self.bg_e2)
        base_denom = self.bg_e2 + self.cfg.beta_stream * stream_mean + self.cfg.gamma_floor * self.med_bg
        locked = self.hub_shield | (self.usage_count >= self.cfg.c_max)
        raw_scores = cur_e2 / base_denom

        by_layer: dict[int, torch.Tensor] = {}
        if self.cfg.alloc_policy in ("per_layer", "mid_band"):
            per_l = max(1, self.cfg.top_k // len(self.active_layers))
            rem = self.cfg.top_k - per_l * len(self.active_layers)
            for idx_a, li in enumerate(self.active_layers):
                k_l = per_l + (1 if idx_a < rem else 0)
                sc_l = raw_scores[li].masked_fill(locked[li], -1.0)
                _, cols = torch.topk(sc_l, min(k_l, self.d_ff))
                by_layer[li] = cols
        elif self.cfg.alloc_policy == "zscore":
            log_s = torch.log(raw_scores.clamp(min=1e-12))
            z = ((log_s - log_s.mean(dim=1, keepdim=True)) / log_s.std(dim=1, keepdim=True).clamp(min=1e-6))
            z = z.masked_fill(locked, -1e9)
            _, flat_idx = torch.topk(z.reshape(-1), self.cfg.top_k)
            tmp: dict[int, list[int]] = {}
            for fi in flat_idx.cpu().tolist():
                tmp.setdefault(fi // self.d_ff, []).append(fi % self.d_ff)
            by_layer = {li: torch.tensor(cols, dtype=torch.long, device=self.device) for li, cols in tmp.items()}
        else:
            sc = raw_scores.masked_fill(locked, -1.0)
            _, flat_idx = torch.topk(sc.reshape(-1), self.cfg.top_k)
            tmp = {}
            for fi in flat_idx.cpu().tolist():
                tmp.setdefault(fi // self.d_ff, []).append(fi % self.d_ff)
            by_layer = {li: torch.tensor(cols, dtype=torch.long, device=self.device) for li, cols in tmp.items()}
        return by_layer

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
        loss = self.model(input_ids=input_ids, labels=labels, use_cache=False).loss
        loss_before = float(loss.item())
        for h in hooks:
            h.remove()
        loss.backward()

        # 2. Claim top_k unlocked slots, snapshot originals for undo, and lock claimed slots
        by_layer = self._select_slots(cur_e2)
        self.stream_e2_sum += cur_e2
        self.n_seen += 1
        for li, cols in by_layer.items():
            self.usage_count[li, cols] += 1
            w = down_params[li].data
            for c in cols.cpu().tolist():
                if (li, c) not in self._undo_ledger:
                    self._undo_ledger[(li, c)] = w[:, c].detach().cpu().clone()

        # 3. Take Trust-Region Frobenius-Normalized Sparse SGD steps ONLY on claimed columns
        for st in range(1, self.cfg.steps_per_example + 1):
            if st > 1:
                if float(loss.item()) < self.cfg.stop_loss:
                    break
                for p in down_params:
                    p.grad = None
                loss = self.model(input_ids=input_ids, labels=labels, use_cache=False).loss
                if float(loss.item()) < self.cfg.stop_loss:
                    break
                loss.backward()

            with torch.no_grad():
                norm2 = sum(
                    float(down_params[li].grad[:, cols].float().pow(2).sum().item())
                    for li, cols in by_layer.items()
                )
                if norm2 > 1e-18:
                    sc = self.cfg.step_scale / math.sqrt(norm2)
                    for li, cols in by_layer.items():
                        down_params[li].data[:, cols] -= (
                            sc * down_params[li].grad[:, cols].float()
                        ).to(down_params[li].dtype)

        with torch.no_grad():
            loss_after = float(self.model(input_ids=input_ids, labels=labels, use_cache=False).loss.item())
        for p in down_params:
            p.grad = None

        return {"loss_before": loss_before, "loss_after": loss_after, "n_claimed": sum(len(c) for c in by_layer.values())}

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
