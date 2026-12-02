"""
Comprehensive CPU pytest suite for Write-Once Native Memory (WONM v2).

Exercises `wonm.py` directly on CPU (zero GPU required):
  1. DenseWONM:
     - Allocation policies: global, per_layer, mid_band, zscore
     - Regression: top_k < len(active_layers), top_k > total_slots, dead-slot filtering in zscore
     - Causal prompt vs full token routing scope invariance
     - Write-once locking (c_max=1), soft rollover (soft_alpha > 0), hub-shield isolation
     - Clipped trust-region under tiny, zero, and NaN/Inf gradients (per_layer_norm True & False)
     - Regression: model.training mode preservation (eval & train) via try/finally
     - Regression: all-(-100) masked labels NaN early-return BEFORE locking any slot
     - SG-WONM surprise-weighted loss & SC-WONM learn_views (is_raw selective gating, per_view_steps)
     - Delta checkpoint save_deltas / load_deltas roundtrip exact output parity & bitwise undo
     - Regression: BF16 high W_down RMS (0.12) w_scale & FP32 sparse-delta no-underflow + bitwise undo
  2. SparseDeltaMoEWrapper & MoEWONM:
     - nonzero_layer_median & nonzero_moe_median sparse-floor invariants (>95% zeros & all-zero layer)
     - Regression (P0-2): 2-layer MoE step-2 (non-zero delta) exact multi-layer grad diff < 1e-6
     - Layout auto-detection for BOTH out_in ([E, d_model, d_ff]) and in_out ([E, d_ff, d_model])
     - 2D [N, H] and 3D [B, T, H] hidden_states + kwarg/swapped-arg forward dispatch
     - End-to-end MoEWONM calibrate -> learn -> save_deltas/load_deltas parity -> exact bitwise undo
"""
from __future__ import annotations

import math
import sys
import types
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from wonm import (  # noqa: E402
    DenseWONM,
    MoEWONM,
    SparseDeltaMoEWrapper,
    WONMConfig,
    compute_surprise_weighted_loss,
    inspect_expert_layout,
    nonzero_layer_median,
    nonzero_moe_median,
)


# ---------------------------------------------------------------------------
# Synthetic Dense & Fused-3D MoE Models (CPU-fast, Deterministic)
# ---------------------------------------------------------------------------
class TinySwiGLUMLP(nn.Module):
    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.gate_proj = nn.Linear(d_model, d_ff, bias=False)
        self.up_proj = nn.Linear(d_model, d_ff, bias=False)
        self.down_proj = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class TinyDecoderLayer(nn.Module):
    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.norm = nn.RMSNorm(d_model)
        self.mlp = TinySwiGLUMLP(d_model, d_ff)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.mlp(self.norm(x))


class TinyCausalLM(nn.Module):
    def __init__(self, vocab: int = 128, d_model: int = 32, d_ff: int = 64, n_layers: int = 8):
        super().__init__()
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(vocab, d_model)
        self.model.layers = nn.ModuleList([TinyDecoderLayer(d_model, d_ff) for _ in range(n_layers)])
        self.lm_head = nn.Linear(d_model, vocab, bias=False)

    def forward(self, input_ids: torch.Tensor, labels: torch.Tensor | None = None, use_cache: bool = False):
        h = self.model.embed_tokens(input_ids)
        for layer in self.model.layers:
            h = layer(h)
        logits = self.lm_head(h)
        loss = None
        if labels is not None:
            loss = F.cross_entropy(
                logits[:, :-1, :].reshape(-1, logits.shape[-1]),
                labels[:, 1:].reshape(-1),
                ignore_index=-100,
            )
        return types.SimpleNamespace(logits=logits, loss=loss)


class TinyFused3DMoEExperts(nn.Module):
    """Fused 3D MoE experts supporting both `out_in` and `in_out` tensor layouts."""

    def __init__(
        self,
        num_experts: int = 6,
        hidden_dim: int = 16,
        intermediate_dim: int = 24,
        layout: str = "out_in",
    ):
        super().__init__()
        assert layout in ("out_in", "in_out")
        self.num_experts = num_experts
        self.hidden_dim = hidden_dim
        self.intermediate_dim = intermediate_dim
        self.layout = layout
        self.act_fn = F.silu
        if layout == "out_in":
            self.gate_up_proj = nn.Parameter(torch.randn(num_experts, 2 * intermediate_dim, hidden_dim) * 0.15)
            self.down_proj = nn.Parameter(torch.randn(num_experts, hidden_dim, intermediate_dim) * 0.15)
        else:
            self.gate_up_proj = nn.Parameter(torch.randn(num_experts, hidden_dim, 2 * intermediate_dim) * 0.15)
            self.down_proj = nn.Parameter(torch.randn(num_experts, intermediate_dim, hidden_dim) * 0.15)

    def forward(self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor):
        orig_shape = hidden_states.shape
        hs_2d = hidden_states.reshape(-1, self.hidden_dim)
        tki_2d = top_k_index.reshape(-1, top_k_index.shape[-1])
        tkw_2d = top_k_weights.reshape(-1, top_k_weights.shape[-1])
        out = torch.zeros_like(hs_2d)
        emask = F.one_hot(tki_2d.long(), num_classes=self.num_experts).permute(2, 1, 0)
        for e_i in range(self.num_experts):
            k_pos, tok_idx = torch.where(emask[e_i])
            if tok_idx.numel() == 0:
                continue
            cs = hs_2d[tok_idx]
            if self.layout == "out_in":
                gate, up = F.linear(cs, self.gate_up_proj[e_i]).chunk(2, dim=-1)
                act = (self.act_fn(gate) * up) * tkw_2d[tok_idx, k_pos, None]
                contrib = F.linear(act, self.down_proj[e_i])
            else:
                gate, up = (cs @ self.gate_up_proj[e_i]).chunk(2, dim=-1)
                act = (self.act_fn(gate) * up) * tkw_2d[tok_idx, k_pos, None]
                contrib = act @ self.down_proj[e_i]
            out = out.index_add(0, tok_idx, contrib)
        return out.reshape(orig_shape)


class TinySwappedSigMoEExperts(TinyFused3DMoEExperts):
    """Variant with swapped argument order `(hidden_states, routing_weights, router_indices)`."""

    def forward(self, hidden_states: torch.Tensor, routing_weights: torch.Tensor, router_indices: torch.Tensor):
        return super().forward(hidden_states, router_indices, routing_weights)


class TinyMoEDecoderLayer(nn.Module):
    def __init__(self, d_model: int, d_ff: int, num_experts: int, top_k: int, layout: str):
        super().__init__()
        self.norm = nn.RMSNorm(d_model)
        self.top_k = top_k
        self.mlp = nn.Module()
        self.mlp.gate = nn.Linear(d_model, num_experts, bias=False)
        self.mlp.experts = TinyFused3DMoEExperts(
            num_experts=num_experts,
            hidden_dim=d_model,
            intermediate_dim=d_ff,
            layout=layout,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        router_logits = self.mlp.gate(h)
        probs = F.softmax(router_logits, dim=-1)
        tkw, tki = torch.topk(probs, self.top_k, dim=-1)
        tkw = tkw / tkw.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        return x + self.mlp.experts(h, tki, tkw)


class TinyMoECausalLM(nn.Module):
    def __init__(
        self,
        vocab: int = 96,
        d_model: int = 24,
        d_ff: int = 24,
        n_layers: int = 3,
        num_experts: int = 6,
        top_k_experts: int = 2,
        layout: str = "out_in",
    ):
        super().__init__()
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(vocab, d_model)
        self.model.layers = nn.ModuleList(
            [TinyMoEDecoderLayer(d_model, d_ff, num_experts, top_k_experts, layout) for _ in range(n_layers)]
        )
        self.lm_head = nn.Linear(d_model, vocab, bias=False)

    def forward(self, input_ids: torch.Tensor, labels: torch.Tensor | None = None, use_cache: bool = False):
        h = self.model.embed_tokens(input_ids)
        for layer in self.model.layers:
            h = layer(h)
        logits = self.lm_head(h)
        loss = None
        if labels is not None:
            loss = F.cross_entropy(
                logits[:, :-1, :].reshape(-1, logits.shape[-1]),
                labels[:, 1:].reshape(-1),
                ignore_index=-100,
            )
        return types.SimpleNamespace(logits=logits, loss=loss)


# ---------------------------------------------------------------------------
# 1. DenseWONM Core & Regression Tests
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("policy", ["global", "per_layer", "mid_band", "zscore"])
def test_dense_allocation_policies(policy: str):
    torch.manual_seed(101)
    model = TinyCausalLM(vocab=128, d_model=32, d_ff=64, n_layers=8)
    cfg = WONMConfig(
        top_k=16,
        step_scale=0.30,
        max_lr=0.75,
        per_layer_norm=True,
        alloc_policy=policy,
        mid_band_range=(0.25, 0.75),
        bg_protect_quantile=0.80,
    )
    ctrl = DenseWONM(model, cfg)
    ctrl.calibrate_background([torch.randint(0, 128, (2, 16)) for _ in range(3)])

    inp = torch.randint(0, 128, (1, 14))
    lbl = inp.clone()
    lbl[:, :7] = -100
    info = ctrl.learn_example(inp, lbl, prompt_start=1, prompt_end=7)

    assert info["n_claimed"] == 16
    assert info["loss_after"] < info["loss_before"]

    counts = ctrl.usage_count.sum(dim=1).tolist()
    assert sum(counts) == 16
    if policy == "per_layer":
        assert counts == [2] * 8
    elif policy == "mid_band":
        assert counts[:2] == [0, 0] and counts[6:] == [0, 0]
        assert counts[2:6] == [4, 4, 4, 4]


def test_dense_top_k_less_than_active_layers_and_large_top_k_guards():
    """Regression: top_k < len(active_layers) never exceeds top_k; top_k > total_slots never crashes."""
    torch.manual_seed(102)
    model = TinyCausalLM(vocab=64, d_model=16, d_ff=16, n_layers=8)
    ctrl = DenseWONM(model, WONMConfig(top_k=4, alloc_policy="per_layer", bg_protect_quantile=0.80))
    ctrl.calibrate_background([torch.randint(0, 64, (2, 12)) for _ in range(3)])
    inp = torch.randint(0, 64, (1, 12))
    lbl = inp.clone()
    lbl[:, :6] = -100
    info = ctrl.learn_example(inp, lbl)
    assert info["n_claimed"] == 4
    assert int((ctrl.usage_count > 0).sum().item()) == 4

    # top_k exceeding total slots (8 * 16 = 128) must clamp cleanly without RuntimeError
    model2 = TinyCausalLM(vocab=64, d_model=16, d_ff=16, n_layers=4)
    ctrl2 = DenseWONM(model2, WONMConfig(top_k=9999, alloc_policy="global", bg_protect_quantile=0.80))
    ctrl2.calibrate_background([torch.randint(0, 64, (2, 12)) for _ in range(2)])
    info2 = ctrl2.learn_example(inp, lbl)
    assert 0 < info2["n_claimed"] <= 4 * 16

    # zscore must never claim dead (cur_e2 == 0) slots
    ctrl3 = DenseWONM(model2, WONMConfig(top_k=10, alloc_policy="zscore", bg_protect_quantile=0.80))
    cur_e2 = torch.zeros((4, 16))
    cur_e2[0, :3] = torch.tensor([1.0, 2.0, 3.0])
    sel = ctrl3._select_slots(cur_e2)
    assert sum(len(c) for c in sel.values()) == 3


def test_dense_was_training_preserved_and_all_masked_nan_no_lock_guard():
    """Regressions: model.training mode restored cleanly; all-(-100) NaN loss never locks slots."""
    torch.manual_seed(103)
    model = TinyCausalLM(vocab=64, d_model=16, d_ff=32, n_layers=4)
    orig_state = {k: v.clone() for k, v in model.state_dict().items()}
    ctrl = DenseWONM(model, WONMConfig(top_k=8, alloc_policy="per_layer"))

    # Start in eval() mode -> must remain eval() after calibrate, learn_example, learn_views
    model.eval()
    ctrl.calibrate_background([torch.randint(0, 64, (2, 12)) for _ in range(2)])
    assert model.training is False

    # All-masked (-100) labels -> NaN loss -> early return BEFORE locking any slots!
    inp = torch.randint(0, 64, (1, 10))
    all_masked = torch.full_like(inp, -100)
    nan_info = ctrl.learn_example(inp, all_masked)
    assert not math.isfinite(nan_info["loss_before"])
    assert nan_info["n_claimed"] == 0
    assert ctrl.n_seen == 0
    assert int(ctrl.usage_count.sum().item()) == 0
    assert len(ctrl._undo_ledger) == 0
    assert model.training is False
    for name, param in model.state_dict().items():
        assert torch.equal(param, orig_state[name])

    # Normal example in eval() mode leaves model in eval() mode
    lbl = inp.clone()
    lbl[:, :5] = -100
    ok_info = ctrl.learn_example(inp, lbl)
    assert ok_info["n_claimed"] == 8
    assert model.training is False

    # Normal example in train() mode leaves model in train() mode
    model.train()
    ctrl.learn_example(inp, lbl)
    assert model.training is True

    # learn_views in eval() mode leaves model in eval() mode
    model.eval()
    ctrl.learn_views([(inp, lbl, 0, 5, False)])
    assert model.training is False


def test_dense_prompt_vs_full_routing_scope():
    """Causal invariance: same prompt + different answer -> identical energy under prompt scope, distinct under full."""
    torch.manual_seed(202)
    base_model = TinyCausalLM(vocab=64, d_model=16, d_ff=32, n_layers=4)
    bg_batches = [torch.randint(0, 64, (2, 12)) for _ in range(3)]

    inp_a = torch.tensor([[1, 2, 3, 4, 5, 6, 10, 11, 12, 13]], dtype=torch.long)
    inp_b = torch.tensor([[1, 2, 3, 4, 5, 6, 50, 51, 52, 53]], dtype=torch.long)
    lbl_a = inp_a.clone()
    lbl_b = inp_b.clone()
    lbl_a[:, :6] = -100
    lbl_b[:, :6] = -100

    def run_once(inp: torch.Tensor, lbl: torch.Tensor, scope: str):
        m = TinyCausalLM(vocab=64, d_model=16, d_ff=32, n_layers=4)
        m.load_state_dict(base_model.state_dict())
        ctrl = DenseWONM(m, WONMConfig(top_k=8, alloc_policy="global", token_scope=scope))
        ctrl.calibrate_background(bg_batches)
        ctrl.learn_example(inp, lbl, prompt_start=0, prompt_end=6)
        return ctrl.stream_e2_sum.clone(), ctrl.usage_count.clone()

    e_pa, u_pa = run_once(inp_a, lbl_a, "prompt")
    e_pb, u_pb = run_once(inp_b, lbl_b, "prompt")
    e_fa, _ = run_once(inp_a, lbl_a, "full")
    e_fb, _ = run_once(inp_b, lbl_b, "full")

    assert torch.allclose(e_pa, e_pb, atol=1e-6)
    assert torch.equal(u_pa, u_pb)
    assert not torch.allclose(e_fa, e_fb, atol=1e-4)
    assert not torch.allclose(e_fa, e_pa, atol=1e-4)


def test_dense_write_once_capacity_hub_shield_and_exact_bitwise_undo():
    torch.manual_seed(303)
    model = TinyCausalLM(vocab=128, d_model=32, d_ff=64, n_layers=6)
    orig_state = {k: v.clone() for k, v in model.state_dict().items()}

    cfg = WONMConfig(
        top_k=12,
        step_scale=0.30,
        max_lr=0.75,
        per_layer_norm=True,
        steps_per_example=3,
        c_max=1,
        bg_protect_quantile=0.80,
        alloc_policy="per_layer",
    )
    ctrl = DenseWONM(model, cfg)
    ctrl.calibrate_background([torch.randint(0, 128, (2, 16)) for _ in range(4)])
    assert int(ctrl.hub_shield.sum().item()) > 0

    for _ in range(6):
        inp = torch.randint(0, 128, (1, 14))
        lbl = inp.clone()
        lbl[:, :8] = -100
        info = ctrl.learn_example(inp, lbl, prompt_start=1, prompt_end=8)
        assert info["n_claimed"] == 12
        assert info["loss_after"] < info["loss_before"]

    assert int(ctrl.usage_count.max().item()) == 1
    assert int((ctrl.usage_count > 0).sum().item()) == 72
    assert ctrl.n_seen == 6
    assert int((ctrl.hub_shield & (ctrl.usage_count > 0)).sum().item()) == 0

    for name, param in model.state_dict().items():
        if "down_proj.weight" not in name:
            assert torch.equal(param, orig_state[name])
    for li, mod in enumerate(ctrl.down_mods):
        orig_w = orig_state[f"model.layers.{li}.mlp.down_proj.weight"]
        changed_cols = (mod.weight.data != orig_w).any(dim=0)
        claimed_cols = ctrl.usage_count[li] > 0
        assert int((changed_cols & ~claimed_cols).sum().item()) == 0

    n_restored = ctrl.restore_original_weights()
    assert n_restored == 72
    assert ctrl.n_seen == 0
    assert int(ctrl.usage_count.sum().item()) == 0
    for name, param in model.state_dict().items():
        assert torch.equal(param, orig_state[name])


def test_dense_soft_decay_capacity_rollover():
    torch.manual_seed(404)
    model = TinyCausalLM(vocab=64, d_model=16, d_ff=16, n_layers=4)
    cfg = WONMConfig(
        top_k=8,
        step_scale=0.30,
        max_lr=0.75,
        c_max=4,
        soft_alpha=10.0,
        min_act_rel=0.02,
        bg_protect_quantile=0.80,
        alloc_policy="per_layer",
    )
    ctrl = DenseWONM(model, cfg)
    ctrl.calibrate_background([torch.randint(0, 64, (2, 12)) for _ in range(3)])

    for _ in range(10):
        inp = torch.randint(0, 64, (1, 10))
        lbl = inp.clone()
        lbl[:, :5] = -100
        info = ctrl.learn_example(inp, lbl)
        assert info["n_claimed"] > 0
        assert math.isfinite(info["loss_after"])

    assert 2 <= int(ctrl.usage_count.max().item()) <= 4
    assert int((ctrl.hub_shield & (ctrl.usage_count > 0)).sum().item()) == 0


@pytest.mark.parametrize("scale_by_weight_rms", [True, False])
@pytest.mark.parametrize("per_layer_norm", [True, False])
@pytest.mark.parametrize("grad_mag", [1e-5, 1e-10, 0.0, float("nan"), float("inf")])
def test_dense_clipped_trust_region_under_tiny_zero_and_nonfinite_gradients(
    scale_by_weight_rms: bool, per_layer_norm: bool, grad_mag: float
):
    torch.manual_seed(505)
    model = TinyCausalLM(vocab=64, d_model=16, d_ff=32, n_layers=4)
    max_lr = 0.50
    ctrl = DenseWONM(
        model,
        WONMConfig(
            top_k=8,
            step_scale=0.40,
            max_lr=max_lr,
            per_layer_norm=per_layer_norm,
            scale_by_weight_rms=scale_by_weight_rms,
        ),
    )
    eff_max_lr = max_lr * ctrl.w_scale
    if not scale_by_weight_rms:
        assert ctrl.w_scale == 1.0
    down_params = [m.weight for m in ctrl.down_mods]
    before = [p.data.clone() for p in down_params]

    by_layer = {li: torch.tensor([0, 1], dtype=torch.long) for li in range(4)}
    for p in down_params:
        p.grad = torch.zeros_like(p)
        p.grad[:, [0, 1]] = grad_mag

    info = ctrl._apply_sparse_step(down_params, by_layer)
    assert math.isfinite(info["gnorm"])

    for li, p in enumerate(down_params):
        assert torch.isfinite(p.data).all(), "NaN or Inf poisoned W_down"
        delta = (p.data[:, [0, 1]] - before[li][:, [0, 1]]).abs().max().item()
        if not math.isfinite(grad_mag) or grad_mag == 0.0:
            assert delta == 0.0
        else:
            assert delta <= eff_max_lr * grad_mag + 1e-7
            assert info["clipped"] == 1.0
            assert ctrl.n_clipped_steps == 1


@pytest.mark.parametrize("per_view_steps", [True, False])
def test_dense_surprise_gate_and_multiview_sc_wonm(per_view_steps: bool):
    torch.manual_seed(606)
    logits = torch.zeros((1, 7, 32), requires_grad=True)
    with torch.no_grad():
        logits[0, 0, 1] = 8.0
        logits[0, 1, 2] = 8.0
        logits[0, 2, 3] = 8.0
        logits[0, 3, 4] = 8.0
        logits[0, 4, 5] = -3.0
        logits[0, 5, 6] = -3.0
    labels = torch.tensor([[0, 1, 2, 3, 4, 5, 6]])
    loss_sg, _ = compute_surprise_weighted_loss(logits, labels)
    loss_sg.backward()
    assert float(logits.grad[0, 4].abs().sum().item()) > 10.0 * float(logits.grad[0, 0].abs().sum().item())

    model = TinyCausalLM(vocab=64, d_model=16, d_ff=32, n_layers=4)
    orig_state = {k: v.clone() for k, v in model.state_dict().items()}
    ctrl = DenseWONM(
        model,
        WONMConfig(top_k=12, step_scale=0.35, max_lr=0.80, alloc_policy="per_layer", surprise_gate=True),
    )
    ctrl.calibrate_background([torch.randint(0, 64, (2, 12)) for _ in range(3)])

    # Mix 1 raw view (is_raw=True) + 2 QA views (is_raw=False) inside one shared bundle
    raw_inp = torch.randint(0, 64, (1, 14))
    raw_lbl = raw_inp.clone()
    raw_lbl[:, :2] = -100
    qa_views = []
    for _ in range(2):
        v_inp = torch.randint(0, 64, (1, 12))
        v_lbl = v_inp.clone()
        v_lbl[:, :6] = -100
        qa_views.append((v_inp, v_lbl, 1, 6, False))

    info_sc = ctrl.learn_views([(raw_inp, raw_lbl, 0, None, True)] + qa_views, per_view_steps=per_view_steps)
    assert info_sc["n_claimed"] == 12
    assert info_sc["loss_after"] < info_sc["loss_before"]
    assert int((ctrl.usage_count > 0).sum().item()) == 12
    assert int(ctrl.usage_count.max().item()) == 1

    assert ctrl.restore_original_weights() == 12
    for name, param in model.state_dict().items():
        assert torch.equal(param, orig_state[name])


def test_dense_save_and_load_deltas_exact_parity(tmp_path: Path):
    """Verify DenseWONM save_deltas/load_deltas roundtrip produces identical logits and supports rollback."""
    torch.manual_seed(650)
    m_src = TinyCausalLM(vocab=64, d_model=16, d_ff=32, n_layers=4)
    m_dst = TinyCausalLM(vocab=64, d_model=16, d_ff=32, n_layers=4)
    m_dst.load_state_dict(m_src.state_dict())
    base_state = {k: v.clone() for k, v in m_src.state_dict().items()}

    cfg = WONMConfig(top_k=8, step_scale=0.35, alloc_policy="per_layer")
    c_src = DenseWONM(m_src, cfg)
    c_src.calibrate_background([torch.randint(0, 64, (2, 12)) for _ in range(3)])

    for _ in range(3):
        inp = torch.randint(0, 64, (1, 12))
        lbl = inp.clone()
        lbl[:, :6] = -100
        c_src.learn_example(inp, lbl)

    ckpt_path = tmp_path / "dense_deltas.pt"
    c_src.save_deltas(ckpt_path)

    c_dst = DenseWONM(m_dst, cfg)
    n_applied = c_dst.load_deltas(ckpt_path)
    assert n_applied == 24
    assert c_dst.n_seen == 3
    assert torch.equal(c_dst.usage_count, c_src.usage_count)
    assert torch.allclose(c_dst.stream_e2_sum, c_src.stream_e2_sum, atol=1e-6)

    probe = torch.randint(0, 64, (2, 10))
    m_src.eval()
    m_dst.eval()
    with torch.no_grad():
        logits_src = m_src(probe).logits
        logits_dst = m_dst(probe).logits
    assert torch.allclose(logits_src, logits_dst, atol=1e-6)

    # Bitwise rollback on destination model recovers exact base weights
    assert c_dst.restore_original_weights() == 24
    for name, param in m_dst.state_dict().items():
        assert torch.equal(param, base_state[name])


def test_dense_bf16_high_rms_no_underflow_and_bitwise_undo():
    """
    Regression: Synthetic BF16 model with high W_down RMS (~0.12, ~4.8x canonical 0.025)
    makes real nonzero progress under DenseWONM (both w_scale and FP32 sparse-delta
    accumulation eliminate BF16 sub-ULP underflow) and restores bitwise exact (0.0e+00).
    """
    torch.manual_seed(675)
    model = TinyCausalLM(vocab=64, d_model=32, d_ff=64, n_layers=4)
    target_rms = 0.12
    with torch.no_grad():
        for layer in model.model.layers:
            w = layer.mlp.down_proj.weight
            cur_rms = float(w.float().pow(2).mean().sqrt().item())
            w.mul_(target_rms / max(cur_rms, 1e-8))
    model = model.to(torch.bfloat16)
    orig_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    cfg = WONMConfig(
        top_k=16,
        step_scale=0.30,
        max_lr=0.75,
        per_layer_norm=True,
        steps_per_example=4,
        c_max=1,
        bg_protect_quantile=0.80,
        alloc_policy="per_layer",
        scale_by_weight_rms=True,
        ref_weight_rms=0.025,
    )
    ctrl = DenseWONM(model, cfg)
    assert abs(ctrl.mean_w_rms - target_rms) < 0.005
    assert abs(ctrl.w_scale - (target_rms / 0.025)) < 0.25

    # Direct FP32 sparse-delta sub-ULP check: at |w| ~= 0.15 (mid-binade [0.125, 0.25)),
    # 1 BF16 ULP is 2^-10 ~= 9.77e-4. Four tiny steps of 3.5e-4 each (< 0.5 ULP) round to
    # zero in naive BF16, but accumulate to 1.4e-3 (> 1 ULP) inside orig_fp32 + delta_fp32.
    m_sub = TinyCausalLM(vocab=32, d_model=16, d_ff=16, n_layers=1)
    with torch.no_grad():
        m_sub.model.layers[0].mlp.down_proj.weight.fill_(0.15)
    m_sub = m_sub.to(torch.bfloat16)
    c_sub = DenseWONM(
        m_sub,
        WONMConfig(top_k=1, step_scale=1.0, max_lr=1.0, per_layer_norm=True, scale_by_weight_rms=False),
    )
    sub_params = [m_sub.model.layers[0].mlp.down_proj.weight]
    sub_by_layer = {0: torch.tensor([0], dtype=torch.long)}
    sub_orig = {0: sub_params[0].data[:, [0]].detach().float().clone()}
    sub_delta = {0: torch.zeros_like(sub_orig[0])}
    w0_val = float(sub_orig[0][0, 0].item())
    # Single sub-ULP naive BF16 subtraction rounds back to w0_val unchanged
    naive_bf16 = sub_params[0].data[:, [0]].clone()
    for _ in range(4):
        naive_bf16 = (naive_bf16.float() - 3.5e-4).to(torch.bfloat16)
    assert torch.equal(naive_bf16, sub_params[0].data[:, [0]])
    # Four identical sub-ULP steps via FP32 sparse-delta buffer accumulate across steps cleanly
    for _ in range(4):
        sub_params[0].grad = torch.zeros_like(sub_params[0])
        sub_params[0].grad[:, 0] = 3.5e-4
        c_sub._apply_sparse_step(sub_params, sub_by_layer, orig_fp32=sub_orig, delta_fp32=sub_delta)
    accum_diff = float((sub_params[0].data[:, 0].float() - w0_val).abs().max().item())
    assert accum_diff >= 9.0e-4, f"Expected FP32 sparse-delta accumulation across BF16 ULP, got {accum_diff}"

    # End-to-end learn_example and learn_views on high-RMS BF16 model
    ctrl.calibrate_background([torch.randint(0, 64, (2, 12)) for _ in range(3)])

    inp = torch.randint(0, 64, (1, 12))
    lbl = inp.clone()
    lbl[:, :6] = -100
    info = ctrl.learn_example(inp, lbl, prompt_start=1, prompt_end=6)
    assert info["n_claimed"] == 16
    assert info["loss_after"] < info["loss_before"], (
        f"Expected BF16 high-RMS loss drop, got {info['loss_before']:.4f} -> {info['loss_after']:.4f}"
    )

    max_claimed_delta = 0.0
    for li, mod in enumerate(ctrl.down_mods):
        orig_w = orig_state[f"model.layers.{li}.mlp.down_proj.weight"]
        claimed = ctrl.usage_count[li] > 0
        assert int(((mod.weight.data != orig_w).any(dim=0) & ~claimed).sum().item()) == 0
        max_claimed_delta = max(
            max_claimed_delta,
            float((mod.weight.data[:, claimed].float() - orig_w[:, claimed].float()).abs().max().item()),
        )
    assert max_claimed_delta > 1e-3, f"Expected real BF16 weight update (>1e-3), got {max_claimed_delta}"

    # Multi-view BF16 update also converges with zero underflow
    v1 = torch.randint(0, 64, (1, 12))
    l1 = v1.clone()
    l1[:, :6] = -100
    v2 = torch.randint(0, 64, (1, 12))
    l2 = v2.clone()
    l2[:, :6] = -100
    info_v = ctrl.learn_views([(v1, l1, 1, 6, False), (v2, l2, 1, 6, False)], per_view_steps=True)
    assert info_v["n_claimed"] == 16
    assert info_v["loss_after"] < info_v["loss_before"]

    # Non-down_proj weights remain bit-for-bit untouched
    for name, param in model.state_dict().items():
        if "down_proj.weight" not in name:
            assert torch.equal(param, orig_state[name])

    # Exact bitwise undo restores EVERY BF16 parameter with max|dW| == 0.0
    n_restored = ctrl.restore_original_weights()
    assert n_restored == 32
    for name, param in model.state_dict().items():
        assert torch.equal(param, orig_state[name]), f"Bitwise undo mismatch on {name}"
        assert float((param.float() - orig_state[name].float()).abs().max().item()) == 0.0


# ---------------------------------------------------------------------------
# 2. Sparse Median, SparseDeltaMoEWrapper & MoEWONM Tests
# ---------------------------------------------------------------------------
def test_nonzero_median_sparse_floor_dense_and_moe():
    sparse_3d = torch.zeros((4, 8, 32), dtype=torch.float32)
    sparse_3d[0, 0, :3] = torch.tensor([0.2, 0.5, 0.9])
    sparse_3d[1, 3, :2] = torch.tensor([1e-12, 1e-11])
    sparse_3d[2, 7, 5] = 1.5

    med_lib = nonzero_layer_median(sparse_3d)
    med_moe = nonzero_moe_median(sparse_3d)
    assert med_lib.shape == (4, 1, 1)
    assert torch.allclose(med_lib, med_moe, atol=1e-12)
    assert abs(float(med_lib[0].item()) - 0.5) < 1e-6
    assert abs(float(med_lib[1].item()) - 1e-8) < 1e-12
    assert abs(float(med_lib[2].item()) - 1.5) < 1e-6
    assert abs(float(med_lib[3].item()) - 1e-6) < 1e-12
    assert float(sparse_3d.reshape(4, -1).median(dim=1).values.max().item()) == 0.0


@pytest.mark.parametrize("layout", ["out_in", "in_out"])
def test_sparse_delta_moe_wrapper_2layer_step2_exact_gradients(layout: str):
    """
    Regression (P0-2 & P0-3): Verify SparseDeltaMoEWrapper achieves <1e-6 exact gradient
    equivalence on a 2-layer MoE at step 2 (non-zero deltas) in BOTH out_in and in_out
    layouts with 3D [B, T, H] hidden_states!
    """
    torch.manual_seed(707)
    E, H, D = 4, 16, 24
    B, T, K = 2, 4, 2

    l0_ref, l1_ref = TinyFused3DMoEExperts(E, H, D, layout), TinyFused3DMoEExperts(E, H, D, layout)
    l0_fld, l1_fld = TinyFused3DMoEExperts(E, H, D, layout), TinyFused3DMoEExperts(E, H, D, layout)
    l0_fld.load_state_dict(l0_ref.state_dict())
    l1_fld.load_state_dict(l1_ref.state_dict())
    for p in list(l0_fld.parameters()) + list(l1_fld.parameters()):
        p.requires_grad_(False)

    w0, w1 = SparseDeltaMoEWrapper(l0_fld), SparseDeltaMoEWrapper(l1_fld)
    w0.install()
    w1.install()

    hs = torch.randn(B, T, H)
    tki0 = torch.randint(0, E, (B, T, K))
    tkw0 = F.softmax(torch.randn(B, T, K), dim=-1)
    tki1 = torch.randint(0, E, (B, T, K))
    tkw1 = F.softmax(torch.randn(B, T, K), dim=-1)
    tgt = torch.randn(B, T, H)

    e0, cols0 = int(tki0[0, 0, 0].item()), torch.tensor([0, 1, 2, 3], dtype=torch.long)
    e1, cols1 = int(tki1[0, 0, 0].item()), torch.tensor([4, 5, 6, 7], dtype=torch.long)

    # Non-zero deltas (step 2 condition that previously caused 75% L0 grad error!)
    init_d0 = torch.randn(H, 4) * 0.4
    init_d1 = torch.randn(H, 4) * 0.4
    with torch.no_grad():
        if layout == "out_in":
            l0_ref.down_proj.data[e0, :, cols0] += init_d0
            l1_ref.down_proj.data[e1, :, cols1] += init_d1
        else:
            l0_ref.down_proj.data[e0, cols0, :] += init_d0.T
            l1_ref.down_proj.data[e1, cols1, :] += init_d1.T

    d0, d1 = nn.Parameter(init_d0.clone()), nn.Parameter(init_d1.clone())
    w0.active_deltas = {e0: (cols0, d0)}
    w1.active_deltas = {e1: (cols1, d1)}

    y_ref = l1_ref(hs + l0_ref(hs, tki0, tkw0), tki1, tkw1)
    F.mse_loss(y_ref, tgt).backward()

    y_fld = l1_fld(hs + l0_fld(hs, tki0, tkw0), tki1, tkw1)
    assert torch.allclose(y_ref, y_fld, atol=1e-5)
    F.mse_loss(y_fld, tgt).backward()

    for p in list(l0_fld.parameters()) + list(l1_fld.parameters()):
        assert p.grad is None

    g0_ref = l0_ref.down_proj.grad[e0, :, cols0] if layout == "out_in" else l0_ref.down_proj.grad[e0, cols0, :].T
    g1_ref = l1_ref.down_proj.grad[e1, :, cols1] if layout == "out_in" else l1_ref.down_proj.grad[e1, cols1, :].T
    assert float((g0_ref - d0.grad).abs().max().item()) < 1e-6
    assert float((g1_ref - d1.grad).abs().max().item()) < 1e-6

    w0.uninstall()
    w1.uninstall()


def test_sparse_delta_moe_wrapper_kwarg_and_swapped_signature():
    """Verify kwarg-safe and swapped-argument-order dispatch in SparseDeltaMoEWrapper."""
    torch.manual_seed(710)
    E, H, D, T, K = 4, 16, 20, 6, 2
    m_ref = TinySwappedSigMoEExperts(E, H, D, layout="in_out")
    m_fld = TinySwappedSigMoEExperts(E, H, D, layout="in_out")
    m_fld.load_state_dict(m_ref.state_dict())
    for p in m_fld.parameters():
        p.requires_grad_(False)

    hs = torch.randn(T, H)
    tki = torch.randint(0, E, (T, K))
    tkw = F.softmax(torch.randn(T, K), dim=-1)
    tgt = torch.randn(T, H)
    e0, cols = int(tki[0, 0].item()), torch.tensor([1, 5, 9], dtype=torch.long)

    w = SparseDeltaMoEWrapper(m_fld)
    w.install()
    dp = nn.Parameter(torch.zeros((H, len(cols)), dtype=torch.float32))
    w.active_deltas = {e0: (cols, dp)}

    # Call with keyword args in swapped order
    y_ref = m_ref(hidden_states=hs, routing_weights=tkw, router_indices=tki)
    F.mse_loss(y_ref, tgt).backward()
    y_fld = m_fld(hidden_states=hs, routing_weights=tkw, router_indices=tki)
    F.mse_loss(y_fld, tgt).backward()

    g_ref = m_ref.down_proj.grad[e0, cols, :].T
    assert float((g_ref - dp.grad).abs().max().item()) < 1e-6
    w.uninstall()


@pytest.mark.parametrize("layout", ["out_in", "in_out"])
def test_moe_wonm_end_to_end_save_load_and_bitwise_undo(layout: str, tmp_path: Path):
    """
    Full end-to-end test of public `MoEWONM` controller in BOTH `out_in` and `in_out` layouts:
      - Layout auto-detection
      - Background calibration + hub shield
      - All-(-100) NaN no-lock guard & was_training restore
      - top_k < n_layers & normal sequential learning (loss drops, zero full-model grads)
      - save_deltas / load_deltas exact output parity on a fresh model
      - Exact bitwise undo via restore_original_weights()
    """
    torch.manual_seed(808)
    m_src = TinyMoECausalLM(vocab=64, d_model=16, d_ff=20, n_layers=3, num_experts=6, top_k_experts=2, layout=layout)
    m_dst = TinyMoECausalLM(vocab=64, d_model=16, d_ff=20, n_layers=3, num_experts=6, top_k_experts=2, layout=layout)
    m_dst.load_state_dict(m_src.state_dict())
    base_state = {k: v.clone() for k, v in m_src.state_dict().items()}

    info0 = inspect_expert_layout(m_src.model.layers[0].mlp.experts)
    assert info0["layout"] == layout

    cfg = WONMConfig(
        top_k=12,
        step_scale=0.35,
        max_lr=0.80,
        per_layer_norm=True,
        steps_per_example=3,
        c_max=1,
        bg_protect_quantile=0.85,
        alloc_policy="per_layer",
    )
    ctrl = MoEWONM(m_src, cfg)
    assert ctrl.layout == layout
    assert ctrl.total_slots == 3 * 6 * 20

    m_src.eval()
    ctrl.calibrate_background([torch.randint(0, 64, (2, 10)) for _ in range(3)])
    assert m_src.training is False

    # All-masked (-100) labels must NOT lock slots
    inp_bad = torch.randint(0, 64, (1, 10))
    bad_info = ctrl.learn_example(inp_bad, torch.full_like(inp_bad, -100))
    assert bad_info["n_claimed"] == 0
    assert ctrl.n_seen == 0
    assert m_src.training is False

    # Sequential learning across 3 examples
    for _ in range(3):
        inp = torch.randint(0, 64, (1, 10))
        lbl = inp.clone()
        lbl[:, :5] = -100
        info = ctrl.learn_example(inp, lbl, prompt_start=0, prompt_end=5)
        assert 0 < info["n_claimed"] <= 12
        assert info["loss_after"] < info["loss_before"]
        assert m_src.training is False

    # Zero base parameter gradients allocated; write-once & hub-shield respected
    for p in m_src.parameters():
        assert p.grad is None
    assert int(ctrl.usage_count.max().item()) == 1
    assert int((ctrl.hub_shield & (ctrl.usage_count > 0)).sum().item()) == 0

    # top_k < n_layers guard on MoEWONM
    ctrl_small = MoEWONM(m_src, WONMConfig(top_k=2, alloc_policy="per_layer"))
    ctrl_small.set_background_energy(ctrl.bg_e2.clone())
    sel_small = ctrl_small._select_slots(torch.ones_like(ctrl.bg_e2))
    assert sum(len(cols) for ed in sel_small.values() for cols in ed.values()) == 2
    ctrl_small.remove_wrappers()

    # save_deltas / load_deltas roundtrip exact output parity
    ckpt_path = tmp_path / f"moe_deltas_{layout}.pt"
    ctrl.save_deltas(ckpt_path)

    ctrl_dst = MoEWONM(m_dst, cfg)
    n_loaded = ctrl_dst.load_deltas(ckpt_path)
    assert n_loaded == len(ctrl._undo_ledger)
    assert ctrl_dst.n_seen == 3
    assert torch.equal(ctrl_dst.usage_count, ctrl.usage_count)

    probe = torch.randint(0, 64, (2, 8))
    with torch.no_grad():
        logits_src = m_src(probe).logits
        logits_dst = m_dst(probe).logits
    assert torch.allclose(logits_src, logits_dst, atol=1e-6)

    # Exact bitwise undo on BOTH controllers
    ctrl.restore_original_weights()
    ctrl_dst.restore_original_weights()
    for name, param in m_src.state_dict().items():
        assert torch.equal(param, base_state[name])
    for name, param in m_dst.state_dict().items():
        assert torch.equal(param, base_state[name])

    ctrl.remove_wrappers()
    ctrl_dst.remove_wrappers()
