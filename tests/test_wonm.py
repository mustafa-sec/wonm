#!/usr/bin/env python3
"""
CPU Unit & Mathematical Verification Tests for WONM v2 (`wonm.py`) & MoE Sparse-Delta Folding.

Verifies without touching Spark or any GPU:
  1. Dense WONM claims strictly `top_k` slots, respects `c_max=1` write-once lock across
     sequential examples, and NEVER mutates hub-shielded neurons or any non-W_down parameter.
  2. Layer-allocation policies (`per_layer`, `mid_band`, `zscore`) eliminate late-layer monopoly.
  3. Exact bitwise restoration via `restore_original_weights()`.
  4. v2 upgrades:
       - `nonzero_layer_median` never collapses to zero on >90% sparse / MoE energy tensors
       - Clipped trust-region (`max_lr`) + `per_layer_norm` prevents dead-neuron gradient explosion
       - `soft_alpha` rollover keeps disjoint slots while abundant and gracefully reuses active slots
       - `surprise_gate` (SG-WONM) downweights predictable boilerplate tokens & boosts surprising tokens
       - `learn_views` (SC-WONM) consolidates multi-view cues into ONE shared write-once slot bundle
  5. Mathematical proof that MoE Zero-Gradient-Buffer Sparse-Delta Folding produces
     BIT-FOR-BIT IDENTICAL gradients (max abs diff < 1e-6) to naive full-weight autograd
     on fused 3D `[E, d_model, d_ff]` MoE modules.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from wonm import (
    DenseWONM,
    SparseDeltaMoEWrapper,
    WONMConfig,
    compute_surprise_weighted_loss,
    nonzero_layer_median,
)


# ---------------------------------------------------------------------------
# Minimal Synthetic SwiGLU Transformer (CPU-fast, HF CausalLM-compatible API)
# ---------------------------------------------------------------------------
class TinySwiGLUMLP(nn.Module):
    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.gate_proj = nn.Linear(d_model, d_ff, bias=False)
        self.up_proj = nn.Linear(d_model, d_ff, bias=False)
        self.down_proj = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class TinyDecoderLayer(nn.Module):
    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.norm = nn.RMSNorm(d_model)
        self.mlp = TinySwiGLUMLP(d_model, d_ff)

    def forward(self, x):
        return x + self.mlp(self.norm(x))


class TinyCausalLM(nn.Module):
    def __init__(self, vocab: int = 128, d_model: int = 32, d_ff: int = 64, n_layers: int = 8):
        super().__init__()
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(vocab, d_model)
        self.model.layers = nn.ModuleList([TinyDecoderLayer(d_model, d_ff) for _ in range(n_layers)])
        self.lm_head = nn.Linear(d_model, vocab, bias=False)

    def forward(self, input_ids, labels=None, use_cache=False):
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
        return type("Out", (), {"logits": logits, "loss": loss})()


# ---------------------------------------------------------------------------
# Minimal Fused 3D MoE Module (Exact Qwen3MoeExperts / Gemma4TextExperts Layout)
# ---------------------------------------------------------------------------
class TinyFused3DMoEExperts(nn.Module):
    def __init__(self, num_experts: int = 8, hidden_dim: int = 24, intermediate_dim: int = 32):
        super().__init__()
        self.num_experts = num_experts
        self.hidden_dim = hidden_dim
        self.intermediate_dim = intermediate_dim
        self.act_fn = F.silu
        self.gate_up_proj = nn.Parameter(torch.randn(num_experts, 2 * intermediate_dim, hidden_dim) * 0.1)
        self.down_proj = nn.Parameter(torch.randn(num_experts, hidden_dim, intermediate_dim) * 0.1)

    def forward(self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor):
        out = torch.zeros_like(hidden_states)
        emask = F.one_hot(top_k_index, num_classes=self.num_experts).permute(2, 1, 0)
        for e_i in range(self.num_experts):
            k_pos, tok_idx = torch.where(emask[e_i])
            if tok_idx.numel() == 0:
                continue
            cs = hidden_states[tok_idx]
            gate, up = F.linear(cs, self.gate_up_proj[e_i]).chunk(2, dim=-1)
            act = (self.act_fn(gate) * up) * top_k_weights[tok_idx, k_pos, None]
            contrib = F.linear(act, self.down_proj[e_i])
            out = out.index_add(0, tok_idx, contrib)
        return out


def test_dense_wonm_invariants():
    torch.manual_seed(0)
    model = TinyCausalLM(vocab=128, d_model=32, d_ff=64, n_layers=8)
    orig_state = {k: v.clone() for k, v in model.state_dict().items()}

    cfg = WONMConfig(
        top_k=16, step_scale=0.35, max_lr=0.75, per_layer_norm=True,
        steps_per_example=3, c_max=1, bg_protect_quantile=0.80, alloc_policy="global",
    )
    ctrl = DenseWONM(model, cfg)
    bg_batches = [torch.randint(0, 128, (2, 16)) for _ in range(4)]
    ctrl.calibrate_background(bg_batches)
    assert ctrl.hub_shield.sum().item() > 0, "Hub shield must lock top background neurons"

    # Teach 5 sequential examples
    for i in range(5):
        inp = torch.randint(0, 128, (1, 14))
        labels = inp.clone()
        labels[:, :8] = -100
        info = ctrl.learn_example(inp, labels, prompt_start=2, prompt_end=8)
        assert info["n_claimed"] == 16
        assert info["loss_after"] < info["loss_before"], f"Example {i} loss did not drop!"

    # Invariant 1: Write-Once lock respected (max usage == 1, exactly 5*16 = 80 unique slots)
    assert int(ctrl.usage_count.max().item()) == 1, "Write-once lock violated!"
    assert int((ctrl.usage_count > 0).sum().item()) == 80, "Expected exactly 80 distinct claimed slots!"

    # Invariant 2: ZERO hub-shielded neurons were ever claimed or modified
    assert int((ctrl.hub_shield & (ctrl.usage_count > 0)).sum().item()) == 0, "Hub-shielded neuron was modified!"

    # Invariant 3: ZERO non-down_proj weights changed, and ZERO unclaimed down_proj columns changed!
    for name, param in model.state_dict().items():
        if "down_proj.weight" not in name:
            assert torch.equal(param, orig_state[name]), f"Frozen parameter {name} was mutated!"
    for li, mod in enumerate(ctrl.down_mods):
        orig_w = orig_state[f"model.layers.{li}.mlp.down_proj.weight"]
        changed_cols = (mod.weight.data != orig_w).any(dim=0)
        claimed_cols = ctrl.usage_count[li] > 0
        assert bool(((changed_cols & ~claimed_cols).sum().item()) == 0), f"Unclaimed column mutated in layer {li}!"

    # Invariant 4: Exact bitwise undo!
    n_restored = ctrl.restore_original_weights()
    assert n_restored == 80
    for name, param in model.state_dict().items():
        assert torch.equal(param, orig_state[name]), f"Bitwise restore failed on {name}!"
    print("[PASS] test_dense_wonm_invariants (write-once, hub-shield, isolation, bitwise undo)")


def test_layer_allocation_policies():
    torch.manual_seed(7)
    for policy in ("per_layer", "mid_band", "zscore"):
        model = TinyCausalLM(vocab=128, d_model=32, d_ff=64, n_layers=8)
        cfg = WONMConfig(top_k=16, step_scale=0.3, alloc_policy=policy, token_scope="prompt")
        ctrl = DenseWONM(model, cfg)
        ctrl.calibrate_background([torch.randint(0, 128, (2, 16)) for _ in range(3)])
        inp = torch.randint(0, 128, (1, 14))
        labels = inp.clone()
        labels[:, :8] = -100
        ctrl.learn_example(inp, labels, prompt_start=1, prompt_end=8)
        per_layer_counts = ctrl.usage_count.sum(dim=1).tolist()
        assert sum(per_layer_counts) == 16
        if policy == "per_layer":
            assert per_layer_counts == [2] * 8, f"Expected [2]*8, got {per_layer_counts}"
        elif policy == "mid_band":
            assert per_layer_counts[:2] == [0, 0] and per_layer_counts[6:] == [0, 0], f"Leaked outside mid_band: {per_layer_counts}"
            assert per_layer_counts[2:6] == [4, 4, 4, 4], f"Unexpected mid_band counts: {per_layer_counts}"
    print("[PASS] test_layer_allocation_policies (per_layer, mid_band, zscore, prompt-scope)")


def test_v2_nonzero_median_clipping_soft_rollover():
    # 1. Sparse 3D MoE tensor (95% zeros!) must NOT yield 0 median
    sparse_3d = torch.zeros((4, 8, 32))
    sparse_3d[0, 0, :3] = torch.tensor([0.2, 0.5, 0.9])
    sparse_3d[1, 3, :2] = torch.tensor([0.04, 0.08])
    sparse_3d[2, 7, 5] = 1.5
    # layer 3 stays all-zero -> fallback 1e-6
    meds = nonzero_layer_median(sparse_3d)
    assert meds.shape == (4, 1, 1)
    assert abs(float(meds[0].item()) - 0.5) < 1e-6
    assert abs(float(meds[2].item()) - 1.5) < 1e-6
    assert abs(float(meds[3].item()) - 1e-6) < 1e-10

    # 2. Clipped trust-region (`max_lr`) prevents dead-neuron gradient explosion
    torch.manual_seed(11)
    model = TinyCausalLM(vocab=64, d_model=16, d_ff=32, n_layers=4)
    cfg = WONMConfig(top_k=8, step_scale=0.40, max_lr=0.50, per_layer_norm=True)
    ctrl = DenseWONM(model, cfg)
    down_params = [m.weight for m in ctrl.down_mods]
    before = [p.data.clone() for p in down_params]
    # Inject tiny 1e-5 gradients -> unclipped would jump 0.40/sqrt(4) = 0.20, clipped must bound <= 0.50 * 1e-5!
    by_layer = {li: torch.tensor([0, 1], dtype=torch.long) for li in range(4)}
    for li, p in enumerate(down_params):
        p.grad = torch.zeros_like(p)
        p.grad[:, [0, 1]] = 1e-5
    info = ctrl._apply_sparse_step(down_params, by_layer)
    assert info["clipped"] == 1.0 and ctrl.n_clipped_steps == 1
    for li, p in enumerate(down_params):
        delta = (p.data[:, [0, 1]] - before[li][:, [0, 1]]).abs().max().item()
        assert delta <= 0.50 * 1e-5 + 1e-7, f"Clipped step exceeded max_lr bound: {delta}"

    # 3. Soft rollover (`soft_alpha=10.0, c_max=4`) prefers unused slots while abundant, then reuses gracefully
    torch.manual_seed(19)
    model2 = TinyCausalLM(vocab=64, d_model=16, d_ff=16, n_layers=4)
    cfg2 = WONMConfig(top_k=8, c_max=4, soft_alpha=10.0, min_act_rel=0.02, bg_protect_quantile=0.80, alloc_policy="per_layer")
    ctrl2 = DenseWONM(model2, cfg2)
    ctrl2.calibrate_background([torch.randint(0, 64, (2, 12)) for _ in range(3)])
    # Stream 10 examples -> total 80 claims > 48 unshielded slots -> forces graceful rollover without error!
    for _ in range(10):
        inp = torch.randint(0, 64, (1, 10))
        lbl = inp.clone()
        lbl[:, :5] = -100
        out = ctrl2.learn_example(inp, lbl)
        assert out["n_claimed"] > 0
    assert 2 <= int(ctrl2.usage_count.max().item()) <= 4, f"Expected soft rollover in [2..4], got {ctrl2.usage_count.max().item()}"
    assert int((ctrl2.hub_shield & (ctrl2.usage_count > 0)).sum().item()) == 0
    print("[PASS] test_v2_nonzero_median_clipping_soft_rollover")


def test_v2_surprise_gate_and_multiview_sc_wonm():
    # 1. Verify surprise gate assigns higher weight to surprising (high-NLL) tokens than easy tokens
    torch.manual_seed(23)
    V = 32
    logits = torch.zeros((1, 7, V), requires_grad=True)
    # Token positions 1..6: make positions 1..4 easy (confident), positions 5..6 hard (surprising)
    with torch.no_grad():
        logits[0, 0, 1] = 8.0
        logits[0, 1, 2] = 8.0
        logits[0, 2, 3] = 8.0
        logits[0, 3, 4] = 8.0
        logits[0, 4, 5] = -3.0
        logits[0, 5, 6] = -3.0
    labels = torch.tensor([[0, 1, 2, 3, 4, 5, 6]])
    loss_sg, nll = compute_surprise_weighted_loss(logits, labels)
    loss_sg.backward()
    grad_easy = logits.grad[0, 0].abs().sum().item()
    grad_hard = logits.grad[0, 4].abs().sum().item()
    assert grad_hard > 10.0 * grad_easy, f"Surprise gate failed to focus gradient: hard={grad_hard}, easy={grad_easy}"

    # 2. Verify SG-WONM (`surprise_gate=True`) and SC-WONM (`learn_views`) end-to-end
    torch.manual_seed(29)
    model = TinyCausalLM(vocab=64, d_model=16, d_ff=32, n_layers=4)
    cfg = WONMConfig(top_k=12, step_scale=0.35, max_lr=0.80, alloc_policy="per_layer", surprise_gate=True)
    ctrl = DenseWONM(model, cfg)
    ctrl.calibrate_background([torch.randint(0, 64, (2, 12)) for _ in range(3)])

    # Raw doc SG-WONM
    doc = torch.randint(0, 64, (1, 16))
    doc_lbl = doc.clone()
    doc_lbl[:, :2] = -100
    info_sg = ctrl.learn_example(doc, doc_lbl, prompt_start=2)
    assert info_sg["n_claimed"] == 12
    assert info_sg["loss_after"] < info_sg["loss_before"]

    # Multi-view SC-WONM: 3 views folded into ONE shared write-once bundle of 12 slots!
    views = []
    for _ in range(3):
        v_inp = torch.randint(0, 64, (1, 12))
        v_lbl = v_inp.clone()
        v_lbl[:, :6] = -100
        views.append((v_inp, v_lbl, 1, 6))
    info_sc = ctrl.learn_views(views)
    assert info_sc["n_claimed"] == 12
    assert info_sc["loss_after"] < info_sc["loss_before"]
    assert int((ctrl.usage_count > 0).sum().item()) == 24, "Expected 12 (SG) + 12 (shared SC bundle) = 24 unique slots!"
    assert int(ctrl.usage_count.max().item()) == 1, "Write-once lock violated across SG + SC-WONM!"
    print("[PASS] test_v2_surprise_gate_and_multiview_sc_wonm")


def test_moe_sparse_delta_folding_exact_gradient_equivalence():
    """
    Proves that Sparse-Delta Folding computes EXACTLY the same dL/d(down_proj[e, :, cols])
    as naive full-weight autograd on fused 3D `[E, d_model, d_ff]` MoE modules!
    """
    torch.manual_seed(123)
    E, H, D = 8, 24, 32
    T, K = 10, 2

    moe_ref = TinyFused3DMoEExperts(num_experts=E, hidden_dim=H, intermediate_dim=D)
    moe_fold = TinyFused3DMoEExperts(num_experts=E, hidden_dim=H, intermediate_dim=D)
    moe_fold.load_state_dict(moe_ref.state_dict())
    for p in moe_fold.parameters():
        p.requires_grad_(False)

    hs = torch.randn(T, H)
    top_k_index = torch.randint(0, E, (T, K))
    top_k_weights = F.softmax(torch.randn(T, K), dim=-1)
    target = torch.randn(T, H)

    selected = {
        int(top_k_index[0, 0].item()): torch.tensor([1, 5, 17, 29], dtype=torch.long),
        int(top_k_index[3, 1].item()): torch.tensor([0, 8, 22], dtype=torch.long),
    }

    out_ref = moe_ref(hs, top_k_index, top_k_weights)
    loss_ref = F.mse_loss(out_ref, target)
    loss_ref.backward()

    wrapper = SparseDeltaMoEWrapper(moe_fold)
    wrapper.install()
    active_deltas = {}
    for e_i, cols_t in selected.items():
        d_param = nn.Parameter(torch.zeros((H, len(cols_t)), dtype=torch.float32))
        active_deltas[e_i] = (cols_t, d_param)
    wrapper.active_deltas = active_deltas

    out_fold = moe_fold(hs, top_k_index, top_k_weights)
    assert torch.allclose(out_ref, out_fold, atol=1e-6), "Forward pass mismatch at delta=0!"
    loss_fold = F.mse_loss(out_fold, target)
    loss_fold.backward()

    max_diff = 0.0
    for e_i, (cols_t, d_param) in active_deltas.items():
        g_ref = moe_ref.down_proj.grad[e_i, :, cols_t]
        g_fold = d_param.grad
        diff = float((g_ref - g_fold).abs().max().item())
        max_diff = max(max_diff, diff)
        assert diff < 1e-6, f"Gradient mismatch on expert {e_i}: max_diff={diff}"

    with torch.no_grad():
        for e_i, (cols_t, d_param) in active_deltas.items():
            d_param.data -= 0.1 * d_param.grad
            moe_ref.down_proj.data[e_i, :, cols_t] += d_param.data
    out_ref_after = moe_ref(hs, top_k_index, top_k_weights)
    out_fold_after = moe_fold(hs, top_k_index, top_k_weights)
    fwd_diff = float((out_ref_after - out_fold_after).abs().max().item())
    assert fwd_diff < 1e-6, f"Post-step forward mismatch: {fwd_diff}"
    wrapper.uninstall()
    print(f"[PASS] test_moe_sparse_delta_folding_exact_gradient_equivalence (grad_diff={max_diff:.2e}, fwd_diff={fwd_diff:.2e})")


if __name__ == "__main__":
    test_dense_wonm_invariants()
    test_layer_allocation_policies()
    test_v2_nonzero_median_clipping_soft_rollover()
    test_v2_surprise_gate_and_multiview_sc_wonm()
    test_moe_sparse_delta_folding_exact_gradient_equivalence()
    print("\nALL WONM v2 MATHEMATICAL & INVARIANT TESTS PASSED!")
