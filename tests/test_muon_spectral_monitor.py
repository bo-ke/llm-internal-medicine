"""CPU-first unit and distributed tests for Muon spectral alignment diagnostics."""

from __future__ import annotations

import math
import socket
import tempfile

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn

from internal_medicine.backends.megatron import (
    MuonSpectralMonitor,
    compute_muon_spectral_metrics,
    setup_monitors,
    setup_muon_spectral_monitor,
)
from internal_medicine.backends.megatron.gather import install_gather_fn
from internal_medicine.core.training_logs import training_logs


# ---------------------------------------------------------------------------
# Helpers for analytic spectral fixtures
# ---------------------------------------------------------------------------


def _orthonormal(m: int, r: int, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    q, _ = torch.linalg.qr(torch.randn(m, r, generator=g, dtype=torch.float64), mode="reduced")
    return q.to(torch.float32)


def _skew_orthogonal(r: int) -> torch.Tensor:
    """Block-diagonal 2x2 rotations [[0, -1], [1, 0]]: Q^T = -Q, Q^T Q = I, diag = 0."""
    assert r % 2 == 0
    q = torch.zeros(r, r, dtype=torch.float32)
    for i in range(0, r, 2):
        q[i, i + 1] = -1.0
        q[i + 1, i] = 1.0
    return q


def _sym_offdiag_orthogonal(r: int) -> torch.Tensor:
    """Block-diagonal 2x2 swaps [[0, 1], [1, 0]]: S^T = S, S^2 = I, diag = 0."""
    assert r % 2 == 0
    s = torch.zeros(r, r, dtype=torch.float32)
    for i in range(0, r, 2):
        s[i, i + 1] = 1.0
        s[i + 1, i] = 1.0
    return s


# ---------------------------------------------------------------------------
# 1. Pure math / analytic identity tests
# ---------------------------------------------------------------------------


def test_pure_polar_scaling_exact():
    r = 16
    u = _orthonormal(r, r, seed=1)
    v = _orthonormal(r, r, seed=2)
    sigma = torch.linspace(10.0, 1.0, r)
    W = (u * sigma.unsqueeze(0)) @ v.T
    M = u @ v.T  # exact polar factor of W

    out = compute_muon_spectral_metrics(W, M, topk=8)
    expected_cos = float(sigma.sum() / (torch.linalg.vector_norm(sigma) * math.sqrt(r)))

    assert out["sanity_fnorm_ratio"] == pytest.approx(1.0, abs=1e-5)
    assert out["norm_trace"] == pytest.approx(1.0, abs=1e-5)
    assert out["E_diag"] == pytest.approx(1.0, abs=1e-5)
    assert out["E_diag_over_random"] == pytest.approx(float(r), abs=1e-4)
    assert out["E_off"] == pytest.approx(0.0, abs=1e-5)
    assert out["E_perp"] == pytest.approx(0.0, abs=1e-5)
    # When E_off == 0, R_skew is a 0/0 ratio over float32 SVD roundoff; must stay bounded in [0, 1].
    assert 0.0 <= out["R_skew"] <= 1.0
    assert out["top1_diag"] == pytest.approx(1.0, abs=1e-5)
    assert out["top8_diag"] == pytest.approx(1.0, abs=1e-5)
    assert out["cos_W_M"] == pytest.approx(expected_cos, abs=1e-5)

    # Exact diagonal W gives identically zero off-diagonal -> R_skew == 0.0.
    out_diag = compute_muon_spectral_metrics(torch.diag(sigma), torch.eye(r), topk=8)
    assert out_diag["E_off"] == 0.0
    assert out_diag["R_skew"] == 0.0

    # Negated polar factor flips signed metrics while preserving energies.
    out_neg = compute_muon_spectral_metrics(W, -M, topk=8)
    assert out_neg["norm_trace"] == pytest.approx(-1.0, abs=1e-5)
    assert out_neg["top1_diag"] == pytest.approx(-1.0, abs=1e-5)
    assert out_neg["top8_diag"] == pytest.approx(-1.0, abs=1e-5)
    assert out_neg["E_diag"] == pytest.approx(1.0, abs=1e-5)
    assert out_neg["cos_W_M"] == pytest.approx(-expected_cos, abs=1e-5)


def test_pure_skew_and_symmetric_in_subspace_rotation():
    r = 16
    u = _orthonormal(r, r, seed=3)
    v = _orthonormal(r, r, seed=4)
    sigma = torch.linspace(5.0, 1.0, r)
    W = (u * sigma.unsqueeze(0)) @ v.T

    # Pure antisymmetric rotation: R_skew == 1, E_off == 1, E_diag == 0
    M_skew = u @ _skew_orthogonal(r) @ v.T
    out_skew = compute_muon_spectral_metrics(W, M_skew, topk=8)
    assert out_skew["sanity_fnorm_ratio"] == pytest.approx(1.0, abs=1e-5)
    assert out_skew["norm_trace"] == pytest.approx(0.0, abs=1e-5)
    assert out_skew["E_diag"] == pytest.approx(0.0, abs=1e-5)
    assert out_skew["E_off"] == pytest.approx(1.0, abs=1e-5)
    assert out_skew["E_perp"] == pytest.approx(0.0, abs=1e-5)
    assert out_skew["R_skew"] == pytest.approx(1.0, abs=1e-5)
    assert out_skew["cos_W_M"] == pytest.approx(0.0, abs=1e-5)

    # Pure symmetric off-diagonal: R_skew == 0, E_off == 1, E_diag == 0
    M_sym = u @ _sym_offdiag_orthogonal(r) @ v.T
    out_sym = compute_muon_spectral_metrics(W, M_sym, topk=8)
    assert out_sym["sanity_fnorm_ratio"] == pytest.approx(1.0, abs=1e-5)
    assert out_sym["E_diag"] == pytest.approx(0.0, abs=1e-5)
    assert out_sym["E_off"] == pytest.approx(1.0, abs=1e-5)
    assert out_sym["R_skew"] == pytest.approx(0.0, abs=1e-5)
    assert out_sym["cos_W_M"] == pytest.approx(0.0, abs=1e-5)


@pytest.mark.parametrize("shape", [(32, 16), (16, 32)])
def test_rectangular_out_of_subspace_energy(shape):
    m, n = shape
    r = min(m, n)
    if m > n:
        u_full = _orthonormal(m, m, seed=5)
        u_w, u_perp = u_full[:, :r], u_full[:, r : 2 * r]
        v_w = _orthonormal(n, r, seed=6)
        sigma = torch.linspace(4.0, 1.0, r)
        W = (u_w * sigma.unsqueeze(0)) @ v_w.T
        M_perp = u_perp @ v_w.T
    else:
        u_w = _orthonormal(m, r, seed=7)
        v_full = _orthonormal(n, n, seed=8)
        v_w, v_perp = v_full[:, :r], v_full[:, r : 2 * r]
        sigma = torch.linspace(4.0, 1.0, r)
        W = (u_w * sigma.unsqueeze(0)) @ v_w.T
        M_perp = u_w @ v_perp.T

    out = compute_muon_spectral_metrics(W, M_perp, topk=8)
    assert out["sanity_fnorm_ratio"] == pytest.approx(1.0, abs=1e-5)
    assert out["E_diag"] == pytest.approx(0.0, abs=1e-5)
    assert out["E_off"] == pytest.approx(0.0, abs=1e-5)
    assert out["E_perp"] == pytest.approx(1.0, abs=1e-5)
    assert out["cos_W_M"] == pytest.approx(0.0, abs=1e-5)


def test_haar_random_orthogonal_baseline():
    r = 64
    W = torch.randn(r, r, generator=torch.Generator().manual_seed(11))
    # Average over several independent Haar orthogonal matrices for tight statistical check.
    e_diag_over_rand = []
    r_skews = []
    for seed in range(20, 40):
        M = _orthonormal(r, r, seed=seed)
        out = compute_muon_spectral_metrics(W, M, topk=8)
        assert out["sanity_fnorm_ratio"] == pytest.approx(1.0, abs=1e-4)
        assert out["E_perp"] == pytest.approx(0.0, abs=1e-4)
        assert out["E_diag"] + out["E_off"] == pytest.approx(1.0, abs=1e-4)
        e_diag_over_rand.append(out["E_diag_over_random"])
        r_skews.append(out["R_skew"])

    assert sum(e_diag_over_rand) / len(e_diag_over_rand) == pytest.approx(1.0, abs=0.35)
    assert sum(r_skews) / len(r_skews) == pytest.approx(0.5, abs=0.05)


def test_topk_clamping_zero_and_validation_guards():
    # r < topk clamping
    W = _orthonormal(4, 4, seed=10)
    M = W.clone()
    out = compute_muon_spectral_metrics(W, M, topk=8)
    assert out["top8_diag"] == pytest.approx(1.0, abs=1e-5)

    out_k2 = compute_muon_spectral_metrics(W, M, topk=2)
    assert "top2_diag" in out_k2 and out_k2["top2_diag"] == pytest.approx(1.0, abs=1e-5)

    # M == 0 and W == 0 produce finite zeros (no NaN/Inf)
    for w_in, m_in in [(W, torch.zeros_like(W)), (torch.zeros_like(W), M)]:
        res = compute_muon_spectral_metrics(w_in, m_in, topk=8)
        assert all(math.isfinite(v) for v in res.values())
        assert res["cos_W_M"] == 0.0

    # Invalid inputs rejected
    with pytest.raises(ValueError):
        compute_muon_spectral_metrics(torch.randn(8), torch.randn(8))
    with pytest.raises(ValueError):
        compute_muon_spectral_metrics(torch.randn(2, 4, 4), torch.randn(2, 4, 4))
    with pytest.raises(ValueError):
        compute_muon_spectral_metrics(torch.randn(4, 8), torch.randn(8, 4))
    with pytest.raises(ValueError):
        compute_muon_spectral_metrics(torch.empty(0, 4), torch.empty(0, 4))
    with pytest.raises(ValueError):
        compute_muon_spectral_metrics(W, M, topk=0)


# ---------------------------------------------------------------------------
# 2. Optimizer integration, scale recovery, split_qkv, zero-invasiveness
# ---------------------------------------------------------------------------


def _build_toy_transformer():
    class _Layer(nn.Module):
        def __init__(self, hidden: int = 32):
            super().__init__()
            self.self_attention = nn.Module()
            self.self_attention.linear_qkv = nn.Linear(hidden, 2 * hidden, bias=False)
            self.self_attention.linear_proj = nn.Linear(hidden, hidden, bias=False)
            self.mlp = nn.Module()
            self.mlp.linear_fc1 = nn.Linear(hidden, 2 * hidden, bias=False)
            self.mlp.experts = nn.Module()
            self.mlp.experts.linear_fc1 = nn.Module()
            self.mlp.experts.linear_fc1.weight0 = nn.Parameter(torch.randn(hidden, hidden) * 0.02)
            self.mlp.experts.linear_fc1.weight1 = nn.Parameter(torch.randn(hidden, hidden) * 0.02)
            self.norm = nn.Parameter(torch.ones(hidden))

    model = nn.Module()
    model.decoder = nn.Module()
    model.decoder.layers = nn.ModuleList([_Layer() for _ in range(4)])
    return model


def test_real_muon_scale_recovery_and_bit_exact_zero_invasiveness():
    from emerging_optimizers.orthogonalized_optimizers.muon import Muon

    training_logs.reset()
    torch.manual_seed(123)
    m_ref = _build_toy_transformer()
    m_mon = _build_toy_transformer()
    m_mon.load_state_dict(m_ref.state_dict())

    params_ref = [p for p in m_ref.parameters() if p.ndim == 2]
    params_mon = [p for p in m_mon.parameters() if p.ndim == 2]

    opt_ref = Muon(params_ref, lr=1e-2, momentum=0.95, nesterov=False, scale_mode="spectral", extra_scale_factor=0.2294)
    opt_mon = Muon(params_mon, lr=1e-2, momentum=0.95, nesterov=False, scale_mode="spectral", extra_scale_factor=0.2294)

    monitor = MuonSpectralMonitor(
        monitor_interval=2,
        sample_layers=[0, 3],
        param_patterns=[r"self_attention\.linear_proj\.weight$"],
        model=m_mon,
    )
    monitor.attach_optimizer(opt_mon)
    try:
        step_outputs = []
        for s in range(5):
            g = torch.Generator().manual_seed(1000 + s)
            for p_r, p_m in zip(params_ref, params_mon, strict=True):
                grad = torch.randn(p_r.shape, generator=g, dtype=p_r.dtype) * 0.1
                p_r.grad = grad.clone()
                p_m.grad = grad.clone()
            opt_ref.step()
            opt_mon.step()
            step_outputs.append(monitor.step())

        # Bit-identical parameter & momentum buffer trajectories across all 5 steps.
        for p_r, p_m in zip(params_ref, params_mon, strict=True):
            assert torch.equal(p_r.data, p_m.data)
            assert torch.equal(opt_ref.state[p_r]["momentum_buffer"], opt_mon.state[p_m]["momentum_buffer"])

        # Fired on steps 0, 2, 4; skipped on steps 1, 3.
        assert step_outputs[0] and not step_outputs[1] and step_outputs[2] and not step_outputs[3] and step_outputs[4]
        latest = step_outputs[4]
        assert "muon_spectral/sanity_fnorm_ratio" in latest
        # Unit-polar recovery: must be close to 1.0 (NOT ~1.3 from spectral*0.2294!).
        assert 0.80 <= latest["muon_spectral/sanity_fnorm_ratio"] <= 1.15
        # Only layers 0 and 3 linear_proj logged (layers 1, 2 & experts excluded).
        per_param_keys = [k for k in latest if k.startswith("muon_spectral/E_diag/")]
        assert sorted(per_param_keys) == [
            "muon_spectral/E_diag/decoder.layers.0.self_attention.linear_proj.weight",
            "muon_spectral/E_diag/decoder.layers.3.self_attention.linear_proj.weight",
        ]
    finally:
        monitor.remove_hooks()
        training_logs.reset()


def test_hyperball_pre_update_and_split_qkv_and_fp16_wrapper():
    from emerging_optimizers.orthogonalized_optimizers.muon import Muon, get_muon_scale_factor

    class _SplitQKVHyperballMuon(Muon):
        def __init__(self, params, qkv_param, qkv_split_shapes, **kwargs):
            super().__init__(params, **kwargs)
            self.split_qkv = True
            self.is_qkv_fn = lambda p: p is qkv_param
            self.qkv_split_shapes = qkv_split_shapes
            self._hb_r = {}

        def orthogonalize(self, p, grad, **kwargs):
            if self.split_qkv and self.is_qkv_fn(p):
                qkv_rows = sum(self.qkv_split_shapes)
                ng = grad.size(0) // qkv_rows
                cols = grad.size(-1)
                parts = torch.split(grad.view(ng, qkv_rows, cols), self.qkv_split_shapes, dim=1)
                out_parts = [self.scaled_orthogonalize_fn(g.reshape(-1, cols)).view(ng, -1, cols) for g in parts]
                return torch.cat(out_parts, dim=1).view(grad.shape)
            return super().orthogonalize(p, grad, **kwargs)

        def pre_weight_update_fn_inplace(self, p, update):
            r = p.detach().norm().item()
            self._hb_r[id(p)] = r
            # Hyperball scales update to ||update|| = R (deliberately breaks ||M||_F / sqrt(r) if hooked too late!)
            update.mul_(r / update.norm().clamp_min(1e-8))

        def post_weight_update_fn_inplace(self, p):
            r = self._hb_r.pop(id(p))
            p.mul_(r / p.norm().clamp_min(1e-8))

    class _FakeFloat16Wrapper:
        def __init__(self, inner_opt, fp32_mains, model_params):
            self.optimizer = inner_opt
            self.fp32_from_float16_groups = [fp32_mains]
            self.float16_groups = [model_params]

    training_logs.reset()
    torch.manual_seed(77)
    model = nn.Module()
    model.decoder = nn.Module()
    model.decoder.layers = nn.ModuleList([nn.Module()])
    # GQA QKV: 2 query groups x (16 Q + 8 K + 8 V) = 64 rows, 32 cols
    qkv_model = nn.Parameter(torch.randn(64, 32, dtype=torch.bfloat16) * 0.02)
    proj_model = nn.Parameter(torch.randn(32, 32, dtype=torch.bfloat16) * 0.02)
    model.decoder.layers[0].self_attention = nn.Module()
    model.decoder.layers[0].self_attention.linear_qkv = nn.Module()
    model.decoder.layers[0].self_attention.linear_qkv.weight = qkv_model
    model.decoder.layers[0].self_attention.linear_proj = nn.Module()
    model.decoder.layers[0].self_attention.linear_proj.weight = proj_model

    # FP32 master copies (distinct object IDs from model params, simulating Float16OptimizerWithFloat16Params)
    qkv_main_ref = qkv_model.detach().float().requires_grad_(True)
    proj_main_ref = proj_model.detach().float().requires_grad_(True)
    qkv_main_mon = qkv_main_ref.detach().clone().requires_grad_(True)
    proj_main_mon = proj_main_ref.detach().clone().requires_grad_(True)

    opt_ref = _SplitQKVHyperballMuon(
        [qkv_main_ref, proj_main_ref],
        qkv_param=qkv_main_ref,
        qkv_split_shapes=[16, 8, 8],
        lr=1.2e-2,
        momentum=0.95,
        nesterov=False,
        scale_mode="spectral",
        extra_scale_factor=0.2294,
    )
    opt_mon = _SplitQKVHyperballMuon(
        [qkv_main_mon, proj_main_mon],
        qkv_param=qkv_main_mon,
        qkv_split_shapes=[16, 8, 8],
        lr=1.2e-2,
        momentum=0.95,
        nesterov=False,
        scale_mode="spectral",
        extra_scale_factor=0.2294,
    )
    wrapper = _FakeFloat16Wrapper(opt_mon, [qkv_main_mon, proj_main_mon], [qkv_model, proj_model])

    monitor = MuonSpectralMonitor(monitor_interval=1, model=model, split_qkv=True)
    monitor.attach_optimizer(wrapper)
    try:
        # Use grad == W on proj so polarized M is aligned with W -> strong positive cos_W_M!
        g_qkv = torch.randn_like(qkv_main_ref)
        g_proj = proj_main_ref.detach().clone()
        qkv_main_ref.grad, proj_main_ref.grad = g_qkv.clone(), g_proj.clone()
        qkv_main_mon.grad, proj_main_mon.grad = g_qkv.clone(), g_proj.clone()

        opt_ref.step()
        opt_mon.step()
        res = monitor.step()

        # Bit-identical trajectory under Hyperball!
        assert torch.equal(qkv_main_ref.data, qkv_main_mon.data)
        assert torch.equal(proj_main_ref.data, proj_main_mon.data)

        # Q, K, V split logged separately and each slice recovers unit-polar sanity ~ 1.0!
        for suf in ("q", "k", "v"):
            key = f"muon_spectral/sanity_fnorm_ratio/decoder.layers.0.self_attention.linear_qkv.weight.{suf}"
            assert key in res
            assert 0.75 <= res[key] <= 1.15
        # Proj received grad == W, so raw polarized M is aligned with W (cos_W_M strongly positive,
        # proving capture happened BEFORE Hyperball retraction which would force cos ~ 0!).
        assert res["muon_spectral/cos_W_M/decoder.layers.0.self_attention.linear_proj.weight"] > 0.75
        assert 0.75 <= res["muon_spectral/sanity_fnorm_ratio/decoder.layers.0.self_attention.linear_proj.weight"] <= 1.15
        assert get_muon_scale_factor(32, 32, mode="spectral") > 1.0  # confirms scaling was non-trivial
    finally:
        monitor.remove_hooks()
        training_logs.reset()


def test_opt_in_registration_expert_filter_and_sharded_skip():
    from emerging_optimizers.orthogonalized_optimizers.muon import Muon

    training_logs.reset()
    model = _build_toy_transformer()

    # "all" must NOT auto-enable muon_spectral (opt-in only).
    md_all = {}
    setup_monitors(model, monitors=["all"], monitor_dict=md_all, monitor_interval=10)
    assert "muon_spectral" not in md_all
    for mon in md_all.values():
        if hasattr(mon, "remove_hooks"):
            mon.remove_hooks()

    # Explicit ["all", "muon_spectral"] MUST enable it with kwargs.
    md_opt = {}
    setup_monitors(
        model,
        monitors=["all", "muon_spectral"],
        monitor_dict=md_opt,
        monitor_interval=10,
        muon_spectral={"every_n_steps": 20, "include_experts": True, "max_experts_per_layer": 1},
    )
    assert "muon_spectral" in md_opt
    assert md_opt["muon_spectral"].effective_interval == 20
    assert md_opt["muon_spectral"].include_experts is True
    for mon in md_opt.values():
        if hasattr(mon, "remove_hooks"):
            mon.remove_hooks()

    # Verify include_experts + max_experts_per_layer=1 + skip_sharded=True
    params = [p for p in model.parameters() if p.ndim == 2]
    opt = Muon(params, lr=1e-2, momentum=0.9, nesterov=False)

    # Mark layer 0 linear_proj as TP-sharded (tp_size=2) -> must be skipped when skip_sharded=True
    class _FakePG:
        def size(self):
            return 2

    class _FakePGColl:
        tp = _FakePG()
        expt_tp = None
        gtp_remat = None
        expt_gtp_remat = None

    opt.pg_collection = _FakePGColl()
    model.decoder.layers[0].self_attention.linear_proj.weight.partition_dim = 0

    mon = MuonSpectralMonitor(
        monitor_interval=1,
        sample_layers=[0],
        include_experts=True,
        max_experts_per_layer=1,
        skip_sharded=True,
        model=model,
    )
    mon.attach_optimizer(opt)
    try:
        for p in params:
            p.grad = torch.randn_like(p) * 0.1
        opt.step()
        res = mon.step()
        e_keys = sorted(k for k in res if k.startswith("muon_spectral/E_diag/"))
        # weight0 included, weight1 capped out, linear_proj skipped because TP-sharded!
        assert "muon_spectral/E_diag/decoder.layers.0.mlp.experts.linear_fc1.weight0" in e_keys
        assert "muon_spectral/E_diag/decoder.layers.0.mlp.experts.linear_fc1.weight1" not in e_keys
        assert "muon_spectral/E_diag/decoder.layers.0.self_attention.linear_proj.weight" not in e_keys
    finally:
        mon.remove_hooks()
        training_logs.reset()


# ---------------------------------------------------------------------------
# 3. Multi-rank Gloo CPU distributed test (LayerWise disjoint ownership)
# ---------------------------------------------------------------------------


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _gloo_worker(rank: int, world_size: int, init_file: str, result_queue):
    from emerging_optimizers.orthogonalized_optimizers.orthogonalized_optimizer import OrthogonalizedOptimizer

    dist.init_process_group(backend="gloo", init_method=f"file://{init_file}", rank=rank, world_size=world_size)
    try:
        training_logs.reset()
        install_gather_fn()

        r = 16
        u = _orthonormal(r, r, seed=101)
        v = _orthonormal(r, r, seed=102)
        sigma = torch.linspace(4.0, 1.0, r)
        W_base = (u * sigma.unsqueeze(0)) @ v.T

        # Full model has 2 layers, but LayerWiseDistributedOptimizer gives rank 0 layer 0 only
        # and rank 1 layer 1 only (disjoint ownership!).
        model = nn.Module()
        model.decoder = nn.Module()
        model.decoder.layers = nn.ModuleList([nn.Module(), nn.Module()])
        p0 = nn.Parameter(W_base.clone())
        p1 = nn.Parameter(W_base.clone())
        model.decoder.layers[0].proj = p0
        model.decoder.layers[1].proj = p1

        # Rank 0: block-orthogonal mix (top 8x8 identity, bottom 8x8 symmetric off-diag)
        # -> exact E_diag=0.5, E_off=0.5, R_skew=0.0 (well-conditioned non-zero off-diag).
        # Rank 1: pure skew rotation -> exact E_diag=0.0, E_off=1.0, R_skew=1.0.
        q_mix = torch.zeros(r, r)
        q_mix[: r // 2, : r // 2] = torch.eye(r // 2)
        q_mix[r // 2 :, r // 2 :] = _sym_offdiag_orthogonal(r // 2)
        M_mix = u @ q_mix @ v.T
        M_skew = u @ _skew_orthogonal(r) @ v.T
        owned_p = p0 if rank == 0 else p1
        fixed_M = M_mix if rank == 0 else M_skew

        opt = OrthogonalizedOptimizer(
            [owned_p],
            lr=1e-3,
            momentum=0.0,
            nesterov=False,
            weight_decay=0.0,
            weight_decay_method="decoupled",
            fp32_matmul_prec="medium",
            scaled_orthogonalize_fn=lambda _g, m=fixed_M: m.clone(),
        )

        # Case A: both ranks own 1 matched param -> global E_diag=0.5, R_skew=0.5, exact per-param
        mon = MuonSpectralMonitor(monitor_interval=1, model=model, sample_layers=[0, 1])
        mon.attach_optimizer(opt)
        owned_p.grad = torch.ones_like(owned_p)
        opt.step()
        mon.step()
        agg_both = training_logs.gather_and_aggregate()
        mon.remove_hooks()
        training_logs.reset()

        # Case B: only rank 0 matches filter (sample_layers=[0]); rank 1 owns 0 matched params -> NO deadlock!
        mon2 = MuonSpectralMonitor(monitor_interval=1, model=model, sample_layers=[0])
        mon2.attach_optimizer(opt)
        owned_p.grad = torch.ones_like(owned_p)
        opt.step()
        mon2.step()
        agg_one = training_logs.gather_and_aggregate()
        mon2.remove_hooks()
        training_logs.reset()

        if rank == 0:
            result_queue.put((agg_both, agg_one))
    finally:
        dist.destroy_process_group()


def test_gloo_disjoint_layerwise_ownership_no_deadlock_and_exact_aggregation():
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    with tempfile.NamedTemporaryFile(delete=True) as f:
        init_file = f.name
    mp.spawn(_gloo_worker, args=(2, init_file, q), nprocs=2, join=True)
    agg_both, agg_one = q.get(timeout=10)

    # Case A: exact global mean across disjointly owned params, and zero-dilution-free per-param tags!
    assert agg_both["muon_spectral/E_diag"] == pytest.approx(0.25, abs=1e-4)
    assert agg_both["muon_spectral/E_off"] == pytest.approx(0.75, abs=1e-4)
    assert agg_both["muon_spectral/R_skew"] == pytest.approx(0.5, abs=1e-4)
    assert agg_both["muon_spectral/E_diag/decoder.layers.0.proj"] == pytest.approx(0.5, abs=1e-4)
    assert agg_both["muon_spectral/E_diag/decoder.layers.1.proj"] == pytest.approx(0.0, abs=1e-4)
    assert agg_both["muon_spectral/R_skew/decoder.layers.0.proj"] == pytest.approx(0.0, abs=1e-4)
    assert agg_both["muon_spectral/R_skew/decoder.layers.1.proj"] == pytest.approx(1.0, abs=1e-4)

    # Case B: rank 1 owned 0 matched params, no deadlock, exact rank-0 values!
    assert agg_one["muon_spectral/E_diag"] == pytest.approx(0.5, abs=1e-4)
    assert agg_one["muon_spectral/E_off"] == pytest.approx(0.5, abs=1e-4)
    assert agg_one["muon_spectral/R_skew"] == pytest.approx(0.0, abs=1e-4)
    assert agg_one["muon_spectral/E_diag/decoder.layers.0.proj"] == pytest.approx(0.5, abs=1e-4)
    assert "muon_spectral/E_diag/decoder.layers.1.proj" not in agg_one
