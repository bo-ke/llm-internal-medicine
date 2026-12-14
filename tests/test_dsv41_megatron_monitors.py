"""Unit tests for DeepSeek-V4.1 Megatron internal_medicine fixes and new monitors.

Covers:
  - P0-1: moe_health zero-copy expert/shared weight norms (no torch.cat, low peak memory)
  - P0-2: massive_act per-token RMS grad-gain hook & chunked/zero-copy metrics
  - P1-3: OptimUpdateMonitor.sampled_this_step
  - P1-4: mhc_health full-recompute / recompute_skip_layers composite guard + single-pass stats
  - P2:   THD zero-padding filtering, aux-loss-off MoE fallback, swiglu_limit clamp rate,
          qk_stats CSA2/CP guards & GQA heads_per_group packed path
  - DSv4.1 monitors: csa2_health (indexer + compressor + L20 candidates + CP THD) and
    engram_health (signed-sqrt gate + inject_ratio + param norms)
  - PP>1 cross-stage gather_and_aggregate
"""

from __future__ import annotations

import importlib
import math
import sys
import tracemalloc
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

importlib.import_module("_backend_env").skip_unless_backend("megatron")

torch = importlib.import_module("torch")
nn = importlib.import_module("torch.nn")

training_logs = importlib.import_module("internal_medicine.core.training_logs").training_logs
moe_metrics = importlib.import_module("internal_medicine.backends.megatron.moe_metrics")
moe_monitor = importlib.import_module("internal_medicine.backends.megatron.moe_monitor")
ma_metrics = importlib.import_module("internal_medicine.backends.megatron.massive_activation_metrics")
ma_monitor = importlib.import_module("internal_medicine.backends.megatron.massive_activation_monitor")
mhc_metrics = importlib.import_module("internal_medicine.backends.megatron.mhc_metrics")
mhc_monitor = importlib.import_module("internal_medicine.backends.megatron.mhc_monitor")
optim_monitor = importlib.import_module("internal_medicine.backends.megatron.optim_update_monitor")
qk_monitor = importlib.import_module("internal_medicine.backends.megatron.qk_monitor")
csa2_metrics = importlib.import_module("internal_medicine.backends.megatron.csa2_metrics")
csa2_monitor = importlib.import_module("internal_medicine.backends.megatron.csa2_monitor")
engram_metrics = importlib.import_module("internal_medicine.backends.megatron.engram_metrics")
engram_monitor = importlib.import_module("internal_medicine.backends.megatron.engram_monitor")
megatron_pkg = importlib.import_module("internal_medicine.backends.megatron")


class _DummyModel(nn.Module):
    """Minimal nn.Module with decoder.layers and real parameters()."""

    def __init__(self, layers, config=None):
        super().__init__()
        self.decoder = nn.Module()
        self.decoder.layers = nn.ModuleList(layers)
        if config is not None:
            self.config = config


# ---------------------------------------------------------------------------
# P0-1 + P2: MoE zero-copy norms, THD padding, aux-loss-off, SwiGLU clamp
# ---------------------------------------------------------------------------


class MoEDSv41Test(unittest.TestCase):
    def setUp(self):
        training_logs.reset()

    def tearDown(self):
        training_logs.reset()

    def test_expert_and_shared_norms_zero_cat_and_exact(self):
        torch.manual_seed(0)
        num_local = 12
        pairs = [(torch.randn(64, 128, dtype=torch.bfloat16), torch.randn(128, 64, dtype=torch.bfloat16)) for _ in range(num_local)]
        ref_norms = torch.stack([torch.cat([w1.flatten(), w2.flatten()]).float().norm() for w1, w2 in pairs])

        with mock.patch.object(torch, "cat", side_effect=AssertionError("torch.cat must not be called")):
            got = moe_metrics.compute_expert_norms(pairs)
            shared_got = moe_metrics.compute_shared_expert_norm([pairs[0][0], pairs[0][1]])

        self.assertAlmostEqual(got["expert_norm_mean"].item(), ref_norms.mean().item(), places=3)
        self.assertAlmostEqual(got["expert_norm_std"].item(), ref_norms.std().item(), places=3)
        self.assertAlmostEqual(got["expert_norm_min"].item(), ref_norms.min().item(), places=3)
        self.assertAlmostEqual(got["expert_norm_max"].item(), ref_norms.max().item(), places=3)
        self.assertAlmostEqual(shared_got.item(), ref_norms[0].item(), places=3)

    def test_expert_norms_transient_memory_is_bounded(self):
        # 16 local experts × 2 × [256, 256] BF16 ≈ 4 MB total; concatenating all 16
        # simultaneously would allocate > 4 MB + FP32 copies. Zero-copy norm should
        # allocate < 1 MB on CPU tracemalloc.
        pairs = [(torch.randn(256, 256, dtype=torch.bfloat16), torch.randn(256, 256, dtype=torch.bfloat16)) for _ in range(16)]
        tracemalloc.start()
        try:
            _ = moe_metrics.compute_expert_norms(pairs)
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        self.assertLess(peak, 2 * 1024 * 1024)

    def test_thd_padding_rows_excluded_from_router_metrics(self):
        # 4 real tokens + 4 zeroed THD padding rows
        real = torch.softmax(torch.randn(4, 8), dim=-1)
        pad = torch.zeros(4, 8)
        combined = torch.cat([real, pad], dim=0)

        ent_real = moe_metrics.compute_router_entropy(real)
        ent_comb = moe_metrics.compute_router_entropy(combined)
        self.assertAlmostEqual(ent_comb.item(), ent_real.item(), places=5)

        ss_real = moe_metrics.compute_topk_score_sum(real, topk=2)
        ss_comb = moe_metrics.compute_topk_score_sum(combined, topk=2)
        # score_sum_min must NOT be pinned to 0.0 by padding rows
        self.assertGreater(ss_comb["score_sum_min"].item(), 0.0)
        for k in ("score_sum_mean", "score_sum_min", "score_sum_max"):
            self.assertAlmostEqual(ss_comb[k].item(), ss_real[k].item(), places=5)

    def test_router_fallback_when_aux_loss_disabled(self):
        class FakeRouter(nn.Module):
            def __init__(self, compact: bool):
                super().__init__()
                self.topk = 2
                self.num_experts = 8
                self.compact = compact
                self.expert_bias = nn.Parameter(torch.zeros(8))

            def forward(self, x):
                logits = torch.randn(x.shape[0], 8)
                probs = torch.softmax(logits, dim=-1)
                routing_map = torch.zeros_like(probs, dtype=torch.bool)
                if self.compact:
                    top_p, top_i = probs.topk(self.topk, dim=-1)
                    return top_p, top_i
                return probs, routing_map

        for compact in (False, True):
            training_logs.reset()
            router = FakeRouter(compact=compact)
            moe = nn.Module()
            moe.router = router
            layer = nn.Module()
            layer.layer_number = 2
            layer.mlp = moe
            model = _DummyModel([layer])
            mon = moe_monitor.MoESpecialistMonitor()
            mon.register_hooks(model)
            _ = router(torch.randn(6, 4))
            mon.step()
            latest = training_logs.get_latest(prefix="moe_health")
            self.assertIn("moe_health/layer_1/score_sum_mean", latest)
            self.assertGreater(latest["moe_health/layer_1/score_sum_mean"], 0.0)
            if not compact:
                self.assertIn("moe_health/layer_1/router_entropy", latest)
            mon.remove_hooks()

    def test_swiglu_clamp_rate_metric_and_hook(self):
        # 4 rows, 8 cols -> x_glu (4 cols), x_lin (4 cols); limit = 10.0
        x_glu = torch.tensor([[12.0, -20.0, 5.0, 10.0]] * 4, dtype=torch.bfloat16)  # 2/4 >= 10 (-20 is NOT clamped!)
        x_lin = torch.tensor([[11.0, -12.0, 3.0, 0.0]] * 4, dtype=torch.bfloat16)  # 2/4 |x| >= 10
        fc1 = torch.cat([x_glu, x_lin], dim=-1)
        rate = moe_metrics.compute_swiglu_clamp_rate(fc1, clamp_value=10.0)
        self.assertAlmostEqual(rate.item(), 0.5, places=5)

        # Hook integration on experts.linear_fc1
        class FakeExperts(nn.Module):
            def __init__(self):
                super().__init__()
                self.config = SimpleNamespace(gated_linear_unit=True, activation_func_clamp_value=10.0, hidden_size=4)
                self.num_local_experts = 1
                self.linear_fc1 = nn.Linear(4, 8, bias=False)
                self.linear_fc1.weight0 = nn.Parameter(torch.ones(8, 4))
                self.linear_fc2 = nn.Module()
                self.linear_fc2.weight0 = nn.Parameter(torch.ones(4, 4))

        experts = FakeExperts()
        with torch.no_grad():
            experts.linear_fc1.weight.fill_(10.0)
        moe = nn.Module()
        moe.router = nn.Linear(4, 4)
        moe.experts = experts
        layer = nn.Module()
        layer.layer_number = 2
        layer.mlp = moe
        model = _DummyModel([layer])

        mon = moe_monitor.MoESpecialistMonitor()
        mon.register_hooks(model)
        _ = experts.linear_fc1(torch.ones(4, 4))
        mon.step()
        latest = training_logs.get_latest(prefix="moe_health")
        self.assertAlmostEqual(latest["moe_health/layer_1/swiglu_clamp_rate"], 1.0, places=5)
        mon.remove_hooks()


# ---------------------------------------------------------------------------
# P0-2 + P2: massive_act low-VRAM hooks & THD padding
# ---------------------------------------------------------------------------


class MassiveActDSv41Test(unittest.TestCase):
    def setUp(self):
        training_logs.reset()

    def tearDown(self):
        training_logs.reset()

    def test_low_vram_metrics_match_fp32_reference(self):
        torch.manual_seed(42)
        pre = torch.randn(300, 1, 64, dtype=torch.bfloat16)
        post = pre * 1.5 + 0.1 * torch.randn_like(pre)
        gin = torch.randn(300, 1, 64, dtype=torch.bfloat16)
        gout = torch.randn(300, 1, 64, dtype=torch.bfloat16)

        # per_channel_max
        ref_pcm = pre.reshape(-1, 64).float().abs().max(dim=0).values
        got_pcm = ma_metrics.compute_per_channel_max(pre)
        self.assertTrue(torch.allclose(got_pcm, ref_pcm, atol=1e-5))

        # activation_scale_stats
        ref_trms = pre.reshape(-1, 64).float().square().mean(-1).sqrt()
        got_scale = ma_metrics.compute_activation_scale_stats(pre)
        self.assertAlmostEqual(got_scale["activation_rms"].item(), ref_trms.square().mean().sqrt().item(), places=4)
        self.assertAlmostEqual(got_scale["activation_rms_std"].item(), ref_trms.std().item(), places=4)

        # spectral_norm_bounds
        ref_pre_rms = pre.reshape(-1, 64).float().square().mean(-1).sqrt()
        ref_post_rms = post.reshape(-1, 64).float().square().mean(-1).sqrt()
        ref_spec = ref_post_rms / ref_pre_rms.clamp(min=1e-8)
        got_spec = ma_metrics.compute_spectral_norm_bounds(pre, post)
        self.assertAlmostEqual(got_spec["spectral_norm_max"].item(), ref_spec.max().item(), places=4)
        self.assertAlmostEqual(got_spec["spectral_norm_min"].item(), ref_spec.min().item(), places=4)

        # grad_gain_bounds
        ref_in = gin.reshape(-1, 64).float().square().mean(-1).sqrt()
        ref_out = gout.reshape(-1, 64).float().square().mean(-1).sqrt()
        ref_gg = ref_in / ref_out.clamp(min=1e-8)
        got_gg = ma_metrics.compute_grad_gain_bounds(gin, gout)
        self.assertAlmostEqual(got_gg["lipschitz_max"].item(), ref_gg.max().item(), places=4)
        self.assertAlmostEqual(got_gg["lipschitz_min"].item(), ref_gg.min().item(), places=4)

        # post_norm_sparsity
        ref_sp = (pre.reshape(-1).float().abs() < 0.5).float().mean()
        got_sp = ma_metrics.compute_post_norm_sparsity(pre, epsilon=0.5)
        self.assertAlmostEqual(got_sp.item(), ref_sp.item(), places=5)

    def test_thd_padding_rows_excluded_in_massive_act(self):
        torch.manual_seed(7)
        real_pre = torch.randn(16, 1, 32, dtype=torch.bfloat16) + 2.0
        real_post = real_pre * 2.0
        pad = torch.zeros(16, 1, 32, dtype=torch.bfloat16)
        comb_pre = torch.cat([real_pre, pad], dim=0)
        comb_post = torch.cat([real_post, pad], dim=0)

        s_real = ma_metrics.compute_spectral_norm_bounds(real_pre, real_post)
        s_comb = ma_metrics.compute_spectral_norm_bounds(comb_pre, comb_post)
        self.assertAlmostEqual(s_comb["spectral_norm_min"].item(), s_real["spectral_norm_min"].item(), places=4)
        self.assertGreater(s_comb["spectral_norm_min"].item(), 1.5)

        sp_real = ma_metrics.compute_post_norm_sparsity(real_pre, epsilon=0.1)
        sp_comb = ma_metrics.compute_post_norm_sparsity(comb_pre, epsilon=0.1)
        self.assertAlmostEqual(sp_comb.item(), sp_real.item(), places=5)

    def test_grad_gain_hook_stores_only_1d_rms_not_full_dy(self):
        class TinyBlock(nn.Module):
            def __init__(self):
                super().__init__()
                self.layer_number = 1
                self.input_layernorm = nn.LayerNorm(32)
                self.proj = nn.Linear(32, 32)

            def forward(self, hidden_states):
                return self.proj(self.input_layernorm(hidden_states))

        block = TinyBlock()
        model = _DummyModel([block])
        mon = ma_monitor.MassiveActivationMonitor(log_lipschitz=True)
        mon.register_hooks(model)

        # Verify save_grad_out stores only a 1D per-token RMS vector (never full dy)
        captured_rms_shapes = []
        orig_from_rms = ma_monitor.compute_grad_gain_bounds_from_rms

        def spy_from_rms(in_rms, out_rms, eps=1e-8):
            captured_rms_shapes.append((tuple(in_rms.shape), tuple(out_rms.shape), out_rms.dtype))
            return orig_from_rms(in_rms=in_rms, out_rms=out_rms, eps=eps)

        x = torch.randn(64, 1, 32, dtype=torch.bfloat16, requires_grad=True)
        block.to(torch.bfloat16)
        with mock.patch.object(ma_monitor, "compute_grad_gain_bounds_from_rms", side_effect=spy_from_rms):
            y = block(x)
            y.float().sum().backward()
        mon.step()
        self.assertEqual(captured_rms_shapes, [((64,), (64,), torch.float32)])
        latest = training_logs.get_latest(prefix="massive_act")
        self.assertIn("massive_act/layer_0/lipschitz_max", latest)
        self.assertIn("massive_act/layer_0/lipschitz_min", latest)
        self.assertGreater(latest["massive_act/layer_0/lipschitz_max"], 0.0)
        mon.remove_hooks()


# ---------------------------------------------------------------------------
# P1-4 + DSv4.1 single-pass mHC tests
# ---------------------------------------------------------------------------


class FakeParamHC(nn.Module):
    def __init__(self, n, layer_number, h_pre, h_post, h_res):
        super().__init__()
        self.n = n
        self.layer_number = layer_number
        self._h_pre = h_pre
        self._h_post = h_post
        self._h_res = h_res
        self.alpha_pre = nn.Parameter(torch.tensor([0.1]))
        self.alpha_post = nn.Parameter(torch.tensor([0.2]))
        self.alpha_res = nn.Parameter(torch.tensor([0.3]))
        self.bias = nn.Parameter(torch.linspace(-0.5, 0.5, 2 * n + n * n))

    def compute_mappings(self, x):
        return self._h_pre, self._h_post, self._h_res


class FakeBoundarySlot(nn.Module):
    def __init__(self, layer_number, hc, has_attn):
        super().__init__()
        self.layer_number = layer_number
        self.hyper_connection = hc
        self.inner_layer = nn.Module()
        self.inner_layer.self_attention = nn.Linear(2, 2) if has_attn else type("IdentityOp", (nn.Module,), {})()


class MHCRecomputeAndSinglePassTest(unittest.TestCase):
    def setUp(self):
        training_logs.reset()
        self._orig_layer = mhc_monitor.HyperConnectionTransformerLayer
        self._orig_mod = mhc_monitor.HyperConnectionModule
        mhc_monitor.HyperConnectionTransformerLayer = type("UnusedLayer", (nn.Module,), {})
        mhc_monitor.HyperConnectionModule = FakeParamHC

    def tearDown(self):
        mhc_monitor.HyperConnectionTransformerLayer = self._orig_layer
        mhc_monitor.HyperConnectionModule = self._orig_mod
        training_logs.reset()

    def _make_hc(self, layer_num, h_res):
        s, b, n, _ = h_res.shape
        return FakeParamHC(
            n=n,
            layer_number=layer_num,
            h_pre=torch.full((s, b, n), 0.5),
            h_post=torch.ones(s, b, n),
            h_res=h_res,
        )

    def test_sinkhorn_ds_err_and_stream_entropy(self):
        n = 4
        eye = torch.eye(n).reshape(1, 1, n, n)
        unif = torch.full((1, 1, n, n), 1.0 / n)
        bad = torch.full((1, 1, n, n), 0.5)  # row sum = 2.0 -> err = 1.0

        self.assertAlmostEqual(mhc_metrics.sinkhorn_ds_error(eye).item(), 0.0, places=6)
        self.assertAlmostEqual(mhc_metrics.sinkhorn_ds_error(unif).item(), 0.0, places=6)
        self.assertAlmostEqual(mhc_metrics.sinkhorn_ds_error(bad).item(), 1.0, places=5)

        self.assertAlmostEqual(mhc_metrics.stream_entropy_norm(eye).item(), 0.0, places=5)
        self.assertAlmostEqual(mhc_metrics.stream_entropy_norm(unif).item(), 1.0, places=5)

    def test_full_recompute_config_disables_composite_keeps_single_layer_and_params(self):
        n = 4
        unif = torch.full((2, 1, n, n), 1.0 / n)
        slots = [
            FakeBoundarySlot(73, self._make_hc(73, unif), has_attn=True),
            FakeBoundarySlot(74, self._make_hc(74, unif), has_attn=False),
        ]
        cfg = SimpleNamespace(recompute_granularity="full", recompute_skip_layers="73,75,77,79")
        model = SimpleNamespace(config=cfg, decoder=SimpleNamespace(layers=nn.ModuleList(slots)))

        mon = mhc_monitor.MHCHealthMonitor()
        targets = mon._prepare_layers(model, chunk_id=0)
        mon.allocate_buffers(torch.device("cpu"))
        mon._attach_hooks(targets)

        # Interleaved order: odd slot 74 (idx 73) first, then even slot 73 (idx 72)
        slots[1].hyper_connection.compute_mappings(torch.randn(2, 1, n * 4))
        slots[0].hyper_connection.compute_mappings(torch.randn(2, 1, n * 4))
        mon.step()

        latest = training_logs.get_latest(prefix="mhc_health")
        # Composite must be suppressed
        self.assertNotIn("mhc_health/layer_72/attn_composite_amax_gain_fwd", latest)
        self.assertNotIn("mhc_health/layer_73/mlp_composite_amax_gain_fwd", latest)
        # Single-layer & param stats must be present and accurate
        self.assertAlmostEqual(latest["mhc_health/layer_72/attn_amax_gain_fwd"], 1.0, places=5)
        self.assertAlmostEqual(latest["mhc_health/layer_72/attn_h_res_ds_err"], 0.0, places=5)
        self.assertAlmostEqual(latest["mhc_health/layer_72/attn_h_res_stream_entropy"], 1.0, places=5)
        self.assertAlmostEqual(latest["mhc_health/layer_72/attn_alpha_pre"], 0.1, places=5)
        self.assertAlmostEqual(latest["mhc_health/layer_73/mlp_alpha_res"], 0.3, places=5)
        self.assertIn("mhc_health/layer_73/mlp_bias_norm", latest)
        mon.remove_hooks()

    def test_runtime_out_of_order_guard_without_config_flag(self):
        n = 4
        eye = torch.eye(n).reshape(1, 1, n, n).expand(2, 1, n, n).contiguous()
        slots = [
            FakeBoundarySlot(1, self._make_hc(1, eye), has_attn=True),
            FakeBoundarySlot(2, self._make_hc(2, eye), has_attn=False),
            FakeBoundarySlot(3, self._make_hc(3, eye), has_attn=True),
            FakeBoundarySlot(4, self._make_hc(4, eye), has_attn=False),
        ]
        # No config on model -> tests dynamic runtime detection
        model = SimpleNamespace(decoder=SimpleNamespace(layers=nn.ModuleList(slots)))
        mon = mhc_monitor.MHCHealthMonitor()
        targets = mon._prepare_layers(model, chunk_id=0)
        mon.allocate_buffers(torch.device("cpu"))
        mon._attach_hooks(targets)

        # Simulate reverse recompute: 4 -> 3 -> 2 -> 1
        for slot in reversed(slots):
            slot.hyper_connection.compute_mappings(torch.randn(2, 1, n * 4))
        mon.step()

        latest = training_logs.get_latest(prefix="mhc_health")
        for idx, comp in ((0, "attn"), (1, "mlp"), (2, "attn"), (3, "mlp")):
            self.assertNotIn(f"mhc_health/layer_{idx}/{comp}_composite_amax_gain_fwd", latest)
            self.assertIn(f"mhc_health/layer_{idx}/{comp}_amax_gain_fwd", latest)
        mon.remove_hooks()


# ---------------------------------------------------------------------------
# P1-3: OptimUpdateMonitor.sampled_this_step
# ---------------------------------------------------------------------------


class OptimSampledFlagTest(unittest.TestCase):
    def test_sampled_this_step_tracks_monitor_interval(self):
        mon = optim_monitor.OptimUpdateMonitor(monitor_interval=3)
        flags = []
        for _ in range(6):
            mon.step()
            flags.append(mon.sampled_this_step)
        self.assertEqual(flags, [True, False, False, True, False, False])


# ---------------------------------------------------------------------------
# P2: qk_stats CSA2 & CP guards
# ---------------------------------------------------------------------------


class QKStatsGuardsTest(unittest.TestCase):
    def setUp(self):
        training_logs.reset()

    def tearDown(self):
        training_logs.reset()

    def test_qk_monitor_skips_csa2_layers(self):
        CompressedSparseAttention2 = type("CompressedSparseAttention2", (nn.Module,), {})
        attn = nn.Module()
        attn.core_attention = CompressedSparseAttention2()
        layer = nn.Module()
        layer.layer_number = 1
        layer.self_attention = attn
        model = SimpleNamespace(decoder=SimpleNamespace(layers=nn.ModuleList([layer])))

        mon = qk_monitor.QKStatsMonitor()
        self.assertEqual(mon._find_attention_layers(model), [])

    def test_qk_monitor_skips_packed_under_cp(self):
        class DummyCore(nn.Module):
            def forward(self, q, k, v, packed_seq_params=None):
                return q

        attn = nn.Module()
        attn.core_attention = DummyCore()
        layer = nn.Module()
        layer.layer_number = 1
        layer.self_attention = attn
        layer.dummy_p = nn.Parameter(torch.zeros(1))
        model = _DummyModel([layer])

        mon = qk_monitor.QKStatsMonitor(use_triton=False)
        mon.register_hooks(model)
        mon.cp_size = 4
        q = torch.randn(8, 4, 8)
        k = torch.randn(8, 2, 8)
        psp = SimpleNamespace(cu_seqlens_q=torch.tensor([0, 32], dtype=torch.int32))
        _ = attn.core_attention(q, k, k, packed_seq_params=psp)
        mon.step()
        self.assertEqual(training_logs.get_latest(prefix="qk_stats"), {})
        mon.remove_hooks()


# ---------------------------------------------------------------------------
# DSv4.1 new monitors: csa2_health & engram_health
# ---------------------------------------------------------------------------


class CSA2HealthMonitorTest(unittest.TestCase):
    def setUp(self):
        training_logs.reset()

    def tearDown(self):
        training_logs.reset()

    def test_csa2_sampled_scores_match_bruteforce_and_handle_thd_cp(self):
        torch.manual_seed(11)
        t_loc, c_glob, n_heads, head_dim, topk = 16, 40, 4, 8, 6
        q = torch.randn(t_loc, n_heads, head_dim)
        k = torch.randn(c_glob, head_dim)
        w = torch.rand(t_loc, n_heads) + 0.1
        # Simulate CP rank 1 owning global positions [20..35] of one sequence (length 40)
        thd_layout = SimpleNamespace(
            valid_tokens=torch.ones(t_loc, dtype=torch.bool),
            sequence_ids=torch.zeros(t_loc, dtype=torch.int32),
            position_ids=torch.arange(20, 20 + t_loc, dtype=torch.int32),
        )
        compressed_layout = SimpleNamespace(
            valid_groups=torch.ones(c_glob, dtype=torch.bool),
            sequence_ids=torch.zeros(c_glob, dtype=torch.int32),
            position_ids=torch.arange(0, c_glob, dtype=torch.int32),
            cu_seqlens_padded=torch.tensor([0, c_glob], dtype=torch.int32),
        )
        row_idx = torch.arange(t_loc, dtype=torch.long)

        got = csa2_metrics.compute_indexer_sampled_scores(
            q, k, w, row_idx, topk=topk, compress_ratio=1,
            thd_layout=thd_layout, compressed_layout=compressed_layout, key_chunk=7,
        )

        # Brute-force reference
        w_scaled = w * (head_dim**-0.5 * n_heads**-0.5)
        dots = torch.einsum("thd,cd->thc", q, k)
        valid = compressed_layout.position_ids[None, :] <= thd_layout.position_ids[:, None]
        scores = (dots.relu() * w_scaled.unsqueeze(-1)).sum(dim=1).masked_fill(~valid, float("-inf"))
        top = scores.topk(topk + 1, dim=-1).values
        ref_margin = (top[:, topk - 1] - top[:, topk]).mean().item()
        ref_dead = ((~((dots > 0) & valid.unsqueeze(1)).any(dim=-1)).float().mean().item())

        self.assertAlmostEqual(got["idx_topk_boundary_margin"].item(), ref_margin, places=5)
        self.assertAlmostEqual(got["idx_relu_dead_head_rate"].item(), ref_dead, places=5)

    def test_csa2_sampled_scores_respects_candidate_blocks_mask(self):
        torch.manual_seed(17)
        t_loc, c_glob, n_heads, head_dim, topk, block_size = 8, 32, 4, 8, 4, 4
        q = torch.randn(t_loc, n_heads, head_dim)
        k = torch.randn(c_glob, head_dim)
        w = torch.rand(t_loc, n_heads) + 0.1
        thd_layout = SimpleNamespace(
            valid_tokens=torch.ones(t_loc, dtype=torch.bool),
            sequence_ids=torch.zeros(t_loc, dtype=torch.int32),
            position_ids=torch.arange(20, 20 + t_loc, dtype=torch.int32),
        )
        compressed_layout = SimpleNamespace(
            valid_groups=torch.ones(c_glob, dtype=torch.bool),
            sequence_ids=torch.zeros(c_glob, dtype=torch.int32),
            position_ids=torch.arange(0, c_glob, dtype=torch.int32),
            cu_seqlens_padded=torch.tensor([0, c_glob], dtype=torch.int32),
        )
        # Restrict each query to candidate blocks {1, 3} (keys 4..7 and 12..15)
        cand = SimpleNamespace(
            indices=torch.tensor([[1, 3]] * t_loc, dtype=torch.int32),
            lengths=torch.full((t_loc,), 2, dtype=torch.int32),
            block_size=block_size,
        )
        row_idx = torch.arange(t_loc, dtype=torch.long)

        got = csa2_metrics.compute_indexer_sampled_scores(
            q, k, w, row_idx, topk=topk, compress_ratio=1,
            candidates=cand, thd_layout=thd_layout, compressed_layout=compressed_layout, key_chunk=5,
        )

        # Brute-force reference with candidate block mask
        w_scaled = w * (head_dim**-0.5 * n_heads**-0.5)
        dots = torch.einsum("thd,cd->thc", q, k)
        causal = compressed_layout.position_ids[None, :] <= thd_layout.position_ids[:, None]
        k_blocks = compressed_layout.position_ids // block_size
        cand_mask = ((k_blocks[None, :, None] == cand.indices[:, None, :]) & (cand.indices[:, None, :] >= 0)).any(-1)
        valid = causal & cand_mask
        scores = (dots.relu() * w_scaled.unsqueeze(-1)).sum(dim=1).masked_fill(~valid, float("-inf"))
        top = scores.topk(topk + 1, dim=-1).values
        ref_margin = (top[:, topk - 1] - top[:, topk]).mean().item()
        ref_topk_mean = top[:, :topk].mean().item()

        self.assertAlmostEqual(got["idx_topk_boundary_margin"].item(), ref_margin, places=5)
        self.assertAlmostEqual(got["idx_topk_score_mean"].item(), ref_topk_mean, places=5)

    def test_csa2_indexer_monitor_error_does_not_crash_forward(self):
        class FakeIndexer(nn.Module):
            def __init__(self):
                super().__init__()
                self.compress_ratio = 1
                self.topk = 4
                self.p = nn.Parameter(torch.zeros(1))

            def _project_inputs(self, x, qr, latent, rope, **kwargs):
                return torch.randn(8, 4, 8), torch.randn(8, 8), torch.rand(8, 4)

            def forward_with_scores(self, x, qr, latent, rope, **kwargs):
                self._project_inputs(x, qr, latent, rope, **kwargs)
                return torch.zeros(8, 4, dtype=torch.int32), None, None

        CompressedSparseAttention2 = type("CompressedSparseAttention2", (nn.Module,), {})
        core = CompressedSparseAttention2()
        core.indexer = FakeIndexer()
        core.compressor = None
        attn = nn.Module()
        attn.core_attention = core
        layer = nn.Module()
        layer.layer_number = 5
        layer.self_attention = attn
        model = _DummyModel([layer])

        mdict = {}
        csa2_monitor.setup_csa2_monitor(model, monitor_dict=mdict)
        with mock.patch.object(csa2_monitor, "compute_indexer_sampled_scores", side_effect=RuntimeError("boom")):
            indices, loss_in, cand = core.indexer.forward_with_scores(
                torch.randn(8, 1, 8), torch.randn(8, 1, 8), None, None
            )
        self.assertEqual(tuple(indices.shape), (8, 4))
        self.assertIsNone(loss_in)
        self.assertIsNone(cand)
        mdict["csa2_health"].remove_hooks()

    def test_csa2_monitor_end_to_end_and_noop(self):
        class FakeCompressor(nn.Module):
            def __init__(self):
                super().__init__()
                self.compress_ratio = 2
                self.linear_wgate = nn.Linear(8, 8, bias=False)

            def _project(self, x):
                return torch.randn(x.shape[0], 1, 8), torch.randn(x.shape[0], 1, 8) * 3.0

        class FakeIndexer(nn.Module):
            def __init__(self):
                super().__init__()
                self.compress_ratio = 1
                self.topk = 4
                self.p = nn.Parameter(torch.zeros(1))

            def _project_inputs(self, x, qr, latent, rope, **kwargs):
                return torch.randn(16, 4, 8), torch.randn(16, 8), torch.rand(16, 4)

            def forward_with_scores(self, x, qr, latent, rope, **kwargs):
                q, k, w = self._project_inputs(x, qr, latent, rope, **kwargs)
                indices = torch.arange(4).unsqueeze(0).expand(16, 4).to(torch.int32)
                cand = SimpleNamespace(
                    indices=torch.tensor([[0, 1]] * 16, dtype=torch.int32),
                    lengths=torch.full((16,), 2, dtype=torch.int32),
                    block_size=4,
                )
                return indices, None, cand

        CompressedSparseAttention2 = type("CompressedSparseAttention2", (nn.Module,), {})
        core = CompressedSparseAttention2()
        core.indexer = FakeIndexer()
        core.compressor = FakeCompressor()
        core.is_candidate_source = True
        core.uses_candidates = False
        attn = nn.Module()
        attn.core_attention = core
        layer = nn.Module()
        layer.layer_number = 5  # global idx 4
        layer.self_attention = attn
        model = _DummyModel([layer])

        mdict = {}
        csa2_monitor.setup_csa2_monitor(model, monitor_dict=mdict)
        self.assertIn("csa2_health", mdict)

        core.compressor._project(torch.randn(16, 1, 8))
        core.indexer.forward_with_scores(torch.randn(16, 1, 8), torch.randn(16, 1, 8), None, None)
        mdict["csa2_health"].step()

        latest = training_logs.get_latest(prefix="csa2_health")
        for key in (
            "idx_q_rms", "idx_k_rms", "idx_w_rms", "idx_relu_dead_head_rate",
            "idx_topk_boundary_margin", "idx_valid_ratio", "idx_local_collapse_rate",
            "idx_cand_hit_rate", "idx_cand_block_util",
            "comp_latent_rms", "comp_gate_entropy", "comp_gate_sat_ratio",
        ):
            self.assertIn(f"csa2_health/layer_4/{key}", latest)
        self.assertAlmostEqual(latest["csa2_health/layer_4/idx_cand_hit_rate"], 1.0, places=5)
        mdict["csa2_health"].remove_hooks()

        # No-op on plain model
        plain = _DummyModel([nn.Linear(4, 4)])
        mdict2 = {}
        csa2_monitor.setup_csa2_monitor(plain, monitor_dict=mdict2)
        self.assertEqual(mdict2, {})


class EngramHealthMonitorTest(unittest.TestCase):
    def setUp(self):
        training_logs.reset()

    def tearDown(self):
        training_logs.reset()

    def test_engram_metrics_match_signed_sqrt_reference_and_monitor_e2e(self):
        torch.manual_seed(3)
        seq, bsz, n, h = 12, 1, 4, 16

        class FakeEngram(nn.Module):
            def __init__(self):
                super().__init__()
                self.n = n
                self.hidden_size = h
                self.config = SimpleNamespace(layernorm_epsilon=1e-6)
                self.wkv = nn.Linear(8, (n + 1) * h, bias=False)
                self.q_weight = nn.Parameter(torch.ones(n * h))
                self.k_weight = nn.Parameter(torch.ones(n * h))

            def forward(self, hidden_states, hash_ids, token_mask=None):
                emb = torch.randn(bsz, seq, 8)
                kv = self.wkv(emb).transpose(0, 1)
                return hidden_states + 0.0 * kv[..., : n * h]

        engram = FakeEngram()
        layer = nn.Module()
        layer.layer_number = 3  # physical layer 2 (L1)
        layer.engram = engram
        model = _DummyModel([layer])

        # Direct reference check against engram.py:_engram_gate_chunk formula
        hidden = torch.randn(seq, bsz, n * h, dtype=torch.bfloat16)
        kv_raw = torch.randn(bsz, seq, (n + 1) * h, dtype=torch.bfloat16)
        got = engram_metrics.compute_engram_gate_and_inject_stats(
            hidden, kv_raw, engram.q_weight, engram.k_weight, n=n, hidden_size=h, eps=1e-6, chunk_size=4
        )
        key_c, val_c = kv_raw.transpose(0, 1).split([n * h, h], dim=-1)
        key_c = key_c.float().unflatten(-1, (n, h))
        h_c = hidden.float().unflatten(-1, (n, h))
        rstd = (h_c.square().mean(-1) + 1e-6).rsqrt() * (key_c.square().mean(-1) + 1e-6).rsqrt()
        gamma = (engram.q_weight.float() * engram.k_weight.float()).view(n, h)
        dot = (h_c * gamma * key_c).sum(-1) * rstd * (h**-0.5)
        ref_gate = torch.sigmoid(torch.copysign(dot.abs().clamp_min(1e-6).sqrt(), dot))
        ref_inj = (ref_gate.unsqueeze(-1) * val_c.float().unsqueeze(-2)).norm() / h_c.norm()

        self.assertAlmostEqual(got["gate_mean"].item(), ref_gate.mean().item(), places=5)
        self.assertAlmostEqual(got["inject_ratio"].item(), ref_inj.item(), places=4)

        # End-to-end hook + step param norms
        mdict = {}
        engram_monitor.setup_engram_monitor(model, monitor_dict=mdict)
        self.assertIn("engram_health", mdict)
        _ = engram(hidden, torch.zeros(bsz, seq, 1, dtype=torch.long))
        mdict["engram_health"].step()
        latest = training_logs.get_latest(prefix="engram_health")
        for key in ("gate_mean", "gate_std", "gate_sat_low", "gate_sat_high", "inject_ratio", "wkv_norm", "q_weight_norm", "k_weight_norm"):
            self.assertIn(f"engram_health/layer_2/{key}", latest)
        self.assertAlmostEqual(latest["engram_health/layer_2/q_weight_norm"], math.sqrt(n * h), places=4)
        mdict["engram_health"].remove_hooks()

        # No-op on plain model
        plain = _DummyModel([nn.Linear(4, 4)])
        mdict2 = {}
        engram_monitor.setup_engram_monitor(plain, monitor_dict=mdict2)
        self.assertEqual(mdict2, {})


# ---------------------------------------------------------------------------
# PP>1 cross-stage gather_and_aggregate
# ---------------------------------------------------------------------------


class MultiStagePPGatherTest(unittest.TestCase):
    def setUp(self):
        training_logs.reset()
        self._orig_gather = getattr(training_logs, "_gather_fn", None)

    def tearDown(self):
        training_logs.set_gather_fn(self._orig_gather)
        training_logs.reset()

    def test_pp_cross_stage_gather_merges_all_stages(self):
        # Stage 0 owns L0..L5 (with engram L2, csa2 L4, mhc L0); Stage 11 owns L72..L79 (with moe L79, massive_act L79)
        stage0 = {
            "engram_health/layer_2/gate_mean": 0.42,
            "engram_health/global_inject_ratio": 1.10,
            "engram_health/global_gate_sat_low": 0.85,
            "csa2_health/layer_4/idx_topk_boundary_margin": 0.15,
            "csa2_health/global_idx_relu_dead_head_rate": 0.065,
            "csa2_health/global_idx_topk_boundary_margin": 0.0003,
            "mhc_health/layer_0/attn_amax_gain_fwd": 1.01,
            "massive_act/global_channel_max": 12.0,
        }
        stage11 = {
            "engram_health/global_inject_ratio": 0.36,
            "engram_health/global_gate_sat_low": 0.99,
            "csa2_health/global_idx_relu_dead_head_rate": 0.010,
            "csa2_health/global_idx_topk_boundary_margin": 0.0008,
            "moe_health/layer_79/expert_norm_mean": 5.5,
            "massive_act/layer_79/lipschitz_max": 1.8,
            "massive_act/global_channel_max": 25.0,
        }
        training_logs.set_gather_fn(lambda _local: [stage0, stage11])
        training_logs.update(**stage11)

        agg = training_logs.gather_and_aggregate()
        self.assertAlmostEqual(agg["engram_health/layer_2/gate_mean"], 0.42)
        self.assertAlmostEqual(agg["csa2_health/layer_4/idx_topk_boundary_margin"], 0.15)
        self.assertAlmostEqual(agg["mhc_health/layer_0/attn_amax_gain_fwd"], 1.01)
        self.assertAlmostEqual(agg["moe_health/layer_79/expert_norm_mean"], 5.5)
        self.assertAlmostEqual(agg["massive_act/layer_79/lipschitz_max"], 1.8)
        # MAX_AGGREGATED / MIN_AGGREGATED reduce across PP stages by max/min, not mean
        self.assertAlmostEqual(agg["massive_act/global_channel_max"], 25.0)
        self.assertAlmostEqual(agg["engram_health/global_inject_ratio"], 1.10)
        self.assertAlmostEqual(agg["engram_health/global_gate_sat_low"], 0.99)
        self.assertAlmostEqual(agg["csa2_health/global_idx_relu_dead_head_rate"], 0.065)
        self.assertAlmostEqual(agg["csa2_health/global_idx_topk_boundary_margin"], 0.0003)

    def test_csa2_and_engram_max_min_cross_rank_contract(self):
        for cls in (csa2_monitor.CSA2HealthMonitor, engram_monitor.EngramHealthMonitor):
            for name in cls.MAX_AGGREGATED:
                for key in (f"{cls.METRIC_PREFIX}/layer_0/{name}", f"{cls.METRIC_PREFIX}/global_{name}"):
                    self.assertTrue(training_logs._is_max_metric(key), key)
                    self.assertFalse(training_logs._is_min_metric(key), key)
            for name in cls.MIN_AGGREGATED:
                for key in (f"{cls.METRIC_PREFIX}/layer_0/{name}", f"{cls.METRIC_PREFIX}/global_{name}"):
                    self.assertTrue(training_logs._is_min_metric(key), key)
                    self.assertFalse(training_logs._is_max_metric(key), key)

    def test_registry_exposes_new_monitors(self):
        self.assertIn("csa2_health", megatron_pkg._MONITOR_MAP)
        self.assertIn("engram_health", megatron_pkg._MONITOR_MAP)


if __name__ == "__main__":
    unittest.main()
