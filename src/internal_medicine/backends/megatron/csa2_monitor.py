"""CSA2 (Compressed Sparse Attention 2) Health Monitor for Megatron-Bridge.

Designed specifically for DeepSeek-V4.1's CSA2 architecture (replacing ``qk_stats``):
  - Hooks the 8 ``CSA2Indexer`` owners (Full + Reindex layers) to monitor:
      * projection RMS (``idx_q_rms``, ``idx_k_rms``, ``idx_w_rms``)
      * sampled ReLU dead-head rate & zero fraction (``idx_relu_dead_head_rate``, ``idx_relu_zero_frac``)
      * top-k boundary margin & sharpness (``idx_topk_score_mean``, ``idx_topk_boundary_margin``, ``idx_topk_margin_ratio``)
      * selection validity & local-window collapse (``idx_valid_ratio``, ``idx_local_collapse_rate``)
      * candidate-block recall & utilization (``idx_cand_hit_rate``, ``idx_cand_block_util``)
  - Hooks the 4 ``CSA2Compressor`` owners to monitor:
      * latent RMS (``comp_latent_rms``)
      * ratio-2 gate stats (``comp_gate_logit_abs_mean``, ``comp_gate_logit_std``,
        ``comp_gate_entropy``, ``comp_gate_sat_ratio``)

Hard no-op on any model without ``CompressedSparseAttention2`` layers.
Transient VRAM stays < 2 MB (row sampling + chunked key streaming), zero D2H
sync in hooks, CP-safe and PP-safe.
"""

from __future__ import annotations

import logging

import torch
import torch.nn as nn

from .base import TorchProbe
from .csa2_metrics import (
    _strided_row_indices,
    compute_compressor_stats,
    compute_indexer_projection_rms,
    compute_indexer_sampled_scores,
    compute_indexer_selection_stats,
)
from .layer_discovery import find_transformer_layers, is_identity_module, unwrap_layer

logger = logging.getLogger(__name__)

_INDEXER_METRICS = (
    "idx_q_rms",
    "idx_k_rms",
    "idx_w_rms",
    "idx_relu_dead_head_rate",
    "idx_relu_zero_frac",
    "idx_topk_score_mean",
    "idx_topk_boundary_margin",
    "idx_topk_margin_ratio",
    "idx_valid_ratio",
    "idx_local_collapse_rate",
)

_CANDIDATE_METRICS = (
    "idx_cand_hit_rate",
    "idx_cand_block_util",
)

_COMPRESSOR_BASE_METRICS = ("comp_latent_rms",)
_COMPRESSOR_GATE_METRICS = (
    "comp_gate_logit_abs_mean",
    "comp_gate_logit_std",
    "comp_gate_entropy",
    "comp_gate_sat_ratio",
)


class CSA2HealthMonitor(TorchProbe):
    """Monitor CSA2 indexer and compressor health on DeepSeek-V4.1."""

    METRIC_PREFIX = "csa2_health"
    MAX_AGGREGATED = {"idx_relu_dead_head_rate", "idx_local_collapse_rate", "comp_gate_sat_ratio"}
    MIN_AGGREGATED = {"idx_topk_boundary_margin", "idx_cand_hit_rate"}

    def __init__(
        self,
        log_per_layer: bool = True,
        log_global: bool = True,
        monitor_interval: int = 1,
        verbose: bool = False,
        row_samples: int = 32,
        key_chunk: int = 256,
        local_window_tokens: int | None = None,
        hook_timing_enabled: bool = False,
        exclude_families=None,
    ):
        super().__init__(
            exclude_families=exclude_families,
            log_per_layer=log_per_layer,
            log_global=log_global,
            monitor_interval=monitor_interval,
            verbose=verbose,
            hook_timing_enabled=hook_timing_enabled,
        )
        self.row_samples = max(1, int(row_samples))
        self.key_chunk = max(16, int(key_chunk))
        self.local_window_tokens = local_window_tokens
        # (module, attr_name, original_bound_method) for clean restoration.
        self._wrapped: list[tuple[nn.Module, str, object]] = []

    def _init_parallel_state(self):
        try:
            from megatron.core import parallel_state

            if parallel_state.model_parallel_is_initialized():
                self.pp_rank = parallel_state.get_pipeline_model_parallel_rank()
        except ImportError:
            pass

    @staticmethod
    def _is_csa2_core(core_attn: nn.Module | None) -> bool:
        if core_attn is None or is_identity_module(core_attn):
            return False
        if type(core_attn).__name__ == "CompressedSparseAttention2":
            return True
        return hasattr(core_attn, "indexer") and hasattr(core_attn, "compressor")

    def _find_csa2_owners(self, model: nn.Module, layer_offset: int = 0):
        """Return ``[(global_idx, core_attn, indexer, compressor)]`` for CSA2 owners."""
        entries = []
        layers = find_transformer_layers(model)
        for local_idx, layer in layers:
            inner = unwrap_layer(layer)
            attn = getattr(inner, "self_attention", None)
            if is_identity_module(attn):
                attn = getattr(inner, "attention", None)
            core = getattr(attn, "core_attention", None) if not is_identity_module(attn) else None
            if not self._is_csa2_core(core):
                continue
            indexer = getattr(core, "indexer", None)
            compressor = getattr(core, "compressor", None)
            if indexer is None and compressor is None:
                continue
            global_idx = self._resolve_layer_idx(layer, local_idx, len(layers), layer_offset)
            entries.append((global_idx, core, indexer, compressor))
        return entries

    def _prepare_layers(self, model: nn.Module, layer_offset: int = 0):
        entries = self._find_csa2_owners(model, layer_offset=layer_offset)
        for global_idx, core, indexer, compressor in entries:
            if indexer is not None:
                for name in _INDEXER_METRICS:
                    self.declare_layer_metric(global_idx, name)
                if getattr(core, "is_candidate_source", False) or getattr(core, "uses_candidates", False):
                    for name in _CANDIDATE_METRICS:
                        self.declare_layer_metric(global_idx, name)
            if compressor is not None:
                for name in _COMPRESSOR_BASE_METRICS:
                    self.declare_layer_metric(global_idx, name)
                if getattr(compressor, "linear_wgate", None) is not None or getattr(compressor, "compress_ratio", 1) == 2:
                    for name in _COMPRESSOR_GATE_METRICS:
                        self.declare_layer_metric(global_idx, name)
        return entries

    def _attach_hooks(self, targets):
        for global_idx, core, indexer, compressor in targets:
            if compressor is not None and hasattr(compressor, "_project"):
                orig_proj = compressor._project
                compressor._project = self._make_compressor_wrapper(orig_proj, global_idx)
                self._wrapped.append((compressor, "_project", orig_proj))
            if indexer is not None and hasattr(indexer, "forward_with_scores") and hasattr(indexer, "_project_inputs"):
                stash: dict[str, object] = {}
                orig_pi = indexer._project_inputs
                orig_fws = indexer.forward_with_scores
                win_tokens = self.local_window_tokens
                if win_tokens is None:
                    cfg = getattr(core, "config", None) or getattr(indexer, "config", None)
                    win_tokens = int(getattr(cfg, "csa_window_size", None) or getattr(cfg, "window_size", None) or 512)
                indexer._project_inputs = self._make_project_inputs_wrapper(orig_pi, stash)
                indexer.forward_with_scores = self._make_indexer_wrapper(
                    orig_fws, indexer, global_idx, stash, win_tokens
                )
                self._wrapped.append((indexer, "_project_inputs", orig_pi))
                self._wrapped.append((indexer, "forward_with_scores", orig_fws))
        logger.info(f"[CSA2Monitor] Wrapped {len(self._wrapped)} CSA2 methods across {len(targets)} owner layers.")

    def _make_compressor_wrapper(self, orig, layer_idx: int):
        def wrapped(x):
            latent, gate = orig(x)
            if not self._should_monitor():
                return latent, gate
            try:
                with torch.no_grad():
                    stats = compute_compressor_stats(
                        latent.detach(),
                        None if gate is None else gate.detach(),
                    )
                for name, val in stats.items():
                    self.record_layer_metric(layer_idx, name, val)
            except Exception as e:
                if self.verbose:
                    logger.error(f"[CSA2Monitor] Compressor error layer {layer_idx}: {e}")
            return latent, gate

        return wrapped

    def _make_project_inputs_wrapper(self, orig, stash: dict[str, object]):
        def wrapped(*args, **kwargs):
            q, k, weights = orig(*args, **kwargs)
            # Only stash on monitored steps; always keep payload tiny (< 1 MB).
            if self._should_monitor():
                try:
                    with torch.no_grad():
                        qd = q.detach()
                        kd = k.detach()
                        wd = weights.detach()
                        rms = compute_indexer_projection_rms(qd, kd, wd)
                        if qd.ndim == 4:
                            # SBHD: [S, B, H, D] -> batch 0 [S, H, D]
                            q_flat = qd[:, 0]
                            k_flat = kd[:, 0]
                            w_flat = wd[:, 0]
                        else:
                            q_flat = qd
                            k_flat = kd
                            w_flat = wd
                        row_idx = _strided_row_indices(q_flat.shape[0], self.row_samples, q_flat.device)
                        stash["rms"] = rms
                        stash["q_sub"] = q_flat[row_idx]
                        stash["w_sub"] = w_flat[row_idx]
                        stash["k_ref"] = k_flat
                        stash["row_idx"] = row_idx
                except Exception as e:
                    stash.clear()
                    if self.verbose:
                        logger.error(f"[CSA2Monitor] _project_inputs capture error: {e}")
            return q, k, weights

        return wrapped

    def _make_indexer_wrapper(
        self,
        orig,
        indexer: nn.Module,
        layer_idx: int,
        stash: dict[str, object],
        local_window_tokens: int,
    ):
        def wrapped(*args, **kwargs):
            stash.clear()
            try:
                result = orig(*args, **kwargs)
                if not self._should_monitor():
                    return result
                try:
                    indices, _loss_inputs, candidate_blocks = result
                    thd_layout = kwargs.get("thd_layout")
                    compressed_layout = kwargs.get("compressed_layout")
                    if thd_layout is not None and compressed_layout is None:
                        compressed_layout = thd_layout.for_compression(indexer.compress_ratio)
                    cand_in = kwargs.get("candidates")
                    cand = candidate_blocks if candidate_blocks is not None else cand_in

                    with torch.no_grad():
                        rms = stash.get("rms")
                        if isinstance(rms, dict):
                            for name, val in rms.items():
                                self.record_layer_metric(layer_idx, name, val)

                        q_sub = stash.get("q_sub")
                        k_ref = stash.get("k_ref")
                        w_sub = stash.get("w_sub")
                        row_idx = stash.get("row_idx")
                        if (
                            isinstance(q_sub, torch.Tensor)
                            and isinstance(k_ref, torch.Tensor)
                            and isinstance(w_sub, torch.Tensor)
                            and isinstance(row_idx, torch.Tensor)
                        ):
                            score_stats = compute_indexer_sampled_scores(
                                q_sub,
                                k_ref,
                                w_sub,
                                row_idx,
                                topk=int(getattr(indexer, "topk", 512)),
                                compress_ratio=int(getattr(indexer, "compress_ratio", 1)),
                                candidates=cand_in,
                                thd_layout=thd_layout,
                                compressed_layout=compressed_layout,
                                key_chunk=self.key_chunk,
                            )
                            for name, val in score_stats.items():
                                self.record_layer_metric(layer_idx, name, val)

                        if isinstance(indices, torch.Tensor):
                            sel_stats = compute_indexer_selection_stats(
                                indices.detach(),
                                compress_ratio=int(getattr(indexer, "compress_ratio", 1)),
                                local_window_tokens=local_window_tokens,
                                thd_layout=thd_layout,
                                compressed_layout=compressed_layout,
                                candidate_blocks=cand,
                            )
                            for name, val in sel_stats.items():
                                self.record_layer_metric(layer_idx, name, val)
                except Exception as e:
                    if self.verbose:
                        logger.error(f"[CSA2Monitor] Indexer error layer {layer_idx}: {e}")
                return result
            finally:
                stash.clear()

        return wrapped

    def register_hooks(self, model: nn.Module):
        self._init_parallel_state()
        targets = self._prepare_layers(model)
        if not targets:
            return
        self.allocate_buffers(next(model.parameters()).device)
        self._attach_hooks(targets)

    def remove_hooks(self):
        for mod, attr, orig in self._wrapped:
            try:
                delattr(mod, attr)
            except AttributeError:
                setattr(mod, attr, orig)
        self._wrapped = []
        super().remove_hooks()


def setup_csa2_monitor(
    model,
    log_per_layer: bool = True,
    log_global: bool = True,
    monitor_interval: int = 1,
    verbose: bool = False,
    row_samples: int = 32,
    key_chunk: int = 256,
    local_window_tokens: int | None = None,
    hook_timing_enabled: bool = False,
    monitor_dict: dict | None = None,
    exclude_families=None,
):
    """Enable the CSA2 health monitor. No-op on non-CSA2 models."""
    monitor = CSA2HealthMonitor(
        exclude_families=exclude_families,
        log_per_layer=log_per_layer,
        log_global=log_global,
        monitor_interval=monitor_interval,
        verbose=verbose,
        row_samples=row_samples,
        key_chunk=key_chunk,
        local_window_tokens=local_window_tokens,
        hook_timing_enabled=hook_timing_enabled,
    )
    models = [model] if not isinstance(model, list) else model
    monitor._init_parallel_state()

    chunk_targets = []
    layer_offset = 0
    for m in models:
        targets = monitor._prepare_layers(m, layer_offset=layer_offset)
        chunk_targets.append(targets)
        layer_offset += len(find_transformer_layers(m))

    if any(chunk_targets):
        device = next((p.device for m in models for p in m.parameters()), None)
        assert device is not None, "no parameters across model chunks; cannot pick a device"
        monitor.allocate_buffers(device)
        for targets in chunk_targets:
            monitor._attach_hooks(targets)
        if monitor_dict is not None:
            monitor_dict["csa2_health"] = monitor
    else:
        logger.info("[CSA2Monitor] No CompressedSparseAttention2 owners found; skipping.")

    return model
