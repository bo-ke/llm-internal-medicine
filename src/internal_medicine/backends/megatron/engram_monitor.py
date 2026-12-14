"""Engram Health Monitor for DeepSeek-V4.1 (Megatron-Bridge backend).

Monitors the conditional-memory Engram layers (L1 / L14, physical layers 2 / 28):
  - ``gate_mean``, ``gate_std`` — signed-sqrt context gate statistics
  - ``gate_sat_low`` (``< 0.05``), ``gate_sat_high`` (``> 0.95``) — gate saturation rates
  - ``inject_ratio`` — ``||gate * val|| / ||h||`` residual injection magnitude
  - ``wkv_norm``, ``q_weight_norm``, ``k_weight_norm`` — trainable parameter norms (step-level)

Hard no-op on any model without ``layer.engram`` modules. Near-zero overhead
(only 2 layers, chunked FP32 math ~10 MB peak, zero D2H sync in hooks).
"""

from __future__ import annotations

import logging
import weakref

import torch
import torch.nn as nn

from .base import TorchProbe
from .engram_metrics import compute_engram_gate_and_inject_stats, compute_engram_param_norms
from .layer_discovery import find_transformer_layers, unwrap_layer

logger = logging.getLogger(__name__)

_ACTIVATION_METRICS = (
    "gate_mean",
    "gate_std",
    "gate_sat_low",
    "gate_sat_high",
    "inject_ratio",
)

_PARAM_METRICS = (
    "wkv_norm",
    "q_weight_norm",
    "k_weight_norm",
)


class EngramHealthMonitor(TorchProbe):
    """Monitor Engram conditional-memory gates, injection ratio, and parameter norms."""

    METRIC_PREFIX = "engram_health"
    MAX_AGGREGATED = {"gate_sat_low", "gate_sat_high", "inject_ratio"}
    MIN_AGGREGATED: set[str] = set()

    def __init__(
        self,
        log_per_layer: bool = True,
        log_global: bool = True,
        monitor_interval: int = 1,
        verbose: bool = False,
        max_tokens: int = 2048,
        chunk_size: int = 64,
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
        self.max_tokens = max(1, int(max_tokens))
        self.chunk_size = max(1, int(chunk_size))
        self._engram_modules: list[tuple[int, weakref.ref]] = []

    def _init_parallel_state(self):
        try:
            from megatron.core import parallel_state

            if parallel_state.model_parallel_is_initialized():
                self.pp_rank = parallel_state.get_pipeline_model_parallel_rank()
        except ImportError:
            pass

    def _find_engram_layers(self, model: nn.Module, layer_offset: int = 0) -> list[tuple[int, nn.Module]]:
        entries = []
        layers = find_transformer_layers(model)
        for local_idx, layer in layers:
            engram = getattr(layer, "engram", None)
            if engram is None:
                engram = getattr(unwrap_layer(layer), "engram", None)
            if not isinstance(engram, nn.Module):
                continue
            global_idx = self._resolve_layer_idx(layer, local_idx, len(layers), layer_offset)
            entries.append((global_idx, engram))
        return entries

    def _prepare_layers(self, model: nn.Module, layer_offset: int = 0) -> list[tuple[int, nn.Module]]:
        entries = self._find_engram_layers(model, layer_offset=layer_offset)
        for global_idx, _ in entries:
            for name in (*_ACTIVATION_METRICS, *_PARAM_METRICS):
                self.declare_layer_metric(global_idx, name)
        return entries

    def _attach_hooks(self, targets: list[tuple[int, nn.Module]]):
        for layer_idx, engram in targets:
            self._engram_modules.append((layer_idx, weakref.ref(engram)))
            stash: dict[str, object] = {}

            pre_hook = engram.register_forward_pre_hook(
                self._make_pre_hook(stash),
                with_kwargs=True,
            )
            self.hooks.append(pre_hook)

            if hasattr(engram, "wkv") and isinstance(engram.wkv, nn.Module):
                wkv_hook = engram.wkv.register_forward_hook(
                    self.timed_hook("engram_gate", self._make_wkv_hook(layer_idx, engram, stash))
                )
                self.hooks.append(wkv_hook)

            post_hook = engram.register_forward_hook(self._make_post_cleanup_hook(stash))
            self.hooks.append(post_hook)

        logger.info(f"[EngramMonitor] Registered {len(self.hooks)} hooks on {len(targets)} Engram layers.")

    def _make_pre_hook(self, stash: dict[str, object]):
        def hook_fn(_module, args, kwargs=None):
            stash.clear()
            if not self._should_monitor():
                return
            hidden_states = args[0] if args else (kwargs or {}).get("hidden_states")
            token_mask = args[2] if len(args) > 2 else (kwargs or {}).get("token_mask")
            if isinstance(hidden_states, torch.Tensor):
                stash["hidden"] = hidden_states.detach()
                stash["mask"] = token_mask.detach() if isinstance(token_mask, torch.Tensor) else None

        return hook_fn

    def _make_wkv_hook(self, layer_idx: int, engram: nn.Module, stash: dict[str, object]):
        def hook_fn(_module, _inputs, output):
            if not self._should_monitor():
                return
            hidden = stash.get("hidden")
            if not isinstance(hidden, torch.Tensor):
                return
            kv_raw = output[0] if isinstance(output, tuple) else output
            if not isinstance(kv_raw, torch.Tensor):
                return
            try:
                cfg = getattr(engram, "config", None)
                eps = float(getattr(cfg, "layernorm_epsilon", 1e-6) if cfg is not None else 1e-6)
                with torch.no_grad():
                    stats = compute_engram_gate_and_inject_stats(
                        hidden,
                        kv_raw.detach(),
                        engram.q_weight.detach(),
                        engram.k_weight.detach(),
                        n=int(engram.n),
                        hidden_size=int(engram.hidden_size),
                        eps=eps,
                        token_mask=stash.get("mask"),
                        max_tokens=self.max_tokens,
                        chunk_size=self.chunk_size,
                    )
                for name, val in stats.items():
                    self.record_layer_metric(layer_idx, name, val)
            except Exception as e:
                if self.verbose:
                    logger.error(f"[EngramMonitor] Gate hook error layer {layer_idx}: {e}")

        return hook_fn

    @staticmethod
    def _make_post_cleanup_hook(stash: dict[str, object]):
        def hook_fn(_module, _inputs, _output):
            stash.clear()

        return hook_fn

    def _record_param_norms(self):
        with torch.no_grad():
            for layer_idx, ref in self._engram_modules:
                engram = ref()
                if engram is None:
                    continue
                try:
                    for name, val in compute_engram_param_norms(engram).items():
                        self.record_layer_metric(layer_idx, name, val)
                except Exception as e:
                    if self.verbose:
                        logger.error(f"[EngramMonitor] Param norm error layer {layer_idx}: {e}")

    def step(self):
        if self._should_monitor(in_forward=False):
            self._record_param_norms()
        super().step()

    def register_hooks(self, model: nn.Module):
        self._init_parallel_state()
        targets = self._prepare_layers(model)
        if not targets:
            return
        self.allocate_buffers(next(model.parameters()).device)
        self._attach_hooks(targets)

    def remove_hooks(self):
        self._engram_modules = []
        super().remove_hooks()


def setup_engram_monitor(
    model,
    log_per_layer: bool = True,
    log_global: bool = True,
    monitor_interval: int = 1,
    verbose: bool = False,
    max_tokens: int = 2048,
    chunk_size: int = 64,
    hook_timing_enabled: bool = False,
    monitor_dict: dict | None = None,
    exclude_families=None,
):
    """Enable the Engram health monitor. No-op on models without Engram layers."""
    monitor = EngramHealthMonitor(
        exclude_families=exclude_families,
        log_per_layer=log_per_layer,
        log_global=log_global,
        monitor_interval=monitor_interval,
        verbose=verbose,
        max_tokens=max_tokens,
        chunk_size=chunk_size,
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
            monitor_dict["engram_health"] = monitor
    else:
        logger.info("[EngramMonitor] No Engram layers found; skipping.")

    return model
