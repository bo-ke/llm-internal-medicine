"""Low-frequency spectral alignment monitor for Muon / Muon-Hyperball optimizers.

Measures the spectral alignment between each sampled 2D FP32 master weight ``W`` and its
post-Newton-Schulz unit-polar update ``M`` by wrapping ``orthogonalize()`` on
``OrthogonalizedOptimizer`` / ``TensorParallelMuon`` (before LR, Hyperball rescaling,
MuonGS radial projection, or retraction mutate ``orth_grad``).

Design properties:
- **Zero-invasive**: runs under ``torch.no_grad()`` and never mutates ``p`` or ``orth_grad``.
- **Scale recovery**: ``TensorParallelMuon`` / ``Muon`` multiply Newton-Schulz output by
  ``get_muon_scale_factor(m, n, scale_mode) * extra_scale_factor`` inside ``orthogonalize()``.
  The monitor reads ``scale_mode`` and ``extra_scale_factor`` from ``scaled_orthogonalize_fn``
  (cached per optimizer instance, fallback ``1.0``) and divides them out on a read-only FP32
  copy so ``M`` is unit-polar (``sanity_fnorm_ratio ≈ 1.0``).
- **Split-QKV aware**: when ``opt.split_qkv`` is enabled on a QKV weight, both ``W`` and
  ``orth_grad`` are split identically via ``qkv_split_shapes`` and logged as ``<name>.q``,
  ``<name>.k``, ``<name>.v`` with each slice's own scale factor divided out.
- **Distributed & deadlock-free**: under ``LayerWiseDistributedOptimizer``, each 2D weight
  lives whole on one owning DP / expert-DP rank. Each rank runs SVD locally only on matched
  parameters it owns (zero collectives inside ``orthogonalize()``). TP/ETP/GTP-sharded
  parameters are skipped by default (``skip_sharded=True``) with a one-time warning.
  In ``step()``, one lockstep world ``all_reduce(SUM)`` computes the exact unweighted global
  mean across all sampled matrices, while per-param tags reduce via
  ``training_logs.gather_and_aggregate()`` without zero-dilution.
"""

from __future__ import annotations

import inspect
import logging
import re
from typing import Any

import torch
import torch.distributed as dist

from ...core.training_logs import training_logs
from .muon_spectral_metrics import compute_muon_spectral_metrics, spectral_metric_keys
from .optim_update_monitor import _strip_module_prefix

logger = logging.getLogger(__name__)

METRIC_PREFIX = "muon_spectral"

_LAYER_IDX_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.")
_EXPERT_WEIGHT_IDX_RE = re.compile(r"\.weight(\d+)$")


def _muon_scale_factor(size_out: int, size_in: int, mode: str | None) -> float:
    """Match ``emerging_optimizers.orthogonalized_optimizers.muon.get_muon_scale_factor``."""
    if mode is None:
        return 1.0
    if mode == "shape_scaling":
        return float(max(1.0, size_out / size_in) ** 0.5)
    if mode == "spectral":
        return float(max(size_out, size_in) ** 0.5)
    if mode == "unit_rms_norm":
        return float((size_out / size_in) ** 0.5)
    try:
        from emerging_optimizers.orthogonalized_optimizers.muon import get_muon_scale_factor

        return float(get_muon_scale_factor(size_out, size_in, mode=mode))
    except Exception:
        return 1.0


def _pg_size(group) -> int:
    if group is None:
        return 1
    if hasattr(group, "size"):
        try:
            return int(group.size())
        except Exception:
            pass
    if dist.is_available() and dist.is_initialized():
        try:
            return int(dist.get_world_size(group))
        except Exception:
            pass
    return 1


def _sharding_axes(opt, p: torch.Tensor) -> list[str]:
    """Return active model-parallel sharding axes for ``p`` (matches ``TensorParallelMuon``)."""
    pg_collection = getattr(opt, "pg_collection", None)
    if pg_collection is None:
        return []
    is_expert = bool(getattr(p, "expert_tp", False))
    axes: list[str] = []

    partition_dim = getattr(p, "partition_dim", None)
    if partition_dim is not None and partition_dim != -1:
        tp_group = getattr(pg_collection, "expt_tp" if is_expert else "tp", None)
        tp_size = _pg_size(tp_group)
        if tp_size > 1:
            axes.append(f"{'expt_tp' if is_expert else 'tp'}={tp_size}")

    if getattr(p, "is_gtp_weight_remat", False):
        attr = "expt_gtp_remat" if is_expert else "gtp_remat"
        gtp_group = getattr(pg_collection, attr, None)
        gtp_size = _pg_size(gtp_group)
        if gtp_size > 1:
            axes.append(f"{attr}={gtp_size}")

    return axes


def _is_expert_param(name: str, p: torch.Tensor) -> bool:
    return (
        ".experts." in name
        or ".local_experts." in name
        or bool(getattr(p, "expert_tp", False))
        or not bool(getattr(p, "allreduce", True))
    )


def _extract_layer_idx(name: str) -> int | None:
    m = _LAYER_IDX_RE.search(name)
    return int(m.group(1)) if m is not None else None


def _extract_expert_idx(name: str) -> int | None:
    m = _EXPERT_WEIGHT_IDX_RE.search(name)
    if m is not None:
        return int(m.group(1))
    m_local = re.search(r"\.local_experts\.(\d+)\.", name)
    return int(m_local.group(1)) if m_local is not None else None


class MuonSpectralMonitor:
    """Low-frequency diagnostic monitor for spectral alignment of Muon polarized updates."""

    def __init__(
        self,
        monitor_interval: int = 1,
        every_n_steps: int | None = None,
        param_patterns: list[str] | tuple[str, ...] | None = None,
        sample_layers: list[int] | tuple[int, ...] | None = None,
        include_experts: bool = False,
        max_experts_per_layer: int | None = 1,
        max_params_per_rank: int | None = None,
        topk: int = 8,
        eps: float = 1e-12,
        split_qkv: bool = True,
        skip_sharded: bool = True,
        log_per_param: bool = True,
        verbose: bool = False,
        model=None,
    ):
        self.monitor_interval = int(monitor_interval or 0)
        self.every_n_steps = int(every_n_steps) if every_n_steps is not None else None
        self.effective_interval = (
            self.every_n_steps if self.every_n_steps is not None else self.monitor_interval
        )
        if (
            self.every_n_steps is not None
            and self.monitor_interval > 0
            and self.every_n_steps % self.monitor_interval != 0
        ):
            logger.warning(
                "[MuonSpectralMonitor] every_n_steps=%d is not a multiple of monitor_interval=%d; "
                "metrics logged on non-aligned steps may be cleared before TensorBoard flush.",
                self.every_n_steps,
                self.monitor_interval,
            )

        self.param_patterns = list(param_patterns) if param_patterns is not None else None
        self._compiled_patterns = [re.compile(pat) for pat in self.param_patterns] if self.param_patterns else None
        self.sample_layers = list(sample_layers) if sample_layers is not None else None
        self._sample_layer_set: set[int] | None = (
            {int(idx) for idx in self.sample_layers} if self.sample_layers is not None else None
        )
        self.include_experts = bool(include_experts)
        self.max_experts_per_layer = max_experts_per_layer
        self.max_params_per_rank = max_params_per_rank
        self.topk = int(topk)
        self.eps = float(eps)
        self.split_qkv = bool(split_qkv)
        self.skip_sharded = bool(skip_sharded)
        self.log_per_param = bool(log_per_param)
        self.verbose = bool(verbose)
        self._model = model

        self._metric_keys = spectral_metric_keys(self.topk)
        self.step_count = 0
        self.latest: dict[str, float] = {}
        self._pending: list[tuple[str, dict[str, float]]] = []
        self._step_recorded_count = 0

        self._patched: list[tuple[Any, str, Any, bool]] = []
        self._in_orthogonalize = 0
        self._model_param_name_by_id: dict[int, str] = {}
        self._main_id_to_name: dict[int, str] = {}
        self._registered_wrappers: set[int] = set()
        self._name_map_built = False
        self._auto_layers_resolved = False
        self._scaling_cache: dict[int, tuple[str | None, float]] = {}
        self._warned_sharded = False

    def _should_monitor(self) -> bool:
        if not self.effective_interval:
            return False
        return self.step_count % self.effective_interval == 0

    def attach_optimizer(self, optimizer) -> bool:
        """Attach directly to an optimizer (unwrapping Chained/LayerWise/Float16 wrappers)."""
        self._ensure_name_map()
        for opt in self._iter_optimizers(optimizer):
            self._register_wrapper_main_map(opt)
            inner = getattr(opt, "optimizer", opt)
            self._wrap_orthogonalize(inner, instance_level=True)
        return bool(self._patched)

    def attach_optimizer_classes(self) -> bool:
        """Patch Muon ``orthogonalize`` + Megatron mixed-precision wrapper classes.

        Matches ``OptimUpdateMonitor.attach_optimizer_classes()`` so setup can run from the
        model-side ``setup_internal_medicine`` entry point before optimizers are constructed.
        """
        # 1. Patch Muon orthogonalize on base and Megatron subclasses.
        orth_classes = []
        try:
            from emerging_optimizers.orthogonalized_optimizers.orthogonalized_optimizer import (
                OrthogonalizedOptimizer,
            )

            orth_classes.append(OrthogonalizedOptimizer)
        except ImportError:
            pass
        try:
            from megatron.core.optimizer.emerging_optimizers import TensorParallelMuon

            orth_classes.append(TensorParallelMuon)
        except ImportError:
            pass
        for cls in orth_classes:
            self._wrap_orthogonalize(cls, instance_level=False)

        # 2. Patch mixed-precision step_with_ready_grads so id(fp32_main) -> model_param name
        #    is populated before inner optimizer.step() runs on the very first monitor step.
        wrapper_classes = []
        try:
            from megatron.core.optimizer.optimizer import MixedPrecisionOptimizer

            wrapper_classes.append(MixedPrecisionOptimizer)
        except ImportError:
            pass
        try:
            from megatron.core.optimizer.distrib_optimizer import DistributedOptimizer

            wrapper_classes.append(DistributedOptimizer)
        except ImportError:
            pass
        for cls in wrapper_classes:
            self._wrap_pre_step_mapper(cls, "step_with_ready_grads", instance_level=False)

        if not self._patched:
            logger.warning(
                "[MuonSpectralMonitor] neither emerging_optimizers nor TensorParallelMuon available; monitor inactive"
            )
        return bool(self._patched)

    def _iter_optimizers(self, optimizer):
        chained = getattr(optimizer, "chained_optimizers", None)
        if chained:
            for opt in chained:
                yield from self._iter_optimizers(opt)
        else:
            yield optimizer

    def _wrap_orthogonalize(self, target, *, instance_level: bool) -> None:
        method = "orthogonalize"
        if instance_level:
            original = getattr(target, method, None)
            if original is None or getattr(original, "_im_spectral_patched", False):
                return
            was_instance_attr = method in vars(target)
        else:
            original = target.__dict__.get(method)
            if original is None or getattr(original, "_im_spectral_patched", False):
                return
            was_instance_attr = False

        monitor = self

        if instance_level:

            def patched(p, grad, *args, **kwargs):
                return monitor._call_orthogonalize(target, original, False, p, grad, *args, **kwargs)

        else:

            def patched(opt_self, p, grad, *args, **kwargs):
                return monitor._call_orthogonalize(opt_self, original, True, p, grad, *args, **kwargs)

        patched._im_spectral_patched = True
        setattr(target, method, patched)
        self._patched.append((target, method, original, was_instance_attr))

    def _wrap_pre_step_mapper(self, target, method: str, *, instance_level: bool) -> None:
        original = getattr(target, method, None) if instance_level else target.__dict__.get(method)
        if original is None or getattr(original, "_im_spectral_map_patched", False):
            return
        was_instance_attr = (method in vars(target)) if instance_level else False
        monitor = self

        if instance_level:

            def patched(*args, **kwargs):
                if monitor._should_monitor():
                    monitor._register_wrapper_main_map(target)
                return original(*args, **kwargs)

        else:

            def patched(opt_self, *args, **kwargs):
                if monitor._should_monitor():
                    monitor._register_wrapper_main_map(opt_self)
                return original(opt_self, *args, **kwargs)

        patched._im_spectral_map_patched = True
        setattr(target, method, patched)
        self._patched.append((target, method, original, was_instance_attr))

    def _call_orthogonalize(self, opt, original, pass_self: bool, p, grad, *args, **kwargs):
        is_outermost = self._in_orthogonalize == 0
        self._in_orthogonalize += 1
        try:
            orth_grad = original(opt, p, grad, *args, **kwargs) if pass_self else original(p, grad, *args, **kwargs)
        finally:
            self._in_orthogonalize -= 1

        if is_outermost and self._should_monitor():
            self._record_safe(opt, p, orth_grad)
        return orth_grad

    def _ensure_name_map(self) -> None:
        if self._name_map_built:
            return
        self._name_map_built = True
        model = self._model
        if model is None:
            return
        chunks = model if isinstance(model, (list, tuple)) else [model]
        layer_indices: set[int] = set()
        for chunk in chunks:
            named = getattr(chunk, "named_parameters", None)
            if named is None:
                continue
            for raw_name, param in named():
                clean = _strip_module_prefix(raw_name)
                self._model_param_name_by_id[id(param)] = clean
                lidx = _extract_layer_idx(clean)
                if lidx is not None:
                    layer_indices.add(lidx)

        # Default low-overhead layer sampling when neither sample_layers nor param_patterns is specified.
        if (
            not self._auto_layers_resolved
            and self._sample_layer_set is None
            and self._compiled_patterns is None
            and layer_indices
        ):
            sorted_layers = sorted(layer_indices)
            self._sample_layer_set = {
                sorted_layers[0],
                sorted_layers[len(sorted_layers) // 2],
                sorted_layers[-1],
            }
            self._auto_layers_resolved = True

    def _register_wrapper_main_map(self, opt) -> None:
        """Map ``id(fp32_main) -> dotted_name`` from a Megatron Float16/Distributed optimizer wrapper."""
        oid = id(opt)
        if oid in self._registered_wrappers:
            return
        self._ensure_name_map()
        if not self._model_param_name_by_id:
            return

        main_groups = getattr(opt, "shard_fp32_from_float16_groups", None)
        model_groups = getattr(opt, "model_float16_groups", None)
        if main_groups is None or model_groups is None:
            main_groups = getattr(opt, "fp32_from_float16_groups", None)
            model_groups = getattr(opt, "float16_groups", None)
        if main_groups is None or model_groups is None:
            return

        mapped = 0
        for main_group, model_group in zip(main_groups, model_groups, strict=False):
            for main, model_param in zip(main_group, model_group, strict=False):
                if main is None or model_param is None:
                    continue
                name = self._model_param_name_by_id.get(id(model_param))
                if name is not None:
                    self._main_id_to_name[id(main)] = name
                    mapped += 1
        if mapped:
            self._registered_wrappers.add(oid)

    def _resolve_param_name(self, p: torch.Tensor) -> str | None:
        self._ensure_name_map()
        pid = id(p)
        name = self._main_id_to_name.get(pid)
        if name is not None:
            return name
        name = self._model_param_name_by_id.get(pid)
        if name is not None:
            return name
        debug_name = getattr(p, "_debug_name", None)
        if isinstance(debug_name, str) and debug_name:
            return _strip_module_prefix(debug_name)
        return None

    def _resolve_muon_scaling(self, opt) -> tuple[str | None, float]:
        """Extract ``(scale_mode, extra_scale_factor)`` from ``opt`` (cached per instance)."""
        oid = id(opt)
        cached = self._scaling_cache.get(oid)
        if cached is not None:
            return cached

        scale_mode = getattr(opt, "scale_mode", None)
        extra_scale_factor = getattr(opt, "extra_scale_factor", None)
        if scale_mode is None or extra_scale_factor is None:
            fn = getattr(opt, "scaled_orthogonalize_fn", None)
            if callable(fn):
                try:
                    nonlocals = inspect.getclosurevars(fn).nonlocals
                    if scale_mode is None:
                        scale_mode = nonlocals.get("scale_mode")
                    if extra_scale_factor is None and "extra_scale_factor" in nonlocals:
                        extra_scale_factor = nonlocals["extra_scale_factor"]
                except Exception:
                    pass

        res = (scale_mode, float(extra_scale_factor) if extra_scale_factor is not None else 1.0)
        self._scaling_cache[oid] = res
        return res

    def _should_measure_param(self, name: str, p: torch.Tensor) -> bool:
        if self.max_params_per_rank is not None and self._step_recorded_count >= self.max_params_per_rank:
            return False

        is_expert = _is_expert_param(name, p)
        if is_expert:
            if not self.include_experts:
                return False
            if self.max_experts_per_layer is not None:
                eidx = _extract_expert_idx(name)
                if eidx is not None and eidx >= self.max_experts_per_layer:
                    return False

        if self._sample_layer_set is not None:
            lidx = _extract_layer_idx(name)
            if lidx is not None and lidx not in self._sample_layer_set:
                return False

        if self._compiled_patterns is not None:
            if not any(rx.search(name) for rx in self._compiled_patterns):
                return False

        return True

    def _extract_qkv_slices(
        self, opt, p: torch.Tensor, orth_grad: torch.Tensor
    ) -> list[tuple[str, torch.Tensor, torch.Tensor]] | None:
        """If ``p`` was split-QKV orthogonalized, return ``[(suffix, W_slice, M_scaled_slice), ...]``."""
        if not self.split_qkv or not getattr(opt, "split_qkv", False):
            return None
        is_qkv_fn = getattr(opt, "is_qkv_fn", None)
        if is_qkv_fn is None:
            return None
        try:
            if not is_qkv_fn(p):
                return None
        except Exception:
            return None

        qkv_split_shapes = getattr(p, "qkv_split_shapes", None)
        if qkv_split_shapes is None:
            qkv_split_shapes = getattr(opt, "qkv_split_shapes", None)
        if not qkv_split_shapes:
            return None
        qkv_rows = sum(qkv_split_shapes)
        if qkv_rows <= 0 or p.size(0) % qkv_rows != 0:
            return None

        num_query_groups = p.size(0) // qkv_rows
        cols = p.size(-1)
        w_parts = torch.split(p.detach().view(num_query_groups, qkv_rows, cols), list(qkv_split_shapes), dim=1)
        u_parts = torch.split(orth_grad.detach().view(num_query_groups, qkv_rows, cols), list(qkv_split_shapes), dim=1)
        suffixes = ("q", "k", "v") if len(qkv_split_shapes) == 3 else tuple(f"part{i}" for i in range(len(qkv_split_shapes)))
        return [
            (suffix, w_part.reshape(-1, cols), u_part.reshape(-1, cols))
            for suffix, w_part, u_part in zip(suffixes, w_parts, u_parts, strict=True)
        ]

    @torch.no_grad()
    def _record_safe(self, opt, p: torch.Tensor, orth_grad: torch.Tensor) -> None:
        try:
            self._record(opt, p, orth_grad)
        except Exception as exc:
            if self.verbose:
                logger.error("[MuonSpectralMonitor] record error: %s", exc)

    @torch.no_grad()
    def _record(self, opt, p: torch.Tensor, orth_grad: torch.Tensor) -> None:
        if not isinstance(p, torch.Tensor) or not isinstance(orth_grad, torch.Tensor):
            return
        if p.ndim != 2 or orth_grad.ndim != 2 or p.shape != orth_grad.shape or p.numel() == 0:
            return

        if self.skip_sharded:
            axes = _sharding_axes(opt, p)
            if axes:
                if not self._warned_sharded:
                    self._warned_sharded = True
                    logger.warning(
                        "[MuonSpectralMonitor] skipping model-parallel sharded parameter %s (%s); "
                        "set skip_sharded=False to measure local shards.",
                        tuple(p.shape),
                        ", ".join(axes),
                    )
                return

        name = self._resolve_param_name(p)
        if name is None:
            if self._compiled_patterns is not None or self._sample_layer_set is not None:
                return
            name = f"param_{p.shape[0]}x{p.shape[1]}_{self._step_recorded_count}"

        if not self._should_measure_param(name, p):
            return

        scale_mode, extra_scale_factor = self._resolve_muon_scaling(opt)
        qkv_slices = self._extract_qkv_slices(opt, p, orth_grad)

        if qkv_slices is not None:
            for suffix, w_slice, u_slice in qkv_slices:
                c = _muon_scale_factor(w_slice.size(0), w_slice.size(1), scale_mode) * extra_scale_factor
                m_unit = u_slice.float() / c if (c > 0.0 and c != 1.0) else u_slice.float()
                metrics = compute_muon_spectral_metrics(w_slice, m_unit, topk=self.topk, eps=self.eps)
                self._pending.append((f"{name}.{suffix}", metrics))
        else:
            c = _muon_scale_factor(p.size(0), p.size(1), scale_mode) * extra_scale_factor
            u_det = orth_grad.detach().float()
            m_unit = u_det / c if (c > 0.0 and c != 1.0) else u_det
            metrics = compute_muon_spectral_metrics(p.detach(), m_unit, topk=self.topk, eps=self.eps)
            self._pending.append((name, metrics))

        self._step_recorded_count += 1

    def _collective_device(self) -> torch.device:
        if dist.is_available() and dist.is_initialized():
            backend = str(dist.get_backend()).lower()
            if backend == "gloo":
                return torch.device("cpu")
            if backend == "nccl":
                return torch.device("cuda", torch.cuda.current_device())
        if torch.cuda.is_available():
            return torch.device("cuda", torch.cuda.current_device())
        return torch.device("cpu")

    @torch.no_grad()
    def step(self, global_step: int | None = None) -> dict[str, float]:
        """Aggregate spectral metrics across ranks, publish to ``training_logs``, and advance step."""
        if global_step is not None:
            self.step_count = int(global_step)
        was_monitor_step = self._should_monitor()
        self.step_count += 1

        pending, self._pending = self._pending, []
        self._step_recorded_count = 0
        self.latest = {}

        if not was_monitor_step:
            return self.latest

        n_metrics = len(self._metric_keys)
        device = self._collective_device()
        acc = torch.zeros(n_metrics + 1, dtype=torch.float64, device=device)
        for _name, mdict in pending:
            for i, key in enumerate(self._metric_keys):
                acc[i] += float(mdict[key])
            acc[n_metrics] += 1.0

        # Lockstep world reduction on every rank (even ranks owning 0 matched params).
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(acc, op=dist.ReduceOp.SUM)

        acc_cpu = acc.cpu()
        count = float(acc_cpu[n_metrics])
        if count > 0.0:
            for i, key in enumerate(self._metric_keys):
                self.latest[f"{METRIC_PREFIX}/{key}"] = float(acc_cpu[i]) / count

        if self.log_per_param and pending:
            for name, mdict in pending:
                for key in self._metric_keys:
                    self.latest[f"{METRIC_PREFIX}/{key}/{name}"] = float(mdict[key])

        if self.latest:
            training_logs.update(**self.latest)
        return self.latest

    def remove_hooks(self) -> None:
        """Restore all patched optimizer methods and clear buffered state."""
        for target, method, original, was_instance_attr in reversed(self._patched):
            current = target.__dict__.get(method) if isinstance(target, type) else getattr(target, method, None)
            if not (
                getattr(current, "_im_spectral_patched", False)
                or getattr(current, "_im_spectral_map_patched", False)
            ):
                continue
            if isinstance(target, type) or was_instance_attr:
                setattr(target, method, original)
            else:
                target.__dict__.pop(method, None)
        self._patched = []
        self._pending = []
        self._step_recorded_count = 0
        self._scaling_cache.clear()
        self._registered_wrappers.clear()


def setup_muon_spectral_monitor(
    model=None,
    optimizer=None,
    monitor_dict: dict | None = None,
    monitor_interval: int = 1,
    every_n_steps: int | None = None,
    param_patterns: list[str] | tuple[str, ...] | None = None,
    sample_layers: list[int] | tuple[int, ...] | None = None,
    include_experts: bool = False,
    max_experts_per_layer: int | None = 1,
    max_params_per_rank: int | None = None,
    topk: int = 8,
    eps: float = 1e-12,
    split_qkv: bool = True,
    skip_sharded: bool = True,
    log_per_param: bool = True,
    verbose: bool = False,
    **_ignored,
):
    """Enable low-frequency Muon spectral alignment diagnostics (opt-in monitor)."""
    monitor = MuonSpectralMonitor(
        monitor_interval=monitor_interval,
        every_n_steps=every_n_steps,
        param_patterns=param_patterns,
        sample_layers=sample_layers,
        include_experts=include_experts,
        max_experts_per_layer=max_experts_per_layer,
        max_params_per_rank=max_params_per_rank,
        topk=topk,
        eps=eps,
        split_qkv=split_qkv,
        skip_sharded=skip_sharded,
        log_per_param=log_per_param,
        verbose=verbose,
        model=model,
    )
    if optimizer is not None:
        monitor.attach_optimizer(optimizer)
    else:
        monitor.attach_optimizer_classes()
    if monitor_dict is not None:
        monitor_dict[METRIC_PREFIX] = monitor
    return model
