"""Megatron-Bridge backend for internal_medicine."""

import logging

from ...core.metric_families import parse_exclusions, validate_exclusions
from .base import TorchProbe
from .gather import install_gather_fn
from .grad_monitor import GradHealthMonitor, setup_grad_monitor
from .massive_activation_monitor import MassiveActivationMonitor, setup_massive_activation_monitor
from .mhc_monitor import MHCHealthMonitor, setup_mhc_monitor
from .moe_monitor import MoESpecialistMonitor, setup_moe_monitor
from .muon_spectral_metrics import compute_muon_spectral_metrics
from .muon_spectral_monitor import MuonSpectralMonitor, setup_muon_spectral_monitor
from .optim_update_monitor import OptimUpdateMonitor, setup_optim_update_monitor
from .ple_monitor import PLEHealthMonitor, setup_ple_monitor
from .qk_monitor import QKStatsMonitor, setup_qk_monitor

logger = logging.getLogger(__name__)

_MONITOR_MAP = {
    "qk_stats": setup_qk_monitor,
    "moe_health": setup_moe_monitor,
    "ple_health": setup_ple_monitor,
    "massive_act": setup_massive_activation_monitor,
    "mhc_health": setup_mhc_monitor,
    "grad_health": setup_grad_monitor,
}

# Opt-in monitors are NOT auto-enabled by monitors=["all"], keeping existing "all" configs
# completely unchanged unless explicitly requested by name.
_OPT_IN_MONITORS = {
    "muon_spectral": setup_muon_spectral_monitor,
}

_ALWAYS_ON_MONITORS = {"optim": setup_optim_update_monitor}


def setup_monitors(
    model, monitors=None, monitor_dict=None, monitor_interval=1, verbose=False, exclude_families=None, **kwargs
):
    """Setup all requested monitors on a Megatron model.

    ``exclude_families``: see the paddlefleet backend's ``setup_monitors``.
    """
    install_gather_fn()
    hook_timing_enabled = bool(kwargs.pop("hook_timing_enabled", False))
    excluded = exclude_families if isinstance(exclude_families, dict) else parse_exclusions(exclude_families)
    all_known = {**_MONITOR_MAP, **_OPT_IN_MONITORS, **_ALWAYS_ON_MONITORS}
    validate_exclusions(excluded, all_known, backend="megatron")

    if monitors is None:
        monitors = ["all"]
    if "all" in monitors:
        extra = [m for m in monitors if m != "all" and m not in _MONITOR_MAP]
        monitors = [*_MONITOR_MAP.keys(), *extra]
    if monitor_dict is None:
        monitor_dict = {}

    seen: set[str] = set()
    ordered_names: list[str] = []
    for name in [*_ALWAYS_ON_MONITORS, *monitors]:
        if name not in seen:
            seen.add(name)
            ordered_names.append(name)

    for name in ordered_names:
        setup_fn = all_known.get(name)
        if setup_fn is None:
            logger.warning(f"[InternalMedicine/megatron] Unknown monitor: {name}, skipping")
            continue
        options = kwargs.get(name, {})
        if name in excluded and "exclude_families" not in options:
            options = {**options, "exclude_families": excluded[name]}
        try:
            setup_fn(
                model,
                monitor_dict=monitor_dict,
                monitor_interval=monitor_interval,
                verbose=verbose,
                hook_timing_enabled=hook_timing_enabled,
                **options,
            )
            logger.info(f"[InternalMedicine/megatron] Enabled monitor: {name}")
        except Exception as e:
            logger.error(f"[InternalMedicine/megatron] Failed to setup {name}: {e}")

    return model


__all__ = [
    "setup_monitors",
    "TorchProbe",
    "QKStatsMonitor",
    "setup_qk_monitor",
    "MoESpecialistMonitor",
    "setup_moe_monitor",
    "PLEHealthMonitor",
    "setup_ple_monitor",
    "MassiveActivationMonitor",
    "setup_massive_activation_monitor",
    "MHCHealthMonitor",
    "setup_mhc_monitor",
    "GradHealthMonitor",
    "setup_grad_monitor",
    "MuonSpectralMonitor",
    "setup_muon_spectral_monitor",
    "compute_muon_spectral_metrics",
    "OptimUpdateMonitor",
    "setup_optim_update_monitor",
]
