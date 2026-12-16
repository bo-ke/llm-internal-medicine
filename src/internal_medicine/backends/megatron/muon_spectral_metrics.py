"""Spectral alignment metrics between a 2D weight matrix W and its Muon polarized update M.

Given a 2D weight ``W`` of shape ``(m, n)`` and its post-Newton-Schulz unit-polar update
``M`` of shape ``(m, n)`` (i.e. before LR/WD/Hyperball rescaling so ``||M||_F / sqrt(r) ≈ 1``),
let ``W = U_W Sigma_W V_W^T`` be the compact SVD (``r = min(m, n)``) and
``M_par = U_W^T M V_W`` in ``R^{r x r}`` be the projection into ``W``'s singular basis.

All computation runs under ``torch.no_grad()`` in ``float32`` without mutating ``W`` or ``M``.
"""

from __future__ import annotations

import math

import torch


def spectral_metric_keys(topk: int = 8) -> tuple[str, ...]:
    """Canonical ordered tuple of scalar keys returned by ``compute_muon_spectral_metrics``."""
    return (
        "sanity_fnorm_ratio",
        "norm_trace",
        "E_diag",
        "E_diag_over_random",
        "E_off",
        "E_perp",
        "R_skew",
        "top1_diag",
        f"top{int(topk)}_diag",
        "cos_W_M",
    )


@torch.no_grad()
def compute_muon_spectral_metrics(
    W: torch.Tensor,
    M: torch.Tensor,
    topk: int = 8,
    eps: float = 1e-12,
) -> dict[str, float]:
    """Compute spectral alignment diagnostics between 2D weight ``W`` and polarized update ``M``.

    Args:
        W: 2D weight matrix of shape ``(m, n)``.
        M: 2D polarized update matrix of shape ``(m, n)`` matching ``W.shape``.
        topk: Number of leading singular directions to average for ``top{topk}_diag``
            (default 8 -> ``top8_diag``); clamped to ``min(topk, min(m, n))``.
        eps: Numerical stability epsilon for denominators.

    Returns:
        Dictionary of 10 Python floats:
        - ``sanity_fnorm_ratio``: ``||M||_F / sqrt(r)`` (ideal ~1.0 for unit-polar ``M``)
        - ``norm_trace``: ``(1 / r) * Tr(M_par)``
        - ``E_diag``: ``(1 / r) * sum_i M_par[i, i]^2``
        - ``E_diag_over_random``: ``r * E_diag`` (ratio vs high-dim random baseline ``1 / r``)
        - ``E_off``: ``(1 / r) * (||M_par||_F^2 - sum_i M_par[i, i]^2)``
        - ``E_perp``: ``max(0, (||M||_F^2 - ||M_par||_F^2) / ||M||_F^2)``
        - ``R_skew``: ``||0.5 * (M_par - M_par^T)||_F^2 / (||off-diag(M_par)||_F^2 + eps)``
        - ``top1_diag``: ``M_par[0, 0]``
        - ``top{topk}_diag``: mean of ``M_par[i, i]`` over ``i < min(topk, r)``
        - ``cos_W_M``: ``sum_i sigma_i * M_par[i, i] / (||W||_F * ||M||_F + eps)``

    Raises:
        ValueError: If ``W`` or ``M`` is not 2D, shapes differ, or either dimension is 0.
    """
    if not isinstance(W, torch.Tensor) or not isinstance(M, torch.Tensor):
        raise ValueError(f"W and M must be torch.Tensor, got {type(W).__name__} and {type(M).__name__}")
    if W.ndim != 2 or M.ndim != 2:
        raise ValueError(f"Expected 2D matrices for W and M, got W.ndim={W.ndim}, M.ndim={M.ndim}")
    if W.shape != M.shape:
        raise ValueError(f"Shape mismatch between W {tuple(W.shape)} and M {tuple(M.shape)}")
    m_rows, n_cols = W.shape
    r = min(m_rows, n_cols)
    if r == 0:
        raise ValueError(f"Empty matrix not supported: shape={tuple(W.shape)}")
    if topk < 1:
        raise ValueError(f"topk must be >= 1, got {topk}")

    w_f = W.detach().to(dtype=torch.float32)
    m_f = M.detach().to(device=w_f.device, dtype=torch.float32)

    # Compact SVD: u (m, r), s (r,) descending, vh (r, n) = V_W^T
    u, s, vh = torch.linalg.svd(w_f, full_matrices=False)

    # Project M into W's singular basis: M_par = U_W^T M V_W in R^{r x r}.
    # Associate along the shorter side to minimize intermediate size and FLOPs.
    if m_rows <= n_cols:
        m_par = (u.transpose(0, 1) @ m_f) @ vh.transpose(0, 1)
    else:
        m_par = u.transpose(0, 1) @ (m_f @ vh.transpose(0, 1))

    diag = torch.diagonal(m_par).clone()
    m_norm_sq = (m_f * m_f).sum()
    m_norm = m_norm_sq.sqrt()
    w_norm = torch.linalg.vector_norm(s)

    m_par_norm_sq = (m_par * m_par).sum()
    diag_norm_sq = (diag * diag).sum()

    # Zero the diagonal in-place to compute off-diagonal energy directly without
    # catastrophic cancellation when M_par is nearly diagonal; this also guarantees
    # 0 <= skew_norm_sq <= off_norm_sq so R_skew stays within [0, 1].
    m_par.fill_diagonal_(0.0)
    off_norm_sq = (m_par * m_par).sum()

    m_skew = 0.5 * (m_par - m_par.transpose(0, 1))
    skew_norm_sq = (m_skew * m_skew).sum()

    sanity_fnorm_ratio = float(m_norm / math.sqrt(r))
    norm_trace = float(diag.sum() / r)
    e_diag = float(diag_norm_sq / r)
    e_diag_over_random = float(diag_norm_sq)
    e_off = float(off_norm_sq / r)

    m_norm_sq_val = float(m_norm_sq)
    if m_norm_sq_val <= 0.0:
        e_perp = 0.0
    else:
        e_perp = float(((m_norm_sq - m_par_norm_sq) / m_norm_sq).clamp_min(0.0))

    r_skew = float(skew_norm_sq / (off_norm_sq + eps))
    top1_diag = float(diag[0])
    k = min(int(topk), r)
    topk_diag = float(diag[:k].mean())
    cos_w_m = float((s * diag).sum() / (w_norm * m_norm + eps))

    return {
        "sanity_fnorm_ratio": sanity_fnorm_ratio,
        "norm_trace": norm_trace,
        "E_diag": e_diag,
        "E_diag_over_random": e_diag_over_random,
        "E_off": e_off,
        "E_perp": e_perp,
        "R_skew": r_skew,
        "top1_diag": top1_diag,
        f"top{int(topk)}_diag": topk_diag,
        "cos_W_M": cos_w_m,
    }
