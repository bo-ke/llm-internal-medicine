"""mHC (Manifold-Constrained Hyper-Connections) metric compute functions.

Pure, stateless tensor -> tensor helpers for the ``mhc_health`` monitor. They
operate on the three mappings a ``HyperConnectionModule`` produces per token:

- ``h_pre``  [s, b, n]      — stream aggregation gate (sigmoid)
- ``h_post`` [s, b, n]      — stream expansion gate (2*sigmoid)
- ``h_res``  [s, b, n, n]   — Sinkhorn doubly-stochastic residual-mixing matrix

``n = num_residual_streams``, ``s`` = sequence, ``b`` = micro-batch.

The ``amax_gain`` diagnostic follows the mHC paper: the max-abs **row** sum of a
mixing matrix bounds the worst-case forward-pass expansion, and the max-abs
**column** sum bounds the backward-pass expansion. For a single doubly-stochastic
``h_res`` both sit at ~1.0; on the *composite* mapping (cumulative product of
``h_res`` across layers) they drift away from 1.0 with depth, flagging
residual-stream amplification.

All functions return 0-dim GPU tensors and never sync the host (no ``.item()`` /
``.cpu()``), so they are safe to call from a forward hot path. See
``.claude/skills/monitor-hook-perf-rules``.
"""

import math

import torch


def amax_gain(mat: torch.Tensor, dim: int) -> torch.Tensor:
    """Per-token max-abs {row|col} sum of a batched ``[..., n, n]`` matrix, meaned over tokens.

    ``dim=-1`` sums over columns -> per-row sums (forward gain); ``dim=-2`` sums
    over rows -> per-column sums (backward gain). ``sum(dim)`` collapses one
    ``n``-axis to ``[..., n]``; ``abs().amax(-1)`` takes the worst stream per token
    (a 1-per-token scalar); ``mean()`` averages over all tokens.

    Returns a 0-dim tensor on ``mat``'s device/dtype (fp32 from ``compute_mappings``).
    """
    sums = mat.sum(dim=dim)  # [..., n]
    return sums.abs().amax(dim=-1).mean()  # 0-dim


def gate_stats(h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Mean and (unbiased) std of a gate tensor ``h`` [s, b, n] over all elements.

    Returns two 0-dim tensors ``(mean, std)``; no host sync.
    """
    return h.mean(), h.std()


def sinkhorn_ds_error(h_res: torch.Tensor) -> torch.Tensor:
    """Mean per-token doubly-stochastic residual error of ``h_res`` [..., n, n].

    Computes ``max(max_i |sum_j h_res_{ij} - 1|, max_j |sum_i h_res_{ij} - 1|)``
    per token, then averages over tokens. Zero for an exact doubly-stochastic
    matrix; rises when Sinkhorn iterations under-converge or logits saturate.
    """
    h = h_res.float()
    row_err = (h.sum(dim=-1) - 1.0).abs().amax(dim=-1)
    col_err = (h.sum(dim=-2) - 1.0).abs().amax(dim=-1)
    return torch.maximum(row_err, col_err).mean()


def stream_entropy_norm(h_res: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Normalized row-wise Shannon entropy of ``h_res`` [..., n, n] in ``[0, 1]``.

    Measures stream mixing diversity across the ``n`` residual streams:
      - ``0.0``: each stream collapses onto a single source stream (permutation / rank-1)
      - ``1.0``: uniform ``1/n`` mixing across all streams.
    """
    n = h_res.shape[-1]
    if n < 2:
        return h_res.new_zeros((), dtype=torch.float32)
    p = h_res.float().clamp(min=0.0)
    p = p / p.sum(dim=-1, keepdim=True).clamp(min=eps)
    ent = -(p * p.clamp(min=eps).log()).sum(dim=-1)
    return (ent / math.log(n)).mean()
