"""Engram conditional-memory health metrics for DeepSeek-V4.1 (L1 / L14).

Computes signed-sqrt gate statistics and injection ratio in small sequence
chunks (~10 MB peak transient memory, zero D2H sync) matching
``deepseek_v41/engram.py:_engram_gate_chunk`` exactly.
"""

from __future__ import annotations

import torch


def compute_engram_gate_and_inject_stats(
    hidden_states: torch.Tensor,
    kv_raw: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    *,
    n: int,
    hidden_size: int,
    eps: float = 1e-6,
    token_mask: torch.Tensor | None = None,
    max_tokens: int = 2048,
    chunk_size: int = 64,
    sat_low: float = 0.05,
    sat_high: float = 0.95,
) -> dict[str, torch.Tensor]:
    """Compute signed-sqrt Engram gate mean/std/saturation and injection ratio.

    Args:
        hidden_states: ``[S, B, n*H]`` input residual streams to ``Engram.forward``.
        kv_raw: ``[B, S, (n+1)*H]`` direct output of ``engram.wkv(emb)`` (before transpose).
        q_weight: ``[n*H]`` query RMSNorm weight parameter.
        k_weight: ``[n*H]`` key RMSNorm weight parameter.
        n: number of mHC residual streams (4 in DSv4.1).
        hidden_size: per-stream hidden dimension H.
        eps: layernorm epsilon.
        token_mask: optional ``[B, S]`` boolean mask (True = valid token).
        max_tokens: max strided tokens sampled across S (keeps compute < 0.2 ms).
        chunk_size: tokens per FP32 chunk (64 * 4 * 5120 * 4B ≈ 5 MB per tensor).
    """
    device = hidden_states.device
    zero = hidden_states.new_zeros((), dtype=torch.float32)
    seq_len = hidden_states.shape[0]
    if seq_len == 0 or hidden_states.numel() == 0 or kv_raw.numel() == 0:
        return {
            "gate_mean": zero,
            "gate_std": zero,
            "gate_sat_low": zero,
            "gate_sat_high": zero,
            "inject_ratio": zero,
        }

    # Stride over sequence dim if S > max_tokens.
    if seq_len > max_tokens:
        s_idx = torch.linspace(0, seq_len - 1, steps=max_tokens, device=device).long()
    else:
        s_idx = torch.arange(seq_len, dtype=torch.long, device=device)

    gamma = (q_weight.float() * k_weight.float()).view(n, hidden_size)

    gate_sum = zero.clone()
    gate_sq_sum = zero.clone()
    low_cnt = zero.clone()
    high_cnt = zero.clone()
    gate_cnt = zero.clone()
    inj_sq_sum = zero.clone()
    h_sq_sum = zero.clone()

    # kv_raw is [B, S, (n+1)*H]; hidden_states is [S, B, n*H].
    kv_sbm = kv_raw.transpose(0, 1)  # view, 0 copy: [S, B, (n+1)*H]
    total_samples = s_idx.shape[0]
    for start in range(0, total_samples, chunk_size):
        idx = s_idx[start : start + chunk_size]
        h_bf16 = hidden_states[idx]  # [c, B, n*H]
        kv_bf16 = kv_sbm[idx]  # [c, B, (n+1)*H]

        key_c, val_c = kv_bf16.split([n * hidden_size, hidden_size], dim=-1)
        key_c = key_c.float().unflatten(-1, (n, hidden_size))  # [c, B, n, H]
        h_c = h_bf16.float().unflatten(-1, (n, hidden_size))  # [c, B, n, H]

        rstd = (h_c.square().mean(-1) + eps).rsqrt() * (key_c.square().mean(-1) + eps).rsqrt()
        dot = (h_c * gamma * key_c).sum(-1) * rstd * (float(hidden_size) ** -0.5)
        gate = torch.sigmoid(torch.copysign(dot.abs().clamp_min(1e-6).sqrt(), dot))  # [c, B, n]

        # Valid mask: honor token_mask if given, else exclude exact-zero THD pad tokens.
        if token_mask is not None:
            valid_tok = token_mask[:, idx].transpose(0, 1).bool()  # [c, B]
        else:
            valid_tok = h_c.abs().amax(dim=(-2, -1)) > 0  # [c, B]
        m = valid_tok.unsqueeze(-1).to(torch.float32)  # [c, B, 1]

        gate_m = gate * m
        gate_sum = gate_sum + gate_m.sum()
        gate_sq_sum = gate_sq_sum + (gate.square() * m).sum()
        low_cnt = low_cnt + ((gate < sat_low).to(torch.float32) * m).sum()
        high_cnt = high_cnt + ((gate > sat_high).to(torch.float32) * m).sum()
        gate_cnt = gate_cnt + m.sum() * float(n)

        # ||gate * val||^2 = sum_{c,b,stream} gate_{c,b,stream}^2 * ||val_{c,b}||^2
        # (avoids materializing the [c, B, n, H] product tensor!)
        val_sq = val_c.float().square().sum(dim=-1)  # [c, B]
        inj_sq = (gate.square() * m).sum(dim=-1) * val_sq  # [c, B]
        h_sq = h_c.square().sum(dim=(-2, -1)) * valid_tok.to(torch.float32)  # [c, B]
        inj_sq_sum = inj_sq_sum + inj_sq.sum()
        h_sq_sum = h_sq_sum + h_sq.sum()

    has_valid = gate_cnt > 0
    safe_cnt = gate_cnt.clamp(min=1.0)
    mean = gate_sum / safe_cnt
    var = (gate_sq_sum / safe_cnt - mean.square()).clamp(min=0.0)
    inject_ratio = torch.where(
        h_sq_sum > 0,
        (inj_sq_sum / h_sq_sum.clamp(min=1e-12)).sqrt(),
        zero,
    )
    return {
        "gate_mean": torch.where(has_valid, mean, zero),
        "gate_std": torch.where(has_valid, var.sqrt(), zero),
        "gate_sat_low": torch.where(has_valid, low_cnt / safe_cnt, zero),
        "gate_sat_high": torch.where(has_valid, high_cnt / safe_cnt, zero),
        "inject_ratio": inject_ratio,
    }


def compute_engram_param_norms(engram_module) -> dict[str, torch.Tensor]:
    """Zero-copy FP32 L2 norms of trainable Engram projection/norm weights."""
    out: dict[str, torch.Tensor] = {}
    wkv = getattr(engram_module, "wkv", None)
    if wkv is not None and isinstance(getattr(wkv, "weight", None), torch.Tensor):
        out["wkv_norm"] = torch.linalg.vector_norm(wkv.weight.detach(), dtype=torch.float32)
    q_weight = getattr(engram_module, "q_weight", None)
    if isinstance(q_weight, torch.Tensor):
        out["q_weight_norm"] = torch.linalg.vector_norm(q_weight.detach(), dtype=torch.float32)
    k_weight = getattr(engram_module, "k_weight", None)
    if isinstance(k_weight, torch.Tensor):
        out["k_weight_norm"] = torch.linalg.vector_norm(k_weight.detach(), dtype=torch.float32)
    return out
