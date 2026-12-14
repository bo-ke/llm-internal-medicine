"""CSA2 (Compressed Sparse Attention 2) metric compute functions for DeepSeek-V4.1.

Pure, stateless, sync-free GPU helpers designed for 256k context under CP>1 and
tight VRAM budgets (< 2 MB transient peak):
  - Compressor stats: latent RMS, ratio-2 gate logit abs-mean/std, pairwise
    softmax entropy, and gate saturation ratio (chunked over token pairs).
  - Indexer projection RMS: zero-copy ``vector_norm`` on Q, K, and head weights.
  - Indexer sampled scoring: evaluates ``row_samples`` uniformly strided queries
    against streaming key chunks (``key_chunk=256`` -> ~2 MB FP32 peak even at
    256k context) to compute exact ReLU dead-head rate, top-k boundary margin,
    and scale-free margin ratio.
  - Indexer selection & candidate-block stats: valid selection ratio, local-window
    collapse rate, candidate-block recall (hit rate), and candidate-block
    utilization — all in global coordinates so CP>1 is handled cleanly.
"""

from __future__ import annotations

import math

import torch


def _rms_zero_copy(x: torch.Tensor) -> torch.Tensor:
    if x.numel() == 0:
        return x.new_zeros((), dtype=torch.float32)
    return torch.linalg.vector_norm(x, dtype=torch.float32) / math.sqrt(float(x.numel()))


def compute_compressor_stats(
    latent: torch.Tensor,
    gate: torch.Tensor | None = None,
    chunk_pairs: int = 1024,
    sat_threshold: float = 0.95,
) -> dict[str, torch.Tensor]:
    """Compute CSA2Compressor latent and ratio-2 gate statistics (< 2 MB peak)."""
    out: dict[str, torch.Tensor] = {
        "comp_latent_rms": _rms_zero_copy(latent),
    }
    if gate is None or gate.numel() < 2:
        return out

    # gate is [T, ..., D] where T is even for ratio-2 pair pooling.
    num_pairs = gate.shape[0] // 2
    if num_pairs == 0:
        return out
    g_pairs = gate[: num_pairs * 2].reshape(num_pairs, 2, -1)
    pair_width = g_pairs.shape[-1]

    abs_sum = gate.new_zeros((), dtype=torch.float32)
    val_sum = gate.new_zeros((), dtype=torch.float32)
    sq_sum = gate.new_zeros((), dtype=torch.float32)
    ent_sum = gate.new_zeros((), dtype=torch.float32)
    sat_cnt = gate.new_zeros((), dtype=torch.float32)
    total_pairs = gate.new_zeros((), dtype=torch.float32)
    total_elems = gate.new_zeros((), dtype=torch.float32)

    inv_log2 = 1.0 / math.log(2.0)
    for start in range(0, num_pairs, chunk_pairs):
        gc = g_pairs[start : start + chunk_pairs].float()  # [c, 2, W]
        # Exclude exact-zero THD padding pairs without D2H sync.
        pair_valid = gc.abs().amax(dim=(1, 2)) > 0  # [c]
        valid_f = pair_valid.to(torch.float32)
        vc = valid_f.sum()

        probs = torch.softmax(gc, dim=1)  # [c, 2, W]
        ent = -(probs * probs.clamp(min=1e-12).log()).sum(dim=1) * inv_log2  # [c, W]
        sat = (probs.amax(dim=1) > sat_threshold).to(torch.float32)  # [c, W]

        m = valid_f[:, None, None]
        m2 = valid_f[:, None]
        abs_sum = abs_sum + (gc.abs() * m).sum()
        val_sum = val_sum + (gc * m).sum()
        sq_sum = sq_sum + (gc.square() * m).sum()
        ent_sum = ent_sum + (ent * m2).sum()
        sat_cnt = sat_cnt + (sat * m2).sum()
        total_pairs = total_pairs + vc * float(pair_width)
        total_elems = total_elems + vc * float(2 * pair_width)

    has_valid = total_elems > 0
    safe_elems = total_elems.clamp(min=1.0)
    safe_pairs = total_pairs.clamp(min=1.0)
    mean = val_sum / safe_elems
    var = (sq_sum / safe_elems - mean.square()).clamp(min=0.0)

    out["comp_gate_logit_abs_mean"] = torch.where(has_valid, abs_sum / safe_elems, gate.new_zeros((), dtype=torch.float32))
    out["comp_gate_logit_std"] = torch.where(has_valid, var.sqrt(), gate.new_zeros((), dtype=torch.float32))
    out["comp_gate_entropy"] = torch.where(has_valid, ent_sum / safe_pairs, gate.new_zeros((), dtype=torch.float32))
    out["comp_gate_sat_ratio"] = torch.where(has_valid, sat_cnt / safe_pairs, gate.new_zeros((), dtype=torch.float32))
    return out


def compute_indexer_projection_rms(
    q: torch.Tensor,
    k: torch.Tensor,
    weights: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Zero-copy FP32 RMS of indexer Q, K, and head-weight projections."""
    return {
        "idx_q_rms": _rms_zero_copy(q),
        "idx_k_rms": _rms_zero_copy(k),
        "idx_w_rms": _rms_zero_copy(weights),
    }


def _strided_row_indices(total_rows: int, max_samples: int, device: torch.device) -> torch.Tensor:
    if total_rows <= 0:
        return torch.empty((0,), dtype=torch.long, device=device)
    n = min(total_rows, max_samples)
    if n == total_rows:
        return torch.arange(total_rows, dtype=torch.long, device=device)
    return torch.linspace(0, total_rows - 1, steps=n, device=device).long()


def compute_indexer_sampled_scores(
    q_sub: torch.Tensor,
    k: torch.Tensor,
    w_sub: torch.Tensor,
    row_indices: torch.Tensor,
    *,
    topk: int,
    compress_ratio: int,
    candidates=None,
    thd_layout=None,
    compressed_layout=None,
    key_chunk: int = 256,
) -> dict[str, torch.Tensor]:
    """Streaming sampled indexer score diagnostics (< 2 MB transient VRAM).

    Args:
        q_sub: ``[R, H, D]`` sampled query projections.
        k: ``[C, D]`` full (global under CP) indexer keys.
        w_sub: ``[R, H]`` sampled head-weight projections (unscaled).
        row_indices: ``[R]`` physical row positions of ``q_sub`` within local Q.
        topk: indexer top-k budget (e.g. 512).
        compress_ratio: 1 or 2.
        thd_layout: optional ``CSA2THDLayout``.
        compressed_layout: optional ``CSA2THDCompressionLayout``.
        key_chunk: keys per streaming tile (default 256 -> 32*64*256*4B = 2 MB).
    """
    device = q_sub.device
    zero = q_sub.new_zeros((), dtype=torch.float32)
    num_rows, n_heads, head_dim = q_sub.shape
    num_keys = k.shape[0]
    if num_rows == 0 or num_keys == 0 or topk <= 0:
        return {
            "idx_relu_dead_head_rate": zero,
            "idx_relu_zero_frac": zero,
            "idx_topk_score_mean": zero,
            "idx_topk_boundary_margin": zero,
            "idx_topk_margin_ratio": zero,
        }

    qf = q_sub.float()
    w_scaled = w_sub.float() * (float(head_dim) ** -0.5 * float(n_heads) ** -0.5)

    use_thd = thd_layout is not None and compressed_layout is not None
    if use_thd:
        q_valid = thd_layout.valid_tokens[row_indices]
        q_seq = thd_layout.sequence_ids[row_indices]
        q_pos = thd_layout.position_ids[row_indices]
        k_valid_all = compressed_layout.valid_groups
        k_seq_all = compressed_layout.sequence_ids
        k_pos_all = compressed_layout.position_ids
    else:
        q_valid = torch.ones((num_rows,), dtype=torch.bool, device=device)
        q_visible = (row_indices + 1) // max(compress_ratio, 1)

    cb_rows: torch.Tensor | None = None
    cb_valid: torch.Tensor | None = None
    cb_block_size = 1
    cand_dense: torch.Tensor | None = None
    if candidates is not None:
        if hasattr(candidates, "indices") and hasattr(candidates, "block_size"):
            cb_idx = candidates.indices
            cb_2d = cb_idx[0] if cb_idx.ndim == 3 else cb_idx
            cb_rows = cb_2d[row_indices].long()
            cb_valid = cb_rows >= 0
            cb_block_size = max(int(candidates.block_size), 1)
        elif isinstance(candidates, torch.Tensor):
            c_2d = candidates[0] if candidates.ndim == 3 else candidates
            cand_dense = c_2d[row_indices].bool()

    head_alive = torch.zeros((num_rows, n_heads), dtype=torch.bool, device=device)
    row_has_key = torch.zeros((num_rows,), dtype=torch.bool, device=device)
    relu_pos_cnt = q_sub.new_zeros((), dtype=torch.int64)
    valid_entries = q_sub.new_zeros((), dtype=torch.int64)

    keep_k = topk + 1
    running_top = torch.full((num_rows, keep_k), float("-inf"), dtype=torch.float32, device=device)

    for c0 in range(0, num_keys, key_chunk):
        c1 = min(c0 + key_chunk, num_keys)
        kc = k[c0:c1].float()  # [c, D]
        dots = torch.einsum("rhd,cd->rhc", qf, kc)  # [R, H, c]

        if use_thd:
            valid_c = (
                q_valid[:, None]
                & k_valid_all[c0:c1][None, :]
                & (q_seq[:, None] == k_seq_all[c0:c1][None, :])
                & (k_pos_all[c0:c1][None, :] + compress_ratio - 1 <= q_pos[:, None])
            )
            if cb_rows is not None and cb_valid is not None:
                k_block_c = (k_pos_all[c0:c1].long() // max(compress_ratio, 1)) // cb_block_size
                in_cand = ((k_block_c[None, :, None] == cb_rows[:, None, :]) & cb_valid[:, None, :]).any(dim=-1)
                valid_c = valid_c & in_cand
        else:
            k_idx = torch.arange(c0, c1, device=device)
            valid_c = k_idx[None, :] < q_visible[:, None]
            if cb_rows is not None and cb_valid is not None:
                k_block_c = k_idx.long() // cb_block_size
                in_cand = ((k_block_c[None, :, None] == cb_rows[:, None, :]) & cb_valid[:, None, :]).any(dim=-1)
                valid_c = valid_c & in_cand
        if cand_dense is not None:
            valid_c = valid_c & cand_dense[:, c0:c1]

        row_has_key = row_has_key | valid_c.any(dim=-1)
        pos_mask = (dots > 0) & valid_c.unsqueeze(1)
        head_alive = head_alive | pos_mask.any(dim=-1)
        relu_pos_cnt = relu_pos_cnt + pos_mask.sum(dtype=torch.int64)
        valid_entries = valid_entries + valid_c.sum(dtype=torch.int64) * n_heads

        # Weighted ReLU score [R, c]
        s_c = (dots.relu() * w_scaled.unsqueeze(-1)).sum(dim=1)
        s_c = s_c.masked_fill(~valid_c, float("-inf"))
        merged = torch.cat((running_top, s_c), dim=-1)
        running_top = merged.topk(min(keep_k, merged.shape[-1]), dim=-1).values
        if running_top.shape[-1] < keep_k:
            pad = torch.full(
                (num_rows, keep_k - running_top.shape[-1]),
                float("-inf"),
                dtype=torch.float32,
                device=device,
            )
            running_top = torch.cat((running_top, pad), dim=-1)

    active_rows = q_valid & row_has_key
    active_row_cnt = active_rows.sum().to(torch.float32)
    dead_heads = (~head_alive) & active_rows.unsqueeze(1)
    dead_head_rate = torch.where(
        active_row_cnt > 0,
        dead_heads.sum().to(torch.float32) / (active_row_cnt * float(n_heads)).clamp(min=1.0),
        zero,
    )
    relu_zero_frac = torch.where(
        valid_entries > 0,
        1.0 - relu_pos_cnt.to(torch.float32) / valid_entries.to(torch.float32).clamp(min=1.0),
        zero,
    )

    topk_vals = running_top[:, :topk]
    topk_finite = topk_vals.isfinite()
    topk_cnt = topk_finite.sum().to(torch.float32)
    topk_mean = torch.where(
        topk_cnt > 0,
        torch.where(topk_finite, topk_vals, torch.zeros_like(topk_vals)).sum() / topk_cnt.clamp(min=1.0),
        zero,
    )

    s_top1 = running_top[:, 0]
    s_k = running_top[:, topk - 1]
    s_k1 = running_top[:, topk]
    margin_valid = active_rows & s_k.isfinite() & s_k1.isfinite()
    margin_cnt = margin_valid.sum().to(torch.float32)
    raw_margin = torch.where(margin_valid, s_k - s_k1, torch.zeros_like(s_k))
    span = torch.where(margin_valid, (s_top1 - s_k1).clamp(min=1e-6), torch.ones_like(s_top1))
    margin_mean = torch.where(margin_cnt > 0, raw_margin.sum() / margin_cnt.clamp(min=1.0), zero)
    margin_ratio = torch.where(
        margin_cnt > 0,
        torch.where(margin_valid, raw_margin / span, torch.zeros_like(raw_margin)).sum() / margin_cnt.clamp(min=1.0),
        zero,
    )

    return {
        "idx_relu_dead_head_rate": dead_head_rate,
        "idx_relu_zero_frac": relu_zero_frac,
        "idx_topk_score_mean": topk_mean,
        "idx_topk_boundary_margin": margin_mean,
        "idx_topk_margin_ratio": margin_ratio,
    }


def compute_indexer_selection_stats(
    indices: torch.Tensor,
    *,
    compress_ratio: int,
    local_window_tokens: int = 512,
    thd_layout=None,
    compressed_layout=None,
    candidate_blocks=None,
    max_rows: int = 256,
) -> dict[str, torch.Tensor]:
    """Compute selection coverage, local-window collapse rate, and candidate-block stats.

    Subsamples at most ``max_rows`` uniformly spaced rows so transient memory
    stays under 1 MB. Works for both THD (including CP>1) and SBHD layouts.
    """
    device = indices.device
    zero = indices.new_zeros((), dtype=torch.float32)
    if indices.numel() == 0:
        out = {"idx_valid_ratio": zero, "idx_local_collapse_rate": zero}
        if candidate_blocks is not None:
            out["idx_cand_hit_rate"] = zero
            out["idx_cand_block_util"] = zero
        return out

    use_thd = thd_layout is not None and compressed_layout is not None
    if indices.ndim == 3:
        # SBHD: [B, S, topk] -> take batch 0 [S, topk]
        idx_2d = indices[0]
    else:
        idx_2d = indices

    total_rows, topk = idx_2d.shape
    row_idx = _strided_row_indices(total_rows, max_rows, device)
    sel = idx_2d[row_idx].long()  # [R, topk]

    if use_thd:
        q_valid = thd_layout.valid_tokens[row_idx]
        q_pos = thd_layout.position_ids[row_idx].long()
        q_seq = thd_layout.sequence_ids[row_idx].long().clamp(min=0)
        valid_sel = (sel >= 0) & q_valid[:, None]
        k_pos_table = compressed_layout.position_ids.long()
        safe_sel = sel.clamp(min=0, max=max(k_pos_table.shape[0] - 1, 0))
        k_pos = k_pos_table[safe_sel] if k_pos_table.shape[0] > 0 else torch.zeros_like(sel)
        dist = q_pos[:, None] - k_pos
    else:
        q_valid = torch.ones((row_idx.shape[0],), dtype=torch.bool, device=device)
        valid_sel = sel >= 0
        q_pos = row_idx.long()
        k_pos = sel.clamp(min=0) * max(compress_ratio, 1)
        dist = q_pos[:, None] - k_pos

    valid_q_cnt = q_valid.sum().to(torch.float32)
    valid_sel_cnt = valid_sel.sum().to(torch.float32)
    valid_ratio = torch.where(
        valid_q_cnt > 0,
        valid_sel_cnt / (valid_q_cnt * float(max(topk, 1))).clamp(min=1.0),
        zero,
    )

    in_local_win = valid_sel & (dist >= 0) & (dist <= int(local_window_tokens))
    local_collapse = torch.where(
        valid_sel_cnt > 0,
        in_local_win.sum().to(torch.float32) / valid_sel_cnt.clamp(min=1.0),
        zero,
    )

    out: dict[str, torch.Tensor] = {
        "idx_valid_ratio": valid_ratio,
        "idx_local_collapse_rate": local_collapse,
    }

    if candidate_blocks is not None and hasattr(candidate_blocks, "indices") and hasattr(candidate_blocks, "block_size"):
        cb_idx = candidate_blocks.indices
        if cb_idx.ndim == 3:
            cb_2d = cb_idx[0]
        else:
            cb_2d = cb_idx
        if cb_2d.shape[0] == total_rows and cb_2d.shape[-1] > 0:
            cb_sub = cb_2d[row_idx].long()  # [R, topk_blocks]
            block_size = max(int(candidate_blocks.block_size), 1)
            if use_thd:
                cu_k = compressed_layout.cu_seqlens_padded.long()
                seq_start = cu_k[q_seq.clamp(max=max(cu_k.numel() - 1, 0))]
                sel_blocks = (sel - seq_start[:, None]).clamp(min=0) // block_size
            else:
                sel_blocks = sel.clamp(min=0) // block_size

            # [R, topk, topk_blocks] bool: 256 * 512 * 32 = 4 MB max -> bound R to 64 -> <= 1 MB!
            r_cb = min(sel_blocks.shape[0], 64)
            sb = sel_blocks[:r_cb]
            vs = valid_sel[:r_cb]
            cb = cb_sub[:r_cb]
            cb_valid = (cb >= 0) & q_valid[:r_cb, None]

            match = (sb.unsqueeze(-1) == cb.unsqueeze(-2)) & vs.unsqueeze(-1) & cb_valid.unsqueeze(-2)
            key_hit = match.any(dim=-1)  # [r_cb, topk]
            block_hit = match.any(dim=-2)  # [r_cb, topk_blocks]

            vs_cnt = vs.sum().to(torch.float32)
            cb_cnt = cb_valid.sum().to(torch.float32)
            out["idx_cand_hit_rate"] = torch.where(vs_cnt > 0, key_hit.sum().to(torch.float32) / vs_cnt.clamp(min=1.0), zero)
            out["idx_cand_block_util"] = torch.where(
                cb_cnt > 0, block_hit.sum().to(torch.float32) / cb_cnt.clamp(min=1.0), zero
            )

    return out
