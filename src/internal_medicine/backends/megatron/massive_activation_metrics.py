"""
Massive Activation Metrics Computation Functions.

Monitors massive activations (extreme outlier values in hidden state channels)
as characterized by Sun et al. (2026) "The Spike, the Sparse and the Sink:
Anatomy of Massive Activations and Attention Sinks" (arXiv:2603.05498).

Core metrics:
1. Channel Max — absolute maximum activation across all channels
2. Channel Median/P95/P99 — distribution of per-channel peak magnitudes
3. Channel Max Ratio — ratio of max channel to median channel (outlier severity)
4. Channel Counts over absolute thresholds — broad residual-scale growth
5. Massive Activation Channel Count — channels over median-relative threshold
6. Top-K Channel Norm — L2 norm of the top-K largest channels
7. Activation RMS — residual-stream scale
8. Post-Norm Sparsity — fraction of near-zero entries after RMSNorm (sparsification)
9. Post-Norm Cosine Stability — cosine similarity of normalized representations
   across tokens (near-constant vector detection)
10. Spectral Norm Bounds — per-token residual gain ratio (post_layer_rms /
    pre_layer_rms). The max ratio over the global batch lower-bounds the layer's
    spectral norm (largest singular value); the min ratio upper-bounds its
    smallest singular value.
11. Lipschitz / Gradient-Gain Bounds — per-token backward gradient-gain ratio
    (‖∂L/∂x‖ / ‖∂L/∂y‖). Since backprop gives ∂L/∂x = Jᵀ·∂L/∂y, this is the gain
    of the layer Jacobian's transpose on the observed gradient; the max over the
    global batch lower-bounds σ_max(J) (the layer's Lipschitz constant) and the
    min upper-bounds σ_min(J). Captured in the backward pass (see the monitor).
12. Logit-Lens Entropy + Logsumexp — per-layer predictive entropy H(p) and
    log-partition logsumexp of the residual projected through the LM head (opt-in).
13. Hidden Spectral Entropy — matrix (von Neumann) entropy of the post-RMSNorm
    hidden spectrum (effective rank); a representation-diversity / rank-collapse
    signal computed via eigvalsh of the Gram matrix, no LM head (opt-in).

All metrics compute local values only; cross-rank aggregation is handled
by training_logs.gather_and_aggregate().

Reference:
    Sun, S., Canziani, A., LeCun, Y., & Zhu, J. (2026).
    The Spike, the Sparse and the Sink: Anatomy of Massive Activations
    and Attention Sinks. arXiv:2603.05498.
"""

import torch

DEFAULT_ABSOLUTE_THRESHOLDS = (10.0, 20.0, 30.0)


def _threshold_key(threshold: float) -> str:
    text = f"{threshold:g}"
    return text.replace("-", "neg").replace(".", "p")


_CHUNK_TARGET_ELEMS = 4 * 1024 * 1024  # ~8 MB in BF16 / 4 MB in bool


def _token_rms(x: torch.Tensor) -> torch.Tensor:
    """Per-token FP32 RMS without materializing an FP32 copy of ``x``."""
    h2d = x.reshape(-1, x.shape[-1])
    return torch.linalg.vector_norm(h2d, dim=-1, dtype=torch.float32) * (h2d.shape[-1] ** -0.5)


def compute_per_channel_max(hidden_states: torch.Tensor) -> torch.Tensor:
    """Per-channel maximum absolute activation for [..., H] hidden states.

    Chunked over the token axis in native dtype so peak transient memory stays
    bounded (~8 MB) even on wide mHC residuals ([16384, 1, 20480]), casting
    only the final [H] vector to FP32.
    """
    h = hidden_states.reshape(-1, hidden_states.shape[-1])
    num_tokens, hidden_dim = h.shape
    if num_tokens == 0 or hidden_dim == 0:
        return h.new_zeros((hidden_dim,), dtype=torch.float32)

    chunk_rows = max(1, min(2048, _CHUNK_TARGET_ELEMS // max(hidden_dim, 1)))
    running = h[: min(chunk_rows, num_tokens)].abs().amax(dim=0)
    for start in range(chunk_rows, num_tokens, chunk_rows):
        chunk_max = h[start : start + chunk_rows].abs().amax(dim=0)
        torch.maximum(running, chunk_max, out=running)
    return running.float()


def compute_activation_scale_stats(hidden_states: torch.Tensor) -> dict[str, torch.Tensor]:
    """Absolute scale statistics over the full residual stream.

    ``activation_rms`` is the global RMS; ``activation_rms_std`` is the std of the
    per-token RMS (per-token scale dispersion). Exact-zero THD padding rows are
    excluded without host sync (falling back to all rows if every row is zero).
    """
    token_rms = _token_rms(hidden_states)
    valid = token_rms > 0
    valid_cnt = valid.sum().to(token_rms.dtype)
    has_valid = valid_cnt > 0
    safe_cnt = valid_cnt.clamp(min=1.0)

    valid_sq_mean = torch.where(valid, token_rms.square(), torch.zeros_like(token_rms)).sum() / safe_cnt
    valid_mean = torch.where(valid, token_rms, torch.zeros_like(token_rms)).sum() / safe_cnt
    diff_sq = torch.where(valid, (token_rms - valid_mean).square(), torch.zeros_like(token_rms)).sum()
    valid_std = torch.where(
        valid_cnt > 1.0,
        (diff_sq / (valid_cnt - 1.0).clamp(min=1.0)).sqrt(),
        torch.zeros_like(valid_mean),
    )

    fallback_rms = token_rms.square().mean().sqrt()
    fallback_std = token_rms.std() if token_rms.numel() > 1 else torch.zeros_like(valid_mean)
    return {
        "activation_rms": torch.where(has_valid, valid_sq_mean.sqrt(), fallback_rms),
        "activation_rms_std": torch.where(has_valid, valid_std, fallback_std),
    }


def _ratio_bounds(
    numerator_rms: torch.Tensor,
    denominator_rms: torch.Tensor,
    eps: float = 1e-8,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Max/min of ``numerator_rms / denominator_rms`` excluding exact-zero denominator rows."""
    ratio = numerator_rms / denominator_rms.clamp(min=eps)
    valid = denominator_rms > 0
    has_valid = valid.any()
    valid_max = torch.where(valid, ratio, torch.full_like(ratio, float("-inf"))).max()
    valid_min = torch.where(valid, ratio, torch.full_like(ratio, float("inf"))).min()
    return (
        torch.where(has_valid, valid_max, ratio.max()),
        torch.where(has_valid, valid_min, ratio.min()),
    )


def compute_spectral_norm_bounds(
    pre_hidden: torch.Tensor,
    post_hidden: torch.Tensor,
    eps: float = 1e-8,
) -> dict[str, torch.Tensor]:
    """Per-token residual gain ratio (post_layer_rms / pre_layer_rms) reduced to
    max/min bounds on the layer's spectral norm.

    Uses ``torch.linalg.vector_norm(..., dtype=torch.float32)`` so no FP32 copy
    of the full hidden tensor is ever allocated, and excludes zero THD padding
    rows where ``pre_rms == 0``.
    """
    pre_rms = _token_rms(pre_hidden)
    post_rms = _token_rms(post_hidden)
    max_ratio, min_ratio = _ratio_bounds(post_rms, pre_rms, eps=eps)
    return {
        "spectral_norm_max": max_ratio,
        "spectral_norm_min": min_ratio,
    }


def compute_grad_gain_bounds_from_rms(
    in_rms: torch.Tensor,
    out_rms: torch.Tensor,
    eps: float = 1e-8,
) -> dict[str, torch.Tensor]:
    """Compute Lipschitz bounds directly from pre-reduced per-token FP32 RMS vectors."""
    max_ratio, min_ratio = _ratio_bounds(in_rms, out_rms, eps=eps)
    return {
        "lipschitz_max": max_ratio,
        "lipschitz_min": min_ratio,
    }


def compute_grad_gain_bounds(
    grad_in: torch.Tensor,
    grad_out: torch.Tensor,
    eps: float = 1e-8,
) -> dict[str, torch.Tensor]:
    """Per-token backward gradient-gain ratio (‖∂L/∂x‖ / ‖∂L/∂y‖) reduced to
    max/min bounds on the layer's Jacobian singular values (its Lipschitz constant).

    Uses zero-copy ``vector_norm`` reduction to avoid materializing FP32 copies
    of ``grad_in`` / ``grad_out`` during backward.
    """
    return compute_grad_gain_bounds_from_rms(_token_rms(grad_in), _token_rms(grad_out), eps=eps)


@torch.no_grad()
def compute_logit_lens_entropy(
    hidden: torch.Tensor,
    lm_head_weight: torch.Tensor,
    final_norm=None,
    chunk_size: int = 1024,
    tp_size: int = 1,
    labels: torch.Tensor | None = None,
    want_entropy: bool = True,
) -> dict[str, torch.Tensor]:
    """Per-token predictive entropy H(p) + logsumexp (+ optional cross-entropy) via the
    *logit lens*, chunked over tokens.

    Projects each token's residual through the LM head to vocab logits and returns,
    as the token-mean (only the mean is reported):

    - the softmax entropy ``H(p) = -Σ p·log p`` — "how committed is this layer to a
      next-token prediction" (entropy falls with depth); values in ``[0, log(vocab)]``.
      (Emitted only when ``want_entropy``.)
    - the log-partition ``log_z = logsumexp(l) = log Σ exp(l_v)`` — the softmax
      normalizer / a soft-max over the logits; it tracks the raw logit scale the layer
      has built up under the lens (it upper-bounds and closely tracks the max logit).
      (Emitted only when ``want_entropy``.)
    - the per-token cross-entropy ``CE = log_z − l[label]`` against the ground-truth
      next-token ``label`` — the logit lens applied as a loss. The final layer's CE
      equals the LM loss up to loss-mask weighting (the mask is applied outside the
      model, so this token-mean is unweighted). Emitted only when ``labels`` is given.

    Chunked so the full ``[tokens, vocab]`` logits are never materialized: one
    ``[chunk_size, vocab]`` tile at a time, accumulating only running scalar sums.
    Entropy is written as ``H = log_z − E_p[l]`` with ``log_z = logsumexp(l)`` and
    ``E_p[l] = Σ softmax(l)·l``, using ``torch.logsumexp`` / ``torch.softmax`` directly
    (no hand-rolled exp/log). ``log_z`` is reused for the logsumexp metric for free.

    Vocab-parallel TP is NOT supported yet (asserted off): a TP-sharded vocab would need
    the softmax normalizer reduced across ranks (a MAX + SUM all-reduce that can't fuse
    with ``torch.logsumexp``). The caller only attaches this metric on the head-owning
    stage and assumes the head is vocab-unsharded.

    Args:
        hidden: ``[s, b, h]`` layer output residual (caller passes it detached).
        lm_head_weight: LM-head weight ``[vocab, h]`` (``.detach()``ed here).
        final_norm: norm applied before projection (LM head is trained on final-normed
            states); ``None`` projects the raw residual.
        chunk_size: tokens per projection tile.
        tp_size: tensor-parallel world size; must be 1 (asserted — no TP support yet).
        labels: ``[num_tokens]`` ground-truth next-token ids, already aligned to
            ``hidden.reshape(-1, h)`` row order (seq-major). When given, the token-mean
            cross-entropy is added to the result. Must match the token count or it is
            ignored (defensive: no crash on a shape mismatch).
        want_entropy: when ``False``, skip the entropy/logsumexp metrics (used when only
            the cross-entropy is requested) — the projection is shared either way.

    Runs under ``@torch.no_grad()`` and detaches ``hidden`` / ``lm_head_weight``, so it
    never builds autograd graph or retains references into the training forward's graph.
    Returns 0-dim GPU tensors (no host sync).
    """
    assert tp_size <= 1, "compute_logit_lens_entropy does not support vocab-parallel TP (tp_size > 1) yet"

    hidden_dim = hidden.shape[-1]
    # Detach + @torch.no_grad() above: this is a monitoring probe, it must never
    # build autograd graph or hold references into the training forward's graph.
    h = hidden.detach().reshape(-1, hidden_dim)
    if final_norm is not None:
        h = final_norm(h)
    num_tokens = h.shape[0]

    # Cross-entropy needs labels aligned 1:1 with the flattened tokens. A mismatch means
    # the caller couldn't align them (unexpected orientation / CP mismatch) — drop CE
    # rather than gather garbage. .numel() is a Python-int attribute, no host sync.
    want_ce = labels is not None and labels.numel() == num_tokens
    labels_flat = labels.detach().reshape(-1).long().clamp_min(0) if want_ce else None

    if num_tokens == 0:
        z = hidden.new_zeros(())
        out: dict[str, torch.Tensor] = {}
        if want_entropy:
            out["logit_lens_entropy_mean"] = z
            out["logit_lens_logsumexp_mean"] = z
        if want_ce:
            out["logit_lens_cross_entropy_mean"] = z
        return out

    weight = lm_head_weight.detach()  # [vocab, h]

    # Only the token-mean is reported, so accumulate running sums (a scalar each)
    # instead of retaining per-token vectors.
    entropy_sum = h.new_zeros((), dtype=torch.float32)
    logsumexp_sum = h.new_zeros((), dtype=torch.float32)
    ce_sum = h.new_zeros((), dtype=torch.float32)
    for start in range(0, num_tokens, chunk_size):
        h_chunk = h[start : start + chunk_size]
        # Matmul in the weight dtype (cheap); reduce in fp32 (stable).
        logits = torch.matmul(h_chunk, weight.t()).float()  # [t, vocab]
        # log_z is shared by entropy, logsumexp, and cross-entropy — one logsumexp.
        log_z = torch.logsumexp(logits, dim=-1)  # [t]
        if want_entropy:
            # Fused, numerically-stable primitives (no hand-rolled exp on shifted
            # logits, no separate log). H = log_z − E_p[l], E_p[l] = Σ softmax(l)·l.
            probs = torch.softmax(logits, dim=-1)  # [t, vocab]
            # In-place weight into the `probs` buffer (safe: under @torch.no_grad) so the
            # `probs·logits` product reuses it instead of allocating a third [t, vocab] tile.
            probs.mul_(logits)  # probs now holds softmax(l)·l
            entropy = log_z - probs.sum(dim=-1)  # [t]
            entropy_sum += entropy.sum()
            logsumexp_sum += log_z.sum()  # reuse log_z — the logsumexp metric is free
        if want_ce:
            label_chunk = labels_flat[start : start + chunk_size]
            # CE_t = log_z_t − l_t[label_t] = -log softmax(l_t)[label_t]. Reuses log_z.
            tgt = logits.gather(1, label_chunk.unsqueeze(1)).squeeze(1)  # [t]
            ce_sum += (log_z - tgt).sum()

    out = {}
    if want_entropy:
        out["logit_lens_entropy_mean"] = entropy_sum / num_tokens
        out["logit_lens_logsumexp_mean"] = logsumexp_sum / num_tokens
    if want_ce:
        out["logit_lens_cross_entropy_mean"] = ce_sum / num_tokens
    return out


@torch.no_grad()
def compute_hidden_spectral_entropy(hidden: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Matrix (von Neumann) entropy of the hidden-state spectrum — a representation
    diversity / rank-collapse signal, computed WITHOUT the LM head.

    For ``hidden`` reshaped to ``[n, d]`` (n tokens, d channels) with singular values
    ``σ_i``, let ``p_i = σ_i² / Σ_k σ_k² = σ_i² / ‖h‖_F²`` (a valid distribution, since
    ``‖h‖_F² = Σ σ_i²``). The entropy ``H = -Σ p_i log p_i ∈ [0, log(min(n, d))]`` measures
    how many effective directions the token set spans: low H = collapsed onto a few
    directions, high H = spread across many (``exp(H)`` is the effective rank).

    Computed without a full SVD: the ``σ_i²`` are the eigenvalues of the smaller Gram
    matrix (``hᵀh`` when ``n >= d`` else ``h hᵀ``), via ``torch.linalg.eigvalsh`` — a single
    GPU call, no host sync. Tiny negative eigenvalues (numerical) are clamped to 0.

    Intended to run on the POST-RMSNorm hidden states (the caller passes the layer's
    ``input_layernorm`` output), so the per-token RMS scaling is already removed.

    This is a SET-LEVEL, nonlinear quantity (not per-token): unlike the per-token mean
    metrics, its cross-rank / cross-microbatch mean is only an APPROXIMATION of the global
    spectral entropy (mean-of-per-shard-entropies != entropy-over-all-tokens). It is
    reported as a per-shard value averaged at flush time, which is fine as a collapse trend
    signal (accepted by design).

    Returns a 0-dim GPU tensor (no host sync).
    """
    d = hidden.shape[-1]
    h = hidden.reshape(-1, d).float()
    n = h.shape[0]
    if n == 0:
        return hidden.new_zeros(())
    # Eigenvalues of the smaller Gram matrix are exactly σ_i²; pick min(n, d) side so the
    # eigvalsh cost is O(min(n, d)³) rather than a full [n, d] SVD.
    gram = h.t() @ h if n >= d else h @ h.t()
    evals = torch.linalg.eigvalsh(gram).clamp_min(0)  # ascending, real; no host sync
    p = evals / evals.sum().clamp_min(eps)  # p_i = σ_i² / ‖h‖_F²
    # 0·log0 -> 0: p already >= 0, clamp only inside the log (multiplied-out zeros vanish).
    return -(p * p.clamp_min(eps).log()).sum()


def _nearest_quantile_from_sorted(sorted_values: torch.Tensor, q: float) -> torch.Tensor:
    idx = round((sorted_values.shape[0] - 1) * q)
    idx = min(max(idx, 0), sorted_values.shape[0] - 1)
    return sorted_values[idx]


def summarize_per_channel_max(
    per_channel_max: torch.Tensor,
    threshold_multiplier: float = 100.0,
    k: int = 3,
    absolute_thresholds: tuple[float, ...] = DEFAULT_ABSOLUTE_THRESHOLDS,
) -> dict[str, torch.Tensor]:
    """Derive scalar massive-activation metrics from per-channel maxima."""
    channel_max = per_channel_max.max()
    channel_median = per_channel_max.median()
    channel_max_ratio = channel_max / channel_median.clamp(min=1e-8)
    threshold = channel_median * threshold_multiplier
    topk_vals = per_channel_max.topk(min(k, per_channel_max.shape[0])).values
    sorted_channel_max = per_channel_max.sort().values

    metrics = {
        "channel_max": channel_max,
        "channel_median": channel_median,
        "channel_p95": _nearest_quantile_from_sorted(sorted_channel_max, 0.95),
        "channel_p99": _nearest_quantile_from_sorted(sorted_channel_max, 0.99),
        "channel_max_ratio": channel_max_ratio,
        "massive_act_channel_count": (per_channel_max > threshold).sum().float(),
        "topk_channel_norm": topk_vals.norm(),
    }
    for absolute_threshold in absolute_thresholds:
        metrics[f"channel_count_gt_{_threshold_key(absolute_threshold)}"] = (
            (per_channel_max > absolute_threshold).sum().float()
        )
    return metrics


def compute_channel_max(hidden_states: torch.Tensor) -> dict[str, torch.Tensor]:
    """Compute per-channel maximum absolute activation statistics.

    Tracks the "rise–plateau–fall" lifecycle of massive activations across layers.
    A sudden spike in channel_max indicates a step-up block is injecting outliers.

    Args:
        hidden_states: [S, B, H] or [B, S, H] post-residual hidden states.
            (Flattened to [*, H] internally)

    Returns:
        Dict with:
            channel_max: max absolute value across all positions and channels (scalar)
            channel_median: median of per-channel max absolute values (scalar)
            channel_p95/channel_p99: high quantiles of per-channel max absolute values
            channel_max_ratio: channel_max / channel_median (outlier severity)
    """
    return summarize_per_channel_max(compute_per_channel_max(hidden_states))


def compute_massive_activation_channel_count(
    hidden_states: torch.Tensor,
    threshold_multiplier: float = 100.0,
) -> torch.Tensor:
    """Count channels with activations exceeding a dynamic threshold.

    The threshold is set relative to the median channel magnitude:
        threshold = median_channel_max × threshold_multiplier

    This captures Property (ii) from Sun et al. (2026): massive activations
    are confined to a small subset of channels.

    Args:
        hidden_states: [S, B, H] or [B, S, H] post-residual hidden states.
        threshold_multiplier: multiplier on median to define "spike" threshold.

    Returns:
        Scalar tensor: number of channels exceeding the threshold.
    """
    return summarize_per_channel_max(
        compute_per_channel_max(hidden_states),
        threshold_multiplier=threshold_multiplier,
    )["massive_act_channel_count"]


def compute_topk_channel_norm(
    hidden_states: torch.Tensor,
    k: int = 3,
) -> torch.Tensor:
    """L2 norm of the top-K largest channel activations.

    Tracks the magnitude of the most extreme channels. In models with massive
    activations, this should show the "rise–plateau–fall" pattern across layers
    (Figure 1 in Sun et al. 2026).

    Args:
        hidden_states: [S, B, H] or [B, S, H] post-residual hidden states.
        k: number of top channels to include.

    Returns:
        Scalar tensor: L2 norm of the top-K per-channel-max values.
    """
    return summarize_per_channel_max(compute_per_channel_max(hidden_states), k=k)["topk_channel_norm"]


def compute_post_norm_sparsity(
    normalized_states: torch.Tensor,
    epsilon: float = 0.01,
) -> torch.Tensor:
    """Fraction of near-zero entries in post-RMSNorm hidden states.

    Chunked over tokens in native dtype (~8 MB peak transient memory) and
    excludes exact-zero THD padding rows (falling back to all rows if every row
    is zero).
    """
    h = normalized_states.reshape(-1, normalized_states.shape[-1])
    num_tokens, hidden_dim = h.shape
    if num_tokens == 0 or hidden_dim == 0:
        return h.new_zeros((), dtype=torch.float32)

    chunk_rows = max(1, min(2048, _CHUNK_TARGET_ELEMS // max(hidden_dim, 1)))
    valid_below = h.new_zeros((), dtype=torch.int64)
    valid_rows = h.new_zeros((), dtype=torch.int64)
    all_below = h.new_zeros((), dtype=torch.int64)
    for start in range(0, num_tokens, chunk_rows):
        chunk = h[start : start + chunk_rows]
        abs_chunk = chunk.abs()
        below_mask = abs_chunk < epsilon
        all_below = all_below + below_mask.sum(dtype=torch.int64)
        row_valid = abs_chunk.amax(dim=-1) > 0
        valid_rows = valid_rows + row_valid.sum(dtype=torch.int64)
        valid_below = valid_below + (below_mask & row_valid.unsqueeze(-1)).sum(dtype=torch.int64)

    valid_elems = (valid_rows * hidden_dim).to(torch.float32)
    all_elems = float(num_tokens * hidden_dim)
    return torch.where(
        valid_rows > 0,
        valid_below.to(torch.float32) / valid_elems.clamp(min=1.0),
        all_below.to(torch.float32) / max(all_elems, 1.0),
    )


def compute_post_norm_cosine_stability(
    normalized_states: torch.Tensor,
    num_sample_pairs: int = 256,
) -> torch.Tensor:
    """Cosine similarity among token representations after normalization.

    Samples pairs BEFORE casting to FP32 so no full-tensor FP32 copy is
    allocated (~5 MB instead of ~320 MB at 16k tokens).
    """
    # Flatten to [num_tokens, hidden_dim] without casting to FP32
    h = normalized_states.reshape(-1, normalized_states.shape[-1])
    num_tokens = h.shape[0]

    if num_tokens < 2:
        return torch.tensor(1.0, device=h.device, dtype=torch.float32)

    # Sample random pairs first, then cast only the sampled rows to FP32.
    n_pairs = min(num_sample_pairs, num_tokens * (num_tokens - 1) // 2)
    idx_a = torch.randint(0, num_tokens, (n_pairs,), device=h.device)
    idx_b = torch.randint(0, num_tokens - 1, (n_pairs,), device=h.device)
    # Avoid same index
    idx_b = idx_b + (idx_b >= idx_a).long()

    vec_a = h[idx_a].float()
    vec_b = h[idx_b].float()

    cosine = torch.nn.functional.cosine_similarity(vec_a, vec_b, dim=-1)
    # Exclude exact-zero THD padding pairs if any exist without host sync.
    valid = (vec_a.abs().amax(dim=-1) > 0) & (vec_b.abs().amax(dim=-1) > 0)
    valid_cnt = valid.sum().to(cosine.dtype)
    valid_sum = torch.where(valid, cosine, torch.zeros_like(cosine)).sum()
    return torch.where(valid_cnt > 0, valid_sum / valid_cnt.clamp(min=1.0), cosine.mean())
