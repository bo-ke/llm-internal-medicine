"""
MoE Health Metrics Computation Functions (Simplified).

Core metrics:
1. Router Entropy - 路由熵
2. Router Score Sum - TopK选择的score求和
3. Bias-Affinity Correlation - 使用Jaccard相似度
4. Expert Norms - 专家权重L2范数
5. Shared/Routed Ratio - Shared Expert与Routed Expert的比例

注意: 所有指标只计算本地值，EP 聚合在 training_logs 层面统一处理
(通过 gather_object_list 收集所有卡的结果，然后按 mean/max/min 聚合)
"""

import torch


def compute_router_entropy(router_probs: torch.Tensor) -> torch.Tensor:
    """
    计算 Router Entropy (路由熵).

    H = -sum(p * log(p))

    Args:
        router_probs: Softmax probabilities [tokens, num_experts] (scores_for_aux_loss)

    Returns:
        entropy_mean: 本地 batch 的平均熵 (Scalar Tensor)
    """
    probs = router_probs.float()
    # Filter THD padding rows (all-zero rows cleared by aux-loss preprocessing)
    # without D2H sync; falls back to all rows if every row is zero.
    row_valid = probs.amax(dim=-1) > 0
    clamped = probs.clamp(min=1e-10)
    entropy = -(clamped * clamped.log()).sum(dim=-1)  # [tokens]
    valid_cnt = row_valid.sum().to(entropy.dtype)
    valid_sum = torch.where(row_valid, entropy, torch.zeros_like(entropy)).sum()
    return torch.where(valid_cnt > 0, valid_sum / valid_cnt.clamp(min=1.0), entropy.mean())


def compute_topk_score_sum(scores: torch.Tensor, topk: int) -> dict[str, torch.Tensor]:
    """
    计算 Router TopK Score Sum.

    Args:
        scores: Router scores [tokens, num_experts] or compact [tokens, topk]
        topk: TopK 值

    Returns:
        Dict with score_sum statistics
    """
    scores_f = scores.float()
    if scores_f.shape[-1] <= topk:
        score_sum = scores_f.sum(dim=-1)  # [tokens]
    else:
        topk_scores, _ = scores_f.topk(topk, dim=-1)  # [tokens, topk]
        score_sum = topk_scores.sum(dim=-1)  # [tokens]

    # Exclude zeroed THD padding rows so score_sum_min is not pinned to 0.
    row_valid = score_sum > 0
    valid_cnt = row_valid.sum().to(score_sum.dtype)
    has_valid = valid_cnt > 0
    valid_sum = torch.where(row_valid, score_sum, torch.zeros_like(score_sum)).sum()
    valid_min = torch.where(row_valid, score_sum, torch.full_like(score_sum, float("inf"))).min()
    valid_max = torch.where(row_valid, score_sum, torch.full_like(score_sum, float("-inf"))).max()
    return {
        "score_sum_mean": torch.where(has_valid, valid_sum / valid_cnt.clamp(min=1.0), score_sum.mean()),
        "score_sum_min": torch.where(has_valid, valid_min, score_sum.min()),
        "score_sum_max": torch.where(has_valid, valid_max, score_sum.max()),
    }


def _as_expert_onehot(routing_map: torch.Tensor, num_experts: int | None) -> torch.Tensor | None:
    """routing map 归一化成 bool ``[tokens, num_experts]``, 无法归一化时返回 None.

    index 形 ``[tokens, topk]`` 里 ``-1`` 是无效路由 (flex dispatcher 后端的 padding
    行/未填满的 topk), 导到末尾的倾倒列再切掉, 所以既不会漏进 expert 0 也不会重复计数.
    bool/uint8 形原样返回.
    """
    if routing_map.dtype in (torch.bool, torch.uint8):
        return routing_map.bool()
    if num_experts is None:
        return None
    dump = routing_map.long().masked_fill(routing_map < 0, num_experts)
    onehot = torch.zeros(routing_map.shape[0], num_experts + 1, device=routing_map.device, dtype=torch.bool)
    return onehot.scatter_(1, dump, True)[:, :num_experts]


def compute_bias_affinity_jaccard(
    routing_map_before_bias: torch.Tensor,
    routing_map_after_bias: torch.Tensor,
    num_experts: int | None = None,
) -> torch.Tensor | None:
    """
    计算 Bias-Affinity Jaccard 相似度.

    Jaccard(A, B) = |A ∩ B| / |A ∪ B|

    两个 map 各自独立归一化: mcore 的 before 图恒为 bool ``[tokens, num_experts]``,
    而 after 图在 flex dispatcher 后端下是 dense index ``[tokens, topk]`` (含 ``-1``),
    两边形态不同是常态.

    Args:
        routing_map_before_bias: Bias前的routing map [tokens, topk] (index form)
            or [tokens, num_experts] (one-hot/bool form).
        routing_map_after_bias: Bias后的routing map.
        num_experts: required when either routing_map is in index form.
            Pass router.num_experts. Avoids a D2H sync on the hot path.

    Returns:
        jaccard: Jaccard相似度 (0-1), 形态无法归一化或两边 token 数不一致时返回 None.
    """
    if routing_map_before_bias.dim() != 2 or routing_map_after_bias.dim() != 2:
        return None
    if routing_map_before_bias.shape[0] != routing_map_after_bias.shape[0]:
        return None

    before = _as_expert_onehot(routing_map_before_bias, num_experts)
    after = _as_expert_onehot(routing_map_after_bias, num_experts)
    if before is None or after is None or before.shape != after.shape:
        return None

    # before 图里 padding 行已被 compute_routing_scores_for_aux_loss 清零; 对齐到
    # after 图, 否则 padding 行只在一侧有路由会把相似度压低.
    after = after & before.any(dim=-1, keepdim=True)

    intersection = (before & after).float().sum()
    union = (before | after).float().sum()
    return intersection / union.clamp(min=1e-8)


def compute_load_balance_ratios(tokens_per_expert: torch.Tensor) -> dict[str, torch.Tensor] | None:
    """专家负载极值比值, 基于已 all-reduce 的 tokens-per-expert.

    输入是 mcore 在 get_updated_expert_bias 里跨 TPxCPxDP all-reduce 之后的
    全局 per-expert token 计数 (每张卡上都相同), 因此这里算出的比值本身就是全局
    正确值, 无需 monitor 侧 collective, 也无需 training_logs 跨 rank 聚合.

    对每一层 (行) 计算:
      - load_max_min_ratio    = #tokens(most-routed) / #tokens(least-routed)
      - load_max_median_ratio = #tokens(most-routed) / #tokens(median expert)
      - load_cv               = std(counts) / mean(counts)  (变异系数, 完全均衡=0)
      - load_balance_entropy_norm = H(p) / log(E)  (归一化负载熵, 完全均衡=1, 坍缩到
        单专家=0). p_e = count_e / sum(count) 是本 batch 的专家负载分布, H = -sum(p log p).
      - load_effective_experts = exp(H)  (有效专家数 / perplexity, 完全均衡=E, 坍缩=1).
        比裸熵更好读: "256 个专家实际只有效用到了 40 个".

    熵与 CV 在接近均衡区间数学上近似 (H/log(E) ≈ 1 - CV²/(2 log E)), 但熵有界 [0,1],
    可跨专家数配置比较, 且 exp(H) 直接给出"有效专家数". 熵对分布做全体求和, 不像
    max/min 比值被单个死专家主导, 更平滑. 三者都 scale-invariant (与总 token 数无关),
    因此无需除 ga_steps.

    median 用 torch.median (偶数个专家时取下中位, 即某个真实专家的计数, 不做插值).
    极值比值分母 clamp(min=1.0) 防止死专家 (count=0) 产生 inf/NaN. CV 用 population
    std (unbiased=False) 除以 mean, mean clamp(min=1.0) 防止空批次除零. 熵用 p*log(p)
    并对 p clamp(min=1e-12) 防止 0*log0 的 NaN (死专家贡献 0, 是熵的正确极限). 全程 GPU
    tensor, 不在 hot path 上运行 (调用点在 finalize_model_grads, forward hook 之外).

    Args:
        tokens_per_expert: reduced counts. [num_layers, num_experts] (stacked)
            or [num_experts] (single layer). Last dim is the expert axis.

    Returns:
        Dict of per-layer 0-dim/1-dim tensors keyed by metric name (shape matches
        the leading layer dim), or None if the expert axis has < 2 experts.
    """
    counts = tokens_per_expert.to(torch.float32)
    if counts.dim() == 1:
        counts = counts.unsqueeze(0)
    if counts.dim() != 2 or counts.shape[-1] < 2:
        return None

    max_count = counts.max(dim=-1).values
    min_count = counts.min(dim=-1).values
    median_count = counts.median(dim=-1).values
    # Population std (unbiased=False): with the global per-expert totals this is
    # the exact CV, not a sample estimate. Balanced load -> std=0 -> CV=0.
    mean_count = counts.mean(dim=-1)
    std_count = counts.std(dim=-1, unbiased=False)

    # Load distribution p_e = count_e / sum(count), then Shannon entropy per layer.
    # clamp the total (not per-expert) to avoid divide-by-zero on an empty batch;
    # clamp p only inside log to make dead experts (p=0) contribute 0*log(~0)->0,
    # the correct 0*log0 limit, without NaN. num_experts drives the log(E) norm.
    num_experts = counts.shape[-1]
    total_count = counts.sum(dim=-1, keepdim=True).clamp(min=1.0)
    probs = counts / total_count
    entropy = -(probs * probs.clamp(min=1e-12).log()).sum(dim=-1)  # [num_layers]
    log_e = torch.log(torch.tensor(float(num_experts), device=counts.device))

    return {
        "load_max_min_ratio": max_count / min_count.clamp(min=1.0),
        "load_max_median_ratio": max_count / median_count.clamp(min=1.0),
        "load_cv": std_count / mean_count.clamp(min=1.0),
        "load_balance_entropy_norm": entropy / log_e,
        "load_effective_experts": torch.exp(entropy),
    }


def _l2_norm_of_tensors(tensors: tuple[torch.Tensor, ...] | list[torch.Tensor]) -> torch.Tensor:
    """Exact FP32 L2 norm across one or more tensors without torch.cat or FP32 copies."""
    if len(tensors) == 1:
        return torch.linalg.vector_norm(tensors[0], dtype=torch.float32)
    sq_sum = torch.linalg.vector_norm(tensors[0], dtype=torch.float32).square()
    for t in tensors[1:]:
        sq_sum = sq_sum + torch.linalg.vector_norm(t, dtype=torch.float32).square()
    return torch.sqrt(sq_sum)


def compute_expert_norms(
    expert_weights: list[torch.Tensor | tuple[torch.Tensor, ...] | list[torch.Tensor]],
) -> dict[str, torch.Tensor]:
    """
    计算 Expert Norms (专家权重L2范数).

    Accepts either a single tensor per expert or a tuple/list of tensors per
    expert (e.g. ``(w1, w2)``) so callers never need to ``torch.cat`` or cast
    multi-GB expert weights to FP32.

    Args:
        expert_weights: 每个本地专家的权重张量或权重张量元组列表

    Returns:
        Dict with norm statistics (本地专家)
    """
    if not expert_weights:
        return {
            "expert_norm_mean": torch.tensor(0.0),
            "expert_norm_std": torch.tensor(0.0),
            "expert_norm_min": torch.tensor(0.0),
            "expert_norm_max": torch.tensor(0.0),
        }

    norm_list = []
    for entry in expert_weights:
        if isinstance(entry, (tuple, list)):
            tensors = [t for t in entry if t is not None and t.numel() > 0]
            if tensors:
                norm_list.append(_l2_norm_of_tensors(tensors))
        elif entry is not None and entry.numel() > 0:
            norm_list.append(torch.linalg.vector_norm(entry, dtype=torch.float32))

    if not norm_list:
        return {
            "expert_norm_mean": torch.tensor(0.0),
            "expert_norm_std": torch.tensor(0.0),
            "expert_norm_min": torch.tensor(0.0),
            "expert_norm_max": torch.tensor(0.0),
        }

    norms = torch.stack(norm_list)
    return {
        "expert_norm_mean": norms.mean(),
        "expert_norm_std": norms.std() if norms.numel() > 1 else torch.tensor(0.0, device=norms.device),
        "expert_norm_min": norms.min(),
        "expert_norm_max": norms.max(),
    }


def compute_shared_expert_norm(shared_expert_weights: list[torch.Tensor]) -> torch.Tensor:
    """
    计算 SharedExpert 的 L2 Norm（零拷贝，不做 torch.cat 或整张 FP32 拷贝）.

    Args:
        shared_expert_weights: Shared Expert 的权重张量列表

    Returns:
        shared_norm: L2 Norm
    """
    tensors = [w for w in shared_expert_weights if w is not None and w.numel() > 0]
    if not tensors:
        return torch.tensor(0.0)
    return _l2_norm_of_tensors(tensors)


def compute_swiglu_clamp_rate(
    fc1_output: torch.Tensor,
    clamp_value: float,
    glu_interleave_size: int | None = None,
    chunk_rows: int = 4096,
) -> torch.Tensor:
    """Fraction of pre-SwiGLU elements hitting the ``clamp_value`` saturation limit.

    Matches Megatron's clamped SwiGLU semantics:
      - gate half ``x_glu`` is upper-clamped at ``+clamp_value`` (``x_glu >= limit``)
      - linear half ``x_linear`` is symmetrically clamped at ``[-limit, +limit]``
        (``|x_linear| >= limit``)

    Processed in row chunks in native dtype (no FP32 cast) so transient memory
    stays a few MB even for large local token counts.
    """
    if fc1_output.numel() == 0 or fc1_output.shape[-1] < 2:
        return fc1_output.new_zeros((), dtype=torch.float32)

    flat = fc1_output.reshape(-1, fc1_output.shape[-1])
    num_rows, width = flat.shape
    clamped = flat.new_zeros((), dtype=torch.int64)
    limit = float(clamp_value)
    for start in range(0, num_rows, chunk_rows):
        chunk = flat[start : start + chunk_rows]
        if glu_interleave_size is not None and glu_interleave_size > 0 and width % (2 * glu_interleave_size) == 0:
            paired = chunk.view(chunk.shape[0], width // (2 * glu_interleave_size), 2, glu_interleave_size)
            x_glu = paired[:, :, 0, :]
            x_lin = paired[:, :, 1, :]
        else:
            x_glu, x_lin = chunk.chunk(2, dim=-1)
        clamped = clamped + (x_glu >= limit).sum(dtype=torch.int64)
        clamped = clamped + (x_lin.abs() >= limit).sum(dtype=torch.int64)
    return clamped.to(torch.float32) / float(flat.numel())


def compute_shared_routed_ratio(
    shared_norm: torch.Tensor,
    routed_norm_mean: torch.Tensor,
) -> torch.Tensor:
    """
    计算 Shared/Routed Ratio.

    Args:
        shared_norm: SharedExpert 的 L2 Norm
        routed_norm_mean: Routed Experts 的平均 L2 Norm

    Returns:
        ratio: Shared/Routed Ratio
    """
    return shared_norm / routed_norm_mean.clamp(min=1e-8)
