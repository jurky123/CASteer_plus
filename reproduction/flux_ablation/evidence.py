"""Probe-free spatial-smoothed cosine and contrastive (D) feature evidence."""

import math
import torch
import torch.nn.functional as F


def normalized_projection(x, directions):
    """RMS-normalized signed projection of x [B, N, C] onto directions [K, C]."""
    x_f = x.float()
    d_f = directions.float()
    if d_f.ndim == 1:
        d_f = d_f.unsqueeze(0)
    rms = x_f.square().mean(-1, keepdim=True).sqrt().clamp_min(1e-6)
    return (x_f @ d_f.T) / rms


def spatial_smooth(scores, kernel_size=3):
    """Apply 2D spatial average pooling to [B, N] or [B, N, K] token maps."""
    if kernel_size <= 1:
        return scores
    if kernel_size % 2 == 0:
        raise ValueError("kernel_size must be an odd positive integer")
    squeeze_last = scores.ndim == 2
    tensor = scores.unsqueeze(-1) if squeeze_last else scores
    if tensor.ndim != 3:
        raise ValueError("Expected [B, N] or [B, N, K] score tensor")
    batch, tokens, channels = tensor.shape
    side = math.isqrt(tokens)
    if side * side != tokens or side < 2:
        return scores
    grid = tensor.transpose(1, 2).reshape(batch, channels, side, side)
    pad = kernel_size // 2
    smoothed = F.avg_pool2d(
        grid,
        kernel_size=kernel_size,
        stride=1,
        padding=pad,
        count_include_pad=False,
    )
    out = smoothed.reshape(batch, channels, tokens).transpose(1, 2)
    return out.squeeze(-1) if squeeze_last else out


def smooth_cosine_scores(x, u, kernel_size=3):
    """Non-negative RMS-normalized projection smoothed over the HxW token grid."""
    raw = normalized_projection(x, u).squeeze(-1).clamp_min(0)
    return spatial_smooth(raw, kernel_size=kernel_size)


def contrastive_evidence(
    x,
    u_target,
    u_retain,
    target_norm,
    retain_norm,
    contrast_weight=0.5,
    kernel_size=3,
):
    """Per-position contrastive score: z_target(h) - lambda * max(0, max_c z_retain_c(h)).

    All reductions are strictly per image and per spatial position.
    """
    if contrast_weight < 0:
        raise ValueError("contrast_weight must be >= 0")
    t_raw = normalized_projection(x, u_target).squeeze(-1)
    t_smooth = spatial_smooth(t_raw, kernel_size=kernel_size)
    mu_t, sigma_t = target_norm
    z_t = (t_smooth - mu_t) / sigma_t.clamp_min(1e-3)
    if u_retain is None or u_retain.numel() == 0 or contrast_weight == 0:
        return z_t
    r_raw = normalized_projection(x, u_retain)
    r_smooth = spatial_smooth(r_raw, kernel_size=kernel_size)
    mu_r, sigma_r = retain_norm
    z_r = (r_smooth - mu_r) / sigma_r.clamp_min(1e-3)
    max_retain = z_r.max(dim=-1).values.clamp_min(0)
    return z_t - contrast_weight * max_retain


def bounded_gate(score, lo, span):
    """Map scalar spatial score [B, N] into [0, 1] gate [B, N, 1]."""
    return ((score - lo) / span.clamp_min(1e-4)).clamp(0, 1).unsqueeze(-1)
