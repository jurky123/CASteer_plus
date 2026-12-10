"""Frozen image scoring, robust sample aggregation and retain-space protection."""

import torch
import torch.nn.functional as F


def quality_weights(positive_margin, negative_margin, temperature=0.03, floor=0.15):
    """Margins are target cosine minus the largest competing-description cosine.

    A good pair contains the target in its positive image and excludes it from
    its negative image. This is a heuristic score, not a calibrated probability.
    """
    p, n = torch.as_tensor(positive_margin).float(), torch.as_tensor(negative_margin).float()
    if p.ndim != 1 or p.shape != n.shape or p.numel() == 0:
        raise ValueError("Expected equally sized nonempty margin vectors")
    if not torch.isfinite(p).all() or not torch.isfinite(n).all():
        raise ValueError("Non-finite quality scores")
    if temperature <= 0 or not 0 < floor <= 1:
        raise ValueError("Invalid temperature or weight floor")
    raw = torch.sigmoid(p / temperature) * torch.sigmoid(-n / temperature)
    if raw.max() < 0.1:
        raise ValueError("All pairs have low target evidence; inspect estimation images")
    weights = raw.clamp(min=floor, max=1.0)
    ess = weights.sum().square() / weights.square().sum()
    return weights, {"raw": raw.tolist(), "weights": weights.tolist(), "effective_samples": ess.item()}


def weighted_direction(differences, weights=None):
    """Unit row vector; equal weights recover the existing mean estimator."""
    d = torch.as_tensor(differences).float()
    w = torch.ones(len(d), device=d.device) if weights is None else torch.as_tensor(weights, device=d.device).float()
    if d.ndim != 2 or w.shape != (len(d),) or not len(d):
        raise ValueError("Expected [pairs, channels] differences and [pairs] weights")
    if not torch.isfinite(d).all() or not torch.isfinite(w).all() or (w < 0).any() or w.sum() <= 0:
        raise ValueError("Invalid differences or weights")
    v = (w[:, None] * d).sum(0, keepdim=True) / w.sum()
    if v.norm() < 1e-8:
        raise ValueError("Degenerate concept direction")
    return F.normalize(v, dim=-1)


def protect_direction(direction, retain_directions, strength=0.7):
    """Remove a configurable fraction of the retain span, handling dependent rows."""
    if not 0 <= strength <= 1:
        raise ValueError("Protection strength must be in [0, 1]")
    if strength == 0:
        return direction.clone()
    v = torch.as_tensor(retain_directions, device=direction.device).float()
    if v.ndim != 2 or v.shape[1] != direction.shape[-1] or not torch.isfinite(v).all():
        raise ValueError("Invalid retain directions")
    _, s, vh = torch.linalg.svd(v, full_matrices=False)
    basis = vh[s > s.max().clamp_min(1e-8) * 1e-5]
    result = direction.float() - strength * ((direction.float() @ basis.T) @ basis)
    if result.norm() < 1e-8:
        raise ValueError("Protection removed the entire target direction")
    return F.normalize(result, dim=-1)
