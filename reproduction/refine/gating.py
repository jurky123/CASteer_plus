"""Shared, configurable inference gates (defaults preserve the archived trial)."""

from dataclasses import dataclass
import math
import torch
from reproduction.refine.evidence import bounded_gate, contrastive_evidence, smooth_cosine_scores


@dataclass(frozen=True)
class GateConfig:
    floor: float = 0.25
    fallback: float = 0.65
    feature_weight: float = 0.75
    presence_floor: float = 0.45
    early_boost: float = 0.2
    max_gain: float = 2.0
    smooth_kernel: int = 3
    contrast_weight: float = 0.5
    attn_blend: float = 0.0

    def __post_init__(self):
        for name in ("floor", "fallback", "feature_weight", "presence_floor", "early_boost", "attn_blend"):
            if not 0 <= getattr(self, name) <= 1:
                raise ValueError(f"{name} must be in [0, 1]")
        if not math.isfinite(self.max_gain) or self.max_gain < 1:
            raise ValueError("max_gain must be finite and >= 1")
        if not isinstance(self.smooth_kernel, int) or self.smooth_kernel < 1 or self.smooth_kernel % 2 == 0:
            raise ValueError("smooth_kernel must be an odd positive integer")
        if not math.isfinite(self.contrast_weight) or self.contrast_weight < 0:
            raise ValueError("contrast_weight must be finite and >= 0")


def edit_gate(mode, x, u, g, stats, step, steps, layer, keyid, *, config=None, evidence=None):
    """Rank-one gates; reductions are per image, never across a CFG batch."""
    cfg = config or GateConfig()
    proj = (x.float() @ u.T).clamp_min(0)
    stage = min(2, step * 3 // steps)
    if mode == "off":
        return torch.ones_like(proj), proj
    if mode == "gate":
        return g, proj
    if mode == "smooth_cos":
        lo, span = stats[0], stats[1]
        scores = smooth_cosine_scores(x, u, kernel_size=cfg.smooth_kernel)
        gate = bounded_gate(scores, lo, span)
        if cfg.attn_blend > 0 and g is not None:
            gate = 1 - (1 - cfg.attn_blend * g) * (1 - gate)
        return gate, proj
    if mode == "contrastive":
        if evidence is None:
            raise ValueError("contrastive mode requires calibrated evidence statistics")
        score = contrastive_evidence(
            x,
            u,
            evidence.get("retain_directions"),
            evidence["target_norm"],
            evidence.get("retain_norm"),
            contrast_weight=cfg.contrast_weight,
            kernel_size=cfg.smooth_kernel,
        )
        lo, span = evidence["contrast_bounds"]
        gate = bounded_gate(score, lo, span)
        if cfg.attn_blend > 0 and g is not None:
            gate = 1 - (1 - cfg.attn_blend * g) * (1 - gate)
        return gate, proj
    if mode in ("early", "middle", "late"):
        active = stage == ["early", "middle", "late"].index(mode)
        return (g if active else cfg.floor + (1 - cfg.floor) * g), proj
    if mode == "floor":
        return cfg.floor + (1 - cfg.floor) * g, proj
    lo, span, top, spread = stats
    scores = proj.squeeze(-1) / x.float().square().mean(-1).sqrt().clamp_min(1e-6)
    r = ((scores - lo) / span).clamp(0, 1).unsqueeze(-1)
    peak = scores.topk(max(1, scores.shape[-1] // 20), dim=-1).values.mean(-1)
    presence = ((peak - top) / spread).clamp(0, 1)[:, None, None]
    if mode == "fallback":
        return torch.maximum(g, cfg.fallback * r), proj
    union = 1 - (1 - g) * (1 - cfg.feature_weight * r)
    if mode == "union":
        return union, proj
    if mode == "selective":
        return union * (cfg.presence_floor + (1 - cfg.presence_floor) * presence), proj
    if mode not in ("energy", "energy_shuffle", "fusion"):
        raise ValueError(f"Unknown gate: {mode}")
    gate = g
    if mode == "fusion":
        gate = union * (cfg.presence_floor + (1 - cfg.presence_floor) * presence)
        if stage == 0:
            gate = gate + cfg.early_boost * presence * (1 - gate)
    energy = proj.square().sum(1, keepdim=True)
    current = (proj * gate).square().sum(1, keepdim=True)
    gain = (energy / current.clamp_min(1e-12)).sqrt().clamp(1, cfg.max_gain)
    gate = gate * (1 + presence * (gain - 1))
    if mode == "energy_shuffle":
        gen = torch.Generator(device=x.device).manual_seed(9023 + keyid + step)
        rand = gate[:, torch.randperm(gate.shape[1], generator=gen, device=x.device)]
        num = (proj * gate).square().sum(1, keepdim=True)
        denom = (proj * rand).square().sum(1, keepdim=True)
        scale = torch.where(denom > 1e-10, (num / denom.clamp_min(1e-12)).sqrt(), torch.ones_like(denom))
        gate = rand * scale
    return gate, proj
