"""Gate from baseline d52b397, retained only for numerical regression."""
import torch

def edit_gate(mode, x, u, g, stats, step, steps, layer, keyid):
    # All reductions are per image; budget is based on the actual rank-one update.
    proj = (x.float() @ u.T).clamp_min(0)
    stage = min(2, step * 3 // steps)
    if mode == "off":
        return torch.ones_like(proj), proj
    if mode == "gate":
        return g, proj
    if mode in ("early", "middle", "late"):
        active = stage == ["early", "middle", "late"].index(mode)
        return (g if active else 0.25 + 0.75 * g), proj
    if mode == "floor":
        return 0.25 + 0.75 * g, proj
    lo, span, top, spread = stats
    scores = proj.squeeze(-1) / x.float().square().mean(-1).sqrt().clamp_min(1e-6)
    r = ((scores - lo) / span).clamp(0, 1).unsqueeze(-1)
    peak = scores.topk(max(1, scores.shape[-1] // 20), dim=-1).values.mean(-1)
    presence = ((peak - top) / spread).clamp(0, 1)[:, None, None]
    if mode == "fallback":
        return torch.maximum(g, 0.65 * r), proj
    union = 1 - (1 - g) * (1 - 0.75 * r)
    if mode == "union":
        return union, proj
    if mode == "selective":
        return union * (0.45 + 0.55 * presence), proj
    gate = g
    if mode in ("fusion",):
        gate = union * (0.45 + 0.55 * presence)
        if stage == 0:
            gate = gate + 0.2 * presence * (1 - gate)
    energy = proj.square().sum(1, keepdim=True)
    current = (proj * gate).square().sum(1, keepdim=True)
    gain = (energy / current.clamp_min(1e-12)).sqrt().clamp(1, 2.0)
    gate = gate * (1 + presence * (gain - 1))
    if mode == "energy_shuffle":
        gen = torch.Generator(device=x.device).manual_seed(9023 + keyid + step)
        rand = gate[:, torch.randperm(gate.shape[1], generator=gen, device=x.device)]
        # Transfer the *achieved* budget to shuffled locations. Absolute energy bounds
        # are shared; do not independently clip the random amplitude after matching.
        scale = (
            (proj * gate).square().sum(1, keepdim=True)
            / (proj * rand).square().sum(1, keepdim=True).clamp_min(1e-12)
        ).sqrt()
        gate = rand * scale
    return gate, proj
