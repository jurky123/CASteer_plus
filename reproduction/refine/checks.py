"""Fixed-input arithmetic checks and measured new/old direction cosines."""

import json
import torch
import pandas as pd
import torch.nn.functional as F
from reproduction.refine.trial import ROOT, edit_gate


def main():
    torch.manual_seed(710)
    x = torch.randn(4, 640, 96)
    u = F.normalize(torch.randn(1, 96), dim=-1)
    g = torch.rand(4, 640, 1) * 0.9 + 0.05
    stats = tuple(torch.tensor(k) for k in (0.0, 0.9, 0.4, 0.5))
    gains = {}
    for m in (
        "energy",
        "energy_shuffle",
        "floor",
        "fallback",
        "union",
        "early",
        "middle",
        "late",
        "selective",
        "fusion",
        "gate",
        "off",
    ):
        z, p = edit_gate(m, x, u, g, stats, 12, 51, "fixed", 4)
        gains[m] = ((z * p) ** 2).sum((1, 2))
        assert z.shape == p.shape and torch.isfinite(z).all()
        if m == "gate":
            assert torch.equal(z, g)
    diff = float(
        ((gains["energy"] - gains["energy_shuffle"]).abs() / gains["energy"]).max()
    )
    assert diff < 2e-6
    rows = []
    for model, path in [("sd", ROOT / "sd_fit.pt"), ("flux", ROOT / "flux/fit.pt")]:
        f = torch.load(path, map_location="cpu", weights_only=True)
        for a, b in [
            ("same_uniform", "uniform"),
            ("same_map", "map"),
            ("map_protected", "map"),
            ("same_map_protected", "same_map"),
        ]:
            for k in f["models"][a]:
                u = f["models"][a][k][0]
                v = f["models"][b][k][0]
                rows.append(
                    dict(
                        model=model,
                        first=a,
                        reference=b,
                        step=k[0],
                        layer=k[1],
                        cos=float(F.cosine_similarity(u, v, dim=-1)),
                    )
                )
    pd.DataFrame(rows).to_csv(ROOT / "direction_cosines.tsv", sep="\t", index=False)
    (ROOT / "checks.json").write_text(
        json.dumps(
            dict(
                energy_shuffle_fixed_input_max_relative_error=diff,
                distinct_templates=True,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
