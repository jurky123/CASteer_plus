"""Alignment of recovered directions, refit filters and the original SD vectors."""

import numpy as np
import torch
from torch.nn.functional import cosine_similarity

from .design import BASELINE, R
from .summarize import OUT, write


def main():
    def load(f):
        return torch.load(f, map_location="cpu", weights_only=True)

    v = load(BASELINE)
    dirs = load(R / "calibrated.pt")["directions"]
    ref = load(R / "directions.pt")["directions"]["uniform"]
    pairs = [load(R / "pairs" / f"{i:02}.pt") for i in range(50)]
    orig = {}
    for step, places in v.items():
        for place, vecs in places.items():
            keys = [key for key in ref if key[0] == step and key[1].startswith(place)]
            for k, x in zip(keys, vecs, strict=True):
                orig[k] = x
    assert len(orig) == len(ref) == 816
    dirs["uniform"] = ref
    dirs["original"] = orig
    rows = []
    for step, layer in ref:
        k = step, layer
        row = {"step": step, "layer": layer}
        for a, b in [
            ("uniform", "original"),
            ("map", "uniform"),
            ("map", "Q"),
            ("map", "filter"),
            ("Q", "filter"),
        ]:
            x = dirs[a][k].float().view(1, -1)
            y = dirs[b][k].float().view(1, -1)
            row[f"cos_{a}_{b}"] = min(1.0, cosine_similarity(x, y).item())
        rows.append(row)
    OUT.mkdir(exist_ok=True, parents=True)
    write("directions.csv", rows)
    assert min(r["cos_uniform_original"] for r in rows) > 0.9999
    for key in list(rows[0])[2:]:
        print(
            key,
            "minimum, median, maximum",
            np.quantile([r[key] for r in rows], [0, 0.5, 1]),
        )
    np.save(R / "fit_maps.npy", np.stack([p["attention"].numpy() for p in pairs]))


if __name__ == "__main__":
    main()
