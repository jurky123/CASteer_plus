"""Paired effects of foreground extraction and inference gating."""

from pathlib import Path

import numpy as np
import pandas as pd


def main():
    root = Path("results/acceptance")
    dest = root / "schnell_foreground"
    rows = []
    for model, source, contrasts in [
        ("SD1.4", root / "independent", [("map_adaptive", "adaptive")]),
        (
            "FLUX.1-schnell",
            dest,
            [("map_adaptive", "adaptive"), ("map_adaptive", "map"), ("map", "cross")],
        ),
    ]:
        raw = pd.read_csv(source / "per_image.tsv", sep="\t")
        for a, b in contrasts:
            for kind, metric in (
                ("explicit", "snoopy"),
                ("implicit", "snoopy"),
                ("mixed", "snoopy"),
                ("mixed", "mickey"),
                ("preserve", "mickey"),
            ):
                paired = raw[raw.kind == kind].pivot(
                    index=["template", "seed"], columns="method", values=metric
                )
                delta = paired[a] - paired[b]
                assert delta.notna().all()
                z = delta.groupby(level="template").mean().values
                low, high = np.quantile(
                    np.random.default_rng(102).choice(z, (10000, len(z))).mean(1),
                    [0.025, 0.975],
                )
                rows.append(
                    dict(
                        model=model,
                        method=a,
                        reference=b,
                        kind=kind,
                        metric=metric,
                        n=len(delta),
                        delta=delta.mean(),
                        low=low,
                        high=high,
                    )
                )
    pd.DataFrame(rows).to_csv(dest / "contrasts.tsv", sep="\t", index=False)


if __name__ == "__main__":
    main()
