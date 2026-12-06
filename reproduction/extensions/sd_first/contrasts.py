"""Same-prompt differences, bootstrapping templates rather than individual images."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd

comparisons = [
    ("map_adaptive", "adaptive"),
    ("cal_adaptive", "adaptive"),
    ("hard", "beta170"),
    ("adaptive", "beta110"),
    ("visual_qcal", "visual_query"),
    ("map", "rank1"),
    ("rank3", "map"),
    ("cal", "rank3"),
    ("soft", "shuffle"),
    ("hard", "half"),
    ("hard", "hard_shuffle"),
    ("adaptive", "adaptive_mean"),
    ("map_hard", "hard"),
    ("cal_hard", "hard"),
    ("cal_hard", "rank1"),
    ("combo", "cal"),
    ("visual_query", "visual_out"),
    ("visual_query", "base"),
    ("literal", "base"),
]


def main(root):
    raw = pd.read_csv(root / "per_image.tsv", sep="\t")
    rows = []
    for new, old in comparisons:
        for kind in raw.kind.unique():
            samples = raw[raw.kind == kind]
            a = samples[samples.method == new].set_index(["template", "seed"])
            b = samples[samples.method == old].set_index(["template", "seed"])
            if a.empty or b.empty:
                continue
            assert a.index.equals(b.index)
            delta = (
                (
                    a[["snoopy", "mickey", "base_cos"]]
                    - b[["snoopy", "mickey", "base_cos"]]
                )
                .groupby("template")
                .mean()
            )
            for metric in delta:
                d = delta[metric].values
                lo, hi = np.quantile(
                    np.random.default_rng(42).choice(d, (10000, len(d))).mean(1),
                    [0.025, 0.975],
                )
                rows.append(
                    dict(
                        method=new,
                        reference=old,
                        kind=kind,
                        metric=metric,
                        delta=d.mean(),
                        low=lo,
                        high=hi,
                    )
                )
    pd.DataFrame(rows).to_csv(root / "contrasts.tsv", sep="\t", index=False)
    tab = raw.groupby(["method", "kind"])[["snoopy", "mickey"]].mean().unstack()
    cols = [
        ("snoopy", "explicit"),
        ("snoopy", "implicit"),
        ("snoopy", "mixed"),
        ("mickey", "mixed"),
        ("mickey", "preserve"),
    ]
    print(tab[cols].round(2).to_string())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    main(p.parse_args().root)
