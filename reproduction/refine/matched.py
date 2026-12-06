"""Interpolate *screening* curves only within the measured β interval."""

import pandas as pd
from reproduction.refine.trial import ROOT
from reproduction.refine.metrics import score_table, METRICS


def main():
    tables = [
        pd.read_csv(ROOT / f, sep="\t")
        for f in ("pilot/scores.tsv", "pilot/semantic_scores/scores.tsv")
    ]
    x = score_table(pd.concat(tables).drop_duplicates(["method", "kind"]))
    goal = x.loc["map_adaptive", "explicit_s"]
    families = [
        "uniform",
        "map_adaptive",
        "energy",
        "fallback",
        "fusion",
        "combo",
        "protect_fusion",
        "intent_local",
    ]
    rows = []
    for family in families:
        points = sorted(
            [
                (b, x.loc[family + (f"@{b}" if b != 2 else ""), METRICS])
                for b in (1.5, 2, 2.5)
            ]
        )
        possible = []
        for (b0, y0), (b1, y1) in zip(points, points[1:]):
            d0 = y0.explicit_s - goal
            d1 = y1.explicit_s - goal
            if d0 * d1 > 0 or d0 == d1:
                continue
            r = -d0 / (d1 - d0)
            y = y0 + r * (y1 - y0)
            possible.append(
                dict(
                    family=family,
                    explicit_match=goal,
                    beta_low=b0,
                    beta_high=b1,
                    fraction=r,
                    **y.to_dict(),
                )
            )
        if possible:
            rows.append(possible[0])
        else:
            rows.append(dict(family=family, explicit_match=goal))
    pd.DataFrame(rows).to_csv(ROOT / "matched_screen.tsv", sep="\t", index=False)


if __name__ == "__main__":
    main()
