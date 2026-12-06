"""Separate exploratory cohort; candidate strengths are selected only on the custom screening split."""

import json
import pandas as pd
from reproduction.refine.anchor import METHODS
from reproduction.refine.finish import ROOT, launch, waitall, waitfile
from reproduction.refine.metrics import score_table, METRICS, UNITS


def gen(model, split, ms, gpus):
    waitall(
        [
            launch(
                "anchor",
                [model, split, *ms, "--worker", i, "--workers", len(gpus)],
                g,
                "anch_" + model + split + str(g),
            )
            for i, g in enumerate(gpus)
        ]
    )


def scoring(model, split, ms):
    return launch(
        "metrics",
        [split, *ms, "--model", model, "--suffix", "anchor_scores"],
        5,
        "anch_score_" + model + split,
    )


def main():
    ref = ["base", "map_adaptive"]
    waitall([scoring("sd", "pilot", ref + METHODS)])
    tab = score_table(pd.read_csv(ROOT / "pilot/anchor_scores/scores.tsv", sep="\t"))
    d = (tab.loc[METHODS, METRICS] - tab.loc["map_adaptive", METRICS]) / UNITS
    ranks = pd.DataFrame(dict(worst=d.max(1), mean=d.mean(1))).sort_values(
        ["worst", "mean"]
    )
    winner = ranks.index[0]
    (ROOT / "anchor_selection.json").write_text(
        json.dumps(dict(winner=winner, ranks=ranks.to_dict()), indent=2)
    )
    waitfile(ROOT / "semantic_finished.json")
    for model in ("sd", "flux"):
        ms = METHODS if model == "sd" else list(dict.fromkeys(["guard", winner]))
        if ms == ["guard"]:
            ms += ["anchor"]
        score = scoring(model, "confirm", ref + ms)
        gen(model, "confirm", ms, [4, 5, 6] if model == "sd" else [4, 6])
        waitall([score])
    for split in ("hard", "aliases", "conflict"):
        if split == "conflict":
            waitall(
                [
                    launch(
                        "trial",
                        [split, "base", "map_adaptive", "--worker", i, "--workers", 3],
                        g,
                        "conflict_ref" + str(g),
                    )
                    for i, g in enumerate([4, 5, 6])
                ]
            )
        score = scoring("sd", split, ref + [winner])
        gen("sd", split, [winner], [4, 5, 6])
        waitall([score])
    (ROOT / "anchor_finished.json").write_text(json.dumps(dict(winner=winner)))


if __name__ == "__main__":
    main()
