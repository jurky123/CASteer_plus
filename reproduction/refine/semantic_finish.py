import time, json
from reproduction.refine.finish import ROOT, launch, waitall, waitfile
from reproduction.refine.metrics import score_table, METRICS, UNITS
import pandas as pd
from reproduction.refine.semantic import METHODS


def scoring(model, split, ms):
    return launch(
        "metrics",
        [split, *ms, "--model", model, "--suffix", "semantic_scores"],
        5,
        "sem_score_" + model + split,
    )


def gen(model, split, methods, gpus):
    waitall(
        [
            launch(
                "semantic",
                [model, split, *methods, "--worker", i, "--workers", len(gpus)],
                g,
                "sem_" + model + split + str(g),
            )
            for i, g in enumerate(gpus)
        ]
    )


def main():
    ref = ["base", "map_adaptive"]
    candidates = METHODS + ["intent_local@1.5", "intent_local@2.5"]
    waitall([scoring("sd", "pilot", ref + candidates)])
    d = score_table(pd.read_csv(ROOT / "pilot/semantic_scores/scores.tsv", sep="\t"))
    z = (d.loc[candidates, METRICS] - d.loc["map_adaptive", METRICS]) / UNITS
    ranks = pd.DataFrame({"worst": z.max(axis=1), "mean": z.mean(axis=1)}).sort_values(
        ["worst", "mean"]
    )
    top = ranks.index[0]
    methods = list(dict.fromkeys(METHODS + [top]))
    (ROOT / "semantic_selection.json").write_text(
        json.dumps(
            dict(pilot_winner=top, confirm_methods=methods, ranking=ranks.to_dict()),
            indent=2,
        )
    )
    # Keep separate from the pre-registered internal-feature-only selection.
    waitfile(ROOT / "finished.json")
    for model, ms in [("sd", methods), ("flux", list(dict.fromkeys(["intent", top])))]:
        score = scoring(model, "confirm", ref + ms)
        gen(model, "confirm", ms, [4, 5, 6] if model == "sd" else [4, 6])
        waitall([score])
    score = scoring("sd", "hard", ref + [top])
    gen("sd", "hard", [top], [4, 5, 6])
    waitall([score])
    for m in ref:
        waitall([launch("trial", ["aliases", m], 4, "alias_" + m)])
    score = scoring("sd", "aliases", ref + [top])
    gen("sd", "aliases", [top], [4, 5, 6])
    waitall([score])
    (ROOT / "semantic_finished.json").write_text(json.dumps(dict(top=top)))


if __name__ == "__main__":
    main()
