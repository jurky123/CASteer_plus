"""Recover image-level official CLIP measurements from the retained Table 5 images."""

from pathlib import Path
import pandas as pd
from core.eval.clip import clip_score


def main():
    root = Path("results/sd14")
    out = Path("results/acceptance/timing")
    rows = []
    checks = []
    for concept in ("snoopy", "mickey"):
        reported = pd.read_csv(root / concept / "clip_score.tsv", sep="\t").set_index(
            "method"
        )
        for method in ("orig", "casteer"):
            files = sorted((root / concept / method).rglob("*.png"))
            assert len(files) == 800
            sc = clip_score(files, [concept] * len(files))
            empty = clip_score(files, [""] * len(files))
            for path, x, a in zip(files, sc, empty):
                rows.append(
                    dict(
                        concept=concept,
                        method=method,
                        image=str(path),
                        prompt=path.parent.name,
                        clip_score=float(x),
                        empty_score=float(a),
                    )
                )
            checks.append(
                dict(
                    concept=concept,
                    method=method,
                    rerun_score=float(sc.mean()),
                    archived_score=float(reported.loc[method, "clip_score"]),
                    rerun_accuracy=float((sc > empty).mean()),
                )
            )
    pd.DataFrame(rows).to_csv(out / "paper_per_image.tsv", sep="\t", index=False)
    pd.DataFrame(checks).to_csv(out / "paper_score_check.tsv", sep="\t", index=False)


if __name__ == "__main__":
    main()
