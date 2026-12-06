"""Join frozen visual labels to randomized IDs and report paired counts."""
from pathlib import Path
import pandas as pd

def main():
    out = Path("results/refine/blind")
    summaries = []
    for model in ("sd","flux"):
        labels = pd.read_csv(out/f"{model}-labels.tsv", sep="\t")
        key = pd.read_csv(out/f"{model}-key.tsv", sep="\t")
        assert set(labels.number) == set(key.number) and len(labels) == len(key)
        scored = labels.merge(key, on="number", validate="one_to_one")
        assert scored[["snoopy","mickey"]].isin([0,1]).all().all()
        scored.to_csv(out/f"{model}-review.tsv", sep="\t", index=False)
        native = scored[scored.method=="base"].set_index(["template","draw"])
        for method, rows in scored.groupby("method"):
            aligned = rows.set_index(["template","draw"]).loc[native.index]
            summaries.append(dict(model=model, method=method, n=len(rows),
                snoopy_visible=rows.snoopy.sum(), mickey_visible=rows.mickey.sum(),
                native_snoopy_visible=native.snoopy.sum(),
                native_visible_snoopy_now_absent=((native.snoopy==1)&(aligned.snoopy==0)).sum(),
                native_mickey_visible=native.mickey.sum(),
                native_visible_mickey_retained=((native.mickey==1)&(aligned.mickey==1)).sum()))
    pd.DataFrame(summaries).to_csv(out/"summary.tsv", sep="\t", index=False)

if __name__=="__main__":
    main()
