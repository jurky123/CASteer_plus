"""Complement the six primary objectives with FID in every prompt group and latency."""

import json, time
from pathlib import Path
import numpy as np, pandas as pd, torch
from cleanfid import fid
from cleanfid.features import build_feature_extractor
from reproduction.refine.fit import ROOT
from reproduction.refine.metrics import exact_fid


@torch.inference_mode()
def main(model):
    root = (ROOT if model == "sd" else ROOT / "flux") / "confirm"
    old = Path("results/scale") / model / "metrics"
    dest = root / "all_fid"
    dest.mkdir(exist_ok=True, parents=True)
    inc = build_feature_extractor(
        "clean", device=torch.device("cuda"), use_dataparallel=False
    )
    while True:
        for summary in sorted((root / "metrics").glob("*.json")):
            d = json.loads(summary.read_text())
            m = d["method"]
            k = d["kind"]
            result = dest / f"{m}_{k}.json"
            if result.exists():
                continue
            if d.get("fid") is not None:
                value = d["fid"]
            else:
                folder = root / m / k
                assert len(list(folder.glob("*.png"))) == 800
                a = fid.get_folder_features(
                    str(folder),
                    inc,
                    num_workers=2,
                    batch_size=32,
                    mode="clean",
                    verbose=False,
                )
                assert a.shape == (800, 2048)
                value = exact_fid(np.load(old / f"base_{k}.npy"), a)
            result.write_text(json.dumps({**d, "fid": value}))
        rows = [json.loads(x.read_text()) for x in dest.glob("*.json")]
        if rows:
            pd.DataFrame(rows).sort_values(["method", "kind"]).to_csv(
                root / "all_fid.tsv", sep="\t", index=False
            )
        if (ROOT / "anchor_finished.json").exists() and len(rows) == len(
            list((root / "metrics").glob("*.json"))
        ):
            break
        time.sleep(25)


if __name__ == "__main__":
    import sys

    main(sys.argv[1])
