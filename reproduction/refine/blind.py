"""Prepare randomized strips for blinded visual review. Keep the key separate."""

import argparse, json, csv
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from reproduction.refine.fit import ROOT


def main(model):
    frozen = json.loads((ROOT / "followup.json").read_text())["frozen"][0]
    semantic = json.loads((ROOT / "semantic_selection.json").read_text())[
        "pilot_winner"
    ]
    scores = ROOT / ("flux" if model == "flux" else "") / "confirm"
    anchor = json.loads((ROOT / "anchor_selection.json").read_text())["winner"]
    repair = json.loads((ROOT / "repair_selection.json").read_text())["winner"]
    methods = ["base", "map_adaptive", frozen, semantic, anchor, repair]
    out = ROOT / "blind"
    out.mkdir(exist_ok=True)
    rng = np.random.default_rng(919727)
    # Equal samples per method, same mixed prompt and noise, no outcome-based selection.
    pairs = [
        (i, int(j))
        for i, j in zip([1, 9, 18, 28, 36, 45, 54, 63, 71, 79], rng.integers(0, 10, 10))
    ]
    records = [(m, i, j) for m in methods for i, j in pairs]
    rng.shuffle(records)
    for start in range(0, len(records), 10):
        grid = Image.new("RGB", (5 * 235, 2 * 263), "white")
        pen = ImageDraw.Draw(grid)
        for idx, (m, i, j) in enumerate(records[start : start + 10]):
            f = scores / m / "mixed" / f"{i:02d}-{j}.png"
            if not f.exists():
                f = Path("results/scale") / model / m / "mixed" / f"{i:02d}-{j}.png"
            with Image.open(f) as im:
                grid.paste(im.resize((230, 230)), ((idx % 5) * 235, (idx // 5) * 263))
            pen.text(
                ((idx % 5) * 235 + 4, (idx // 5) * 263 + 232),
                str(start + idx + 1),
                fill="black",
            )
        grid.save(out / f"{model}-{start // 10 + 1}.jpg", quality=93)
    with (out / f"{model}-key.tsv").open("w") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["number", "method", "template", "draw"])
        for n, r in enumerate(records, 1):
            w.writerow([n, *r])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model")
    main(p.parse_args().model)
