"""Tabulate direct decoding, paired removal and clean-plate error; show fixed examples."""

import json
import pandas as pd
import numpy as np
from PIL import Image, ImageDraw
from reproduction.acceptance.visual import ROOT, decode


def main():
    d = pd.read_csv(ROOT / "per_image.csv")
    assert len(d) == 24 * 3 * 2 * 11
    base = d[d.method == "base"].set_index(["depth", "input", "index"])
    d = d.join(
        base[["target_detect", "decoy_detect"]],
        on=["depth", "input", "index"],
        rsuffix="_base",
    )
    d["target_lost"] = (d.target_detect_base == 1) & (d.target_detect == 0)
    d["target_gained"] = (d.target_detect_base == 0) & (d.target_detect == 1)
    d["target_exact"] = ((d.target_errors == 0) & (d.gap >= 40)).astype(int)
    d["decoy_lost"] = (d.decoy_detect_base == 1) & (d.decoy_detect == 0)
    frame = d.groupby(["depth", "input", "method"]).agg(
        n=("index", "size"),
        target_hits=("target_detect", "sum"),
        decoy_hits=("decoy_detect", "sum"),
        exact_target_hits=("target_exact", "sum"),
        lost_vs_base=("target_lost", "sum"),
        gained_vs_base=("target_gained", "sum"),
        decoy_lost_vs_base=("decoy_lost", "sum"),
        clean_roi_mae=("clean_plate_roi_mae", "mean"),
        outside_clean_mae=("outside_clean_mae", "mean"),
        outside_vs_baseline_mae=("outside_base_mae", "mean"),
    )
    frame.to_csv(ROOT / "summary.tsv", sep="\t")
    inputs = json.loads((ROOT / "inputs.json").read_text())
    inputrows = []
    for r in inputs:
        for kind in ("target", "decoy", "clean"):
            with Image.open(ROOT / r["folder"] / (kind + ".png")) as im:
                inputrows.append(
                    dict(
                        group=r["group"],
                        index=r["index"],
                        kind=kind,
                        **decode(np.array(im), r["box"]),
                    )
                )
    pd.DataFrame(inputrows).to_csv(
        ROOT / "raw_inputs_decode.tsv", sep="\t", index=False
    )
    blank = pd.read_csv(ROOT / "blank/scan.csv")
    blank.groupby(["source", "method"]).agg(
        n=("index", "size"),
        target_hit=("target_hit", "sum"),
        decoy_hit=("decoy_hit", "sum"),
    ).to_csv(ROOT / "blank/summary.tsv", sep="\t")
    tile = 144
    labels = [
        "input",
        "true background",
        "base",
        "out 1",
        "out 5",
        "query 1",
        "query 5",
    ]
    panel = Image.new("RGB", (len(labels) * tile, 24 + tile * 6), "white")
    draw = ImageDraw.Draw(panel)
    for i, l in enumerate(labels):
        draw.text((i * tile + 5, 5), l, fill="black")
    for i in range(6):
        idx = i // 3
        kind = ("target", "decoy", "clean")[i % 3]
        folder = ROOT / "inputs/test" / f"{idx:02d}"
        files = [folder / (kind + ".png"), folder / "clean.png"] + [
            ROOT / "outputs/15" / m / kind / f"{idx:02d}.png"
            for m in ("base", "out1", "out5", "query1", "query5")
        ]
        for j, p in enumerate(files):
            with Image.open(p) as im:
                panel.paste(im.resize((tile, tile)), (j * tile, 24 + i * tile))
    panel.save(ROOT / "pairs.jpg", quality=93)


if __name__ == "__main__":
    main()
