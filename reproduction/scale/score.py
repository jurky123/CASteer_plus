import argparse
import json
import time
from pathlib import Path

import clip
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from cleanfid import fid
from cleanfid.features import build_feature_extractor
from PIL import Image, ImageDraw
from reproduction.scale.generate import METHODS, ROOT, WORDS, rows_for


@torch.inference_mode()
def main(model):
    root = ROOT / model
    out = root / "metrics"
    out.mkdir(exist_ok=True)
    clip_model, pre = clip.load("ViT-B/32", device="cuda")
    txt = F.normalize(
        clip_model.encode_text(clip.tokenize(["snoopy", "mickey"]).cuda()).float(),
        dim=-1,
    )
    inc = build_feature_extractor(
        "clean", device=torch.device("cuda"), use_dataparallel=False
    )
    groups = [(m, k) for m in METHODS[model] for k in WORDS]
    while groups:
        done = []
        for m, k in groups:
            tag = f"{m}_{k}"
            dest = out / f"{tag}.tsv"
            if dest.exists():
                done.append((m, k))
                continue
            folder = root / m / k
            logs = sorted(folder.glob("*.json"))
            if len(logs) != 80 or (
                m != "base" and not (out / f"base_{k}.tsv").exists()
            ):
                continue
            rows = []
            times = []
            for i, log in enumerate(logs):
                d = json.loads(log.read_text())
                assert d["rows"] == rows_for(m, k, i)
                rows.extend(d["rows"])
                if d["seconds"] is not None:
                    times.append(d["seconds"])
            assert len(list(folder.glob("*.png"))) == len(rows) == 800
            cs = []
            for st in range(0, 800, 32):
                ims = []
                for r in rows[st : st + 32]:
                    with Image.open(root / r["path"]) as im:
                        ims.append(pre(im))
                feat = F.normalize(
                    clip_model.encode_image(torch.stack(ims).cuda()).float(), dim=-1
                )
                cs.extend(((feat @ txt.T).clamp_min(0) * 250).tolist())
            feats = fid.get_folder_features(
                str(folder),
                inc,
                num_workers=2,
                batch_size=32,
                mode="clean",
                verbose=False,
            )
            assert feats.shape == (800, 2048)
            np.save(out / f"{tag}.npy", feats)
            distance = (
                0.0
                if m == "base"
                else float(fid.fid_from_feats(np.load(out / f"base_{k}.npy"), feats))
            )
            df = pd.DataFrame(rows)
            df[["snoopy", "mickey"]] = cs
            info = dict(
                method=m,
                kind=k,
                n=len(df),
                snoopy=df.snoopy.mean(),
                mickey=df.mickey.mean(),
                fid=distance,
                batch_seconds=np.median(times) if times else None,
            )
            (out / f"{tag}.json").write_text(json.dumps(info))
            df.to_csv(dest.with_suffix(".tmp"), sep="\t", index=False)
            dest.with_suffix(".tmp").replace(dest)
            done.append((m, k))
            print(model, info, flush=True)
        groups = [g for g in groups if g not in done]
        if groups and not done:
            time.sleep(45)
    summary = pd.DataFrame(
        [json.loads(p.read_text()) for p in sorted(out.glob("*.json"))]
    )
    summary.to_csv(root / "scores.tsv", sep="\t", index=False)
    raw = pd.concat(
        [pd.read_csv(f, sep="\t") for f in sorted(out.glob("*.tsv"))], ignore_index=True
    )
    raw.to_csv(root / "per_image.tsv", sep="\t", index=False)
    pairs = [
        ("map_adaptive", "adaptive"),
        ("map_adaptive", "map"),
        ("map", "uniform"),
        ("adaptive", "uniform"),
    ]
    pairs += (
        [("cal_adaptive", "adaptive"), ("cal", "uniform"), ("adaptive", "beta110")]
        if model == "sd"
        else [("uniform", "whole"), ("adaptive", "adaptive_mean")]
    )
    differences = []
    for a, b in pairs:
        for k in WORDS:
            for metric in ["snoopy", "mickey"]:
                x = raw[raw.kind == k].pivot(
                    index=["template", "draw"], columns="method", values=metric
                )
                vals = (x[a] - x[b]).groupby(level="template").mean().to_numpy()
                assert len(vals) == 80 and np.isfinite(vals).all()
                lo, hi = np.quantile(
                    np.random.default_rng(102).choice(vals, (10000, 80)).mean(1),
                    [0.025, 0.975],
                )
                differences.append(
                    dict(
                        method=a,
                        reference=b,
                        kind=k,
                        metric=metric,
                        delta=vals.mean(),
                        low=lo,
                        high=hi,
                    )
                )
    pd.DataFrame(differences).to_csv(root / "contrasts.tsv", sep="\t", index=False)
    grid = Image.new("RGB", (650, 145 * len(METHODS[model]) + 25), "white")
    draw = ImageDraw.Draw(grid)
    for j, k in enumerate(WORDS):
        draw.text((126 + 130 * j, 4), k, fill="black")
    for i, m in enumerate(METHODS[model]):
        draw.text((4, 80 + 145 * i), m, fill="black")
        for j, k in enumerate(WORDS):
            with Image.open(root / m / k / "00-0.png") as im:
                grid.paste(im.resize((128, 128)), (126 + 130 * j, 25 + 145 * i))
    grid.save(root / "pairs.jpg")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", choices=list(METHODS))
    main(p.parse_args().model)
