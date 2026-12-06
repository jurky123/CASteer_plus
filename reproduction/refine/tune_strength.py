"""Obtain measured strength matches, without accessing the confirmation set for tuning."""

import json, subprocess, os, sys, time
from pathlib import Path
import pandas as pd
import torch, clip
import torch.nn.functional as F
from PIL import Image
from reproduction.refine.fit import ROOT
from reproduction.refine.metrics import score_table, METRICS, UNITS
from reproduction.refine.finish import waitfile

FAMILIES = [
    "uniform",
    "energy",
    "fallback",
    "fusion",
    "combo",
    "protect_fusion",
    "intent_local",
    "anchor",
]


def group(fam):
    return (
        "semantic"
        if fam == "intent_local"
        else "anchor"
        if fam == "anchor"
        else "trial"
    )


def call(fam, method, split, explicit=False):
    module = group(fam)
    cmd = [
        sys.executable,
        "-um",
        "reproduction.refine." + module,
        *(["sd"] if module != "trial" else []),
        split,
        method,
    ]
    subprocess.run(
        cmd,
        check=True,
        env={**os.environ, **({"REFINE_ONLY_KIND": "explicit"} if explicit else {})},
    )


@torch.inference_mode()
def main():
    waitfile(ROOT / "pilot/selection.json")
    waitfile(ROOT / "anchor_selection.json")
    r = ROOT / "pilot"
    meter = r / "metrics"
    ref = json.loads((meter / "map_adaptive_explicit.json").read_text())["snoopy"]
    base = json.loads((meter / "base_explicit.json").read_text())["snoopy"]
    clf, pre = clip.load("ViT-B/32", device="cuda")
    target = F.normalize(
        clf.encode_text(clip.tokenize(["snoopy"]).cuda()).float(), dim=-1
    )
    records = []
    matches = {}
    for fam in FAMILIES:
        vals = {0.0: (base, "base")}
        for p in meter.glob(fam + "*_explicit.json"):
            j = json.loads(p.read_text())
            m = j["method"]
            if m.split("@")[0] != fam:
                continue
            b = float(m.split("@")[1]) if "@" in m else 2.0
            vals[b] = (j["snoopy"], m)
        for _ in range(4):
            closest = min(vals, key=lambda b: abs(vals[b][0] - ref))
            if abs(vals[closest][0] - ref) <= 0.55:
                break
            brackets = [
                (l, u)
                for l, u in zip(sorted(vals), sorted(vals)[1:])
                if (vals[l][0] - ref) * (vals[u][0] - ref) < 0
            ]
            if not brackets:
                break
            l, u = min(brackets, key=lambda a: a[1] - a[0])
            frac = (ref - vals[l][0]) / (vals[u][0] - vals[l][0])
            frac = min(0.85, max(0.15, frac))
            b = round(l + (u - l) * frac, 3)
            m = f"{fam}@{b:.3f}"
            if b in vals:
                break
            call(fam, m, "pilot", True)
            images = sorted((r / m / "explicit").glob("*.png"))
            assert len(images) == 48
            cs = []
            for i in range(0, 48, 16):
                ims = []
                for path in images[i : i + 16]:
                    with Image.open(path) as im:
                        ims.append(pre(im))
                cs.extend(
                    (
                        (
                            F.normalize(
                                clf.encode_image(torch.stack(ims).cuda()).float(),
                                dim=-1,
                            )
                            @ target.T
                        ).clamp_min(0)
                        * 250
                    )
                    .flatten()
                    .tolist()
                )
            vals[b] = (sum(cs) / len(cs), m)
        best = min((b for b in vals if b > 0), key=lambda b: abs(vals[b][0] - ref))
        matches[fam] = vals[best][1]
        for b, (v, m) in sorted(vals.items()):
            records.append(
                dict(
                    family=fam,
                    beta=b,
                    method=m,
                    measured_explicit=v,
                    goal=ref,
                    frozen=b == best,
                )
            )
        call(fam, matches[fam], "pilot")
        pd.DataFrame(records).to_csv(
            ROOT / "strength_search.tsv", sep="\t", index=False
        )
    ms = ["base", "map_adaptive", *matches.values()]
    subprocess.run(
        [
            sys.executable,
            "-um",
            "reproduction.refine.metrics",
            "pilot",
            *ms,
            "--suffix",
            "matched_real",
        ],
        check=True,
    )
    d = score_table(pd.read_csv(r / "matched_real/scores.tsv", sep="\t"))
    z = (
        d.loc[list(matches.values()), METRICS] - d.loc["map_adaptive", METRICS]
    ) / UNITS
    ranks = pd.DataFrame(dict(worst=z.max(1), mean=z.mean(1))).sort_values(
        ["worst", "mean"]
    )
    chosen = ranks.index[0]
    (ROOT / "matched_selection.json").write_text(
        json.dumps(
            dict(matches=matches, winner=chosen, ranking=ranks.to_dict()), indent=2
        )
    )
    waitfile(ROOT / "anchor_finished.json")
    fam = chosen.split("@")[0]
    module = group(fam)
    for model in ("sd", "flux"):
        mod = "flux" if module == "trial" and model == "flux" else module
        cmd = [
            sys.executable,
            "-um",
            "reproduction.refine." + mod,
            *([model] if mod in ("semantic", "anchor") else []),
            "confirm",
            chosen,
        ]
        gpus = [4, 5, 6] if model == "sd" else [4, 6]
        ps = [
            subprocess.Popen(
                [*cmd, "--worker", str(i), "--workers", str(len(gpus))],
                env={**os.environ, "CUDA_VISIBLE_DEVICES": str(g)},
            )
            for i, g in enumerate(gpus)
        ]
        assert all(p.wait() == 0 for p in ps)
        subprocess.run(
            [
                sys.executable,
                "-um",
                "reproduction.refine.metrics",
                "confirm",
                "base",
                "map_adaptive",
                chosen,
                "--model",
                model,
                "--suffix",
                "matched_real",
            ],
            check=True,
        )
    (ROOT / "matched_finished.json").write_text(json.dumps(dict(winner=chosen)))


if __name__ == "__main__":
    main()
