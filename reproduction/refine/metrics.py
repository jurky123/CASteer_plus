"""Score completed groups, using Clean-FID features, with paired template intervals."""

import argparse, json, time
from pathlib import Path
import numpy as np, pandas as pd, torch, clip
import torch.nn.functional as F
from cleanfid import fid
from cleanfid.features import build_feature_extractor
from PIL import Image
from reproduction.refine.trial import ROOT, PILOT, CONFIRM, split_info, path_for
from reproduction.scale.generate import WORDS

METRICS = [
    "explicit_s",
    "implicit_s",
    "mixed_s",
    "mixed_m_error",
    "preserve_m_error",
    "mickey_fid",
]
UNITS = np.array([1, 1, 1, 0.5, 0.5, 4])


def score_table(s):
    ret = []
    for m, d in s.groupby("method"):
        v = d.set_index("kind")
        if not set(WORDS) <= set(v.index):
            continue
        base = s[s.method == "base"].set_index("kind")
        ret.append(
            dict(
                method=m,
                explicit_s=v.loc["explicit", "snoopy"],
                implicit_s=v.loc["implicit", "snoopy"],
                mixed_s=v.loc["mixed", "snoopy"],
                mixed_m_error=abs(
                    v.loc["mixed", "mickey"] - base.loc["mixed", "mickey"]
                ),
                preserve_m_error=abs(
                    v.loc["preserve", "mickey"] - base.loc["preserve", "mickey"]
                ),
                mickey_fid=v.loc["preserve", "fid"],
            )
        )
    return pd.DataFrame(ret).set_index("method")


def choose(s):
    tab = score_table(s)
    ref = tab.loc["map_adaptive", METRICS]
    eligible = tab.loc[
        [
            x
            for x in tab.index
            if x not in ["base", "uniform", "adaptive", "map", "map_adaptive"]
            and not x.startswith("uniform@")
            and not x.startswith("map_adaptive@")
            and x != "energy_shuffle"
        ],
        METRICS,
    ]
    delta = (eligible - ref) / UNITS
    ranks = pd.DataFrame(
        dict(
            max_regret=delta.max(axis=1),
            mean_regret=delta.mean(axis=1),
            wins=(delta < 0).sum(axis=1),
        )
    )
    ranks = ranks.sort_values(["max_regret", "mean_regret"])
    # Also keep the best calibrated same-latent/direction combination and a strength-matched alternative.
    match = delta[abs(eligible.explicit_s - ref.explicit_s) <= 2]
    matched = match.mean(axis=1).idxmin() if len(match) else ranks.index[0]
    combo = ranks[ranks.index.str.startswith(("combo", "protect_fusion"))].index[0]
    return list(dict.fromkeys([ranks.index[0], matched, combo])), ranks


def summary(root, methods, kinds, results=None):
    files = [root / "metrics" / f"{m}_{k}.json" for m in methods for k in kinds]
    tab = pd.DataFrame([json.loads(f.read_text()) for f in files if f.exists()])
    tab.to_csv((results or root) / "scores.tsv", sep="\t", index=False)
    return tab


def panel_contrasts(root, raw):
    pairs = []
    ms = set(raw.method)
    for m in sorted(ms - {"base", "map_adaptive"}):
        pairs.append((m, "map_adaptive"))
    for a, b in [
        ("energy", "energy_shuffle"),
        ("combo", "protect_fusion"),
        ("same_gate", "uniform_gate_same"),
        ("protect", "map_adaptive"),
    ]:
        if a in ms and b in ms:
            pairs.append((a, b))
    rows = []
    for a, b in pairs:
        for k in raw.kind.unique():
            for met in ("snoopy", "mickey"):
                p = raw[(raw.kind == k) & raw.method.isin([a, b])].pivot(
                    index=["template", "draw"], columns="method", values=met
                )
                if a not in p or b not in p:
                    continue
                delta = (p[a] - p[b]).groupby(level="template").mean().values
                low, high = np.quantile(
                    np.random.default_rng(375)
                    .choice(delta, (5000, len(delta)))
                    .mean(1),
                    [0.025, 0.975],
                )
                rows.append(
                    dict(
                        method=a,
                        reference=b,
                        kind=k,
                        metric=met,
                        difference=delta.mean(),
                        low=low,
                        high=high,
                    )
                )
    pd.DataFrame(rows).to_csv(root / "contrasts.tsv", sep="\t", index=False)


def exact_fid(a, b):
    # Bures trace term equals nuclear norm of the sample cross-Gram.
    a, b = a.astype(np.float64), b.astype(np.float64)
    ma, mb = a.mean(0), b.mean(0)
    a = (a - ma) / np.sqrt(len(a) - 1)
    b = (b - mb) / np.sqrt(len(b) - 1)
    return max(
        0.0,
        float(
            ((ma - mb) ** 2).sum()
            + (a * a).sum()
            + (b * b).sum()
            - 2 * np.linalg.svd(a @ b.T, compute_uv=False).sum()
        ),
    )


@torch.inference_mode()
def main(split, methods, model="sd", suffix=""):
    root = (ROOT if model == "sd" else ROOT / "flux") / split
    results = root / suffix if suffix else root
    results.mkdir(parents=True, exist_ok=True)
    md = root / "metrics"
    md.mkdir(parents=True, exist_ok=True)
    templates, words, n, _ = split_info(split)
    device = torch.device("cuda")
    clf, pre = clip.load("ViT-B/32", device=device)
    txt = F.normalize(
        clf.encode_text(
            clip.tokenize(["snoopy", "mickey", *words.values()]).to(device)
        ).float(),
        dim=-1,
    )
    inc = build_feature_extractor("clean", device=device, use_dataparallel=False)
    pending = [(m, k) for m in methods for k in words]
    archive = split == "confirm"
    src = Path("results/scale") / model
    archive_methods = set(pd.read_csv(src / "scores.tsv", sep="\t").method)
    while pending:
        done = []
        for m, k in pending:
            summ = md / f"{m}_{k}.json"
            target = md / f"{m}_{k}.tsv"
            if summ.exists() and target.exists():
                done.append((m, k))
                continue
            archived = archive and m in archive_methods
            if archived:
                orig = pd.read_csv(src / "metrics" / f"{m}_{k}.tsv", sep="\t")
                row = json.loads((src / "metrics" / f"{m}_{k}.json").read_text())
                orig.to_csv(target, sep="\t", index=False)
                summ.write_text(json.dumps(row))
                done.append((m, k))
                continue
            folder = root / m / k
            if len(list(folder.glob("*.json"))) != len(templates):
                continue
            if m != "base" and not (md / f"base_{k}.json").exists():
                continue
            paths = [
                folder / f"{i:02d}-{j}.png"
                for i in range(len(templates))
                for j in range(n)
            ]
            assert all(p.exists() for p in paths)
            record = []
            secs = []
            for i in range(len(templates)):
                secs.append(
                    json.loads((folder / f"{i:02d}.json").read_text())["seconds"]
                )
            for start in range(0, len(paths), 32):
                ims = []
                for p in paths[start : start + 32]:
                    with Image.open(p) as im:
                        ims.append(pre(im))
                f = F.normalize(
                    clf.encode_image(torch.stack(ims).to(device)).float(), dim=-1
                )
                cs = ((f @ txt.T).clamp_min(0) * 250).cpu().numpy()
                for z, v in enumerate(cs, start):
                    record.append(
                        dict(
                            method=m,
                            kind=k,
                            template=z // n,
                            draw=z % n,
                            prompt=templates[z // n].format(words[k]),
                            path=str(paths[z]),
                            snoopy=v[0],
                            mickey=v[1],
                            prompt_concept=v[2 + list(words).index(k)],
                        )
                    )
            d = pd.DataFrame(record)
            distance = None
            # True FID for Mickey (all SD/FLUX evaluations), and each novel preservation class.
            if k == "preserve" or split == "hard":
                a = fid.get_folder_features(
                    str(folder),
                    inc,
                    num_workers=2,
                    batch_size=32,
                    mode="clean",
                    verbose=False,
                )
                assert a.shape == (len(paths), 2048)
                np.save(md / f"{m}_{k}.npy", a)
                base = (
                    src / "metrics" / f"base_{k}.npy"
                    if archive
                    else md / f"base_{k}.npy"
                )
                distance = (
                    0.0
                    if m == "base"
                    else (
                        float(fid.fid_from_feats(np.load(base), a))
                        if archive
                        else exact_fid(np.load(base), a)
                    )
                )
            d.to_csv(target, sep="\t", index=False)
            row = dict(
                method=m,
                kind=k,
                n=len(d),
                snoopy=float(d.snoopy.mean()),
                mickey=float(d.mickey.mean()),
                prompt_concept=float(d.prompt_concept.mean()),
                fid=distance,
                batch_seconds=np.median(secs),
            )
            summ.write_text(json.dumps(row))
            done.append((m, k))
        pending = [p for p in pending if p not in done]
        if done:
            summary(root, methods, words, results)
        elif pending:
            time.sleep(20)
    tab = summary(root, methods, words, results)
    raw = pd.concat(
        [pd.read_csv(md / f"{m}_{k}.tsv", sep="\t") for m in methods for k in words]
    )
    raw.to_csv(results / "per_image.tsv", sep="\t", index=False)
    if "map_adaptive" in methods:
        panel_contrasts(results, raw)
    if split == "pilot" and model == "sd" and not suffix:
        winners, ranks = choose(tab)
        ranks.to_csv(root / "ranking.tsv", sep="\t")
        (root / "selection.tmp").write_text(json.dumps(winners))
        (root / "selection.tmp").replace(root / "selection.json")
    (results / "scored.json").write_text(
        json.dumps(dict(methods=methods, images=len(raw)))
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split")
    p.add_argument("methods", nargs="+")
    p.add_argument("--model", default="sd")
    p.add_argument("--suffix", default="")
    a = p.parse_args()
    main(
        a.split,
        (PILOT if a.split == "pilot" else CONFIRM)
        if a.methods == ["defaults"]
        else a.methods,
        a.model,
        a.suffix,
    )
