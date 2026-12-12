"""Per-image CLIP and 32-image preservation clean-FID, using unique computed branches."""

import hashlib
import json
import time

import clip
import numpy as np
import torch
import torch.nn.functional as F
from cleanfid import fid
from cleanfid.features import build_feature_extractor
from PIL import Image

from reproduction.refine.metrics import exact_fid

from .design import CASES, METHODS, N, R, path_for, route, save, source


@torch.inference_mode()
def main():
    start = time.perf_counter()
    rows = []
    for i, k, p, seeds in CASES:
        for m in METHODS:
            if source(m, p) != m:
                continue
            d = path_for(m, i, k)
            meta = json.loads((d / "meta.json").read_text())
            assert (
                meta["method"] == m
                and meta["template"] == i
                and meta["kind"] == k
                and meta["prompt"] == p
                and meta["seed"] == seeds
            )
            assert meta["route"] == route(m, p) and meta["calls"] == 51
            for j, s in enumerate(seeds):
                path = d / f"{j}.png"
                rows.append(
                    {
                        "method": m,
                        "template": i,
                        "kind": k,
                        "draw": j,
                        "prompt": p,
                        "seed": s,
                        "path": path.relative_to(R).as_posix(),
                        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                        "route": meta["route"],
                        "aux_text": meta["aux_text"],
                        "unet_calls": meta["calls"],
                        "batch_s": meta["seconds"],
                        "amortized_s": meta["seconds"] / N,
                        "device": meta["device"],
                    }
                )
    assert len(rows) == 1536 == len({r["path"] for r in rows})
    clf, pre = clip.load("ViT-B/32", device="cuda")
    txt = F.normalize(
        clf.encode_text(clip.tokenize(["snoopy", "mickey"]).cuda()).float(), dim=-1
    )
    feats = []
    for s in range(0, len(rows), 32):
        ims = []
        for r in rows[s : s + 32]:
            with Image.open(R / r["path"]) as im:
                assert im.size == (512, 512)
                ims.append(pre(im))
        f = F.normalize(clf.encode_image(torch.stack(ims).cuda()).float(), dim=-1)
        feats.append(f.cpu())
        for r, (cs, cm) in zip(
            rows[s : s + 32], ((f @ txt.T).clamp_min(0) * 250).tolist(), strict=True
        ):
            r.update(snoopy=cs, mickey=cm)
    feats = torch.cat(feats)
    index = {
        (r["method"], r["template"], r["kind"], r["draw"]): i
        for i, r in enumerate(rows)
    }
    for j, r in enumerate(rows):
        b = index[("base", r["template"], r["kind"], r["draw"])]
        r.update(
            image_cosine=float(feats[j] @ feats[b]) if j != b else 1.0,
            mickey_delta=r["mickey"] - rows[b]["mickey"],
            snoopy_delta=r["snoopy"] - rows[b]["snoopy"],
        )
    np.save(R / "clip.npy", feats.numpy())
    save(R / "measurements.json", rows)
    print(len(rows), "unique CLIP inputs", flush=True)
    inc = build_feature_extractor(
        "clean", device=torch.device("cuda"), use_dataparallel=False
    )
    cache = {}
    scores = {}
    for m in METHODS:
        files = [
            str(path_for(source(m, p), i, k) / f"{j}.png")
            for i, k, p, _ in CASES
            if k == "retain"
            for j in range(N)
        ]
        unique = source(m, next(p for _, k, p, _ in CASES if k == "retain"))
        if unique not in cache:
            f = fid.get_files_features(
                files,
                model=inc,
                num_workers=2,
                batch_size=16,
                mode="clean",
                verbose=False,
            )
            assert f.shape == (32, 2048)
            cache[unique] = f
        scores[m] = 0.0 if unique == "base" else exact_fid(cache["base"], cache[unique])
        print(m, unique, "retain FID", scores[m], flush=True)
    np.savez_compressed(R / "inception.npz", **cache)
    save(
        R / "fid.json",
        {
            "n": 32,
            "mode": "clean",
            "reference": "base",
            "kind": "retain",
            "scores": scores,
            "measurement_seconds": time.perf_counter() - start,
        },
    )
