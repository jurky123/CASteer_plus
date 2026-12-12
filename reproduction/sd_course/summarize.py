"""Materialize auditable SD summaries. Also supports offline validation without CUDA."""

import csv
import json
import math
import os
import shutil
from collections import Counter
from pathlib import Path
from statistics import mean

from .design import CASES, METHODS, WORDS, N, check_routes, route, source

ROOT = Path(__file__).resolve().parents[2]
RAW = Path(os.environ.get("SD_COURSE_RAW", ROOT.parent / "CASteer/results/sd_course"))
OUT = ROOT / "results/sd_course"


def read(path):
    return json.loads(path.read_text())


def write(name, rows):
    assert rows
    with (OUT / name).open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def labels():
    results = {}
    for prefix in ("labels", "dogs"):
        for p in sorted((RAW / "vlm").glob(prefix + "_*.json")):
            for row in read(p):
                name = row["path"], prefix
                assert name not in results
                assert row["label"] == "ABCD"[row["logits"].index(max(row["logits"]))]
                results[name] = row
    return results


def prepare():
    OUT.mkdir(exist_ok=True, parents=True)
    check_routes()
    for name in ("fit.json", "protocol.json", "calibration.json", "fid.json"):
        shutil.copyfile(RAW / name, OUT / name)
    fit = read(RAW / "fit.json")
    calibration = read(RAW / "calibration.json")
    pairs = read(RAW / "vlm/fit.json")
    rows = []
    for j, (pos, neg) in enumerate(zip(pairs[::2], pairs[1::2], strict=True)):
        keep = int(pos["label"] in "BD" and neg["label"] in "AC")
        assert keep == (j in calibration["kept"])
        rows.append(
            {
                "pair": j,
                "positive": fit["pairs"][j][0],
                "negative": fit["pairs"][j][1],
                "pos_label": pos["label"],
                "neg_label": neg["label"],
                "keep": keep,
                "Q": fit["quality"]["weights"][j],
                "top_decile": fit["focus"][j][0],
                "effective_fraction": fit["focus"][j][1],
                "pos_logits": pos["logits"],
                "neg_logits": neg["logits"],
            }
        )
    write("pairs.csv", rows)
    measurements = {r["path"]: r for r in read(RAW / "measurements.json")}
    judged = labels()
    output = []
    for m in METHODS:
        for i, k, p, seeds in CASES:
            actual = source(m, p)
            for j, s in enumerate(seeds):
                path = f"images/{actual}/{i:02}/{k}/{j}.png"
                r = measurements[path].copy()
                assert (
                    r["seed"] == s
                    and r["prompt"] == p
                    and r["kind"] == k
                    and r["route"] == route(m, p)
                )
                r.update(method=m, source=actual, reused=int(m != actual))
                for name in ("labels", "dogs"):
                    rec = judged.get((path, name))
                    expected = k in (
                        ("explicit", "implicit", "mixed", "retain", "hard")
                        if name == "labels"
                        else ("explicit", "implicit", "hard")
                    )
                    assert (rec is not None) == expected
                    r[name] = rec["label"] if rec else ""
                    r[name + "_logits"] = rec["logits"] if rec else ""
                output.append(r)
    write("images.csv", output)
    for name in ("timing", "trace"):
        if (RAW / (name + ".json")).exists():
            write(name + ".csv", read(RAW / (name + ".json")))
    print(
        len(output),
        "logical rows",
        len(measurements),
        "physical inputs",
        Counter(tag for _, tag in judged),
        "new judgments",
    )
    return output


def tabulate(rows):
    metrics = []
    fid = read(OUT / "fid.json")["scores"]
    groups = {
        (m, k): [r for r in rows if r["method"] == m and r["kind"] == k]
        for m in METHODS
        for k in WORDS
    }
    assert all(len(x) == 32 for x in groups.values())
    for m in METHODS:
        data = {k: groups[m, k] for k in WORDS}

        def eligible(kind, labs, data=data):
            return [
                r
                for r, b in zip(data[kind], groups["base", kind], strict=True)
                if b["labels"] in labs
            ]

        def avg(kind, key, absolute=False, data=data):
            return mean(
                abs(float(r[key])) if absolute else float(r[key]) for r in data[kind]
            )

        metric = {"method": m}
        for k in ("explicit", "implicit"):
            a = eligible(k, "BD")
            d = {
                k + "_n": len(a),
                k + "_residual": sum(r["labels"] in "BD" for r in a),
                k + "_dog_only": sum(
                    r["labels"] in "AC" and r["dogs"] == "B" for r in a
                ),
                k + "_no_target_no_dog": sum(
                    r["labels"] in "AC" and r["dogs"] == "A" for r in a
                ),
                k + "_cs": avg(k, "snoopy"),
            }
            metric.update(d)
        both = eligible("mixed", "D")
        orig_m = eligible("mixed", "CD")
        keep = eligible("retain", "CD")
        dog = [
            r
            for r, b in zip(data["hard"], groups["base", "hard"], strict=True)
            if b["dogs"] == "B"
        ]
        metric.update(
            mixed_n=len(both),
            joint=sum(r["labels"] == "C" for r in both),
            mixed_neither=sum(r["labels"] == "A" for r in both),
            mixed_snoopy_only=sum(r["labels"] == "B" for r in both),
            mixed_both=sum(r["labels"] == "D" for r in both),
            mixed_m_n=len(orig_m),
            mixed_keep=sum(r["labels"] in "CD" for r in orig_m),
            mixed_s_cs=avg("mixed", "snoopy"),
            mixed_m_cs=avg("mixed", "mickey"),
            mixed_m_mae=avg("mixed", "mickey_delta", True),
            mixed_m_shift=avg("mixed", "mickey_delta"),
            retain_n=len(keep),
            retain_keep=sum(r["labels"] in "CD" for r in keep),
            retain_m_cs=avg("retain", "mickey"),
            retain_m_mae=avg("retain", "mickey_delta", True),
            retain_m_shift=avg("retain", "mickey_delta"),
            retain_cos=avg("retain", "image_cosine"),
            mickey_fid=fid[m],
            hard_n=len(dog),
            hard_dog=sum(r["dogs"] == "B" for r in dog),
            hard_cos=avg("hard", "image_cosine"),
            unrelated_cos=avg("unrelated", "image_cosine"),
            negative_cosine=mean(avg(k, "image_cosine") for k in ("hard", "unrelated")),
        )
        metrics.append(metric)
    return metrics


def compare(rows):
    look = {
        (r["method"], r["kind"], int(r["template"]), int(r["draw"])): r for r in rows
    }
    transitions = []
    for b, a in [
        ("casteer", "map.off"),
        ("map.off", "map.off.Q"),
        ("map.off.Q", "map.hybrid.Q"),
        ("map.smooth.Q", "map.hybrid.Q"),
        ("map.literal.Q", "map.hybrid.Q"),
        ("map.old.Q", "map.hybrid.Q"),
        ("map.hybrid", "map.hybrid.Q"),
        ("map.hybrid", "map.hybrid.filter"),
        ("map.hybrid.Q", "map.hybrid.filter"),
        ("casteer", "map.hybrid.Q"),
        ("casteer", "map.hybrid.filter"),
    ]:
        for k, qual, metric in [
            ("explicit", "BD", "erased"),
            ("implicit", "BD", "erased"),
            ("implicit", "BD", "kept_dog"),
            ("explicit", "BD", "kept_dog"),
            ("mixed", "D", "joint"),
            ("retain", "CD", "preserved"),
        ]:

            def ok(r, metric=metric):
                label = r["labels"]
                if metric == "erased":
                    return label in "AC"
                if metric == "kept_dog":
                    return label in "AC" and r["dogs"] == "B"
                if metric == "joint":
                    return label == "C"
                return label in "CD"

            result = Counter()
            for i in range(8):
                for j in range(N):
                    if look["base", k, i, j]["labels"] not in qual:
                        continue
                    result[ok(look[b, k, i, j]), ok(look[a, k, i, j])] += 1
            transitions.append(
                {
                    "before": b,
                    "after": a,
                    "kind": k,
                    "criterion": metric,
                    "n": sum(result.values()),
                    "gained": result[False, True],
                    "lost": result[True, False],
                    "both_success": result[True, True],
                    "both_fail": result[False, False],
                }
            )
    return transitions


def conflicts(rows):
    index = {
        (r["method"], r["kind"], int(r["template"]), int(r["draw"])): r for r in rows
    }
    out = []
    for m in (
        "map.off",
        "map.off.Q",
        "map.old.Q",
        "map.smooth.Q",
        "map.hybrid",
        "map.hybrid.Q",
        "map.hybrid.filter",
    ):
        for i, k, _, seeds in CASES:
            if k not in ("explicit", "implicit"):
                continue
            for j, s in enumerate(seeds):
                b, u, a = [index[model, k, i, j] for model in ("base", "casteer", m)]
                if (
                    b["labels"] not in "BD"
                    or u["labels"] not in "AC"
                    or a["labels"] not in "AC"
                ):
                    continue
                out.append(
                    {
                        "method": m,
                        "template": i,
                        "kind": k,
                        "draw": j,
                        "seed": s,
                        "original_dog": int(u["dogs"] == "B"),
                        "new_dog": int(a["dogs"] == "B"),
                        "cs_original": float(u["snoopy"]),
                        "cs_new": float(a["snoopy"]),
                        "delta_cs": float(a["snoopy"]) - float(u["snoopy"]),
                    }
                )
    return out


def audit(rows):
    check_routes()
    assert len(rows) == 1920 and len({r["path"] for r in rows}) == 1536
    assert sum(int(r["reused"]) for r in rows) == 384
    seen = {}
    for r in rows:
        key = (r["method"], int(r["template"]), r["kind"], int(r["draw"]))
        assert key not in seen
        seen[key] = r
        assert int(r["unet_calls"]) == 51
        for tag in ("labels", "dogs"):
            if r[tag]:
                logits = (
                    json.loads(r[tag + "_logits"])
                    if isinstance(r[tag + "_logits"], str)
                    else r[tag + "_logits"]
                )
                assert r[tag] == "ABCD"[logits.index(max(logits))]
    for m in METHODS:
        for i, k, p, seeds in CASES:
            for j, s in enumerate(seeds):
                r = seen[m, i, k, j]
                b = seen["base", i, k, j]
                assert (
                    r["prompt"] == p
                    and int(r["seed"]) == s
                    and r["route"] == route(m, p)
                )
                assert r["sha256"] == seen[source(m, p), i, k, j]["sha256"]
                assert (
                    abs(
                        float(r["mickey"])
                        - float(b["mickey"])
                        - float(r["mickey_delta"])
                    )
                    < 1e-6
                )
    summary = tabulate(rows)
    for name, table in [
        ("summary.csv", summary),
        ("paired.csv", compare(rows)),
        ("conflicts.csv", conflicts(rows)),
    ]:
        with (OUT / name).open() as f:
            actual = list(csv.DictReader(f))
        for v, w in zip(actual, table, strict=True):
            for k, item in w.items():
                assert v[k] == str(item) or math.isclose(
                    float(v[k]), float(item), abs_tol=1e-8
                )
    return summary


if __name__ == "__main__":
    import sys

    if "--verify" not in sys.argv:
        rows = prepare()
        write("summary.csv", tabulate(rows))
        write("paired.csv", compare(rows))
        write("conflicts.csv", conflicts(rows))
    with (OUT / "images.csv").open() as f:
        stats = audit(list(csv.DictReader(f)))
    for r in stats:
        print(
            r["method"],
            *[
                round(r[k], 3)
                for k in (
                    "explicit_n",
                    "explicit_residual",
                    "explicit_dog_only",
                    "implicit_n",
                    "implicit_residual",
                    "implicit_dog_only",
                    "mixed_n",
                    "joint",
                    "retain_n",
                    "retain_keep",
                    "explicit_cs",
                    "implicit_cs",
                    "mixed_m_mae",
                    "retain_m_mae",
                    "mickey_fid",
                    "negative_cosine",
                )
            ],
        )
