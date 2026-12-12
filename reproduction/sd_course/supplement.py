"""Post-hoc probes, kept separate from the fixed six-category benchmark."""

import csv
import hashlib
import math
import shutil
import sys
from statistics import mean, median

from .design import WORDS
from .summarize import OUT, RAW, read, write


def dataset(name):
    with (OUT / (name + ".csv")).open() as stream:
        return list(csv.DictReader(stream))


def materialize():
    for name in ["matched_design", "noun_design"]:
        shutil.copyfile(RAW / (name + ".json"), OUT / (name + ".json"))
    dog = {d["path"]: d for d in read(RAW / "vlm/dogmatched.json")}
    matched = read(RAW / "matched.json")
    for r in matched:
        d = dog.get(r["path"])
        r.update(dogs=d["label"] if d else "", dogs_logits=d["logits"] if d else "")
    write("matched.csv", matched)
    write("noun.csv", read(RAW / "noun.json"))
    write("timing.csv", read(RAW / "timing.json"))
    write("trace.csv", read(RAW / "trace.json"))
    for r in dataset("images") + dataset("matched") + dataset("noun"):
        if r.get("reused") == "1":
            continue
        assert hashlib.sha256((RAW / r["path"]).read_bytes()).hexdigest() == r["sha256"]


def derived():
    main = dataset("images")
    matched = dataset("matched")
    noun = dataset("noun")
    assert len(matched) == 64 and len(noun) == 48
    assert len({x["path"] for x in main + matched + noun}) == 1648
    assert max(float(r["worst_relative_error"]) for r in matched) < 1e-5

    def by(r):
        return (r["kind"], r["template"], r["draw"])

    native = {by(r): r for r in main if r["method"] == "base"}
    for r in matched:
        assert all(r[key] == native[by(r)][key] for key in ("prompt", "seed"))
    rows = []
    for m in [
        "casteer",
        "map.off.Q",
        "map.matched.Q",
        "map.hybrid.Q",
        "map.hybrid.filter",
    ]:
        sel = [
            r
            for r in main + matched
            if r["method"] == m and r["kind"] in ("explicit", "mixed")
        ]
        named = [
            r
            for r in sel
            if r["kind"] == "explicit" and native[by(r)]["labels"] in "BD"
        ]
        joint = [
            r for r in sel if r["kind"] == "mixed" and native[by(r)]["labels"] == "D"
        ]
        keep = [
            r for r in sel if r["kind"] == "mixed" and native[by(r)]["labels"] in "CD"
        ]
        assert len(sel) == 64 and (len(named), len(joint), len(keep)) == (31, 9, 28)
        rows.append(
            {
                "method": m,
                "explicit_n": len(named),
                "residual": sum(r["labels"] in "BD" for r in named),
                "dog_only": sum(
                    r["dogs"] == "B" and r["labels"] in "AC" for r in named
                ),
                "explicit_cs": mean(
                    float(r["snoopy"]) for r in sel if r["kind"] == "explicit"
                ),
                "mixed_n": len(joint),
                "joint": sum(r["labels"] == "C" for r in joint),
                "keep_n": len(keep),
                "mixed_keep": sum(r["labels"] in "CD" for r in keep),
                "mixed_m_mae": mean(
                    abs(float(r["mickey"]) - float(native[by(r)]["mickey"]))
                    for r in sel
                    if r["kind"] == "mixed"
                ),
            }
        )
    index = {(r["method"], r["template"], r["draw"]): r for r in noun}
    examples = []
    for i in range(4):
        for j in range(4):
            b, u, h = [
                index[m, str(i), str(j)] for m in ("base", "casteer", "map.hybrid.Q")
            ]
            assert (
                b["prompt"] == u["prompt"] == h["prompt"]
                and b["seed"] == u["seed"] == h["seed"]
            )
            examples.append(
                {
                    "template": i,
                    "draw": j,
                    "seed": b["seed"],
                    "native": b["labels"],
                    "original": u["labels"],
                    "hybrid": h["labels"],
                    "original_dog": u["dogs"],
                    "hybrid_dog": h["dogs"],
                    "cs_native": float(b["snoopy"]),
                    "cs_original": float(u["snoopy"]),
                    "cs_hybrid": float(h["snoopy"]),
                }
            )
    timings = []
    for m in (
        "base",
        "casteer",
        "map.off.Q",
        "map.old.Q",
        "map.hybrid.Q",
        "map.hybrid.filter",
    ):
        t = [r for r in dataset("timing") if r["method"] == m]
        assert len(t) == 6 and max(int(a["max_pixel_change"]) for a in t) == 0
        timings.append(
            {
                "method": m,
                "device": t[0]["device"],
                "batches": len(t),
                "images": len(t) * 4,
                "mean_s": mean(float(x["seconds_per_image"]) for x in t),
                "median_s": median(float(x["seconds_per_image"]) for x in t),
                "min_s": min(float(x["seconds_per_image"]) for x in t),
                "max_s": max(float(x["seconds_per_image"]) for x in t),
            }
        )
    trace = []
    for k in WORDS:
        t = [r for r in dataset("trace") if r["kind"] == k]
        assert len(t) == 32 and max(int(x["max_pixel_change"]) for x in t) == 0
        trace.append(
            dict(
                kind=k,
                n=len(t),
                **{
                    key: mean(float(x[key]) for x in t)
                    for key in [
                        "positive_fraction",
                        "active_fraction",
                        "projection",
                        "gated_projection",
                        "mean_gate",
                        "ratio",
                    ]
                },
            )
        )
    return {
        "matched_summary": rows,
        "noun_summary": examples,
        "time_summary": timings,
        "trace_summary": trace,
    }


def verify():
    for name, records in derived().items():
        for a, b in zip(dataset(name), records, strict=True):
            assert all(
                a[k] == str(v) or math.isclose(float(a[k]), float(v), abs_tol=1e-7)
                for k, v in b.items()
            )
    assert len(dataset("directions")) == 816
    assert len(dataset("pairs")) == 50
    assert len({i["device"] for i in dataset("timing")}) == 1
    print(
        "Verified 64 matched-strength and 48 named-dog outputs, 144 timed and 192 unedited replays."
    )


if __name__ == "__main__":
    if "--verify" not in sys.argv:
        materialize()
        for name, rows in derived().items():
            write(name + ".csv", rows)
    verify()
