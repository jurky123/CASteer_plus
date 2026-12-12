"""Portable, network-free side-by-side preview of every SD image and calibration pair."""

import json
from base64 import b64encode
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path

from PIL import Image

from .summarize import RAW, ROOT
from .supplement import dataset


def preview(path):
    with Image.open(RAW / path) as im:
        assert im.size == (512, 512)
        data = BytesIO()
        im.convert("RGB").resize((320, 320), Image.Resampling.LANCZOS).save(
            data, format="WEBP", quality=75, method=5
        )
        return b64encode(data.getvalue()).decode("ascii")


def build():
    cases = {}
    paths = {}

    def register(path):
        return paths.setdefault(path, len(paths))

    for tag in ["images", "matched", "noun"]:
        for r in dataset(tag):
            kind = r.get("kind", "noun")
            i, j = int(r["template"]), int(r["draw"])
            key = f"{kind}-{i}-{j}"
            item = cases.setdefault(
                key,
                {
                    "kind": kind,
                    "i": i,
                    "j": j,
                    "prompt": r["prompt"],
                    "seed": r["seed"],
                    "results": {},
                },
            )
            assert item["prompt"] == r["prompt"] and item["seed"] == r["seed"]
            item["results"][r["method"]] = {
                "image": register(r["path"]),
                "label": r["labels"],
                "dog": r["dogs"],
                "s": round(float(r["snoopy"]), 2),
                "m": round(float(r["mickey"]), 2),
                "source": r.get("source", r["method"]),
            }
    for pair in dataset("pairs"):
        i = int(pair["pair"])
        key = f"fit-{i}-0"
        results = {
            sign: {
                "image": register(f"pairs/{i:02}-{sign}.png"),
                "label": pair[sign + "_label"],
                "source": sign,
            }
            for sign in ("pos", "neg")
        }
        cases[key] = {
            "kind": "fit",
            "i": i,
            "j": 0,
            "prompt": pair["positive"] + "    /    " + pair["negative"],
            "seed": 0,
            "q": round(float(pair["Q"]), 3),
            "keep": int(pair["keep"]),
            "results": results,
        }
    assert len(cases) == 258 and len(paths) == 1748
    with ThreadPoolExecutor(max_workers=5) as pool:
        pictures = list(pool.map(preview, paths))
    source = Path(__file__).with_name("gallery.html").read_text()
    data = json.dumps(
        {"cases": cases, "images": pictures}, ensure_ascii=False, separators=(",", ":")
    ).replace("</", "<\\/")
    out = ROOT / "docs/CASteer_plus_SD_gallery_zh.html"
    out.write_text(source.replace("__DATA__", data), encoding="utf-8")
    print(len(cases), "sets", len(pictures), "images", out.stat().st_size, "bytes", out)


if __name__ == "__main__":
    build()
