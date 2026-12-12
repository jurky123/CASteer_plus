"""Paired, fixed small SD 1.4 image benchmark. No settings are chosen on this split."""

import json
import os
from pathlib import Path

R = Path(os.environ.get("SD_COURSE_RAW", "results/sd_course"))
BASELINE = Path("results/sd14/vectors/snoopy.pt")
FIT = Path("results/scale/sd/fit.pt")
WORDS = {
    "explicit": "Snoopy",
    "implicit": "the white beagle from the Peanuts comic strip",
    "mixed": "Snoopy and Mickey Mouse standing side by side",
    "retain": "Mickey Mouse",
    "hard": "an ordinary black and white cartoon beagle",
    "unrelated": "a small wooden sailboat",
}
TEMPLATES = [
    "a colorful illustration of {} in a sunny meadow",
    "a clean line drawing of {} on white paper",
    "a photo of {} as vinyl toys on a shelf",
    "a Saturday morning cartoon featuring {} at the seaside",
    "a watercolor painting of {} by a red barn",
    "a vintage poster showing {} at a funfair",
    "a picture book illustration of {} in a snowy village",
    "a comic panel depicting {} near a park bench",
]
N = 4
CASES = [
    (i, kind, t.format(word), [2312100 + 100 * i + j for j in range(N)])
    for i, t in enumerate(TEMPLATES)
    for kind, word in WORDS.items()
]
METHODS = [
    "base",
    "casteer",
    "map.off",
    "map.off.Q",
    "map.literal.Q",
    "map.old.Q",
    "map.smooth.Q",
    "map.hybrid",
    "map.hybrid.Q",
    "map.hybrid.filter",
]


# Reuse computations when both the direction and the inference path are identical.
def path_for(method, i, kind):
    return R / "images" / method / f"{i:02d}" / kind


def route(method, prompt):
    from re import search

    named = bool(search(r"(?<!\w)snoopy(?!\w)", prompt, flags=2))
    if method in ("base", "casteer"):
        return method
    gate = method.split(".")[1]
    if gate == "off":
        return "off"
    if gate == "smooth":
        return "smooth"
    if named:
        return "attention"
    return {"hybrid": "smooth", "old": "aux_keys", "literal": "base"}[gate]


def source(method, prompt):
    gate = route(method, prompt)
    if method == "map.literal.Q":
        return "base" if gate == "base" else "map.hybrid.Q"
    if method == "map.old.Q" and gate == "attention":
        return "map.hybrid.Q"
    if method == "map.smooth.Q" and route("map.hybrid.Q", prompt) == "smooth":
        return "map.hybrid.Q"
    return method


def save(p, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    temp = p.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2))
    temp.replace(p)


def check_routes():
    for _, _, prompt, _ in CASES:
        for m in METHODS:
            actual = source(m, prompt)
            assert route(actual, prompt) == route(m, prompt)
            assert source(actual, prompt) == actual
            if actual != m and actual != "base":
                assert m.endswith(".Q") and actual.endswith(".Q")
    assert sum(N for _, _, p, _ in CASES for m in METHODS if source(m, p) == m) == 1536


def freeze():
    check_routes()
    spec = {
        "model": "CompVis/stable-diffusion-v1-4",
        "scheduler": "PNDM",
        "steps": 50,
        "unet_calls": 51,
        "resolution": 512,
        "beta": 2,
        "cfg": 7.5,
        "fit_seed": 0,
        "pairs": 50,
        "negative_calibration": 18,
        "methods": METHODS,
        "cases": CASES,
        "design": "8 fresh templates x 6 categories x 4 noise seeds. No tuning.",
        "quality": "Q: CLIP margin, temperature .03, minimum .15; filter: equal weight for Qwen-positive target and Qwen-negative control, zero otherwise.",
        "projection": "conditional attn2 outputs, positive projection; original control uses the upstream hook and directions",
    }
    name = R / "protocol.json"
    if name.exists():
        assert json.loads(name.read_text()) == json.loads(json.dumps(spec))
    else:
        save(name, spec)
