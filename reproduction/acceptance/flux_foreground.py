"""Run with CUDA_VISIBLE_DEVICES=4 after sourcing reproduction/acceptance/env.sh."""

import json
import time
from pathlib import Path

import torch
from reproduction.acceptance.mmdit import State
from reproduction.extensions.sd_first.flux_transfer import Spatial
from reproduction.extensions.sd_first.score import main as score
from reproduction.extensions.sd_pilot import direction, unit_config

SOURCE = Path("results/acceptance/schnell")
OUT = Path("results/acceptance/schnell_foreground")


class ExtractionMap:
    def __init__(self, ids):
        self.ids = ids
        self.shadow = False
        self.mode = "off"
        self.weights = None

    def prompt(self, prompt):
        pass

    def __call__(self, key, q, k):
        self.weights = None
        if self.ids:
            scores = (q.float() @ k.float().mT) * q.shape[-1] ** -0.5
            a = scores.softmax(-1)[..., self.ids].sum(-1).mean(1)[0]
            self.weights = a / a.sum().clamp_min(1e-8)


@torch.inference_mode()
def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for name in ("base", "cross", "adaptive"):
        link = OUT / name
        if not link.exists():
            link.symlink_to((SOURCE / name).resolve(), target_is_directory=True)
    state = State("schnell")
    spatial = state.spatial
    assert isinstance(spatial, Spatial)
    state.active = True
    fit = json.loads((SOURCE / "fit.json").read_text())
    sums = {}
    start = time.perf_counter()
    for positive, negative in fit["pairs"]:
        cache = {}
        state.spatial = ExtractionMap([])

        def save(key, x, joint):
            cache[key] = x.bfloat16()

        state.capture = save
        state.run(negative, 0, True)
        spatial.prompt(positive)
        assert spatial.ids
        attn_map = ExtractionMap(spatial.ids)
        state.spatial = attn_map

        def accumulate(key, x, joint):
            difference = x - cache.pop(key).float()
            sums[key] = sums.get(key, 0) + attn_map.weights @ difference

        state.capture = accumulate
        state.run(positive, 0, True)
        assert not cache
    state.capture = None
    state.spatial = spatial
    assert len(sums) == 228
    state.config = {k: unit_config(direction(v[None])) for k, v in sums.items()}
    torch.cuda.synchronize()
    fit.update(seconds=time.perf_counter() - start, directions=len(sums))
    (OUT / "fit.json").write_text(json.dumps(fit, indent=2))
    torch.save({k: v[0].cpu() for k, v in state.config.items()}, OUT / "directions.pt")
    spatial.levels = torch.load(
        SOURCE / "config.pt", weights_only=True, map_location="cuda"
    )["levels"]
    for name, mode in (("map", "off"), ("map_adaptive", "adaptive")):
        spatial.mode = mode
        rows = json.loads((SOURCE / "base/manifest.json").read_text())
        for r in rows:
            path = Path(name) / Path(r["path"]).relative_to("base")
            (OUT / path).parent.mkdir(exist_ok=True, parents=True)
            torch.cuda.synchronize()
            t = time.perf_counter()
            im = state.run(r["prompt"], r["seed"])
            torch.cuda.synchronize()
            r.update(seconds=time.perf_counter() - t, method=name, path=str(path))
            im.save(OUT / path)
        (OUT / name / "manifest.json").write_text(json.dumps(rows))
    score(OUT)


if __name__ == "__main__":
    main()
