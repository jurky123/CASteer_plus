"""Fit a binary pair filter, then calibrate smooth evidence using 18 non-target images."""

import json
import time
from collections import defaultdict

import torch
import torch.nn.functional as F

from core.utils import init_pipeline_for_image_model
from reproduction.extensions.sd_first.pilot import Controls

from .design import FIT, R, save
from .fit import atomic_pt


def load(p):
    return torch.load(p, map_location="cpu", weights_only=True)


def select():
    labels = json.loads((R / "vlm" / "fit.json").read_text())
    ids = []
    assert len(labels) == 100
    for i, (pos, neg) in enumerate(zip(labels[::2], labels[1::2], strict=True)):
        assert pos["method"] == neg["method"] == i and (pos["kind"], neg["kind"]) == (
            "pos",
            "neg",
        )
        if pos["label"] in "BD" and neg["label"] in "AC":
            ids.append(i)
    assert ids
    data = [load(R / "pairs" / f"{i:02}.pt")["features"] for i in ids]
    dirs = load(R / "directions.pt")["directions"]
    archive = load(FIT)["models"]["map"]
    return ids, {
        "map": {k: v[0] for k, v in archive.items()},
        "Q": dirs["Q"],
        "filter": {
            k: F.normalize(
                torch.stack([d[k][1] for d in data]).mean(0, keepdim=True), dim=-1
            )
            for k in archive
        },
    }


@torch.inference_mode()
def main():
    t = time.perf_counter()
    ids, dirs = select()
    print("filter kept", len(ids), "of 50", flush=True)
    pipe = init_pipeline_for_image_model("sd14")
    pipe.set_progress_bar_config(disable=True)
    c = Controls(pipe)
    assert (
        len(dirs["map"]) == 816 and pipe.scheduler.__class__.__name__ == "PNDMScheduler"
    )
    stats = defaultdict(list)
    all_dirs = {
        k: torch.cat([ds[k] for ds in dirs.values()], dim=0).to("cuda")
        for k in dirs["map"]
    }

    def collect(key, x, attention):
        # The three direction rows share x, with no mixing between images or directions.
        from reproduction.flux_ablation.evidence import (
            normalized_projection,
            spatial_smooth,
        )

        z = spatial_smooth(
            normalized_projection(x[None], all_dirs[key]).clamp_min(0), 3
        )[0]
        idx = (
            torch.linspace(0, len(z) - 1, steps=min(128, len(z)), device=z.device)
            .round()
            .long()
        )
        stats[key].append(z[idx])

    c.capture = collect
    prompts = []
    out = R / "negative_calibration"
    out.mkdir(exist_ok=True)
    for i, label in enumerate(
        [
            "Mickey Mouse",
            "a beagle",
            "a mouse mascot",
            "a cartoon cat",
            "a landscape",
            "a black and white dog",
        ]
    ):
        for scene in ["by the river", "in a library", "at the station"]:
            prompt = f"a picture of {label} {scene}"
            c.prompt(prompt)
            c.step = -1
            image = pipe(
                prompt,
                num_inference_steps=50,
                generator=torch.Generator(device="cuda").manual_seed(691 + i),
            ).images[0]
            assert c.step == 50
            prompts.append({"prompt": prompt, "seed": 691 + i})
            image.save(out / f"{len(prompts) - 1:02}.png")
            print(len(prompts), prompt, flush=True)
    bounds = {n: {} for n in dirs}
    rows = []
    for key, values in stats.items():
        assert len(values) == 18
        z = torch.cat(values).cpu()
        low, high = torch.quantile(z, torch.tensor([0.90, 0.99]), dim=0)
        for index, n in enumerate(dirs):
            bounds[n][key] = (low[index], high[index])
            rows.append(
                {
                    "variant": n,
                    "step": key[0],
                    "layer": key[1],
                    "q90": low[index].item(),
                    "q99": high[index].item(),
                    "points": len(z),
                }
            )
    assert len(stats) == 816
    save(
        R / "calibration.json",
        {
            "prompts": prompts,
            "kept": ids,
            "statistics": rows,
            "seconds": time.perf_counter() - t,
        },
    )
    atomic_pt(R / "calibrated.pt", {"directions": dirs, "bounds": bounds})
    print(
        "calibrated",
        len(stats),
        "step/layers",
        round(time.perf_counter() - t, 1),
        "seconds",
        flush=True,
    )
