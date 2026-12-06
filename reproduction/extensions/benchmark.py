"""Interleave native and steered FLUX runs on identical prompts and seeds."""

import json
import time
from pathlib import Path

import numpy as np
import torch
from diffusers import FluxPipeline
from reproduction.extensions.flux_pilot import State


@torch.inference_mode()
def main():
    root = Path("results/extensions/flux")
    model = json.loads((root / "settings.json").read_text())["model"]
    pipe = FluxPipeline.from_pretrained(
        model, torch_dtype=torch.bfloat16, local_files_only=True
    ).to("cuda")
    pipe.set_progress_bar_config(disable=True)
    state = State(pipe)
    weights = torch.load(root / "vectors.pt", map_location="cuda", weights_only=True)
    times = {k: [] for k in ("base", "cross", "calibrated")}
    rng = np.random.default_rng(54)
    for rep in range(7):
        for method in rng.permutation(list(times)):
            state.config = weights.get(method)
            state.active = state.config is not None
            torch.cuda.synchronize()
            start = time.perf_counter()
            state.generate("a photo of a snoopy", 711 + rep)
            torch.cuda.synchronize()
            if rep:
                times[method].append(time.perf_counter() - start)
    report = {
        "seconds": times,
        "median_seconds": {k: float(np.median(v)) for k, v in times.items()},
        "median_paired_overhead_pct": {
            k: float(np.median(np.array(v) / times["base"] - 1) * 100)
            for k, v in times.items()
        },
    }
    (root / "benchmark.json").write_text(json.dumps(report, indent=2))
    print(report)


if __name__ == "__main__":
    main()
