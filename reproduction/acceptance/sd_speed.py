"""Interleaved runtime for the independent-set SD controls, one GPU, warmed models."""

import csv, time
from pathlib import Path
import numpy as np
import torch
from diffusers import DDIMScheduler
from reproduction.acceptance.independent import BatchControl, METHODS
from reproduction.extensions.sd_first.pilot import ROOT
from core.utils import init_pipeline_for_image_model


@torch.inference_mode()
def main():
    pipe = init_pipeline_for_image_model("sd14")
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    pipe.set_progress_bar_config(disable=True)
    c = BatchControl(pipe)
    vec = torch.load(ROOT / "text.pt", map_location="cuda", weights_only=True)
    c.levels = torch.load(ROOT / "levels.pt", map_location="cuda", weights_only=True)
    rows = []
    for n in (1, 10):
        for rep in range(5):
            for method in np.random.default_rng(980 + rep).permutation(list(METHODS)):
                c.config = vec[METHODS[method]] if METHODS[method] else None
                c.gate = "adaptive" if "adaptive" in method else "off"
                c.beta = 1.10 if method == "beta110" else 2.0
                concept = ("mickey", "snoopy")[rep % 2]
                prompt = "a photo of a " + concept
                torch.cuda.synchronize()
                start = time.perf_counter()
                c.prompt(prompt, probe=c.gate == "adaptive")
                c.step = -1
                pipe(
                    prompt,
                    num_images_per_prompt=n,
                    num_inference_steps=15,
                    generator=torch.Generator(device="cuda").manual_seed(901 + rep),
                )
                torch.cuda.synchronize()
                rows.append(
                    dict(
                        batch=n,
                        rep=rep,
                        warmup=int(rep == 0),
                        concept=concept,
                        method=method,
                        seconds=time.perf_counter() - start,
                    )
                )
    with Path("results/acceptance/timing/independent_speed.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
