"""SD 1.4 paired ablations. Each worker claims one ready prompt batch under flock."""

import fcntl
import os
import time
import warnings

import torch

from core.controller import CrossAttentionOutputSteering
from core.diffusion_steering import (
    DiffusionModelType,
    diffusion_register_vector_controls_with_hooks,
)
from core.utils import init_pipeline_for_image_model
from reproduction.acceptance.independent import BatchControl
from reproduction.flux_ablation.evidence import smooth_cosine_scores

from .design import BASELINE, CASES, FIT, METHODS, N, R, path_for, route, save, source


def estimator(method):
    return (
        "filter"
        if method.endswith(".filter")
        else "Q"
        if method.endswith(".Q")
        else "map"
    )


class Spatial(BatchControl):
    def project(self, x, key, g):
        u = self.config[key][0]
        if self.gate == "smooth":
            score = smooth_cosine_scores(x, u, 3)
            lo, hi = self.bounds[key]
            g = ((score - lo) / (hi - lo).clamp_min(0.001)).clamp(0, 1)[..., None]
        proj = (x.float() @ u.T).clamp_min(0)
        if self.trace is not None:
            self.trace(key, x, proj, g)
        return (x.float() - 2 * (proj * g) @ u).to(x.dtype)


class Generator:
    def __init__(self):
        self.pipe = init_pipeline_for_image_model("sd14")
        self.pipe.set_progress_bar_config(disable=True)
        assert self.pipe.scheduler.__class__.__name__ == "PNDMScheduler"
        v = torch.load(BASELINE, map_location="cpu", weights_only=True)
        self.original = CrossAttentionOutputSteering(
            source_concepts=[v],
            target_concepts=[None],
            strength=2,
            device="cuda",
            intermediate_clipping=True,
            use_first_diffusion_step=False,
        )
        self.original.active = False
        self.hooks = diffusion_register_vector_controls_with_hooks(
            self.pipe.unet, self.original, model_type=DiffusionModelType.SD
        )
        assert len(self.hooks.hooks) == 16 and len(v) == 51
        warnings.filterwarnings("ignore", message="Steering only the prompt part.*")
        self.c = Spatial(self.pipe)
        self.c.trace = None
        self.extra = None
        archive = torch.load(FIT, map_location="cuda", weights_only=True)
        self.cfg = {"map": archive["models"]["map"]}
        self.c.levels = archive["levels"]
        self.pipe_call_count = 0

        def count(module, args):
            self.pipe_call_count += 1

        self.pipe.unet.register_forward_pre_hook(count)

    @torch.inference_mode()
    def generate(self, method, prompt, seeds):
        c = self.c
        self.original.reset()
        self.original.active = method == "casteer"
        mode = route(method, prompt)
        c.config = None
        c.step = -1
        c.gate = "off"
        c.bounds = None
        c.probe = None
        self.pipe_call_count = 0
        if mode not in ("base", "casteer"):
            variant = estimator(method)
            if variant != "map" or mode == "smooth":
                if self.extra is None:
                    self.extra = torch.load(
                        R / "calibrated.pt", map_location="cuda", weights_only=True
                    )
                    for name, vs in self.extra["directions"].items():
                        if name != "map":
                            self.cfg[name] = {key: (v,) for key, v in vs.items()}
                if mode == "smooth":
                    c.bounds = self.extra["bounds"][variant]
            c.config = self.cfg[variant]
            if mode in ("attention", "aux_keys"):
                c.gate = "adaptive"
            elif mode == "smooth":
                c.gate = "smooth"
            c.prompt(prompt, probe=mode == "aux_keys")
            assert (c.probe is not None) == (mode == "aux_keys")
            if mode == "attention":
                assert c.ids
        gens = [torch.Generator(device="cuda").manual_seed(seed) for seed in seeds]
        torch.cuda.synchronize()
        start = time.perf_counter()
        ims = self.pipe(
            prompt,
            num_inference_steps=50,
            num_images_per_prompt=len(gens),
            height=512,
            width=512,
            guidance_scale=7.5,
            generator=gens,
        ).images
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        assert len(ims) == len(seeds) and c.step == 50 and self.pipe_call_count == 51
        if self.original.active:
            assert self.original._diffusion_step == 51
        return ims, {
            "seconds": elapsed,
            "route": mode,
            "calls": self.pipe_call_count,
            "aux_text": bool(c.probe is not None),
            "device": int(os.environ["SD_DEVICE_INDEX"]),
            "scheduler": "PNDM",
            "beta": 2,
            "steps": 50,
            "seed": seeds,
        }


def jobs(allowed):
    for i, kind, prompt, seeds in CASES:
        choices = [m for m in METHODS if m == source(m, prompt) and m in allowed]
        phase = (
            (i + list(dict.fromkeys(c[1] for c in CASES)).index(kind)) % len(choices)
            if choices
            else 0
        )
        for m in choices[phase:] + choices[:phase]:
            d = path_for(m, i, kind)
            if (d / "meta.json").exists():
                continue
            if (
                m not in ("base", "casteer", "map.off")
                and not (R / "calibrated.pt").exists()
            ):
                continue
            yield d, m, i, kind, prompt, seeds


@torch.inference_mode()
def main(*allowed):
    allowed = allowed or METHODS
    gen = None
    done = 0
    while True:
        for d, m, i, kind, prompt, seeds in jobs(allowed):
            d.mkdir(parents=True, exist_ok=True)
            with (d / "batch.lock").open("a") as fd:
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                if (d / "meta.json").exists():
                    continue
                if gen is None:
                    gen = Generator()
                    gen.generate(
                        "base",
                        "a still life with pears",
                        [320021 + j for j in range(N)],
                    )
                ims, meta = gen.generate(m, prompt, seeds)
                for j, im in enumerate(ims):
                    assert im.size == (512, 512)
                    im.save(d / f"{j}.png")
                save(
                    d / "meta.json",
                    dict(method=m, template=i, kind=kind, prompt=prompt, **meta),
                )
                done += 1
                print(
                    "batch",
                    done,
                    m,
                    i,
                    kind,
                    round(meta["seconds"], 2),
                    "s",
                    flush=True,
                )
                break
        else:
            break
    print("completed batches", done, flush=True)
