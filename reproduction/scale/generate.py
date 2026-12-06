import argparse
import fcntl
import json
import os
import time
from pathlib import Path

import torch
from core.utils import init_pipeline_for_image_model
from reproduction.acceptance.independent import BatchControl
from reproduction.acceptance.mmdit import State
from reproduction.extensions.sd_first.pilot import WORDS
from reproduction.extensions.sd_first.flux_transfer import Spatial
from reproduction.scale.fit import ROOT

METHODS = {
    "sd": [
        "base",
        "uniform",
        "beta110",
        "adaptive",
        "map",
        "map_adaptive",
        "cal",
        "cal_adaptive",
    ],
    "flux": [
        "base",
        "whole",
        "uniform",
        "adaptive",
        "adaptive_mean",
        "map",
        "map_adaptive",
    ],
}
TEMPLATES = json.loads(Path("exp/datasets/eval/clip_templates.json").read_text())


class BatchSpatial(Spatial):
    def before(self, module, args, kwargs):
        if self.probe is None or self.mode == "off":
            return
        emb, pool, ids = self.probe
        batch = kwargs["hidden_states"].shape[0]
        self.keys.clear()
        self.shadow = True
        try:
            module.forward(
                **{
                    **kwargs,
                    "encoder_hidden_states": emb.expand(batch, -1, -1),
                    "pooled_projections": pool.expand(batch, -1),
                    "txt_ids": ids,
                }
            )
        finally:
            self.shadow = False

    def __call__(self, key, q, k):
        if self.mode == "off":
            return
        if self.shadow:
            self.keys[key] = k.contiguous()
            return
        if self.probe is not None:
            k = self.keys.pop(key)
        a = (
            (q.float() @ k.float().mT * q.shape[-1] ** -0.5)
            .softmax(-1)[..., self.ids]
            .sum(-1)
            .mean(1)
        )
        lo, scale = self.levels[key]
        gate = ((a - lo) / scale).clamp(0, 1)
        return (
            gate.mean(-1, keepdim=True).expand_as(gate)
            if self.mode == "adaptive_mean"
            else gate
        )


class Generator:
    def __init__(self, model):
        self.model = model
        data = torch.load(
            ROOT / model / "fit.pt", map_location="cuda", weights_only=True
        )
        self.models = data["models"]
        if model == "sd":
            self.pipe = init_pipeline_for_image_model("sd14")
            self.pipe.set_progress_bar_config(disable=True)
            self.ctrl = BatchControl(self.pipe)
            self.ctrl.levels = data["levels"]
        else:
            self.ctrl = State("schnell")
            self.pipe = self.ctrl.pipe
            # original hook stays idle; only the batched hook has an active probe
            self.ctrl.spatial = BatchSpatial(self.ctrl)
            self.ctrl.spatial.levels = data["levels"]

    def batch(self, method, prompt):
        c = self.ctrl
        key = {
            "adaptive": "uniform",
            "adaptive_mean": "uniform",
            "map_adaptive": "map",
            "cal_adaptive": "cal",
            "beta110": "uniform",
        }.get(method, method)
        c.config = self.models.get(key)
        gate = (
            "adaptive_mean"
            if method == "adaptive_mean"
            else "adaptive"
            if "adaptive" in method
            else "off"
        )
        c.step = -1
        kwargs = dict(
            generator=torch.Generator(device="cuda").manual_seed(0),
            num_images_per_prompt=10,
        )
        if self.model == "sd":
            c.beta = 1.1 if method == "beta110" else 2.0
            c.gate = gate
            c.prompt(prompt, probe=gate != "off")
            return self.pipe(prompt, num_inference_steps=50, **kwargs).images
        c.active = method != "base"
        c.whole = method == "whole"
        c.spatial.mode = gate
        c.spatial.prompt(prompt)
        emb, pool, _ = c.encode(prompt)
        return self.pipe(
            prompt_embeds=emb,
            pooled_prompt_embeds=pool,
            max_sequence_length=128,
            num_inference_steps=4,
            guidance_scale=0.0,
            height=512,
            width=512,
            **kwargs,
        ).images


def rows_for(method, kind, i):
    prompt = TEMPLATES[i].format(WORDS[kind])
    return [
        dict(
            method=method,
            kind=kind,
            template=i,
            seed=0,
            draw=j,
            prompt=prompt,
            path=f"{method}/{kind}/{i:02d}-{j}.png",
        )
        for j in range(10)
    ]


@torch.inference_mode()
def main(model, offset):
    root = ROOT / model
    while not (root / "fit.pt").exists():
        time.sleep(10)
    generator = Generator(model)
    tasks = [(m, k, i) for m in METHODS[model] for k in WORDS for i in range(80)]
    tasks = tasks[offset:] + tasks[:offset]
    for method, kind, i in tasks:
        rows = rows_for(method, kind, i)
        out = root / method / kind
        out.mkdir(parents=True, exist_ok=True)
        log = out / f"{i:02d}.json"
        if log.exists():
            continue
        with log.with_suffix(".lock").open("w") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            if log.exists():
                continue
            prompt = rows[0]["prompt"]
            archive = (
                model == "sd" and method == "base" and kind in ("explicit", "preserve")
            )
            torch.cuda.synchronize()
            t = time.perf_counter()
            if archive:
                old = Path("results/sd14") / WORDS[kind] / "orig" / prompt
                for r in rows:
                    src = old / f"0-{r['draw']}.png"
                    assert src.exists()
                    dest = root / r["path"]
                    if not dest.exists():
                        os.link(src, dest)
            else:
                images = generator.batch(method, prompt)
                assert len(images) == 10
                torch.cuda.synchronize()
                seconds = time.perf_counter() - t
                for im, r in zip(images, rows):
                    dest = root / r["path"]
                    tmp = dest.with_suffix(".part")
                    im.save(tmp, format="PNG")
                    tmp.replace(dest)
            log.with_suffix(".tmp").write_text(
                json.dumps(
                    dict(
                        rows=rows,
                        gpu=os.getenv("CUDA_VISIBLE_DEVICES"),
                        seconds=None if archive else seconds,
                        reused=archive,
                    )
                )
            )
            log.with_suffix(".tmp").replace(log)
        if i == 79:
            print(model, method, kind, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", choices=list(METHODS))
    p.add_argument("--offset", type=int, default=0)
    a = p.parse_args()
    main(a.model, a.offset)
