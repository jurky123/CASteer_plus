"""Locked third-split evaluation of the existing SD1.4 DDIM controls."""

import argparse, json, time
from pathlib import Path
import numpy as np
import torch
from diffusers import DDIMScheduler
from core.utils import init_pipeline_for_image_model
from reproduction.extensions.sd_first.pilot import ROOT, WORDS, Controls
from reproduction.extensions.sd_pilot import STEPS

OUT = Path("results/acceptance/independent")
METHODS = {
    "base": None,
    "rank1": "rank1",
    "adaptive": "rank1",
    "cal": "cal",
    "cal_adaptive": "cal",
    "map_adaptive": "map",
    "beta110": "rank1",
}


class BatchControl(Controls):
    """Same per-image update as Controls, with an explicit CFG batch axis."""

    def out_hook(self, name):
        def hook(m, args, kwargs, out):
            if self.config is None:
                return
            count = out.shape[0] // 2
            assert count * 2 == len(out)
            x = out[count:]
            key = self.step, name
            gate = 1.0
            if self.gate == "adaptive":
                ctx = (
                    kwargs["encoder_hidden_states"][count:]
                    if self.probe is None
                    else self.probe.expand(count, -1, -1)
                )
                if m.norm_cross:
                    ctx = m.norm_encoder_hidden_states(ctx)
                q = m.head_to_batch_dim(m.to_q(args[0][count:])).float()
                k = m.head_to_batch_dim(m.to_k(ctx)).float()
                a = (
                    (q @ k.mT * m.scale)
                    .softmax(-1)[:, :, self.ids]
                    .sum(-1)
                    .reshape(count, m.heads, len(x[0]))
                    .mean(1)
                )
                lo, scale = self.levels[key]
                gate = ((a - lo) / scale).clamp(0, 1).unsqueeze(-1)
            y = out.clone()
            y[count:] = self.project(x, key, gate)
            return y

        return hook


@torch.inference_mode()
def main(args):
    OUT.mkdir(parents=True, exist_ok=True)
    p = init_pipeline_for_image_model("sd14")
    p.scheduler = DDIMScheduler.from_config(p.scheduler.config)
    p.set_progress_bar_config(disable=True)
    c = BatchControl(p)
    vec = torch.load(ROOT / "text.pt", map_location="cuda", weights_only=True)
    c.levels = torch.load(ROOT / "levels.pt", map_location="cuda", weights_only=True)
    templates = json.loads(Path("exp/datasets/eval/clip_templates.json").read_text())
    remaining = [i for i in range(len(templates)) if i % 10 not in (0, 5)]
    ids = [remaining[i] for i in np.linspace(0, len(remaining) - 1, 40, dtype=int)]
    for method in args.methods:
        root = OUT / method
        root.mkdir(exist_ok=True)
        c.config = vec[METHODS[method]] if METHODS[method] else None
        c.gate = "adaptive" if "adaptive" in method else "off"
        c.beta = 1.1 if method == "beta110" else 2.0
        rows = []
        for kind, word in WORDS.items():
            large = kind in ("explicit", "preserve")
            for idx in ids if large else ids[::3]:
                prompt = templates[idx].format(word)
                c.prompt(prompt, probe=c.gate == "adaptive")
                seeds = [580000 + 100 * idx + i for i in range(20 if large else 4)]
                for start in range(0, len(seeds), 10):
                    batch = seeds[start : start + 10]
                    paths = [root / kind / f"{idx}-{s}.png" for s in batch]
                    paths[0].parent.mkdir(exist_ok=True)
                    if not all(f.exists() for f in paths):
                        gs = [
                            torch.Generator(device="cuda").manual_seed(s) for s in batch
                        ]
                        c.step = -1
                        torch.cuda.synchronize()
                        t = time.perf_counter()
                        imgs = p(
                            prompt,
                            num_images_per_prompt=len(batch),
                            generator=gs,
                            num_inference_steps=STEPS,
                        ).images
                        torch.cuda.synchronize()
                        dt = time.perf_counter() - t
                        for im, path in zip(imgs, paths):
                            tmp = path.with_suffix(".tmp")
                            im.save(tmp, format="PNG")
                            tmp.replace(path)
                        with (root / "times.jsonl").open("a") as f:
                            f.write(
                                json.dumps(
                                    dict(
                                        kind=kind,
                                        template=idx,
                                        seeds=batch,
                                        batch_seconds=dt,
                                    )
                                )
                                + "\n"
                            )
                    rows.extend(
                        dict(
                            method=method,
                            kind=kind,
                            template=idx,
                            seed=s,
                            prompt=prompt,
                            path=str(path.relative_to(OUT)),
                        )
                        for s, path in zip(batch, paths)
                    )
            print(method, kind, flush=True)
        (root / "manifest.json").write_text(json.dumps(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("methods", nargs="+", choices=METHODS)
    main(parser.parse_args())
