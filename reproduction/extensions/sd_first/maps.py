"""Show head-averaged Snoopy attention on the native SD generation trajectory."""

import json
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from diffusers import DDIMScheduler
from core.utils import init_pipeline_for_image_model
from reproduction.extensions.sd_first.pilot import ROOT, WORDS, Controls
from reproduction.extensions.sd_pilot import sample


@torch.inference_mode()
def main():
    pipe = init_pipeline_for_image_model("sd14")
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    pipe.set_progress_bar_config(disable=True)
    c = Controls(pipe)
    panel = Image.new("RGB", (3 * 240, 4 * 268), "white")
    draw = ImageDraw.Draw(panel)
    stats = {}
    for i, (kind, words) in enumerate(WORDS.items()):
        prompt = f"a bad photo of a {words}"
        c.prompt(prompt, probe=True)
        maps = []

        def observe(key, x, a):
            if a is None:
                return
            side = int(len(a) ** 0.5)
            maps.append(
                F.interpolate(
                    a.view(1, 1, side, side),
                    size=(240, 240),
                    mode="bilinear",
                    align_corners=False,
                )[0, 0]
            )

        c.capture = observe
        im = sample(pipe, c, prompt, 123).resize((240, 240))
        avg = torch.stack(maps).mean(0).cpu().numpy()
        stats[kind] = dict(
            prompt=prompt,
            probe=c.probe is not None,
            min=float(avg.min()),
            mean=float(avg.mean()),
            max=float(avg.max()),
            maps=len(maps),
        )
        h = (avg - avg.min()) / max(1e-8, avg.max() - avg.min())
        grey = Image.fromarray((h * 255).astype("uint8")).convert("RGB")
        color = np.array(im).astype(float)
        alpha = 0.62 * h[:, :, None]
        overlay = Image.fromarray(
            (
                color * (1 - alpha) + np.array([255, 20, 0])[None, None, :] * alpha
            ).astype("uint8")
        )
        for j, x in enumerate((im, grey, overlay)):
            panel.paste(x, (j * 240, i * 268))
        draw.text(
            (4, i * 268 + 242),
            kind + (" | auxiliary keys" if c.probe is not None else " | native keys"),
            fill="black",
        )
    panel.save(ROOT / "maps.jpg", quality=92)
    (ROOT / "maps.json").write_text(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
