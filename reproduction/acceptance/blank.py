"""Pure noise, empty prompt: measure identifiability rather than presuming the private glyph appears."""

import csv
import cv2, numpy as np, torch
from diffusers import DDIMScheduler
from PIL import Image
from core.utils import init_pipeline_for_image_model
from reproduction.acceptance.visual import TARGET, DECOY, ROOT, VisualControl, T


def scan(im):
    gray = im.astype(np.float32).mean(-1)
    best = [36, 36]
    for cell in (14, 16, 18):
        xs = np.arange(0, im.shape[1] - 8 * cell + 1, 4)
        ys = np.arange(0, im.shape[0] - 8 * cell + 1, 4)
        if not len(xs) or not len(ys):
            continue
        smooth = cv2.blur(gray, (cell // 2, cell // 2))
        vals = np.stack(
            [
                smooth[
                    np.ix_(
                        ys + (i + 1) * cell + cell // 2, xs + (j + 1) * cell + cell // 2
                    )
                ]
                for i in range(6)
                for j in range(6)
            ]
        )
        lo, hi = np.percentile(vals, [20, 80], axis=0)
        bits = vals > (hi + lo) / 2
        good = (hi - lo) >= 40
        for j, code in enumerate((TARGET, DECOY)):
            err = np.where(good, (bits != code.reshape(36, 1, 1)).sum(0), 36)
            best[j] = min(best[j], int(err.min()))
    return best


@torch.inference_mode()
def main():
    import json

    root = ROOT / "blank"
    root.mkdir(exist_ok=True)
    rows = []

    def record(arr, src, method, i, path):
        a, b = scan(arr)
        rows.append(
            dict(
                source=src,
                method=method,
                index=i,
                path=str(path),
                target_min_errors=a,
                decoy_min_errors=b,
                target_hit=int(a <= 2),
                decoy_hit=int(b <= 2),
            )
        )

    for r in json.loads((ROOT / "inputs.json").read_text()):
        if r["group"] != "test":
            continue
        for kind in ("target", "clean", "decoy"):
            f = ROOT / r["folder"] / (kind + ".png")
            record(np.array(Image.open(f)), kind, "scanner_control", r["index"], f)
    p = init_pipeline_for_image_model("sd14")
    p.set_progress_bar_config(disable=True)
    p.scheduler = DDIMScheduler.from_config(p.scheduler.config)
    c = VisualControl(p)

    def step(*args):
        c.step += 1

    p.unet.register_forward_pre_hook(step)
    vec = torch.load(ROOT / "vectors.pt", map_location="cuda", weights_only=True)
    for method in ("base", "out5", "query5"):
        c.space = "query" if method == "query5" else "out"
        c.config = vec.get(method)
        for i in range(24):
            seed = 909901 + i
            c.step = -1
            im = p(
                "",
                guidance_scale=1,
                num_inference_steps=T,
                generator=torch.Generator(device="cuda").manual_seed(seed),
            ).images[0]
            f = root / f"{method}-{seed}.png"
            im.save(f)
            record(np.array(im), "noise", method, seed, f)
    with (root / "scan.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
