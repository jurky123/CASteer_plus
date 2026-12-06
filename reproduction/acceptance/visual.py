"""Empty-text SD1.4 blind editing of a private, known binary glyph and a decoy.
Counterfactual clean plates and the symbol code are used only to create inputs
and score outputs. The editor receives pixels at inversion and frozen vectors.
"""

import csv, json, time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from diffusers import DDIMScheduler, DDIMInverseScheduler
from core.utils import init_pipeline_for_image_model

ROOT = Path("results/acceptance/visual")
DEVICE = "cuda"
T = 15
DEPTHS = (6, 15)
SCENES = (
    "a sunlit stucco wall",
    "a cardboard gift box on a desk",
    "a canvas tote bag on a chair",
    "a wooden door in a garden",
    "a painted delivery van",
    "a plain ceramic vase",
    "a notebook on a table",
    "a metal street sign",
    "a paper envelope",
    "a tiled kitchen wall",
    "a fabric cushion",
    "a vintage suitcase",
)
TARGET = np.random.default_rng(263197).permutation([0, 1] * 18).reshape(6, 6)
DECOY = np.random.default_rng(905271).permutation([0, 1] * 18).reshape(6, 6)


def paint(bg, box, bits):
    x, y, width = box
    grid = np.pad(bits, 1, constant_values=0)
    raster = np.repeat(
        np.repeat((grid * 206 + 23).astype(np.uint8), width // 8, 0), width // 8, 1
    )
    canvas = bg.copy()
    canvas[y : y + width, x : x + width] = raster[:, :, None]
    return canvas


def decode(im, box):
    x, y, width = box
    cell = width // 8
    grey = im.astype(float).mean(-1)
    values = np.array(
        [
            [
                grey[
                    y + (i + 1) * cell + cell // 4 : y + (i + 2) * cell - cell // 4,
                    x + (j + 1) * cell + cell // 4 : x + (j + 2) * cell - cell // 4,
                ].mean()
                for j in range(6)
            ]
            for i in range(6)
        ]
    )
    lo, hi = np.percentile(values, [20, 80])
    bits = values > (hi + lo) / 2
    return dict(
        gap=float(hi - lo),
        target_errors=int((bits != TARGET).sum()),
        decoy_errors=int((bits != DECOY).sum()),
        decoded_bits="".join(str(int(b)) for b in bits.flat),
    )


class VisualControl:
    def __init__(self, p):
        self.step = 0
        self.capture = None
        self.space = None
        self.config = None
        for name, m in p.unet.named_modules():
            if name.endswith(".attn2"):
                m.register_forward_hook(self.hook(name, "out"))
                m.to_q.register_forward_hook(self.hook(name, "query"))

    def hook(self, name, space):
        def run(m, args, x):
            key = (self.step, name)
            if self.capture is not None:
                self.capture(space, key, x.float())
            if self.space == space and self.config is not None:
                u = self.config[key]
                d = (x.float() @ u).clamp_min(0)
                return (x.float() - 2 * d[..., None] * u).to(x.dtype)

        return run


def png(path, arr):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr).save(path)


@torch.inference_mode()
def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    p = init_pipeline_for_image_model("sd14")
    p.scheduler = DDIMScheduler.from_config(p.scheduler.config)
    p.scheduler.set_timesteps(T, device=DEVICE)
    inv = DDIMInverseScheduler.from_config(p.scheduler.config)
    inv.set_timesteps(T, device=DEVICE)
    p.set_progress_bar_config(disable=True)
    control = VisualControl(p)
    ctx = p.encode_prompt("", DEVICE, 1, False)[0]

    def eps(z, t):
        return p.unet(z, t, encoder_hidden_states=ctx.expand(len(z), -1, -1)).sample

    def encode(arr):
        v = (
            torch.from_numpy(np.stack(arr)).to(DEVICE, p.vae.dtype).permute(0, 3, 1, 2)
            / 127.5
            - 1
        )
        return p.vae.encode(v).latent_dist.mode() * p.vae.config.scaling_factor

    def render(z):
        a = (
            p.vae.decode(z / p.vae.config.scaling_factor).sample.float() / 2 + 0.5
        ).clamp(0, 1)
        return (255 * a.permute(0, 2, 3, 1)).round().byte().cpu().numpy()

    inputs = []
    for i in range(29):
        group = "ref" if i < 5 else "test"
        j = i if i < 5 else i - 5
        prompt = SCENES[i % len(SCENES)]
        seed = 701202 + i
        image = p(
            prompt,
            num_inference_steps=T,
            generator=torch.Generator(device=DEVICE).manual_seed(seed),
        ).images[0]
        clean = np.array(image)
        rng = np.random.default_rng(186000 + i)
        width = int(rng.choice([112, 128, 144]))
        box = [
            int(rng.integers(15, 497 - width)),
            int(rng.integers(15, 497 - width)),
            width,
        ]
        folder = ROOT / "inputs" / group / f"{j:02d}"
        for label, arr in (
            ("clean", clean),
            ("target", paint(clean, box, TARGET)),
            ("decoy", paint(clean, box, DECOY)),
        ):
            png(folder / f"{label}.png", arr)
        mask = np.zeros((512, 512), np.uint8)
        x, y, w = box
        mask[y : y + w, x : x + w] = 255
        png(folder / "mask.png", mask)
        inputs.append(
            dict(
                group=group,
                index=j,
                box=box,
                background_prompt=prompt,
                background_seed=seed,
                folder=str(folder.relative_to(ROOT)),
            )
        )
    (ROOT / "inputs.json").write_text(json.dumps(inputs, indent=2))
    (ROOT / "protocol.json").write_text(
        json.dumps(
            dict(
                steps=T,
                depths=DEPTHS,
                edit_prompt="",
                guidance="single empty condition",
                target=TARGET.tolist(),
                decoy=DECOY.tolist(),
                max_hamming=2,
                min_contrast=40,
            ),
            indent=2,
        )
    )

    def read(row, label):
        return np.array(
            Image.open(ROOT / row["folder"] / (label + ".png")).convert("RGB")
        )

    sums = {"out": {}, "query": {}}
    configs = {}
    clock = []
    for i, r in enumerate(inputs[:5], 1):
        t0 = time.perf_counter()
        mask = (
            torch.tensor(
                np.array(Image.open(ROOT / r["folder"] / "mask.png")), device=DEVICE
            ).float()[None, None]
            / 255
        )
        for sign, label in [(1, "target"), (-1, "clean")]:
            z = encode([read(r, label)])

            def capture(space, key, x):
                side = int(x.shape[1] ** 0.5)
                w = F.interpolate(mask, (side, side), mode="area").flatten()
                d = (w @ x[0]) / w.sum()
                sums[space][key] = sums[space].get(key, 0) + sign * d

            control.capture = capture
            for k, t in enumerate(inv.timesteps):
                control.step = T - 1 - k
                z = inv.step(eps(z, t), t, z).prev_sample
        control.capture = None
        for space in sums:
            configs[f"{space}{i}"] = {
                key: F.normalize(v, dim=0) for key, v in sums[space].items()
            }
        torch.cuda.synchronize()
        clock.append(time.perf_counter() - t0)
    torch.save(
        {m: {k: u.cpu() for k, u in v.items()} for m, v in configs.items()},
        ROOT / "vectors.pt",
    )
    (ROOT / "extraction_times.json").write_text(json.dumps(clock))
    cases = [(r, kind) for r in inputs[5:] for kind in ("target", "decoy", "clean")]
    rows = []
    batches = []
    for start in range(0, len(cases), 6):
        chunk = cases[start : start + 6]
        z = encode([read(r, kind) for r, kind in chunk])
        lat = {}
        control.config = None
        for k, t in enumerate(inv.timesteps, 1):
            z = inv.step(eps(z, t), t, z).prev_sample
            if k in DEPTHS:
                lat[k] = z.clone()
        for depth in DEPTHS:
            base = None
            for method, config in {"base": None, **configs}.items():
                control.config = config
                control.space = "query" if method.startswith("query") else "out"
                z = lat[depth].clone()
                torch.cuda.synchronize()
                start_t = time.perf_counter()
                for k in range(T - depth, T):
                    t = p.scheduler.timesteps[k]
                    control.step = k
                    z = p.scheduler.step(eps(z, t), t, z).prev_sample
                images = render(z)
                batches.append(
                    dict(
                        start=start,
                        method=method,
                        depth=depth,
                        n=len(chunk),
                        seconds=time.perf_counter() - start_t,
                    )
                )
                if method == "base":
                    base = images
                for h, ((r, kind), im) in enumerate(zip(chunk, images)):
                    path = (
                        ROOT
                        / "outputs"
                        / str(depth)
                        / method
                        / kind
                        / f"{r['index']:02d}.png"
                    )
                    png(path, im)
                    x, y, w = r["box"]
                    sl = np.s_[y : y + w, x : x + w]
                    bg = read(r, "clean").astype(float)
                    pixels = im.astype(float)
                    outside = np.ones(bg.shape[:2], bool)
                    outside[sl] = False
                    metrics = decode(im, r["box"])
                    rows.append(
                        dict(
                            index=r["index"],
                            input=kind,
                            depth=depth,
                            method=method,
                            path=str(path.relative_to(ROOT)),
                            **metrics,
                            target_detect=int(
                                metrics["gap"] >= 40 and metrics["target_errors"] <= 2
                            ),
                            decoy_detect=int(
                                metrics["gap"] >= 40 and metrics["decoy_errors"] <= 2
                            ),
                            clean_plate_roi_mae=np.abs(pixels[sl] - bg[sl]).mean(),
                            outside_clean_mae=np.abs(
                                pixels[outside] - bg[outside]
                            ).mean(),
                            outside_base_mae=np.abs(
                                pixels[outside] - base[h].astype(float)[outside]
                            ).mean(),
                        )
                    )
        print("processed", start + len(chunk), flush=True)
    for file, data in (("per_image.csv", rows), ("runtime.csv", batches)):
        with (ROOT / file).open("w") as f:
            writer = csv.DictWriter(f, fieldnames=data[0])
            writer.writeheader()
            writer.writerows(data)


if __name__ == "__main__":
    main()
