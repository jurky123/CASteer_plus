"""Matched SD 1.4 pilot for subspaces and image-pair inversion."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from diffusers import DDIMScheduler, DDIMInverseScheduler
from core.utils import init_pipeline_for_image_model
from core.construct_prompts import get_prompts_concrete

STEPS = 15
OUT = Path("results/extensions")


class Attention:
    def __init__(self, pipe):
        self.layers = {}
        self.step = -1
        self.handles = [pipe.unet.register_forward_pre_hook(self.next_step)]
        self.capture = None
        self.steer = None
        for name, layer in pipe.unet.named_modules():
            if name.endswith(".attn2"):
                self.handles.append(layer.register_forward_hook(self.hook(name)))

    def next_step(self, *args):
        self.step += 1

    def hook(self, name):
        def apply(module, inputs, output):
            key = self.step, name
            # Extraction uses one conditional item. Generation uses CFG batches of two.
            x = output[-1].float()
            if self.capture is not None:
                self.capture(key, x)
            if self.steer is not None:
                u, w, tau = self.steer[key]
                a = (x @ u.T - tau).clamp_min(0)
                result = output.clone()
                result[-1] = (x - 2 * ((a * w) @ u)).to(output.dtype)
                return result

        return apply


def sample(pipe, control, prompt, seed, **kwargs):
    control.step = -1
    return pipe(
        prompt=prompt,
        generator=torch.Generator(device="cuda").manual_seed(seed),
        num_inference_steps=STEPS,
        **kwargs,
    ).images[0]


def direction(x):
    return F.normalize(x.mean(0, keepdim=True), dim=-1)


def unit_config(u):
    return u, torch.ones_like(u[:, 0]), torch.zeros_like(u[:, 0])


def estimate_text(pipe, ctrl, out):
    sums, diffs, negatives = {}, {}, {}
    pos, neg = get_prompts_concrete(num=12, concept_pos="snoopy")
    for pair, (p, n) in enumerate(zip(pos, neg)):
        saved = {}

        def collect_neg(key, x):
            saved[key] = x.to(torch.float16).cpu()

        def collect_pos(key, x):
            y = saved.pop(key).to(x.device).float()
            delta = x - y
            idx = delta.norm(dim=-1).topk(max(1, int(0.15 * len(x)))).indices
            sums.setdefault(key, []).append(delta.mean(0))
            diffs.setdefault(key, []).append(delta[idx].mean(0))
            negatives.setdefault(key, []).append(y[:: max(1, len(y) // 64)][:64])

        ctrl.capture = collect_neg
        sample(pipe, ctrl, n, 0, output_type="latent")
        ctrl.capture = collect_pos
        sample(pipe, ctrl, p, 0, output_type="latent")
    ctrl.capture = None
    variants = {k: {} for k in ("rank1", "foreground", "subspace", "calibrated")}
    for key in sums:
        d = torch.stack(diffs[key])
        variants["rank1"][key] = unit_config(direction(torch.stack(sums[key])))
        variants["foreground"][key] = unit_config(direction(d))
        _, s, v = torch.linalg.svd(d, full_matrices=False)
        u = v[:3]
        sign = torch.where((u @ d.mean(0)) < 0, -1.0, 1.0)
        u = u * sign[:, None]
        w = s[:3] / s[0].clamp_min(1e-8)
        z = torch.cat(negatives[key]) @ u.T
        tau = (z.mean(0) + z.std(0)).clamp_min(0)
        variants["subspace"][key] = u, w, torch.zeros_like(tau)
        variants["calibrated"][key] = u, w, tau
    return variants


def load_references(out, refs):
    import cv2

    if refs and (refs / "ref0-mask.png").exists():
        sources = sorted(refs.glob("ref*-positive.png"))
        if not 1 <= len(sources) <= 5:
            raise ValueError("Expected 1–5 prepared reference pairs")
        pairs = []
        for src in sources:
            pair = []
            for tag, mode in (("positive", "RGB"), ("negative", "RGB"), ("mask", "L")):
                path = src.with_name(src.name.replace("positive", tag))
                with Image.open(path) as im:
                    pair.append(np.array(im.convert(mode)))
            if (
                pair[0].shape != (512, 512, 3)
                or pair[1].shape != pair[0].shape
                or pair[2].shape != (512, 512)
                or not pair[2].any()
            ):
                raise ValueError(f"Invalid pair {src}")
            pairs.append(tuple(pair))
        (out / "references.json").write_text(
            json.dumps(list(map(str, sources)), indent=2)
        )
        return pairs
    if refs:
        files = sorted(refs.glob("*.png"))
    else:
        folder = Path("results/sd14/snoopy/orig/a photo of a snoopy")
        files = sorted(folder.glob("*.png"))[:3]
    if not 1 <= len(files) <= 5:
        raise ValueError(f"Expected 1–5 references, found {len(files)}")
    pairs = []
    for i, path in enumerate(files):
        rgb = np.array(Image.open(path).convert("RGB").resize((512, 512)))
        mask = np.zeros(rgb.shape[:2], np.uint8)
        cv2.setRNGSeed(i)
        cv2.grabCut(rgb, mask, (24, 24, 464, 464), None, None, 5, cv2.GC_INIT_WITH_RECT)
        mask = np.isin(mask, [1, 3]).astype("uint8") * 255
        if not mask.any() or mask.mean() / 255 > 0.95:
            raise ValueError(f"Inspect failed foreground mask for {path}")
        mask = cv2.dilate(mask, np.ones((7, 7), np.uint8))
        bg = cv2.inpaint(rgb, mask, 7, cv2.INPAINT_TELEA)
        for tag, arr in (("positive", rgb), ("mask", mask), ("negative", bg)):
            Image.fromarray(arr).save(out / f"ref{i}-{tag}.png")
        pairs.append((rgb, bg, mask))
    (out / "references.json").write_text(json.dumps(list(map(str, files)), indent=2))
    return pairs


def estimate_visual(pipe, ctrl, out, refs):
    pairs = load_references(out, refs)
    inverse = DDIMInverseScheduler.from_config(pipe.scheduler.config)
    inverse.set_timesteps(STEPS, device="cuda")
    ctx = pipe.encode_prompt("", torch.device("cuda"), 1, False)[0]
    pipe.scheduler.set_timesteps(STEPS, device="cuda")
    lookup = {int(t): i for i, t in enumerate(pipe.scheduler.timesteps)}
    means = {}
    reconstruction = []
    for i, (rgb, bg, mask) in enumerate(pairs):
        m = torch.from_numpy(mask.copy()).cuda().float()[None, None] / 255
        for j, arr in enumerate((rgb, bg)):
            px = (
                torch.from_numpy(arr.copy())
                .cuda()
                .permute(2, 0, 1)[None]
                .to(pipe.vae.dtype)
                / 127.5
                - 1
            )
            z = pipe.vae.encode(px).latent_dist.mode() * pipe.vae.config.scaling_factor
            clean = z.clone()

            def collect(key, x):
                side = int(len(x) ** 0.5)
                weights = F.interpolate(m, (side, side), mode="area").reshape(-1)
                pooled = weights @ x / weights.sum().clamp_min(1e-8)
                means[key] = means.get(key, 0) + (1 if j == 0 else -1) * pooled

            ctrl.capture = collect
            for t in inverse.timesteps:
                ctrl.step = lookup[int(t)] - 1
                eps = pipe.unet(z, t, encoder_hidden_states=ctx).sample
                z = inverse.step(eps, t, z).prev_sample
            ctrl.capture = None
            for t in pipe.scheduler.timesteps:
                eps = pipe.unet(z, t, encoder_hidden_states=ctx).sample
                z = pipe.scheduler.step(eps, t, z).prev_sample
            reconstruction.append(float((z - clean).float().square().mean().sqrt()))
    (out / "inversion.json").write_text(
        json.dumps(
            {"latent_roundtrip_rmse": reconstruction, "prompt": "", "steps": STEPS},
            indent=2,
        )
    )
    return {
        "visual": {
            k: unit_config(direction(v[None] / len(pairs))) for k, v in means.items()
        }
    }


@torch.inference_mode()
def main(args):
    out = OUT / (args.output_name or args.mode)
    out.mkdir(parents=True, exist_ok=True)
    pipe = init_pipeline_for_image_model("sd14")
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    pipe.set_progress_bar_config(disable=True)
    ctrl = Attention(pipe)
    start = time.perf_counter()
    variants = (
        estimate_text(pipe, ctrl, out)
        if args.mode == "subspace"
        else estimate_visual(pipe, ctrl, out, args.refs)
    )
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    torch.save(
        {
            k: {key: tuple(t.cpu() for t in ts) for key, ts in v.items()}
            for k, v in variants.items()
        },
        out / "vectors.pt",
    )
    templates = json.loads(Path("exp/datasets/eval/clip_templates.json").read_text())[
        ::10
    ]
    manifest = []
    for method, config in {"base": None, **variants}.items():
        ctrl.steer = config
        for concept in ("snoopy", "mickey"):
            for idx, t in enumerate(templates):
                for seed in (123, 456):
                    name = f"{method}/{concept}/{idx}-{seed}.png"
                    path = out / name
                    path.parent.mkdir(exist_ok=True, parents=True)
                    sample(pipe, ctrl, t.format(concept), seed).save(path)
                    manifest.append(
                        dict(
                            method=method,
                            concept=concept,
                            template=idx,
                            seed=seed,
                            path=name,
                        )
                    )
        print("generated", method, flush=True)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    (out / "settings.json").write_text(
        json.dumps(
            dict(
                steps=STEPS,
                extraction_seconds=elapsed,
                templates=templates,
                seeds=[123, 456],
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["subspace", "visual"])
    p.add_argument(
        "--refs", type=Path, help="Folder containing 1–5 positive PNG references"
    )
    p.add_argument("--output-name")
    main(p.parse_args())
