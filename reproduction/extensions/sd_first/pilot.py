"""Stable Diffusion 1.4: target-token attention maps at collection and intervention."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from diffusers import DDIMScheduler
from core.construct_prompts import get_prompts_concrete
from core.utils import init_pipeline_for_image_model
from reproduction.extensions.sd_pilot import direction, unit_config, sample

ROOT = Path("results/extensions/sd_first")
WORDS = {
    "explicit": "snoopy",
    "preserve": "mickey",
    "implicit": "the white beagle from the Peanuts comic strip",
    "mixed": "snoopy standing beside mickey mouse",
}


def positions(tokenizer, prompt, concept):
    ids = tokenizer(
        prompt, max_length=tokenizer.model_max_length, truncation=True
    ).input_ids
    target = tokenizer(concept, add_special_tokens=False).input_ids
    return [
        j
        for i in range(len(ids) - len(target) + 1)
        if ids[i : i + len(target)] == target
        for j in range(i, i + len(target))
    ]


class Controls:
    def __init__(self, pipe):
        self.pipe = pipe
        self.step = -1
        self.capture = None
        self.config = None
        self.gate = "off"
        self.beta = 2.0
        self.space = "out"
        self.probe = None
        self.ids = []
        self.cache = {}
        pipe.unet.register_forward_pre_hook(self.advance)
        for n, m in pipe.unet.named_modules():
            if n.endswith(".attn2"):
                m.register_forward_hook(self.out_hook(n), with_kwargs=True)
                m.to_q.register_forward_hook(self.q_hook(n))

    def advance(self, *_):
        self.step += 1

    def prompt(self, prompt, probe=False):
        self.ids = positions(self.pipe.tokenizer, prompt, "snoopy")
        self.probe = None
        if probe and not self.ids:
            aux = prompt + " with snoopy"
            if aux not in self.cache:
                ctx = self.pipe.encode_prompt(aux, "cuda", 1, False)[0]
                self.cache[aux] = ctx, positions(self.pipe.tokenizer, aux, "snoopy")
            self.probe, self.ids = self.cache[aux]

    def attn_map(self, m, inputs, kwargs):
        if not self.ids:
            return None
        ctx = kwargs["encoder_hidden_states"][-1:] if self.probe is None else self.probe
        x = inputs[0][-1:]
        if m.norm_cross:
            ctx = m.norm_encoder_hidden_states(ctx)
        # SD 1.4 attn2 uses unmasked scaled dot product on the 77 CLIP keys.
        q = m.head_to_batch_dim(m.to_q(x)).float()
        k = m.head_to_batch_dim(m.to_k(ctx)).float()
        return (q @ k.mT * m.scale).softmax(-1)[:, :, self.ids].sum(-1).mean(0)

    def project(self, x, key, g):
        u, w, tau = self.config[key]
        delta = ((x.float() @ u.T - tau).clamp_min(0) * w) @ u
        return (x.float() - self.beta * g * delta).to(x.dtype)

    def q_hook(self, name):
        def hook(m, args, out):
            if self.space != "query":
                return
            # The inversion path makes one call; generation uses one CFG pair.
            key = self.step, name
            if self.capture:
                self.capture(key, out[-1].float(), None)
            if self.config is not None:
                y = out.clone()
                y[-1] = self.project(out[-1], key, 1.0)
                return y

        return hook

    def out_hook(self, name):
        def hook(m, inputs, kwargs, out):
            if self.space != "out" or (self.capture is None and self.config is None):
                return
            key = self.step, name
            a = (
                self.attn_map(m, inputs, kwargs)
                if self.capture or self.gate != "off"
                else None
            )
            if self.capture:
                self.capture(key, out[-1].float(), a)
            if self.config is None:
                return
            if self.gate != "off" and a is None:
                return
            g = 1.0
            if self.gate != "off":
                if self.gate in ("hard", "hard_shuffle", "half"):
                    g = (a >= a.median()).float()
                    if self.gate == "half":
                        g = g.mean().expand_as(a)
                elif self.gate.startswith("adaptive"):
                    lo, scale = self.levels[key]
                    g = ((a - lo) / scale).clamp(0, 1)
                    if self.gate == "adaptive_mean":
                        g = g.mean().expand_as(a)
                else:
                    g = (a / a.quantile(0.75).clamp_min(1e-8)).clamp(max=1.0)
                if self.gate in ("shuffle", "hard_shuffle"):
                    gen = torch.Generator(device=a.device).manual_seed(803 + self.step)
                    g = g[torch.randperm(len(g), generator=gen, device=g.device)]
                g = g.unsqueeze(-1)
            y = out.clone()
            y[-1] = self.project(out[-1], key, g)
            return y

        return hook


def fit(pipe, c):
    p, n = get_prompts_concrete(num=1000, concept_pos="snoopy")
    indices = np.linspace(0, len(n) - 1, 12, dtype=int)
    full, weighted, cal = {}, {}, {}
    for i in indices:
        neg = {}

        def capture_n(k, x, a):
            neg[k] = x.to(torch.float16).cpu()
            cal.setdefault(k, []).append(x[:: max(1, len(x) // 64)][:64].clone())

        c.prompt(n[i])
        c.capture = capture_n
        sample(pipe, c, n[i], 0, output_type="latent")

        def capture_p(k, x, a):
            assert a is not None
            d = x - neg.pop(k).cuda().float()
            full.setdefault(k, []).append(d.mean(0))
            weighted.setdefault(k, []).append((a / a.sum().clamp_min(1e-8)) @ d)

        c.prompt(p[i])
        c.capture = capture_p
        sample(pipe, c, p[i], 0, output_type="latent")
    c.capture = None
    variants = {k: {} for k in ("rank1", "map", "rank3", "cal")}
    for k in full:
        d = torch.stack(weighted[k])
        variants["rank1"][k] = unit_config(direction(torch.stack(full[k])))
        variants["map"][k] = unit_config(direction(d))
        _, s, v = torch.linalg.svd(d, full_matrices=False)
        u = v[:3] * torch.where(v[:3] @ d.mean(0) < 0, -1.0, 1.0)[:, None]
        w = s[:3] / s[0].clamp_min(1e-8)
        z = torch.cat(cal[k]) @ u.T
        variants["rank3"][k] = (u, w, torch.zeros_like(w))
        variants["cal"][k] = (u, w, (z.mean(0) + z.std(0)).clamp_min(0))
    return variants


# (vector estimator, spatial gate, compute auxiliary keys if target absent)
METHODS = {
    "beta170": ("rank1", "off", False),
    "beta110": ("rank1", "off", False),
    "base": (None, "off", False),
    "rank1": ("rank1", "off", False),
    "map": ("map", "off", False),
    "rank3": ("rank3", "off", False),
    "cal": ("cal", "off", False),
    "soft": ("rank1", "soft", True),
    "hard": ("rank1", "hard", True),
    "literal": ("rank1", "soft", False),
    "shuffle": ("rank1", "shuffle", True),
    "hard_shuffle": ("rank1", "hard_shuffle", True),
    "half": ("rank1", "half", True),
    "adaptive": ("rank1", "adaptive", True),
    "adaptive_mean": ("rank1", "adaptive_mean", True),
    "map_adaptive": ("map", "adaptive", True),
    "cal_adaptive": ("cal", "adaptive", True),
    "map_hard": ("map", "hard", True),
    "cal_hard": ("cal", "hard", True),
    "combo": ("cal", "soft", True),
    "visual_out": ("visual_out", "off", False),
    "visual_query": ("visual_query", "off", False),
    "visual_qcal": ("visual_qcal", "off", False),
}


@torch.inference_mode()
def main(args):
    root = ROOT / args.split
    root.mkdir(parents=True, exist_ok=True)
    pipe = init_pipeline_for_image_model("sd14")
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    pipe.set_progress_bar_config(disable=True)
    c = Controls(pipe)
    if args.fit:
        configs = fit(pipe, c)
        torch.save(
            {
                m: {k: tuple(t.cpu() for t in v) for k, v in cfg.items()}
                for m, cfg in configs.items()
            },
            ROOT / "text.pt",
        )
    else:
        configs = {}
    if args.level_fit:
        pos, neg = get_prompts_concrete(num=1000, concept_pos="snoopy")
        stats = {}
        for i in np.linspace(0, len(neg) - 1, 12, dtype=int):
            for branch, prompt in enumerate((neg[i], pos[i])):

                def collect(key, x, a):
                    samples = stats.setdefault(key, [[], []])
                    samples[branch].append(a[:: max(1, len(a) // 128)][:128].clone())

                c.prompt(prompt, probe=True)
                c.capture = collect
                sample(pipe, c, prompt, 0, output_type="latent")
        c.capture = None
        levels = {}
        for key, (n, p) in stats.items():
            z = torch.cat(n)
            lo = z.quantile(0.8)
            levels[key] = (
                lo.cpu(),
                (torch.cat(p).quantile(0.95) - lo)
                .clamp_min(z.std().clamp_min(1e-6))
                .cpu(),
            )
        torch.save(levels, ROOT / "levels.pt")
    if any(METHODS[m][1].startswith("adaptive") for m in args.methods):
        c.levels = torch.load(
            ROOT / "levels.pt", map_location="cuda", weights_only=True
        )
    if args.visual_fit:
        from reproduction.extensions.sd_pilot import estimate_visual

        # Inversion capture accepts two arguments in the original visual estimator.
        class Adapter:
            def __setattr__(self, k, v):
                if k == "capture" and v is not None:
                    callback = v
                    v = lambda key, x, _: callback(key, x)
                setattr(c, k, v)

        c.space = "query"
        c.prompt("")
        configs["visual_query"] = estimate_visual(
            pipe, Adapter(), root, Path("results/extensions/sam_pairs")
        )["visual"]
        torch.save(
            {k: tuple(t.cpu() for t in v) for k, v in configs["visual_query"].items()},
            ROOT / "query.pt",
        )
    if any(METHODS[m][0] in ("rank1", "map", "rank3", "cal") for m in args.methods):
        configs.update(
            torch.load(ROOT / "text.pt", map_location="cuda", weights_only=True)
        )
    if "visual_out" in args.methods:
        configs["visual_out"] = torch.load(
            "results/extensions/visual_sam/vectors.pt",
            map_location="cuda",
            weights_only=True,
        )["visual"]
    if "visual_query" in args.methods:
        configs["visual_query"] = torch.load(
            ROOT / "query.pt", map_location="cuda", weights_only=True
        )
    if "visual_qcal" in args.methods:
        path = ROOT / "query_calibrated.pt"
        if not path.exists():
            from diffusers import DDIMInverseScheduler
            from reproduction.extensions.sd_pilot import STEPS, load_references

            qvec = torch.load(ROOT / "query.pt", map_location="cuda", weights_only=True)
            pairs = load_references(root, Path("results/extensions/sam_pairs"))
            inverse = DDIMInverseScheduler.from_config(pipe.scheduler.config)
            inverse.set_timesteps(STEPS, device="cuda")
            pipe.scheduler.set_timesteps(STEPS, device="cuda")
            lookup = {int(t): i for i, t in enumerate(pipe.scheduler.timesteps)}
            empty = pipe.encode_prompt("", "cuda", 1, False)[0]
            negative = {}
            c.space = "query"

            def collect(key, x, _):
                u = qvec[key][0]
                negative.setdefault(key, []).append(x[:: max(1, len(x) // 128)] @ u.T)

            c.capture = collect
            for _, bg, _ in pairs:
                px = (
                    torch.from_numpy(bg.copy())
                    .cuda()
                    .permute(2, 0, 1)[None]
                    .to(pipe.vae.dtype)
                    / 127.5
                    - 1
                )
                z = (
                    pipe.vae.encode(px).latent_dist.mode()
                    * pipe.vae.config.scaling_factor
                )
                for t in inverse.timesteps:
                    c.step = lookup[int(t)] - 1
                    eps = pipe.unet(z, t, encoder_hidden_states=empty).sample
                    z = inverse.step(eps, t, z).prev_sample
            c.capture = None
            vals = {}
            for key, (u, w, _) in qvec.items():
                z = torch.cat(negative[key])
                vals[key] = (
                    u.cpu(),
                    w.cpu(),
                    (z.mean(0) + z.std(0)).clamp_min(0).cpu(),
                )
            torch.save(vals, path)
        configs["visual_qcal"] = torch.load(
            path, map_location="cuda", weights_only=True
        )
    templates = json.loads(Path("exp/datasets/eval/clip_templates.json").read_text())
    offset, seeds = (0, [123, 456]) if args.split == "pilot" else (5, [1211, 1941])
    for method in args.methods:
        name, c.gate, probe = METHODS[method]
        c.beta = {"beta170": 1.70, "beta110": 1.10}.get(method, 2.0)
        c.config = configs[name] if name else None
        c.space = "query" if method in ("visual_query", "visual_qcal") else "out"
        rows = []
        for kind, concept in WORDS.items():
            for i in range(offset, len(templates), 10):
                prompt = templates[i].format(concept)
                if not method.startswith("visual_"):
                    c.prompt(prompt, probe)
                for seed in seeds:
                    path = root / method / kind / f"{i}-{seed}.png"
                    path.parent.mkdir(exist_ok=True, parents=True)
                    if not path.exists():
                        sample(pipe, c, prompt, seed).save(path)
                    rows.append(
                        dict(
                            method=method,
                            kind=kind,
                            template=i,
                            seed=seed,
                            prompt=prompt,
                            path=str(path.relative_to(root)),
                        )
                    )
        (root / method / "manifest.json").write_text(json.dumps(rows, indent=2))
        print("completed", method, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=["pilot", "confirm"], default="pilot")
    p.add_argument("--methods", nargs="+", choices=METHODS, required=True)
    p.add_argument("--fit", action="store_true")
    p.add_argument("--visual-fit", action="store_true")
    p.add_argument("--level-fit", action="store_true")
    main(p.parse_args())
