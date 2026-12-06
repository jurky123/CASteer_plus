"""Same-seed FLUX image ablations for joint steering, calibrated subspaces and RF inversion."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from diffusers import FluxPipeline
from diffusers.pipelines.flux.pipeline_flux import calculate_shift
from core.construct_prompts import get_prompts_concrete
from reproduction.extensions.flux_joint import JointProcessor
from reproduction.extensions.sd_pilot import (
    OUT,
    direction,
    unit_config,
    load_references,
)

RES = 512
STEPS = 16
TEXT = 128


class State:
    def __init__(self, pipe):
        self.active = False
        self.config = None
        self.capture = None
        self.whole = False
        self.audit = False
        self.audit_values = {}
        self.text_length = TEXT
        self.step = -1
        self.encodings = {}
        self.pipe = pipe
        for name, proc in pipe.transformer.attn_processors.copy().items():
            layer = pipe.transformer.get_submodule(name.removesuffix(".processor"))
            layer.set_processor(JointProcessor(self, name))
        pipe.transformer.register_forward_pre_hook(self.next_step)

    def next_step(self, *args):
        self.step += 1

    def encode(self, prompt):
        if prompt not in self.encodings:
            self.encodings[prompt] = self.pipe.encode_prompt(
                prompt, device="cuda", max_sequence_length=TEXT
            )
        return self.encodings[prompt]

    def generate(self, prompt, seed, latent=False):
        self.step = -1
        emb, pool, _ = self.encode(prompt)
        return self.pipe(
            prompt_embeds=emb,
            pooled_prompt_embeds=pool,
            height=RES,
            width=RES,
            num_inference_steps=STEPS,
            max_sequence_length=TEXT,
            guidance_scale=3.5,
            generator=torch.Generator(device="cuda").manual_seed(seed),
            output_type="latent" if latent else "pil",
        ).images[0]


def fit_text(state, spread=False):
    state.active = True
    positives, negatives = get_prompts_concrete(num=8, concept_pos="snoopy")
    if spread:
        positives, negatives = get_prompts_concrete(num=1000, concept_pos="snoopy")
        indices = np.linspace(0, len(negatives) - 1, 8, dtype=int)
        positives = [positives[i] for i in indices]
        negatives = [negatives[i] for i in indices]
    cross_mean, whole_mean, fg_samples, calibration = {}, {}, {}, {}
    for pair, (p, n) in enumerate(zip(positives, negatives)):
        neg = {}

        def capture_neg(key, x, whole):
            neg[key] = x.to(torch.bfloat16).cpu(), whole.mean(0)
            calibration.setdefault(key, []).append(
                x[:: max(1, len(x) // 32)][:32].clone()
            )

        def capture_pos(key, x, whole):
            ref, avg = neg.pop(key)
            d = x - ref.to(x.device).float()
            idx = d.norm(dim=-1).topk(max(1, int(0.15 * len(d)))).indices
            fg_samples.setdefault(key, []).append(d[idx].mean(0))
            cross_mean[key] = cross_mean.get(key, 0) + d.mean(0)
            whole_mean[key] = whole_mean.get(key, 0) + (whole.mean(0) - avg)

        state.capture = capture_neg
        state.generate(n, 0, True)
        state.capture = capture_pos
        state.generate(p, 0, True)
        print("text pair", pair + 1, flush=True)
    state.capture = None
    models = {
        name: {} for name in ("whole", "cross", "foreground", "subspace", "calibrated")
    }
    for key in cross_mean:
        d = torch.stack(fg_samples[key])
        models["whole"][key] = unit_config(direction(whole_mean[key][None]))
        models["cross"][key] = unit_config(direction(cross_mean[key][None]))
        models["foreground"][key] = unit_config(direction(d))
        _, s, u = torch.linalg.svd(d, full_matrices=False)
        u = u[:3]
        u = u * torch.where((u @ d.mean(0)) < 0, -1.0, 1.0)[:, None]
        w = s[:3] / s[0].clamp_min(1e-8)
        z = torch.cat(calibration[key]) @ u.T
        tau = (z.mean(0) + z.std(0)).clamp_min(0)
        models["subspace"][key] = u, w, torch.zeros_like(tau)
        models["calibrated"][key] = u, w, tau
    return models


def fit_references(state, out, refs):
    pipe = state.pipe
    pairs = load_references(out, refs)
    emb, pool, txt_ids = state.encode("")
    side = RES // pipe.vae_scale_factor
    img_ids = pipe._prepare_latent_image_ids(1, side // 2, side // 2, "cuda", emb.dtype)
    cfg = pipe.scheduler.config
    mu = calculate_shift(
        len(img_ids),
        cfg.base_image_seq_len,
        cfg.max_image_seq_len,
        cfg.base_shift,
        cfg.max_shift,
    )
    pipe.scheduler.set_timesteps(
        sigmas=np.linspace(1, 1 / STEPS, STEPS), device="cuda", mu=mu
    )
    sigmas = pipe.scheduler.sigmas.float().cpu().tolist()
    guidance = torch.tensor([3.5], device="cuda")
    means = {}
    errors = []

    def velocity(z, sigma):
        return pipe.transformer(
            hidden_states=z,
            timestep=torch.full((1,), sigma, device=z.device, dtype=z.dtype),
            guidance=guidance,
            pooled_projections=pool,
            encoder_hidden_states=emb,
            txt_ids=txt_ids,
            img_ids=img_ids,
            return_dict=False,
        )[0].float()

    for i, (pos, neg, mask) in enumerate(pairs):
        weights = F.interpolate(
            torch.tensor(mask, device="cuda").float()[None, None],
            (side // 2, side // 2),
            mode="area",
        ).flatten()
        weights = weights / weights.sum()
        for j, arr in enumerate((pos, neg)):
            px = (
                torch.from_numpy(arr.copy())
                .cuda()
                .permute(2, 0, 1)[None]
                .to(pipe.vae.dtype)
                / 127.5
                - 1
            )
            lat = (
                pipe.vae.encode(px).latent_dist.mode() - pipe.vae.config.shift_factor
            ) * pipe.vae.config.scaling_factor
            z = pipe._pack_latents(lat, 1, lat.shape[1], side, side)
            clean = z.clone()
            # Integrate from clean to noise. Probe the resulting trajectory at the
            # exact noise levels used by the forward sampler, including sigma=1.
            for step in reversed(range(STEPS)):
                state.active = False
                dt = sigmas[step] - sigmas[step + 1]
                z = (z.float() + dt * velocity(z, sigmas[step + 1])).to(emb.dtype)
                state.step = step - 1
                state.active = True

                def capture(key, x, _):
                    means[key] = means.get(key, 0) + (1 if j == 0 else -1) * (
                        weights @ x
                    )

                state.capture = capture
                velocity(z, sigmas[step])
                state.capture = None
            state.active = False
            for step in range(STEPS):
                z = (
                    z.float()
                    + (sigmas[step + 1] - sigmas[step]) * velocity(z, sigmas[step])
                ).to(emb.dtype)
            errors.append(float((z.float() - clean.float()).square().mean().sqrt()))
        print("visual pair", i + 1, flush=True)
    (out / "inversion.json").write_text(
        json.dumps(
            dict(
                prompt="", solver="Euler", sigmas=sigmas, latent_roundtrip_rmse=errors
            ),
            indent=2,
        )
    )
    return {k: unit_config(direction(v[None])) for k, v in means.items()}


@torch.inference_mode()
def main(args):
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    pipe = FluxPipeline.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, local_files_only=True
    ).to("cuda")
    pipe.set_progress_bar_config(disable=True)
    state = State(pipe)
    vectors = out / "vectors.pt"
    if vectors.exists():
        variants = torch.load(vectors, map_location="cuda", weights_only=True)
    else:
        state.audit = True
        start = time.perf_counter()
        variants = fit_text(state, args.spread_classes)
        state.audit = False
        (out / "audit.json").write_text(json.dumps(state.audit_values, indent=2))
        text_time = time.perf_counter() - start
        start = time.perf_counter()
        if not args.spread_classes:
            variants["visual"] = fit_references(state, out, args.refs)
        (out / "extraction.json").write_text(
            json.dumps(
                dict(
                    text_seconds=text_time, visual_seconds=time.perf_counter() - start
                ),
                indent=2,
            )
        )
        torch.save(
            {
                m: {k: tuple(t.cpu() for t in ts) for k, ts in config.items()}
                for m, config in variants.items()
            },
            vectors,
        )
    # Matched no-edit trajectory tests the custom attention path independent of erasure.
    state.active = False
    state.config = None
    probe = "a photo of a mickey"
    native = state.generate(probe, 987, True)
    state.active = True
    gates = []

    def audit_gate(key, x, whole):
        u, _, tau = variants["calibrated"][key]
        proj = x @ u.T
        gates.append(
            torch.stack(((proj > 0).float().mean(), (proj > tau).float().mean()))
        )

    state.capture = audit_gate
    identity = state.generate(probe, 987, True)
    state.capture = None
    rates = torch.stack(gates).mean(0).tolist()
    (out / "identity.json").write_text(
        json.dumps(
            dict(
                native_vs_decomposed_latent_rel_rms=float(
                    (native.float() - identity.float()).norm() / native.float().norm()
                ),
                probe=probe,
                seed=987,
                rank3_gate_positive=rates[0],
                rank3_gate_above_threshold=rates[1],
            ),
            indent=2,
        )
    )
    templates = json.loads(Path("exp/datasets/eval/clip_templates.json").read_text())[
        ::10
    ]
    rows = []
    times = {}
    for method, config in {"base": None, **variants}.items():
        if args.spread_classes and method not in ("base", "foreground", "calibrated"):
            continue
        state.active = config is not None
        state.whole = method == "whole"
        state.config = config
        elapsed = []
        for concept in ("snoopy", "mickey"):
            for idx, t in enumerate(templates):
                prompt = t.format(concept)
                state.encode(prompt)
                for seed in (123, 456):
                    name = f"{method}/{concept}/{idx}-{seed}.png"
                    path = out / name
                    path.parent.mkdir(parents=True, exist_ok=True)
                    if not path.exists():
                        torch.cuda.synchronize()
                        start = time.perf_counter()
                        im = state.generate(prompt, seed)
                        torch.cuda.synchronize()
                        elapsed.append(time.perf_counter() - start)
                        im.save(path)
                    rows.append(
                        dict(
                            method=method,
                            concept=concept,
                            template=idx,
                            seed=seed,
                            path=name,
                        )
                    )
        if elapsed:
            times[method] = float(np.median(elapsed))
        print("generated", method, times.get(method), flush=True)
    (out / "settings.json").write_text(
        json.dumps(
            dict(
                model=str(args.model),
                steps=STEPS,
                resolution=RES,
                text_length=TEXT,
                seeds=[123, 456],
                templates=templates,
                median_seconds_per_image=times,
            ),
            indent=2,
        )
    )
    (out / "manifest.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("cache/flux-lite/16b9373dd3d05bc5f125558f5e2b8470fbb873e8"),
    )
    parser.add_argument("--refs", type=Path)
    parser.add_argument("--out", type=Path, default=OUT / "flux")
    parser.add_argument("--spread-classes", action="store_true")
    main(parser.parse_args())
