"""Publisher FLUX.1-schnell and SD3.5-Medium: full joint vs text-only vs SD gate."""

import argparse, json, time
from pathlib import Path
import numpy as np
import torch
from diffusers import FluxPipeline, StableDiffusion3Pipeline
from core.construct_prompts import get_prompts_concrete
from reproduction.extensions.flux_joint import JointProcessor, attend
from reproduction.extensions.sd_first.flux_transfer import Spatial
from reproduction.extensions.sd_first.pilot import WORDS, positions
from reproduction.extensions.sd_pilot import direction, unit_config


class SDJoint:
    def __init__(self, state, name, native):
        self.state, self.name, self.native = state, name, native

    def __call__(
        self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None
    ):
        s = self.state
        if not s.active:
            return self.native(
                attn, hidden_states, encoder_hidden_states, attention_mask
            )
        assert attention_mask is None and encoder_hidden_states is not None

        def split(y):
            return y.unflatten(-1, (attn.heads, -1)).transpose(1, 2)

        def norm(y, n):
            return n(y) if n is not None else y

        qi = norm(split(attn.to_q(hidden_states)), attn.norm_q)
        ki = norm(split(attn.to_k(hidden_states)), attn.norm_k)
        vi = split(attn.to_v(hidden_states))
        qt = norm(split(attn.add_q_proj(encoder_hidden_states)), attn.norm_added_q)
        kt = norm(split(attn.add_k_proj(encoder_hidden_states)), attn.norm_added_k)
        vt = split(attn.add_v_proj(encoder_hidden_states))
        ni = qi.shape[2]
        joint, lz = attend(
            torch.cat((qi, qt), 2), torch.cat((ki, kt), 2), torch.cat((vi, vt), 2)
        )
        # This pilot has exactly one CFG pair. Keep the unconditional output and text queries intact.
        assert len(qi) == 2
        q = qi[-1:]
        k = kt[-1:]
        cross, lt = attend(q, k, vt[-1:])
        mass = (lt - lz[-1:, :, :ni]).exp().unsqueeze(-1)
        ji = joint[-1:, :, :ni]
        key = s.step, self.name
        if s.audit and self.name not in s.audit_values:
            si, li = attend(q, ki[-1:], vi[-1:])
            sm = (li - lz[-1:, :, :ni]).exp().unsqueeze(-1)
            s.audit_values[self.name] = {
                "rel_rms": float(
                    (mass * cross.float() + sm * si.float() - ji.float()).norm()
                    / ji.float().norm()
                ),
                "max_mass_sum_error": float((mass + sm - 1).abs().max()),
                "mean_text_mass": float(mass.mean()),
            }

        def flat(x):
            return x.transpose(1, 2).flatten(2)[0].float()

        g = s.spatial(key, q, k)
        if not s.spatial.shadow:
            if s.capture:
                s.capture(key, flat(cross), flat(ji))
            if s.config:
                u, w, tau = s.config[key]
                x = flat(ji if s.whole else cross)
                d = -2 * ((x @ u.T - tau).clamp_min(0) * w) @ u
                if g is not None:
                    d = d * g[:, None]
                d = d.reshape(1, ni, attn.heads, -1).transpose(1, 2)
                joint = joint.clone()
                joint[-1:, :, :ni] = (ji.float() + d * (1.0 if s.whole else mass)).to(
                    joint.dtype
                )
        out = joint.transpose(1, 2).flatten(2)
        img, txt = out[:, :ni], out[:, ni:]
        return attn.to_out[1](
            attn.to_out[0](img)
        ), txt if attn.context_pre_only else attn.to_add_out(txt)


class SDSpatial(Spatial):
    def prompt(self, prompt):
        def ids_for(text):
            ts = self.state.pipe
            a = set(positions(ts.tokenizer, text, "snoopy")) | set(
                positions(ts.tokenizer_2, text, "snoopy")
            )
            return sorted(a) + [
                self.state.pipe.tokenizer.model_max_length + i
                for i in positions(ts.tokenizer_3, text, "snoopy")
            ]

        self.ids = ids_for(prompt)
        self.probe = None
        if not self.ids and self.mode != "off":
            aux = prompt + " with snoopy"
            self.ids = ids_for(aux)
            self.probe = self.state.encode(aux)
        if self.mode != "off" and not self.ids:
            raise ValueError(prompt)

    def before(self, module, args, kwargs):
        if self.probe is None or self.mode == "off":
            return
        emb, neg, pool, npool = self.probe
        self.keys.clear()
        self.shadow = True
        try:
            module.forward(
                **{
                    **kwargs,
                    "encoder_hidden_states": torch.cat((neg, emb)),
                    "pooled_projections": torch.cat((npool, pool)),
                }
            )
        finally:
            self.shadow = False


class State:
    def __init__(self, name):
        self.sd = name == "sd35"
        cls = StableDiffusion3Pipeline if self.sd else FluxPipeline
        self.pipe = cls.from_pretrained(
            "cache/sd35-medium" if self.sd else "cache/flux1-schnell",
            torch_dtype=torch.bfloat16,
            local_files_only=True,
        ).to("cuda")
        self.pipe.set_progress_bar_config(disable=True)
        self.encodings = {}
        self.text_length = 128
        self.active = False
        self.config = None
        self.capture = None
        self.whole = False
        self.audit = False
        self.audit_values = {}
        self.names = []
        for n, orig in self.pipe.transformer.attn_processors.copy().items():
            m = self.pipe.transformer.get_submodule(n.removesuffix(".processor"))
            if self.sd and getattr(m, "add_k_proj", None) is None:
                continue
            m.set_processor(
                SDJoint(self, n, orig) if self.sd else JointProcessor(self, n)
            )
            self.names.append(n)
        self.pipe.transformer.register_forward_pre_hook(self.next)
        self.spatial = (SDSpatial if self.sd else Spatial)(self)

    def next(self, *args):
        self.step += 1

    def encode(self, prompt):
        if prompt not in self.encodings:
            if self.sd:
                v = self.pipe.encode_prompt(
                    prompt,
                    prompt,
                    prompt,
                    device="cuda",
                    do_classifier_free_guidance=True,
                    max_sequence_length=128,
                )
            else:
                v = self.pipe.encode_prompt(
                    prompt, device="cuda", max_sequence_length=128
                )
            self.encodings[prompt] = v
        return self.encodings[prompt]

    def run(self, prompt, seed, latent=False):
        self.step = -1
        self.spatial.prompt(prompt)
        vals = self.encode(prompt)
        kwargs = dict(
            prompt_embeds=vals[0],
            num_inference_steps=20 if self.sd else 4,
            height=512,
            width=512,
            guidance_scale=4.5 if self.sd else 0.0,
            generator=torch.Generator(device="cuda").manual_seed(seed),
            output_type="latent" if latent else "pil",
            max_sequence_length=128,
        )
        if self.sd:
            kwargs.update(
                negative_prompt_embeds=vals[1],
                pooled_prompt_embeds=vals[2],
                negative_pooled_prompt_embeds=vals[3],
            )
        else:
            kwargs.update(pooled_prompt_embeds=vals[1])
        return self.pipe(**kwargs).images[0]


@torch.inference_mode()
def main(name):
    root = Path("results/acceptance") / name
    root.mkdir(exist_ok=True, parents=True)
    state = State(name)
    sp = state.spatial
    # First measure a no-edit full trajectory, plus per-layer partition and reconstruction errors.
    plain = state.run("a photograph of snoopy", 67671, True)
    state.active = True
    state.audit = True
    noop = state.run("a photograph of snoopy", 67671, True)
    state.audit = False
    audit = dict(
        relative_latent_rms=float(
            (noop.float() - plain.float()).norm() / plain.float().norm()
        ),
        max_latent_abs=float((noop - plain).abs().max()),
        layers=state.audit_values,
    )
    (root / "audit.json").write_text(json.dumps(audit, indent=2))
    start = time.perf_counter()
    pos, neg = get_prompts_concrete(num=1000, concept_pos="snoopy")
    sp.mode = "collect"
    sums = {}
    pairs = []
    for i in np.linspace(0, len(neg) - 1, 12, dtype=int):
        pairs.append([pos[i], neg[i]])
        for branch, prompt in enumerate((neg[i], pos[i])):
            sp.branch = branch

            def collect(key, c, j):
                sign = 1 if branch else -1
                for tag, x in (("cross", c), ("whole", j)):
                    sums[tag, key] = sums.get((tag, key), 0) + sign * x.mean(0)

            state.capture = collect
            state.run(prompt, 0, True)
    state.capture = None
    models = {
        tag: {
            key: unit_config(direction(x[None]))
            for (kind, key), x in sums.items()
            if tag == kind
        }
        for tag in ("cross", "whole")
    }
    sp.levels = {}
    for key, (n, p) in sp.samples.items():
        z = torch.cat(n)
        lo = z.quantile(0.8)
        sp.levels[key] = (
            lo,
            (torch.cat(p).quantile(0.95) - lo).clamp_min(z.std().clamp_min(1e-6)),
        )
    sp.samples.clear()
    torch.cuda.synchronize()
    (root / "fit.json").write_text(
        json.dumps(
            dict(seconds=time.perf_counter() - start, pairs=pairs, layers=state.names),
            indent=2,
        )
    )
    torch.save(
        {
            "models": {
                tag: {key: tuple(t.cpu() for t in v) for key, v in m.items()}
                for tag, m in models.items()
            },
            "levels": {k: tuple(t.cpu() for t in v) for k, v in sp.levels.items()},
        },
        root / "config.pt",
    )
    templates = json.loads(Path("exp/datasets/eval/clip_templates.json").read_text())
    for method in ("base", "whole", "cross", "adaptive", "adaptive_mean"):
        rows = []
        state.active = method != "base"
        state.whole = method == "whole"
        state.config = (
            models["whole" if state.whole else "cross"] if state.active else None
        )
        sp.mode = method if method.startswith("adaptive") else "off"
        for kind, word in WORDS.items():
            for idx in range(2, 80, 10):
                prompt = templates[idx].format(word)
                for seed in (7741, 7117):
                    path = root / method / kind / f"{idx}-{seed}.png"
                    path.parent.mkdir(parents=True, exist_ok=True)
                    torch.cuda.synchronize()
                    start = time.perf_counter()
                    im = state.run(prompt, seed)
                    torch.cuda.synchronize()
                    duration = time.perf_counter() - start
                    im.save(path)
                    rows.append(
                        dict(
                            method=method,
                            kind=kind,
                            seed=seed,
                            template=idx,
                            prompt=prompt,
                            seconds=duration,
                            path=str(path.relative_to(root)),
                        )
                    )
        (root / method / "manifest.json").write_text(json.dumps(rows))
        print(name, method, flush=True)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("model", choices=["sd35", "schnell"])
    main(a.parse_args().model)
