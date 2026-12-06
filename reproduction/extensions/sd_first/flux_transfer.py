"""Transfer only the independently tested SD spatial gate to the FLUX text branch."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from diffusers import FluxPipeline
from core.construct_prompts import get_prompts_concrete
from reproduction.extensions.flux_pilot import State
from reproduction.extensions.sd_first.pilot import ROOT, WORDS, positions


class Spatial:
    def __init__(self, state):
        self.state = state
        self.shadow = False
        self.mode = "off"
        self.probe = None
        self.keys = {}
        self.ids = []
        self.samples = {}
        self.branch = 0
        state.pipe.transformer.register_forward_pre_hook(self.before, with_kwargs=True)

    def prompt(self, prompt):
        tok = self.state.pipe.tokenizer_2
        self.ids = positions(tok, prompt, "snoopy")
        self.probe = None
        if not self.ids and self.mode != "off":
            aux = prompt + " with snoopy"
            self.ids = positions(tok, aux, "snoopy")
            self.probe = self.state.encode(aux)
        if self.mode != "off" and not self.ids:
            raise ValueError(prompt)

    def before(self, module, args, kwargs):
        if self.probe is None or self.mode == "off":
            return
        emb, pool, ids = self.probe
        # Evaluate the auxiliary text stream at the same latent and noise level.
        # Direct forward avoids recursively invoking this top-level pre-hook.
        self.shadow = True
        self.keys.clear()
        try:
            module.forward(
                **{
                    **kwargs,
                    "encoder_hidden_states": emb,
                    "pooled_projections": pool,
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
            .mean(1)[0]
        )
        if self.mode == "collect":
            self.samples.setdefault(key, [[], []])[self.branch].append(
                a[:: max(1, len(a) // 128)][:128].clone()
            )
            return
        lo, scale = self.levels[key]
        g = ((a - lo) / scale).clamp(0, 1)
        return g.mean().expand_as(g) if self.mode == "adaptive_mean" else g


@torch.inference_mode()
def main(args):
    root = ROOT / "flux_transfer"
    root.mkdir(parents=True, exist_ok=True)
    pipe = FluxPipeline.from_pretrained(
        "cache/flux-lite/16b9373dd3d05bc5f125558f5e2b8470fbb873e8",
        torch_dtype=torch.bfloat16,
        local_files_only=True,
    ).to("cuda")
    pipe.set_progress_bar_config(disable=True)
    state = State(pipe)
    spatial = state.spatial = Spatial(state)
    cfg = torch.load(
        "results/extensions/flux_spread/vectors.pt",
        map_location="cuda",
        weights_only=True,
    )["cross"]
    file = root / "levels.pt"
    if args.fit:
        state.active = True
        spatial.mode = "collect"
        pos, neg = get_prompts_concrete(num=1000, concept_pos="snoopy")
        for i in np.linspace(0, len(neg) - 1, 12, dtype=int):
            for branch, prompt in enumerate((neg[i], pos[i])):
                spatial.branch = branch
                spatial.prompt(prompt)
                state.generate(prompt, 0, True)
        levels = {}
        for key, (n, p) in spatial.samples.items():
            z = torch.cat(n)
            lo = z.quantile(0.8)
            levels[key] = (
                lo.cpu(),
                (torch.cat(p).quantile(0.95) - lo)
                .clamp_min(z.std().clamp_min(1e-6))
                .cpu(),
            )
        torch.save(levels, file)
        spatial.samples.clear()
    if any(m.startswith("adaptive") for m in args.methods):
        spatial.levels = torch.load(file, map_location="cuda", weights_only=True)
    templates = json.loads(Path("exp/datasets/eval/clip_templates.json").read_text())
    for method in args.methods:
        spatial.mode = method if method.startswith("adaptive") else "off"
        state.config = None if method == "base" else cfg
        state.active = state.config is not None
        rows = []
        for kind, concept in WORDS.items():
            for idx in range(5, len(templates), 10):
                prompt = templates[idx].format(concept)
                spatial.prompt(prompt)
                for seed in (1211, 1941):
                    path = root / method / kind / f"{idx}-{seed}.png"
                    path.parent.mkdir(exist_ok=True, parents=True)
                    if not path.exists():
                        state.generate(prompt, seed).save(path)
                    rows.append(
                        dict(
                            method=method,
                            kind=kind,
                            template=idx,
                            seed=seed,
                            prompt=prompt,
                            path=str(path.relative_to(root)),
                        )
                    )
        (root / method / "manifest.json").write_text(json.dumps(rows, indent=2))
        print("completed", method, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--fit", action="store_true")
    p.add_argument(
        "--methods",
        nargs="+",
        required=True,
        choices=["base", "rank1", "adaptive", "adaptive_mean"],
    )
    main(p.parse_args())
