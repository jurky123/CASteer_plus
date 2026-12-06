"""Evaluate locked SD policies on conditional text attention of FLUX.1-schnell."""

import argparse, json, time, fcntl, os
from pathlib import Path
import torch
import torch.nn.functional as F
from core.construct_prompts import get_prompts_concrete
from reproduction.refine.fit import ROOT, PREVIOUS, NEG, SCENES, feature_score, config
from reproduction.refine.trial import (
    METHODS,
    base_name,
    beta_for,
    split_info,
    edit_gate,
)
from reproduction.acceptance.mmdit import State
from reproduction.scale.generate import BatchSpatial
from reproduction.extensions.sd_first.pilot import positions


@torch.inference_mode()
def fit():
    root = ROOT / "flux"
    root.mkdir(parents=True, exist_ok=True)
    if (root / "fit.pt").exists():
        return
    start = time.perf_counter()
    c = State("schnell")
    c.active = True
    old = torch.load(PREVIOUS / "flux/fit.pt", weights_only=True, map_location="cuda")
    models = {m: old["models"][m] for m in ("uniform", "map")}
    pos, neg = get_prompts_concrete(50, concept_pos="snoopy")
    shadow = False

    class CaptureMap:
        mode = "off"

        def prompt(self, prompt):
            self.ids = positions(c.pipe.tokenizer_2, prompt, "snoopy")

        def __call__(self, key, q, k):
            self.a = None
            if not shadow and self.ids:
                self.a = (
                    (q.float() @ k.float().mT * q.shape[-1] ** -0.5)
                    .softmax(-1)[..., self.ids]
                    .sum(-1)
                    .mean(1)[0]
                )

    mapper = CaptureMap()
    mapper.shadow = False
    c.spatial = mapper
    sums = {m: {} for m in ("same_uniform", "same_map")}
    cache = {}

    def before(module, args, kw):
        nonlocal shadow
        shadow = True
        try:
            module.forward(
                **{
                    **kw,
                    "encoder_hidden_states": e,
                    "pooled_projections": pool,
                    "txt_ids": ids,
                }
            )
        finally:
            shadow = False

    hd = c.pipe.transformer.register_forward_pre_hook(before, with_kwargs=True)

    def capture(key, x, j):
        if shadow:
            cache[key] = x.bfloat16()
        else:
            diff = x - cache.pop(key).float()
            a = mapper.a
            for m, v in [
                ("same_uniform", diff.mean(0)),
                ("same_map", (a / a.sum().clamp_min(1e-8)) @ diff),
            ]:
                sums[m][key] = sums[m].get(key, 0) + v

    c.capture = capture
    for p, n in zip(pos, neg):
        e, pool, ids = c.encode(n)
        c.run(p, 0, True)
        assert not cache
    hd.remove()
    for m, vals in sums.items():
        models[m] = {k: config(F.normalize(v[None], dim=-1)) for k, v in vals.items()}
    nuisance = {}
    for idx, w in enumerate(NEG):
        for scene in SCENES:
            for sign, p in [
                (-1, "a picture " + scene),
                (1, "a picture of " + w + " " + scene),
            ]:

                def collect(k, x, j):
                    z = nuisance.setdefault(k, {})
                    z[idx] = z.get(idx, 0) + sign * x.mean(0)

                c.capture = collect
                c.run(p, 12, True)
    for m in ("map", "same_map"):
        out = {}
        for k, (u, _, _) in models[m].items():
            q = torch.linalg.qr(
                torch.stack(list(nuisance[k].values())).T, mode="reduced"
            ).Q
            out[k] = config(F.normalize(u - 0.7 * ((u @ q) @ q.T), dim=-1))
        models[m + "_protected"] = out
    sam = {}
    tops = {}
    for w in NEG:
        for i, scene in enumerate(SCENES):

            def collect(k, x, j):
                for m, v in models.items():
                    z = feature_score(x, v[k][0])
                    tag = m, k
                    sam.setdefault(tag, []).append(z[:: max(1, len(z) // 96)][:96])
                    tops.setdefault(tag, []).append(
                        z.topk(max(1, len(z) // 20)).values.mean()
                    )

            c.capture = collect
            c.run("a picture of " + w + " " + scene, 62 + i, True)
    stats = {}
    for (m, k), v in sam.items():
        q = torch.quantile(torch.cat(v), torch.tensor([0.90, 0.99], device="cuda"))
        t = torch.stack(tops[m, k])
        stats.setdefault(m, {})[k] = (
            q[0],
            (q[1] - q[0]).clamp_min(0.01),
            t.quantile(0.85),
            t.std().clamp_min(0.02),
        )
    assert all(len(v) == 228 for v in models.values())
    torch.save(dict(models=models, stats=stats, levels=old["levels"]), root / "fit.tmp")
    (root / "fit.tmp").replace(root / "fit.pt")
    (root / "fit.json").write_text(
        json.dumps(
            dict(
                seconds=time.perf_counter() - start,
                pairs=list(zip(pos, neg)),
                nuisance=NEG,
            )
        )
    )


@torch.inference_mode()
def generate(split, methods, worker, workers):
    c = State("schnell")
    c.spatial = BatchSpatial(c)
    f = torch.load(ROOT / "flux/fit.pt", map_location="cuda", weights_only=True)
    c.spatial.levels = f["levels"]
    layer_ids = {n: i for i, n in enumerate(c.names)}
    templates, words, n, seed = split_info(split)
    for m in methods:
        dm, mode = METHODS[base_name(m)]
        if split == "confirm" and m in (
            "base",
            "uniform",
            "map",
            "adaptive",
            "map_adaptive",
        ):
            continue
        c.active = mode != "base"
        c.config = f["models"][dm] if c.active else None
        c.spatial.mode = "off" if mode in ("base", "off") else "adaptive"

        def project(key, x, u, g):
            gate, proj = edit_gate(
                mode,
                x,
                u,
                g.unsqueeze(-1) if g is not None else 1.0,
                f["stats"][dm][key],
                key[0],
                4,
                key[1],
                layer_ids[key[1]],
            )
            return -beta_for(m) * (gate * proj) @ u

        c.refine_project = project
        for k, word in words.items():
            for i in range(worker, len(templates), workers):
                folder = ROOT / "flux" / split / m / k
                folder.mkdir(parents=True, exist_ok=True)
                log = folder / f"{i:02d}.json"
                if log.exists():
                    continue
                with log.with_suffix(".lock").open("w") as lf:
                    try:
                        fcntl.flock(lf, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        continue
                    if log.exists():
                        continue
                    p = templates[i].format(word)
                    c.spatial.prompt(p)
                    emb, pool, _ = c.encode(p)
                    c.step = -1
                    torch.cuda.synchronize()
                    t = time.perf_counter()
                    images = c.pipe(
                        prompt_embeds=emb,
                        pooled_prompt_embeds=pool,
                        max_sequence_length=128,
                        num_inference_steps=4,
                        guidance_scale=0.0,
                        height=512,
                        width=512,
                        num_images_per_prompt=n,
                        generator=torch.Generator(device="cuda").manual_seed(
                            seed if split == "confirm" else seed + i
                        ),
                    ).images
                    torch.cuda.synchronize()
                    dt = time.perf_counter() - t
                    for j, im in enumerate(images):
                        im.save(folder / f"{i:02d}-{j}.png")
                    log.with_suffix(".tmp").write_text(
                        json.dumps(
                            dict(
                                prompt=p,
                                seconds=dt,
                                draws=n,
                                seed=seed if split == "confirm" else seed + i,
                            )
                        )
                    )
                    log.with_suffix(".tmp").replace(log)
        print(m, worker, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action")
    p.add_argument("methods", nargs="*")
    p.add_argument("--worker", type=int, default=0)
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    if a.action == "fit":
        fit()
    else:
        generate(a.action, a.methods, a.worker, a.workers)
