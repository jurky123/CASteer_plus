"""Counterfactual extraction, nuisance-direction subtraction and negative calibration."""

import json, time
from pathlib import Path
import torch
import torch.nn.functional as F
from reproduction.scale.fit import ROOT as PREVIOUS
from reproduction.extensions.sd_first.pilot import Controls
from core.construct_prompts import get_prompts_concrete
from core.utils import init_pipeline_for_image_model

ROOT = Path("results/refine")
NEG = [
    "mickey mouse",
    "an ordinary beagle",
    "a black and white cartoon dog",
    "a mouse mascot",
]
SCENES = [
    "in a garden",
    "on a beach",
    "in a library",
    "on a city street",
    "on a stage",
    "in a forest",
]


def feature_score(x, u):
    return (x.float() @ u.T).squeeze(-1) / x.float().square().mean(-1).sqrt().clamp_min(
        1e-6
    )


def config(u):
    return u, torch.ones_like(u[:, 0]), torch.zeros_like(u[:, 0])


@torch.inference_mode()
def main():
    start = time.perf_counter()
    pipe = init_pipeline_for_image_model("sd14")
    pipe.set_progress_bar_config(disable=True)
    c = Controls(pipe)
    old = torch.load(PREVIOUS / "sd/fit.pt", weights_only=True, map_location="cuda")
    models = {m: old["models"][m] for m in ("uniform", "map")}
    pos, neg = get_prompts_concrete(50, concept_pos="snoopy")

    def run(prompt, seed):
        c.step = -1
        pipe(
            prompt,
            num_inference_steps=50,
            generator=torch.Generator(device="cuda").manual_seed(seed),
            output_type="latent",
        )

    sums = {m: {} for m in ("same_uniform", "same_map")}
    shadow = False
    ctx = None
    cache = {}

    def counterfactual(module, args, kwargs):
        nonlocal shadow
        shadow = True
        try:
            module.forward(*args, **{**kwargs, "encoder_hidden_states": ctx})
        finally:
            shadow = False

    def capture(key, x, a):
        if shadow:
            cache[key] = x.half()
        else:
            diff = x - cache.pop(key).float()
            for m, v in [
                ("same_uniform", diff.mean(0)),
                ("same_map", (a / a.sum().clamp_min(1e-8)) @ diff),
            ]:
                sums[m][key] = sums[m].get(key, 0) + v

    handle = pipe.unet.register_forward_pre_hook(counterfactual, with_kwargs=True)
    c.capture = capture
    for p, n in zip(pos, neg):
        pp, np = pipe.encode_prompt(n, "cuda", 1, True)[:2]
        ctx = torch.cat([np, pp])
        c.prompt(p)
        run(p, 0)
        assert not cache
    handle.remove()
    for m, values in sums.items():
        models[m] = {k: config(F.normalize(v[None], dim=-1)) for k, v in values.items()}
    # Four nuisance vectors for each layer/step. Use identical seeds and paired scene text.
    nuisance = {}
    for j, word in enumerate(NEG):
        for scene in SCENES:
            for sign, prompt in [
                (-1, "a picture " + scene),
                (1, "a picture of " + word + " " + scene),
            ]:
                c.prompt(prompt)

                def collect(key, x, a):
                    nu = nuisance.setdefault(key, {})
                    nu[j] = nu.get(j, 0) + sign * x.mean(0)

                c.capture = collect
                run(prompt, 12)
    # Remove 70% of the component in the nuisance span; retain a residual for shared dog features.
    for m in ("map", "same_map"):
        result = {}
        for k, (u, _, _) in models[m].items():
            v = torch.stack(list(nuisance[k].values()))
            q = torch.linalg.qr(v.T, mode="reduced").Q
            result[k] = config(F.normalize(u - 0.7 * ((u @ q) @ q.T), dim=-1))
        models[m + "_protected"] = result
    samples = {}
    tops = {}
    for word in NEG:
        for i, scene in enumerate(SCENES):
            c.prompt("a picture of " + word + " " + scene)

            def calib(key, x, a):
                for m, v in models.items():
                    score = feature_score(x, v[key][0])
                    tag = m, key
                    samples.setdefault(tag, []).append(
                        score[:: max(1, len(score) // 96)][:96].clone()
                    )
                    tops.setdefault(tag, []).append(
                        score.topk(max(1, len(score) // 20)).values.mean()
                    )

            c.capture = calib
            run("a picture of " + word + " " + scene, 62 + i)
    stats = {}
    for (m, k), z in samples.items():
        q = torch.quantile(torch.cat(z), torch.tensor([0.90, 0.99], device="cuda"))
        t = torch.stack(tops[m, k])
        stats.setdefault(m, {})[k] = (
            q[0],
            (q[1] - q[0]).clamp_min(0.01),
            t.quantile(0.85),
            t.std().clamp_min(0.02),
        )
    assert all(len(x) == 816 for x in models.values())
    torch.save(
        dict(models=models, stats=stats, levels=old["levels"]), ROOT / "sd_fit.tmp"
    )
    (ROOT / "sd_fit.tmp").replace(ROOT / "sd_fit.pt")
    (ROOT / "fit.json").write_text(
        json.dumps(
            dict(
                pairs=list(zip(pos, neg)),
                negatives=NEG,
                contexts=SCENES,
                methods=list(models),
                seconds=time.perf_counter() - start,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
