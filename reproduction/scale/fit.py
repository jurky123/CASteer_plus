import argparse
import json
import time
from pathlib import Path

import torch
from core.construct_prompts import get_prompts_concrete
from core.utils import init_pipeline_for_image_model
from reproduction.acceptance.mmdit import State
from reproduction.extensions.sd_first.pilot import Controls
from reproduction.extensions.sd_pilot import direction, unit_config

ROOT = Path("results/scale")


@torch.inference_mode()
def fit(model):
    root = ROOT / model
    root.mkdir(parents=True, exist_ok=True)
    if (root / "fit.pt").exists():
        return
    start = time.perf_counter()
    is_sd = model == "sd"
    if is_sd:
        pipe = init_pipeline_for_image_model("sd14")
        pipe.set_progress_bar_config(disable=True)
        ctrl = Controls(pipe)
    else:
        ctrl = State("schnell")
        ctrl.active = True
        spatial = ctrl.spatial

        class Map:
            def __init__(self):
                self.shadow = False
                self.mode = "collect"

            def prompt(self, prompt):
                spatial.mode = self.mode
                spatial.prompt(prompt)

            def __call__(self, key, q, k):
                if spatial.shadow:
                    spatial.keys[key] = k.contiguous()
                    self.shadow = True
                    return
                self.shadow = False
                if spatial.probe is not None:
                    k = spatial.keys.pop(key)
                self.a = (
                    (q.float() @ k.float().mT * q.shape[-1] ** -0.5)
                    .softmax(-1)[..., spatial.ids]
                    .sum(-1)
                    .mean(1)[0]
                )

        wrap = Map()
        ctrl.spatial = wrap
    p, n = get_prompts_concrete(50, concept_pos="snoopy")
    uniform, weighted, joints, negvals, levels = {}, {}, {}, {}, {}
    for pos, neg in zip(p, n):
        cache = {}
        for branch, prompt in enumerate([neg, pos]):

            def capture(key, x, a, j=None):
                arr = levels.setdefault(key, [[], []])
                arr[branch].append(a[:: max(1, len(a) // 128)][:128].clone())
                if not branch:
                    cache[key] = x.half() if is_sd else x.bfloat16()
                    if is_sd:
                        negvals.setdefault(key, []).append(
                            x[:: max(1, len(x) // 64)][:64].half().cpu()
                        )
                else:
                    diff = x - cache.pop(key).float()
                    uniform.setdefault(key, []).append(diff.mean(0))
                    weighted.setdefault(key, []).append(
                        (a / a.sum().clamp_min(1e-8)) @ diff
                    )
                if j is not None:
                    joints[key] = joints.get(key, 0) + (1 if branch else -1) * j.mean(0)

            if is_sd:
                ctrl.prompt(prompt, probe=True)
                ctrl.capture = capture
                ctrl.step = -1
                pipe(
                    prompt,
                    num_inference_steps=50,
                    generator=torch.Generator(device="cuda").manual_seed(0),
                    output_type="latent",
                )
            else:
                ctrl.capture = lambda key, x, j: capture(key, x, wrap.a, j)
                ctrl.run(prompt, 0, True)
        assert not cache
    models = {"uniform": {}, "map": {}}
    thresholds = {}
    for k in uniform:
        d = torch.stack(weighted[k])
        models["uniform"][k] = unit_config(direction(torch.stack(uniform[k])))
        models["map"][k] = unit_config(direction(d))
        if is_sd:
            _, s, v = torch.linalg.svd(d, full_matrices=False)
            u = v[:3] * torch.where(v[:3] @ d.mean(0) < 0, -1.0, 1.0)[:, None]
            z = torch.cat(negvals.pop(k)).to(u)
            z = z @ u.T
            models.setdefault("cal", {})[k] = (
                u,
                s[:3] / s[0].clamp_min(1e-8),
                (z.mean(0) + z.std(0)).clamp_min(0),
            )
        else:
            models.setdefault("whole", {})[k] = unit_config(direction(joints[k][None]))
        a, b = map(torch.cat, levels[k])
        lo = a.quantile(0.8)
        thresholds[k] = (lo, (b.quantile(0.95) - lo).clamp_min(a.std().clamp_min(1e-6)))
    assert len(uniform) == (816 if is_sd else 228)
    torch.cuda.synchronize()
    (root / "fit.json").write_text(
        json.dumps(
            dict(
                model=model,
                pairs=list(zip(p, n)),
                seed=0,
                steps=50 if is_sd else 4,
                seconds=time.perf_counter() - start,
                directions=len(uniform),
            ),
            indent=2,
        )
    )
    torch.save(dict(models=models, levels=thresholds), root / "fit.tmp")
    (root / "fit.tmp").replace(root / "fit.pt")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("model", choices=["sd", "flux"])
    fit(ap.parse_args().model)
