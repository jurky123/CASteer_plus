"""Replay frozen forward passes to measure training maps and gate activity.

Runs from the experimental tree. It never rewrites the fits or archived renders.
"""
import csv
import os
import time
from contextlib import ExitStack
from unittest.mock import patch
from reproduction.flux_ablation import queue
from reproduction.flux_ablation.design import R, K, path, cases, read, save

OUT = R / "final_analysis"


def acquire(stack):
    while True:
        devices, eligible = queue.inventory()
        for index, uuid, util, free in sorted(devices, key=lambda x: (int(x[2]), -int(x[3]))):
            if uuid not in eligible or int(free) < 50 * 1024:
                continue
            device = queue.lock("device_" + uuid)
            if not device:
                continue
            for i in range(3):
                slot = queue.lock("slot_" + str(i))
                if slot:
                    stack.enter_context(device)
                    stack.enter_context(slot)
                    os.environ["CUDA_VISIBLE_DEVICES"] = uuid
                    print("Tracing on device", index, flush=True)
                    return
            device.close()
        time.sleep(12)


def main():
    import torch
    import numpy as np
    from PIL import Image
    from reproduction.flux_ablation.render import Renderer, explicit_target_ids
    from reproduction.flux_ablation.evidence import smooth_cosine_scores
    from reproduction.extensions.sd_first.pilot import positions
    from reproduction.extensions import flux_joint

    renderer = Renderer()
    c, sp = renderer.c, renderer.sp
    c.active = True
    data = torch.load(R / "fit.pt", map_location="cuda", weights_only=True)
    renderer.data = data
    sp.levels = data["levels"]
    original = flux_joint.attend
    logz = []
    maps = {}
    checks = []
    records = []

    def observe(q, k, v):
        out, norm = original(q, k, v)
        logz.append(norm)
        return out, norm

    def project(key, x, u, g):
        joint, text = logz
        logz.clear()
        mass = (text - joint[:, :, -1024:]).exp()
        b = x.reshape(-1, 1024, x.shape[-1])
        proj = (b @ u.T).clamp_min(0)
        if g is None:
            t = smooth_cosine_scores(b, u, 3)
            lo, hi = data["stats"]["map_Q", key][4:6]
            g = ((t-lo)/(hi-lo).clamp_min(.001)).clamp(0, 1)
        gate = g.reshape(proj.shape)
        delta = -2 * (proj * gate) @ u
        # Before casting to BF16, for every token, include each head's own text mass.
        weighted = delta.unflatten(-1, (mass.shape[1], -1)) * mass.transpose(1, 2).unsqueeze(-1)
        norm = weighted.flatten(2).norm(dim=2)
        g = gate.squeeze(-1)
        stats = torch.stack([(g>0).float().mean(1), (norm>0).float().mean(1), g.mean(1),
                             mass.mean((1,2)), norm.sum(1), (norm*(g<.3)).sum(1),
                             (norm*(g>=.8)).sum(1), (g>=.8).float().mean(1)], dim=1)
        trace[key] = stats
        gate_maps.append(g)
        return delta.reshape(x.shape)

    with torch.inference_mode(), patch.object(flux_joint, "attend", observe):
        c.config = data["models"]["map_Q"]
        c.refine_project = project
        for i in range(8):
            for kind, prompt, seed, n in cases("dev", i):
                trace = {}
                gate_maps = []
                sp.ids = explicit_target_ids(c.pipe.tokenizer_2, prompt)
                sp.mode = "adaptive" if sp.ids else "off"
                sp.probe = None
                sp.probe_calls = 0
                c.step = -1
                emb, pool, _ = c.encode(prompt)
                images = c.pipe(prompt_embeds=emb, pooled_prompt_embeds=pool, num_inference_steps=4,
                                guidance_scale=0., height=512, width=512, max_sequence_length=128,
                                num_images_per_prompt=n, generator=torch.Generator(device="cuda").manual_seed(seed)).images
                assert not logz and len(trace)==228 and sp.probe_calls==0
                view = torch.stack(gate_maps).mean(0).cpu().numpy()
                batch = torch.stack(list(trace.values())).cpu().numpy()
                for j, im in enumerate(images):
                    with Image.open(path("dev", "map.hybrid.Q", i, kind)/f"{j}.png") as ref:
                        error = np.abs(np.asarray(im).astype(float)-np.asarray(ref))
                    checks.append(dict(template=i, kind=kind, draw=j, max_error=int(error.max()), mae=float(error.mean())))
                    maps[f"{kind}_{i}_{j}"] = view[j].reshape(32,32)
                    for key, values in zip(trace, batch[:,j], strict=True):
                        records.append([i,kind,j,*key,*values])
            print("dev",i,flush=True)
    with (OUT/"trace.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["template","kind","draw","step","layer","gate_active","edited","mean_gate","mass",
                    "sum_norm","weak_norm","strong_norm","strong_fraction"])
        w.writerows(records)
    save(OUT/"replay.json",checks)
    np.savez_compressed(OUT/"gate_maps.npz",**maps)
    c.refine_project = None
    c.config = None
    class FitMaps:
        shadow = False
        def prompt(self, prompt):
            self.ids = positions(c.pipe.tokenizer_2, prompt, "snoopy")
            self.maps = []
        def __call__(self,key,q,k):
            scores = (q.float() @ k.float().mT * q.shape[-1]**-.5).softmax(-1)
            a = scores[...,self.ids].sum(-1).mean(1)[0]
            self.maps.append(a/a.sum().clamp_min(1e-8))
    c.spatial = FitMaps()
    fit_maps, fit_summary = [], []
    with torch.inference_mode():
        for i,(p,_) in enumerate(read(R/"fit.json")["pairs"]):
            c.run(p,0,True)
            a = torch.stack(c.spatial.maps)
            assert a.shape==(228,1024)
            fit_maps.append(a.mean(0).reshape(32,32).cpu().numpy())
            fit_summary.append(dict(pair=i, top102_mass=a.topk(102,dim=1).values.sum(1).mean().item(),
                                    effective_tokens=(1/a.square().sum(1)).mean().item()))
    save(OUT/"fit_concentration.json",fit_summary)
    np.save(OUT/"fit_maps.npy",np.stack(fit_maps))
    print("50 estimation maps",flush=True)


if __name__ == "__main__":
    with ExitStack() as locks:
        acquire(locks)
        main()
