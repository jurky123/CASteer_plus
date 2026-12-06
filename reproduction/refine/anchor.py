"""Preserve an attended region of a native reference trajectory for co-occurring concepts."""

import argparse, json, os, time, fcntl
from pathlib import Path
import torch
import torch.nn.functional as F
from core.utils import init_pipeline_for_image_model
from reproduction.refine.trial import ROOT, split_info, edit_gate
from reproduction.refine.intent import Intent
from reproduction.refine.semantic import SDControl, FluxSpatial
from reproduction.extensions.sd_first.pilot import positions
from reproduction.acceptance.mmdit import State

METHODS = ["guard", "anchor_light", "anchor"]


def balanced(a, keep, levels, e):
    t, r = e["target"], e["retain"]
    uncertain = (1 - t) * (1 - r)
    lo, scale = levels
    g = ((a - lo) / scale).clamp(0, 1)
    # Unknown requests retain activation-based editing; a high retain score alone reduces it.
    intensity = 0.055 + 1.30 * t + 1.03 * uncertain
    floor = (0.50 * t + 0.35 * uncertain) * (1 - r) + 0.12 * t * r
    ratio = keep / (a + keep + 1e-8)
    return (
        intensity
        * (floor + (1 - floor) * g)
        * (1 - 0.78 * ratio.square() if torch.is_tensor(ratio) else 1.0)
    )


class Tape:
    def __init__(self, model, weight):
        self.size = 64 if model == "sd" else 32
        self.masks = []
        self.states = []
        self.maps = []
        self.model = model
        self.weight = weight

    def collect(self, a, k):
        side = round(a.shape[-1] ** 0.5)
        if side not in (16, 32):
            return
        # Same native latent for both named attention maps; only confident keep pixels are anchored.
        ratio = k / (a + k + 1e-8)
        reliability = (
            k / k.quantile(0.75, dim=-1, keepdim=True).clamp_min(1e-7)
        ).clamp(0, 1)
        conf = ((ratio - 0.48) / 0.32).clamp(0, 1) * reliability
        self.maps.append(
            F.interpolate(
                conf.reshape(-1, 1, side, side),
                size=(self.size, self.size),
                mode="bilinear",
                align_corners=False,
            )
        )

    def save(self, pipe, i, t, kw):
        assert self.maps
        mask = torch.stack(self.maps).mean(0)
        self.maps.clear()
        self.masks.append(
            mask if self.model == "sd" else mask.flatten(2).transpose(1, 2)
        )
        self.states.append(kw["latents"].clone())
        return kw

    def mix(self, pipe, i, t, kw):
        z = kw["latents"]
        weight = self.weight * self.masks[i]
        assert z.shape == self.states[i].shape
        kw["latents"] = torch.lerp(z.float(), self.states[i].float(), weight).to(
            z.dtype
        )
        return kw


@torch.inference_mode()
def main(model, split, methods, worker, workers):
    root = (ROOT if model == "sd" else ROOT / "flux") / split
    tmpl, words, batch, seed = split_info(split)
    if os.environ.get("REFINE_ONLY_KIND"):
        k = os.environ["REFINE_ONLY_KIND"]
        words = {k: words[k]}
    enc = None if all(m.startswith("fusion_anchor") for m in methods) else Intent()
    f = torch.load(
        ROOT / ("sd_fit.pt" if model == "sd" else "flux/fit.pt"),
        map_location="cuda",
        weights_only=True,
    )
    if model == "sd":
        pipe = init_pipeline_for_image_model("sd14")
        pipe.set_progress_bar_config(disable=True)
        st = c = SDControl(pipe)
        tok = pipe.tokenizer
        c.beta = 2.0
    else:
        st = State("schnell")
        pipe = st.pipe
        st.active = True
        c = st.spatial = FluxSpatial(st)
        c.mode = "adaptive"
        tok = pipe.tokenizer_2
    c.local = True
    c.levels = f["levels"]
    c.make_gate = balanced
    config = f["models"]["map"]
    for m in methods:
        name, _, strength = m.partition("@")
        beta = float(strength) if strength else 2.0
        repair = name.startswith("fusion_anchor")
        if repair:
            c.make_gate=lambda a,keep,level,e:((a-level[0])/level[1]).clamp(0,1)
        else:c.make_gate=balanced
        layer_ids={k[1]:i for i,k in enumerate(q for q in c.levels if q[0]==0)}
        def adjusted(key,x,u,g):
            return edit_gate("fusion",x,u,g[...,None],f["stats"]["map"][key],key[0],51 if model=="sd" else 4,key[1],layer_ids[key[1]])[0].squeeze(-1)
        c.adjusted = adjusted if repair else None
        if model == "sd":
            c.beta = beta
        else:
            st.refine_project = lambda key, x, u, g: (
                -beta * ((x @ u.T).clamp_min(0) * (adjusted(key,x,u,g) if repair else g).unsqueeze(-1)) @ u
            )
        for kind, word in words.items():
            for i in range(worker, len(tmpl), workers):
                folder = root / m / kind
                folder.mkdir(parents=True, exist_ok=True)
                log = folder / f"{i:02d}.json"
                with log.with_suffix(".lock").open("w") as lock:
                    try:
                        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        continue
                    if log.exists():
                        continue
                    p = tmpl[i].format(word)
                    c.intent = {} if repair else enc(p)
                    c.keep_ids = positions(tok, p, "mickey")
                    use_anchor = bool(
                        c.keep_ids and name != "guard" and (repair or c.intent["target"] > 0.15)
                    )
                    ref = root / ("guard" + ("@" + strength if strength else "")) / kind
                    if repair:ref=root/"fusion"/kind
                    if not use_anchor and name != "guard" and (ref / log.name).exists():
                        for j in range(batch):
                            filename = f"{i:02d}-{j}.png"
                            if not (folder / filename).exists():
                                os.link(ref / filename, folder / filename)
                        orig = json.loads((ref / log.name).read_text())
                        orig["reused_equivalent"] = "fusion" if repair else "guard"
                        log.with_suffix(".tmp").write_text(json.dumps(orig))
                        log.with_suffix(".tmp").replace(log)
                        continue
                    tape = Tape(model, {"anchor_light":.28,"fusion_anchor_light":.28,"fusion_anchor":.8,"fusion_anchor_strong":1.0}.get(name,.80))

                    def run(native):
                        st.step = -1
                        c.native_capture = native
                        st.config = None if native else config
                        kw = dict(
                            num_images_per_prompt=batch,
                            generator=torch.Generator(device="cuda").manual_seed(
                                seed if split == "confirm" else seed + i
                            ),
                        )
                        if use_anchor:
                            kw["callback_on_step_end"] = (
                                tape.save if native else tape.mix
                            )
                        if native:
                            kw["output_type"] = "latent"
                        if model == "sd":
                            c.prompt(p, probe=True)
                            return pipe(p, num_inference_steps=50, **kw).images
                        c.prompt(p)
                        emb, pool, _ = st.encode(p)
                        return pipe(
                            prompt_embeds=emb,
                            pooled_prompt_embeds=pool,
                            num_inference_steps=4,
                            height=512,
                            width=512,
                            max_sequence_length=128,
                            guidance_scale=0.0,
                            **kw,
                        ).images

                    torch.cuda.synchronize()
                    t = time.perf_counter()
                    if use_anchor:
                        c.record_attention = tape.collect
                        run(True)
                    ims = run(False)
                    torch.cuda.synchronize()
                    dt = time.perf_counter() - t
                    for j, im in enumerate(ims):
                        im.save(folder / f"{i:02d}-{j}.png")
                    log.with_suffix(".tmp").write_text(
                        json.dumps(
                            dict(
                                prompt=p,
                                evidence=c.intent,
                                anchored=use_anchor,
                                seconds=dt,
                                draws=batch,
                            )
                        )
                    )
                    log.with_suffix(".tmp").replace(log)
        print(model, split, m, worker, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("split")
    p.add_argument("methods", nargs="+")
    p.add_argument("--worker", type=int, default=0)
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    main(a.model, a.split, a.methods, a.worker, a.workers)
