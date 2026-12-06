import os

"""Explicitly test the contribution of prompt evidence and protected-token attention."""

import argparse, json, time
import torch
from core.utils import init_pipeline_for_image_model
from reproduction.refine.fit import ROOT
from reproduction.refine.trial import split_info
from reproduction.refine.intent import Intent, ANCHORS, NEG
from reproduction.extensions.sd_first.pilot import Controls, positions
from reproduction.scale.generate import BatchSpatial
from reproduction.acceptance.mmdit import State

METHODS = ["intent", "intent_local", "intent_local_neutral"]


class SDControl(Controls):
    def out_hook(self, name):
        def hook(m, inputs, kw, out):
            b = out.shape[0] // 2
            x = out[b:]
            k = (self.step, name)
            ctx = kw["encoder_hidden_states"][b:]
            q = m.head_to_batch_dim(m.to_q(inputs[0][b:])).float()

            def amap(context, ids):
                if m.norm_cross:
                    context = m.norm_encoder_hidden_states(context)
                key = m.head_to_batch_dim(m.to_k(context)).float()
                return (
                    (q @ key.mT * m.scale)
                    .softmax(-1)[..., ids]
                    .sum(-1)
                    .reshape(b, m.heads, x.shape[1])
                    .mean(1)
                )

            a = amap(
                ctx if self.probe is None else self.probe.expand(b, -1, -1), self.ids
            )
            keep = amap(ctx, self.keep_ids) if self.keep_ids and self.local else 0.0
            if getattr(self, "native_capture", False):
                self.record_attention(a, keep)
                return
            gate = (
                self.make_gate(a, keep, self.levels[k], self.intent)
                if hasattr(self, "make_gate")
                else gate_for(a, keep, self.levels[k], self.intent)
            )
            u = self.config[k][0]
            if getattr(self,"adjusted",None):gate=self.adjusted(k,x,u,gate)
            d = (x.float() @ u.T).clamp_min(0)
            y = out.clone()
            y[b:] = (x.float() - self.beta * (d * gate[..., None]) @ u).to(x.dtype)
            return y

        return hook


def gate_for(a, keep, levels, e):
    lo, scale = levels
    g = ((a - lo) / scale).clamp(0, 1)
    target, retain = e["target"], e["retain"]
    floor = 0.55 * target * (1 - retain)
    protect = 1 - 0.85 * (keep / (a + keep + 1e-8)) ** 2
    return (0.08 + 1.22 * target) * (floor + (1 - floor) * g) * protect


class FluxSpatial(BatchSpatial):
    def __call__(self, key, q, k):
        if self.shadow:
            self.keys[key] = k.contiguous()
            return
        src = self.keys.pop(key) if self.probe is not None else k

        def att(context, ids):
            return (
                (q.float() @ context.float().mT * q.shape[-1] ** -0.5)
                .softmax(-1)[..., ids]
                .sum(-1)
                .mean(1)
            )

        a = att(src, self.ids)
        keep = att(k, self.keep_ids) if self.keep_ids and self.local else 0.0
        if getattr(self, "native_capture", False):
            self.record_attention(a, keep)
            return
        return (
            self.make_gate(a, keep, self.levels[key], self.intent)
            if hasattr(self, "make_gate")
            else gate_for(a, keep, self.levels[key], self.intent)
        )


@torch.inference_mode()
def main(model, split, methods, worker, workers):
    import fcntl

    root = (ROOT if model == "sd" else ROOT / "flux") / split
    tmpl, words, batch, seed = split_info(split)
    if os.environ.get("REFINE_ONLY_KIND"):
        k = os.environ["REFINE_ONLY_KIND"]
        words = {k: words[k]}
    intent = Intent()
    (ROOT / "intent_fit.json").write_text(
        json.dumps(dict(anchors=ANCHORS, negatives=NEG, bounds=intent.bounds), indent=2)
    )
    f = torch.load(
        ROOT / ("sd_fit.pt" if model == "sd" else "flux/fit.pt"),
        map_location="cuda",
        weights_only=True,
    )
    if model == "sd":
        pipe = init_pipeline_for_image_model("sd14")
        pipe.set_progress_bar_config(disable=True)
        st = ctrl = SDControl(pipe)
        tok = pipe.tokenizer
    else:
        st = State("schnell")
        pipe = st.pipe
        st.active = True
        ctrl = st.spatial = FluxSpatial(st)
        ctrl.mode = "adaptive"
        tok = pipe.tokenizer_2
    st.config = f["models"]["map"]
    ctrl.levels = f["levels"]
    for method in methods:
        ctrl.local = method.startswith("intent_local")
        beta = float(method.split("@")[1]) if "@" in method else 2.0
        if model == "sd":
            ctrl.beta = beta
        else:
            st.refine_project = lambda k, x, u, g: (
                -beta * ((x @ u.T).clamp_min(0) * g.unsqueeze(-1)) @ u
            )
        for kind, w in words.items():
            for i in range(worker, len(tmpl), workers):
                folder = root / method / kind
                folder.mkdir(parents=True, exist_ok=True)
                log = folder / f"{i:02d}.json"
                with log.with_suffix(".lock").open("w") as lock:
                    try:
                        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        continue
                    if log.exists():
                        continue
                    p = tmpl[i].format(w)
                    e = intent(p)
                    if "neutral" in method:
                        e = {"target": 0.75, "retain": 0.5}  # no semantic adaptation
                    ctrl.intent = e
                    ctrl.keep_ids = positions(tok, p, "mickey")
                    st.step = -1
                    kwargs = dict(
                        generator=torch.Generator(device="cuda").manual_seed(
                            seed if split == "confirm" else seed + i
                        ),
                        num_images_per_prompt=batch,
                    )
                    torch.cuda.synchronize()
                    t = time.perf_counter()
                    if model == "sd":
                        ctrl.prompt(p, probe=True)
                        imgs = pipe(p, num_inference_steps=50, **kwargs).images
                    else:
                        ctrl.prompt(p)
                        emb, pool, _ = st.encode(p)
                        imgs = pipe(
                            prompt_embeds=emb,
                            pooled_prompt_embeds=pool,
                            num_inference_steps=4,
                            height=512,
                            width=512,
                            max_sequence_length=128,
                            guidance_scale=0.0,
                            **kwargs,
                        ).images
                    torch.cuda.synchronize()
                    dt = time.perf_counter() - t
                    for j, im in enumerate(imgs):
                        im.save(folder / f"{i:02d}-{j}.png")
                    log.with_suffix(".tmp").write_text(
                        json.dumps(dict(prompt=p, evidence=e, seconds=dt, draws=batch))
                    )
                    log.with_suffix(".tmp").replace(log)
        print(model, split, method, worker, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("split")
    p.add_argument("methods", nargs="+")
    p.add_argument("--worker", type=int, default=0)
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    main(a.model, a.split, a.methods, a.worker, a.workers)
