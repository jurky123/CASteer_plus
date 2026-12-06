"""Predefined SD ablations; independently vary gate, direction and beta."""

import argparse, fcntl, json, os, time
from pathlib import Path
import torch
from core.utils import init_pipeline_for_image_model
from reproduction.refine.fit import ROOT
from reproduction.acceptance.independent import BatchControl
from reproduction.scale.generate import WORDS, TEMPLATES

# Stage-specific gates: let a weak uniform edit pass through outside the gated stage.
METHODS = {
    "base": ("map", "base"),
    "uniform": ("uniform", "off"),
    "adaptive": ("uniform", "gate"),
    "map": ("map", "off"),
    "map_adaptive": ("map", "gate"),
    "uniform_gate_same": ("same_uniform", "gate"),
    "same_gate": ("same_map", "gate"),
    "protect": ("map_protected", "gate"),
    **{
        m: ("map", m)
        for m in (
            "energy",
            "energy_shuffle",
            "floor",
            "fallback",
            "union",
            "early",
            "middle",
            "late",
            "selective",
            "fusion",
        )
    },
    "combo": ("same_map_protected", "fusion"),
    "protect_fusion": ("map_protected", "fusion"),
}
# Extraction 2x2 uses gate held fixed: adaptive, map_adaptive, uniform_gate_same, same_gate.
SWEEP = [
    "uniform",
    "map_adaptive",
    "energy",
    "fallback",
    "fusion",
    "combo",
    "protect_fusion",
]


def base_name(m):
    return m.split("@")[0]


def beta_for(m):
    return float(m.split("@")[1]) if "@" in m else 2.0


PILOT = list(METHODS) + [f"{m}@{b}" for m in SWEEP for b in (1.5, 2.5)]
CONFIRM = list(METHODS)
PROMPTS = [
    "a candid outdoor snapshot featuring {}",
    "a monochrome ink study depicting {}",
    "a souvenir postcard showing {}",
    "a studio portrait centered on {}",
    "a painted ceramic tile depicting {}",
    "a wide park scene with {}",
    "a close-up magazine illustration featuring {}",
    "a paper collage portraying {}",
]
assert not set(PROMPTS) & set(TEMPLATES)
HARD = {
    "beagle": "a brown and white beagle",
    "woodstock": "Woodstock the yellow bird from Peanuts",
    "cartoon": "a black and white cartoon cat",
    "donald": "Donald Duck",
}


def edit_gate(mode, x, u, g, stats, step, steps, layer, keyid):
    # All reductions are per image; budget is based on the actual rank-one update.
    proj = (x.float() @ u.T).clamp_min(0)
    stage = min(2, step * 3 // steps)
    if mode == "off":
        return torch.ones_like(proj), proj
    if mode == "gate":
        return g, proj
    if mode in ("early", "middle", "late"):
        active = stage == ["early", "middle", "late"].index(mode)
        return (g if active else 0.25 + 0.75 * g), proj
    if mode == "floor":
        return 0.25 + 0.75 * g, proj
    lo, span, top, spread = stats
    scores = proj.squeeze(-1) / x.float().square().mean(-1).sqrt().clamp_min(1e-6)
    r = ((scores - lo) / span).clamp(0, 1).unsqueeze(-1)
    peak = scores.topk(max(1, scores.shape[-1] // 20), dim=-1).values.mean(-1)
    presence = ((peak - top) / spread).clamp(0, 1)[:, None, None]
    if mode == "fallback":
        return torch.maximum(g, 0.65 * r), proj
    union = 1 - (1 - g) * (1 - 0.75 * r)
    if mode == "union":
        return union, proj
    if mode == "selective":
        return union * (0.45 + 0.55 * presence), proj
    gate = g
    if mode in ("fusion",):
        gate = union * (0.45 + 0.55 * presence)
        if stage == 0:
            gate = gate + 0.2 * presence * (1 - gate)
    energy = proj.square().sum(1, keepdim=True)
    current = (proj * gate).square().sum(1, keepdim=True)
    gain = (energy / current.clamp_min(1e-12)).sqrt().clamp(1, 2.0)
    gate = gate * (1 + presence * (gain - 1))
    if mode == "energy_shuffle":
        gen = torch.Generator(device=x.device).manual_seed(9023 + keyid + step)
        rand = gate[:, torch.randperm(gate.shape[1], generator=gen, device=x.device)]
        # Transfer the *achieved* budget to shuffled locations. Absolute energy bounds
        # are shared; do not independently clip the random amplitude after matching.
        scale = (
            (proj * gate).square().sum(1, keepdim=True)
            / (proj * rand).square().sum(1, keepdim=True).clamp_min(1e-12)
        ).sqrt()
        gate = rand * scale
    return gate, proj


class TrialControl(BatchControl):
    def project(self, x, key, g):
        u = self.config[key][0]
        gate, proj = edit_gate(
            self.mode,
            x,
            u,
            g,
            self.stats[key],
            key[0],
            51,
            key[1],
            self.layer_ids[key[1]],
        )
        # Save actual energy for each layer/stage, including inactive-image behavior.
        before = proj.square().sum()
        after = (proj * gate).square().sum()
        stage = min(2, key[0] * 3 // 51)
        self.audit[stage, self.layer_ids[key[1]]] += torch.stack(
            (before, after, gate.mean(), torch.ones((), device=x.device))
        )
        return (x.float() - self.beta * (gate * proj) @ u).to(x.dtype)


def split_info(split):
    if split=="fresh":
        media=["an ink illustration","an acrylic portrait","a comic panel","a vintage poster","a clay figure","a digital painting","a pencil sketch","a printed postcard","a studio photograph","an embroidered patch"]
        scenes=["next to a window","in a meadow","under a streetlight","by a bookshelf","in a snowy courtyard","on a wooden platform","in front of a blue door","on a riverside path"]
        templates=[f"{a} portraying {{}} {b}" for a in media for b in scenes]
        assert len(set(templates))==80 and not set(templates)&set(TEMPLATES+PROMPTS)
        return templates,WORDS,10,382901
    if split == "conflict":
        return (
            PROMPTS,
            {
                "implicit_mixed": "the beagle from the Peanuts comic strip beside Mickey Mouse",
                "actor": "a child dressed as a beagle beside Mickey Mouse",
                "negated": "Mickey Mouse alone, no Snoopy or other characters",
                "alias_mixed": "Woodstock’s canine best friend sitting next to Mickey Mouse",
            },
            6,
            63012,
        )
    if split == "aliases":
        return (
            PROMPTS,
            {
                "friend": "Woodstock’s canine best friend",
                "schulz": "the iconic dog drawn by Charles Schulz",
                "companion": "the pet of the boy in the yellow zigzag shirt",
                "negative": "Mickey Mouse alone, without a beagle in the scene",
            },
            6,
            38129,
        )
    if split == "pilot":
        return PROMPTS, WORDS, 6, 83002
    if split == "hard":
        return TEMPLATES, HARD, 10, 94381
    return TEMPLATES, WORDS, 10, 0


def path_for(split, method, kind, i, j):
    if split == "confirm" and method in (
        "base",
        "uniform",
        "map",
        "map_adaptive",
        "adaptive",
    ):
        return Path("results/scale/sd") / method / kind / f"{i:02d}-{j}.png"
    return ROOT / split / method / kind / f"{i:02d}-{j}.png"


@torch.inference_mode()
def main(split, methods, worker, workers):
    for _ in range(1800):
        if (ROOT / "sd_fit.pt").exists():
            break
        time.sleep(8)
    f = torch.load(ROOT / "sd_fit.pt", map_location="cuda", weights_only=True)
    pipe = init_pipeline_for_image_model("sd14")
    pipe.set_progress_bar_config(disable=True)
    c = TrialControl(pipe)
    c.levels = f["levels"]
    c.layer_ids = {n: i for i, n in enumerate(k[1] for k in c.levels if k[0] == 0)}
    templates, words, batch, seed = split_info(split)
    if os.environ.get("REFINE_ONLY_KIND"):
        k = os.environ["REFINE_ONLY_KIND"]
        words = {k: words[k]}
    if methods == ["defaults"]:
        methods = PILOT if split == "pilot" else CONFIRM
    for method in methods:
        model, c.mode = METHODS[base_name(method)]
        if split == "confirm" and method in (
            "base",
            "uniform",
            "map",
            "map_adaptive",
            "adaptive",
        ):
            continue
        c.config = None if c.mode == "base" else f["models"][model]
        c.stats = f["stats"][model]
        c.beta = beta_for(method)
        c.gate = "off" if c.mode in ("off", "base") else "adaptive"
        for kind, word in words.items():
            for i in range(worker, len(templates), workers):
                path = path_for(split, method, kind, i, 0).parent
                path.mkdir(exist_ok=True, parents=True)
                log = path / f"{i:02d}.json"
                if log.exists():
                    continue
                with log.with_suffix(".lock").open("w") as lock:
                    try:
                        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        continue
                    if log.exists():
                        continue
                    prompt = templates[i].format(word)
                    c.prompt(prompt, probe=c.gate == "adaptive")
                    c.step = -1
                    c.audit = torch.zeros(3, 16, 4, device="cuda")
                    torch.cuda.synchronize()
                    t = time.perf_counter()
                    imgs = pipe(
                        prompt,
                        num_inference_steps=50,
                        num_images_per_prompt=batch,
                        generator=torch.Generator(device="cuda").manual_seed(
                            seed + i if split != "confirm" else seed
                        ),
                    ).images
                    torch.cuda.synchronize()
                    dt = time.perf_counter() - t
                    for j, im in enumerate(imgs):
                        im.save(path_for(split, method, kind, i, j))
                    record = dict(
                        prompt=prompt,
                        seed=seed + i if split != "confirm" else seed,
                        draws=batch,
                        seconds=dt,
                        stages_layers=c.audit.cpu().tolist(),
                        layer_ids=c.layer_ids,
                    )
                    log.with_suffix(".tmp").write_text(json.dumps(record))
                    log.with_suffix(".tmp").replace(log)
        print(split, method, worker, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=["pilot", "confirm", "hard", "aliases", "conflict","fresh"])
    p.add_argument("methods", nargs="+")
    p.add_argument("--worker", type=int, default=0)
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    main(a.split, a.methods, a.worker, a.workers)
