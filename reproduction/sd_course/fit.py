"""Refit SD token-weighted differences, save all raw pairs and soft Q weights."""

import time

import clip
import torch
import torch.nn.functional as F

from core.construct_prompts import get_prompts_concrete
from core.utils import init_pipeline_for_image_model
from reproduction.extensions.sd_first.pilot import Controls
from reproduction.flux_ablation.quality import quality_weights

from .design import FIT, R, save


def atomic_pt(dst, data):
    temp = dst.with_suffix(".part")
    torch.save(data, temp)
    temp.replace(dst)


@torch.inference_mode()
def main():
    t = time.perf_counter()
    pipe = init_pipeline_for_image_model("sd14")
    assert pipe.scheduler.__class__.__name__ == "PNDMScheduler"
    pipe.set_progress_bar_config(disable=True)
    c = Controls(pipe)
    clf, pre = clip.load("ViT-B/32", device="cuda")
    desc = ["Snoopy", "Mickey Mouse", "an ordinary beagle", "a dog", "a landscape"]
    texts = F.normalize(clf.encode_text(clip.tokenize(desc).cuda()).float(), dim=-1)

    def render(prompt):
        c.step = -1
        c.prompt(prompt, probe=True)
        im = pipe(
            prompt,
            num_inference_steps=50,
            generator=torch.Generator(device="cuda").manual_seed(0),
        ).images[0]
        assert c.step == 50
        score = (
            F.normalize(clf.encode_image(pre(im)[None].cuda()).float(), dim=-1)
            @ texts.T
        )[0]
        return im, score.cpu()

    out = R / "pairs"
    out.mkdir(exist_ok=True)
    pairs = list(zip(*get_prompts_concrete(50, concept_pos="snoopy")))
    assert len(pairs) == 50
    raw = []
    for i, (positive, negative) in enumerate(pairs):
        dst = out / f"{i:02}.pt"
        if dst.exists():
            item = torch.load(dst, map_location="cpu", weights_only=True)
            assert item["prompts"] == [positive, negative]
        else:
            neg = {}
            vec = {}
            focus = []
            maps = []

            def collect_neg(key, x, a, neg=neg):
                neg[key] = x.half()

            c.capture = collect_neg
            ni, ns = render(negative)

            def collect_pos(key, x, a, neg=neg, vec=vec, focus=focus, maps=maps):
                w = a / a.sum().clamp_min(1e-8)
                d = x - neg.pop(key).float()
                vec[key] = torch.stack([d.mean(0), w @ d])
                focus.append(
                    torch.stack(
                        (
                            w.topk(max(1, len(w) // 10)).values.sum(),
                            1 / w.square().sum() / len(w),
                        )
                    )
                )
                side = int(len(w) ** 0.5)
                maps.append(
                    F.interpolate(
                        (w * len(w)).view(1, 1, side, side),
                        size=(32, 32),
                        mode="bilinear",
                        align_corners=False,
                    )[0, 0]
                )

            c.capture = collect_pos
            pi, ps = render(positive)
            assert not neg and len(vec) == 816
            pi.save(out / f"{i:02}-pos.png")
            ni.save(out / f"{i:02}-neg.png")
            item = {
                "prompts": [positive, negative],
                "features": {k: v.cpu() for k, v in vec.items()},
                "scores": torch.stack([ps, ns]),
                "concentration": torch.stack(focus).mean(0).cpu(),
                "attention": torch.stack(maps).mean(0).cpu(),
            }
            atomic_pt(dst, item)
        raw.append(item)
        print(
            "pair",
            i + 1,
            positive,
            "elapsed",
            round(time.perf_counter() - t, 1),
            flush=True,
        )
    scores = torch.stack([item["scores"] for item in raw])
    margins = scores[:, :, 0] - scores[:, :, 1:].amax(-1)
    w, detail = quality_weights(margins[:, 0], margins[:, 1])
    old = torch.load(FIT, map_location="cpu", weights_only=True)
    directions = {m: {} for m in ("uniform", "map", "Q")}
    for key in raw[0]["features"]:
        d = torch.stack([item["features"][key] for item in raw])
        for m, v in [
            ("uniform", d[:, 0]),
            ("map", d[:, 1]),
            ("Q", w[:, None] * d[:, 1]),
        ]:
            directions[m][key] = F.normalize(v.mean(0, keepdim=True), dim=-1)

    def min_cos(m):
        return min(
            float(F.cosine_similarity(x, old["models"][m][k][0]))
            for k, x in directions[m].items()
        )

    checks = {m: min_cos(m) for m in ("uniform", "map")}
    print("archive checks", checks)
    assert min(checks.values()) > 0.999
    atomic_pt(R / "directions.pt", {"directions": directions, "levels": old["levels"]})
    save(
        R / "fit.json",
        {
            "pairs": pairs,
            "descriptions": desc,
            "scores": scores.tolist(),
            "margins": margins.tolist(),
            "quality": detail,
            "focus": [i["concentration"].tolist() for i in raw],
            "archive_cosines": checks,
            "seconds": time.perf_counter() - t,
        },
    )
