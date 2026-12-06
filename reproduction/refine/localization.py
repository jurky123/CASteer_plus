"""Check actual PNDM attention maps against three previously annotated references."""

import json
import numpy as np, pandas as pd, torch
import torch.nn.functional as F
from PIL import Image
from scipy.stats import rankdata
from pathlib import Path
from core.utils import init_pipeline_for_image_model
from reproduction.extensions.sd_first.pilot import positions
from reproduction.refine.fit import ROOT


@torch.inference_mode()
def main():
    p = init_pipeline_for_image_model("sd14")
    p.set_progress_bar_config(disable=True)
    prompt = "a photo of a snoopy"
    ids = positions(p.tokenizer, prompt, "snoopy")
    masks = torch.tensor(
        np.stack(
            [
                np.asarray(Image.open(f"results/extensions/sam_pairs/ref{i}-mask.png"))
                / 255
                for i in range(3)
            ]
        )
    ).float()[:, None]
    mask_cache = {}
    rows = []
    step = -1

    def advance(*_):
        nonlocal step
        step += 1

    p.unet.register_forward_pre_hook(advance)

    def hook(name):
        def capture(m, args, kw, out):
            h = args[0][10:13]
            ctx = kw["encoder_hidden_states"][10:13]
            if m.norm_cross:
                ctx = m.norm_encoder_hidden_states(ctx)
            q = m.head_to_batch_dim(m.to_q(h)).float()
            k = m.head_to_batch_dim(m.to_k(ctx)).float()
            a = (
                (q @ k.mT * m.scale)
                .softmax(-1)[..., ids]
                .sum(-1)
                .reshape(3, m.heads, h.shape[1])
                .mean(1)
                .cpu()
                .numpy()
            )
            side = int(h.shape[1] ** 0.5)
            if side not in mask_cache:
                mask_cache[side] = (
                    F.interpolate(masks, size=(side, side), mode="area")
                    .flatten(1)
                    .numpy()
                    >= 0.5
                )
            for i, (s, mask) in enumerate(zip(a, mask_cache[side])):
                size = mask.sum()
                bg = len(s) - size
                rank = rankdata(s)[mask].sum()
                pred = np.argpartition(s, -size)[-size:]
                inter = mask[pred].sum()
                rows.append(
                    dict(
                        step=step,
                        stage=min(2, step * 3 // 51),
                        layer=name,
                        reference=i,
                        side=side,
                        area=size / len(s),
                        auc=(rank - size * (size + 1) / 2) / (size * bg),
                        iou=inter / (2 * size - inter),
                        mass=s[mask].sum() / s.sum(),
                    )
                )

        return capture

    for name, m in p.unet.named_modules():
        if name.endswith(".attn2"):
            m.register_forward_hook(hook(name), with_kwargs=True)
    imgs = p(
        prompt,
        num_inference_steps=50,
        num_images_per_prompt=10,
        generator=torch.Generator(device="cuda").manual_seed(0),
    ).images
    exact = [
        np.array_equal(
            np.array(img),
            np.array(Image.open(f"results/extensions/sam_pairs/ref{i}-positive.png")),
        )
        for i, img in enumerate(imgs[:3])
    ]
    assert all(exact) and len(rows) == 3 * 16 * 51
    df = pd.DataFrame(rows)
    df.to_csv(ROOT / "localization.csv", index=False)
    df.groupby("stage")[["auc", "iou", "mass", "area"]].mean().to_csv(
        ROOT / "localization_stages.tsv", sep="\t"
    )


if __name__ == "__main__":
    main()
