"""Build text-free SAM/inpainting pairs from PNGs and user-selected pixel boxes."""

import argparse
import json
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
import torch
from diffusers import StableDiffusionInpaintPipeline
from segment_anything import sam_model_registry, SamPredictor
from core.utils import init_pipeline_for_image_model


@torch.inference_mode()
def main(args):
    files = json.loads(args.boxes.read_text())
    if not 1 <= len(files) <= 5:
        raise ValueError("Expected 1–5 references")
    args.out.mkdir(parents=True, exist_ok=True)
    predictor = SamPredictor(
        sam_model_registry["vit_h"](checkpoint=str(args.sam)).cuda()
    )
    pairs = []
    for i, (path, box) in enumerate(files.items()):
        image = np.array(Image.open(path).convert("RGB").resize((512, 512)))
        predictor.set_image(image)
        masks, scores, _ = predictor.predict(box=np.array(box), multimask_output=True)
        mask = masks[np.argmax(scores)].astype(np.uint8) * 255
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
        mask = cv2.dilate(mask, np.ones((11, 11), np.uint8))
        pairs.append((image, mask))
    del predictor
    pipe = StableDiffusionInpaintPipeline.from_pipe(
        init_pipeline_for_image_model("sd14")
    )
    pipe.set_progress_bar_config(disable=True)
    grid = Image.new("RGB", (540, 180 * len(pairs)))
    for i, (rgb, mask) in enumerate(pairs):
        pos = Image.fromarray(rgb)
        seg = Image.fromarray(mask)
        # Start from a classical fill to avoid conditioning on the entity under the mask.
        fill = Image.fromarray(cv2.inpaint(rgb, mask, 7, cv2.INPAINT_TELEA))
        pred = pipe(
            prompt="",
            image=fill,
            mask_image=seg,
            height=512,
            width=512,
            strength=0.75,
            guidance_scale=1.0,
            num_inference_steps=35,
            generator=torch.Generator(device="cuda").manual_seed(i),
        ).images[0]
        neg = Image.composite(pred, pos, seg)
        for j, (tag, im) in enumerate(
            (("positive", pos), ("mask", seg), ("negative", neg))
        ):
            im.save(args.out / f"ref{i}-{tag}.png")
            grid.paste(im.convert("RGB").resize((180, 180)), (j * 180, i * 180))
    (args.out / "boxes.json").write_text(args.boxes.read_text())
    grid.save(args.out / "reference_pairs.jpg", quality=92)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--boxes", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--sam",
        type=Path,
        default=Path("cache/sam/sam_vit_h_4b8939.pth"),
    )
    main(p.parse_args())
