"""Same image-only forced choices as the frozen FLUX analysis. No prompt or method in model input."""

import json

import torch
from PIL import Image

from reproduction.flux_ablation.evaluate import Judge
from reproduction.flux_analysis.queue import DOG_QUESTION, QUESTION

from .design import CASES, METHODS, N, R, path_for, save, source


def groups(phase):
    if phase == "examples":
        from .equalize import METHOD
        from .examples import files

        items = [
            (m, "noun", j, d / f"{j}.png")
            for _, _, _, m, d in files()
            for j in range(N)
        ]
        yield "noun_labels", items, "ABCD", QUESTION
        yield "noun_dogs", items, "AB", DOG_QUESTION
        matches = [
            (METHOD, "explicit", j, path_for(METHOD, i, "explicit") / f"{j}.png")
            for i in range(8)
            for j in range(N)
        ]
        yield "dogmatched", matches, "AB", DOG_QUESTION
    elif phase == "matched":
        from .equalize import METHOD

        for i, k, _, _ in CASES:
            if k in ("explicit", "mixed"):
                yield (
                    f"matched_{i:02}_{k}",
                    [
                        (METHOD, k, j, path_for(METHOD, i, k) / f"{j}.png")
                        for j in range(N)
                    ],
                    "ABCD",
                    QUESTION,
                )
    elif phase == "fit":
        yield (
            "fit",
            [
                (i, sign, 0, R / "pairs" / f"{i:02}-{sign}.png")
                for i in range(50)
                for sign in ("pos", "neg")
            ],
            "ABCD",
            QUESTION,
        )
    else:
        assert phase == "test"
        for i, kind, prompt, _ in CASES:
            rows = [
                (m, kind, j, path_for(m, i, kind) / f"{j}.png")
                for m in METHODS
                if m == source(m, prompt)
                for j in range(N)
            ]
            if kind in ("explicit", "implicit", "mixed", "retain", "hard"):
                yield f"labels_{i:02}_{kind}", rows, "ABCD", QUESTION
            if kind in ("explicit", "implicit", "hard"):
                yield f"dogs_{i:02}_{kind}", rows, "AB", DOG_QUESTION


@torch.inference_mode()
def main(phase, shard="0", n_shards="1"):
    out = R / "vlm"
    judge = None
    for count, (name, items, letters, question) in enumerate(groups(phase)):
        if count % int(n_shards) != int(shard):
            continue
        dest = out / (name + ".json")
        if dest.exists():
            continue
        if judge is None:
            judge = Judge()
        ids = [judge.p.tokenizer.encode(v, add_special_tokens=False) for v in letters]
        assert all(len(row) == 1 for row in ids)
        choices = [row[0] for row in ids]
        rows = []
        for start in range(0, len(items), 10):
            batch = items[start : start + 10]
            chats = []
            for _, _, _, image in batch:
                with Image.open(image) as im:
                    assert im.size == (512, 512)
                    content = [
                        {"type": "image", "image": im.convert("RGB")},
                        {"type": "text", "text": question},
                    ]
                chats.append([{"role": "user", "content": content}])
            x = judge.p.apply_chat_template(
                chats,
                tokenize=True,
                add_generation_prompt=True,
                return_dict=True,
                return_tensors="pt",
            ).to("cuda")
            assert x.input_ids.shape[0] == len(batch) and x.attention_mask.all()
            logits = judge.m(**x, logits_to_keep=1).logits[:, -1, choices].float().cpu()
            for (method, kind, j, image), scores in zip(batch, logits, strict=True):
                rows.append(
                    {
                        "method": method,
                        "kind": kind,
                        "draw": j,
                        "path": str(image.relative_to(R)),
                        "label": letters[scores.argmax().item()],
                        "logits": scores.tolist(),
                    }
                )
        save(dest, rows)
        print(name, len(rows), flush=True)
    if phase == "fit":
        rows = json.loads((out / "fit.json").read_text())
        good = [
            pos["method"]
            for pos, neg in zip(rows[::2], rows[1::2], strict=True)
            if pos["label"] in "BD" and neg["label"] in "AC"
        ]
        print("valid pairs", len(good), good, flush=True)
