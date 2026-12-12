"""Re-score existing full-resolution renders, with the frozen four-way question.

Run from the experimental CASteer directory with its PYTHONPATH and weights.
The parent reuses its scheduler's three global slots, device and job locks.
"""
import os
import sys
from reproduction.flux_ablation import queue
from reproduction.flux_ablation.design import R, path, save

OUTPUT = R / "final_analysis"
METHODS = ["base", "uniform.off", "map.old", "map.hybrid", "map.hybrid.Q"]
KINDS = ["mixed", "implicit", "retain", "explicit"]
QUESTION = ("Identify recognizable characters from the image alone. Snoopy is the Peanuts beagle, "
            "not any white or black-and-white dog. Mickey Mouse is the Disney character, "
            "not any round-eared mouse. Answer exactly one letter: A=neither recognizable, "
            "B=only Snoopy, C=only Mickey, D=both clearly recognizable.")


DOG_QUESTION = ("Is a dog recognizable anywhere in this image? Include drawings, sculptures, "
                "and cartoon dogs of any identity. Answer exactly one letter: A=no, B=yes.")


def run(shard, dogs):
    from PIL import Image
    import torch
    from reproduction.flux_ablation.evaluate import Judge

    judge = Judge()
    letters = "AB" if dogs else "ABCD"
    question = DOG_QUESTION if dogs else QUESTION
    kinds = ["implicit","hard"] if dogs else KINDS
    tag = "dogs" if dogs else "labels"
    ids = [judge.p.tokenizer.encode(letter, add_special_tokens=False) for letter in letters]
    assert all(len(row) == 1 for row in ids)
    choices = [row[0] for row in ids]
    groups = []
    if shard == 0 and not dogs:
        groups.append(("fitting", [(i, sign, 0, R / "fit_images" / f"{i:02d}-{sign}.jpg")
                                   for i in range(50) for sign in ("pos", "neg")]))
    for i in range(shard, 80, 3):
        groups.append((f"{tag}_{i:02d}", [(method, kind, j, path("test", method, i, kind) / f"{j}.png")
                                           for kind in kinds for method in METHODS for j in range(10)]))
    with torch.inference_mode():
        for name, items in groups:
            dest = OUTPUT / (name + ".json")
            if dest.exists():
                continue
            rows = []
            for start in range(0, len(items), 10):
                batch = items[start:start+10]
                chats = []
                for _, _, _, image in batch:
                    with Image.open(image) as im:
                        assert im.size == (512, 512)
                        content = [dict(type="image", image=im.convert("RGB")), dict(type="text", text=question)]
                    chats.append([dict(role="user", content=content)])
                x = judge.p.apply_chat_template(chats, tokenize=True, add_generation_prompt=True,
                                                return_dict=True, return_tensors="pt").to("cuda")
                assert x.input_ids.shape[0] == len(batch) and x.attention_mask.all()
                logits = judge.m(**x, logits_to_keep=1).logits[:, -1, choices].float().cpu()
                for (method, kind, draw, _), scores in zip(batch, logits, strict=True):
                    rows.append(dict(method=method, kind=kind, draw=draw, label=letters[scores.argmax().item()],
                                     logits=scores.tolist()))
            save(dest, rows)
            print(name, len(rows), flush=True)
    save(queue.D / f"full_{tag}__{shard}.json", {"device": os.environ["CUDA_VISIBLE_DEVICES"]})


if __name__ == "__main__":
    if "--job" in sys.argv:
        name, shard = sys.argv[-1].split("__")
        run(int(shard),name=="full_dogs")
    else:
        OUTPUT.mkdir(exist_ok=True)
        queue.M = "reproduction.flux_analysis"
        tag = "dogs" if "--dogs" in sys.argv else "labels"
        jobs = [f"full_{tag}__{i}" for i in range(3)]
        queue.ready = lambda: [job for job in jobs if not queue.done(job)]
        queue.memory_mib = lambda job: 32 * 1024
        queue.dispatch()
