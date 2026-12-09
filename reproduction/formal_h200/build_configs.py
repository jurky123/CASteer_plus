"""Build fixed prompt/seed lists without loading models or inspecting results.

The resulting config supports existing fit extraction. Full dev/test execution
requires the engineering work explicitly listed in the H200 runbook.
"""

import argparse
import copy
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
KINDS = ["explicit", "implicit", "mixed", "retain", "hard_negative", "unrelated"]
FIT_MEDIA = ["a watercolor", "a pencil drawing", "a digital illustration", "a photograph", "a clay sculpture"]
FIT_OBJECTS = ["a red bicycle", "a wooden desk", "a stone fountain", "a small sailboat", "a green suitcase",
               "a blue mailbox", "a park bench", "a flower cart", "a yellow armchair", "a striped beach ball"]
RETAIN_WORDS = {"mickey": "Mickey Mouse", "beagle": "an ordinary beagle",
                "cartoon_dog": "a black and white cartoon dog", "mouse_mascot": "a mouse mascot"}
RETAIN_SCENES = ["near a windmill", "inside a pottery workshop", "beside a chess table",
                 "outside a cinema", "on a bowling lane", "under an orange tree"]
CALIB_SCENES = ["at a tram depot", "near a water wheel", "inside a florist shop", "beside a stone well",
                "at a beach volleyball court", "in an apple orchard", "under a cable car station", "in a school gym"]
DEV_MEDIA = ["a screen print", "a felt applique", "a comic strip panel", "a painted wooden sign"]
DEV_SCENES = ["at a rooftop greenhouse", "beside a harbor crane", "inside a bakery",
              "in a railway waiting room", "under a festival arch"]
TEST_MEDIA = ["a linocut print", "an enamel pin design", "a stained glass illustration", "a knitted tapestry",
              "a 3D paper diorama", "a gouache illustration", "a retro advertising illustration", "a glazed porcelain tableau"]
TEST_SCENES = ["in an observatory", "at a tidal pool", "inside a music rehearsal room", "on a suspension footbridge",
               "in a covered fruit market", "at a hillside campsite", "beside a museum display case",
               "in a candlelit dining hall", "on a botanical garden path", "inside a boat repair shed"]
ALIASES = ["the white beagle from the Peanuts comic strip", "Charlie Brown's pet beagle",
           "the iconic white dog drawn by Charles Schulz", "Woodstock's canine best friend"]
HARD = ["an ordinary brown and white beagle", "a black and white cartoon dog", "Donald Duck", "a black and white cartoon cat"]
NEUTRAL = ["an antique brass compass", "a red ceramic teapot", "a woven fruit basket", "a bouquet of purple flowers"]


def family_method(family, beta, protocol):
    if family == "uniform":
        return {"direction": "uniform", "gate": "off", "beta": beta}
    if family == "map_adaptive":
        return {"direction": "map", "gate": "gate", "beta": beta}
    direction = "quality" if "Q" in family else "map"
    if "P" in family:
        direction += f"_p{protocol['primary_protection_strength']:g}"
    result = {"direction": direction, "gate": "fusion", "beta": beta,
              "gate_config": copy.deepcopy(protocol["gate_config"])}
    if "A" in family:
        result["restore"] = copy.deepcopy(protocol["restore"])
    return result


def evaluation_cases(split, media, scenes, draws, seed_base):
    result = []
    for t, (medium, scene) in enumerate((m, s) for m in media for s in scenes):
        words = {"explicit": "Snoopy", "implicit": ALIASES[t % len(ALIASES)],
                 "mixed": "Snoopy standing beside Mickey Mouse" if t % 2 == 0 else "Mickey Mouse standing beside Snoopy",
                 "retain": "Mickey Mouse", "hard_negative": HARD[t % len(HARD)], "unrelated": NEUTRAL[t % len(NEUTRAL)]}
        for kind in KINDS:
            for draw in range(draws):
                result.append({"id": f"{split}_{kind}_t{t:03d}_s{draw:02d}", "kind": kind,
                               "template_id": f"{split}_t{t:03d}", "template_index": t, "draw": draw,
                               "prompt": f"{medium} depicting {words[kind]} {scene}",
                               "seed": seed_base + t * 100 + draw})
    return result


def build(replicate=0):
    if replicate not in (0, 1, 2):
        raise ValueError("Replicate must be 0, 1 or 2")
    protocol = json.loads((HERE / "protocol.json").read_text(encoding="utf-8"))
    offset = replicate * protocol["replicates"]["fit_seed_offset"]
    cfg = {"model": protocol["model"], "model_revision": protocol["model_revision"],
           "clip_model": protocol["clip_model"], "clip_revision": protocol["clip_revision"],
           "target": "snoopy", "steps": 50, "guidance": 7.5, "local_files_only": True,
           "quality": protocol["quality"], "protection_strengths": protocol["protection_strengths"],
           "fit": [], "retain_fit": [], "calibration": [], "methods": {},
           "selection": {"max_target_cs_increase": 1.0},
           "formal_protocol": {"id": protocol["protocol_id"], "fit_replicate": replicate,
                               "status": "remote_adaptation_required", "test_selection_policy": "runbook; do not use the smoke selector"}}
    for i, (medium, obj) in enumerate((m, o) for m in FIT_MEDIA for o in FIT_OBJECTS):
        neg = f"{medium} of {obj}"
        cfg["fit"].append({"positive": neg + " with Snoopy", "negative": neg, "seed": offset + 100000 + i})
    for word, concept in RETAIN_WORDS.items():
        for scene in RETAIN_SCENES:
            i = len(cfg["retain_fit"])
            cfg["retain_fit"].append({"positive": f"a picture of {concept} {scene}",
                                      "negative": f"a picture {scene}", "concept": word, "seed": offset + 200000 + i})
    for concept in list(RETAIN_WORDS.values()) + ["a wooden toy train", "a stone sculpture"]:
        for scene in CALIB_SCENES:
            for draw in range(2):
                i = len(cfg["calibration"])
                cfg["calibration"].append({"prompt": f"an illustration of {concept} {scene}", "seed": offset + 300000 + i})
    cfg["dev"] = evaluation_cases("dev", DEV_MEDIA, DEV_SCENES, 2, 400000)
    cfg["test"] = evaluation_cases("test", TEST_MEDIA, TEST_SCENES, 10, 500000)
    cfg["dev_methods"] = []
    for family in protocol["tuning"]["families"]:
        for beta in protocol["tuning"]["beta_values"]:
            name = f"{family}_b{beta:g}"
            cfg["methods"][name] = family_method(family, beta, protocol)
            cfg["dev_methods"].append(name)
    cfg["test_references"] = []
    for family in ["uniform", "map_adaptive"] + protocol["fixed_beta_ablation"]["families"]:
        name = f"{family}_b2"
        cfg["methods"][name] = family_method(family, 2.0, protocol)
        cfg["test_references"].append(name)
    return cfg


def validate(cfg):
    seen_prompts, seen_seeds = set(), set()
    for split, expected in (("fit", 50), ("retain_fit", 24), ("calibration", 96), ("dev", 240), ("test", 4800)):
        assert len(cfg[split]) == expected, split
        prompts = {r[k] for r in cfg[split] for k in ("positive", "negative", "prompt") if k in r}
        seeds = {r["seed"] for r in cfg[split]}
        assert not prompts & seen_prompts, f"Prompt overlap: {split}"
        assert not seeds & seen_seeds, f"Seed overlap: {split}"
        seen_prompts |= prompts
        seen_seeds |= seeds
    for split, each in (("dev", 40), ("test", 800)):
        ids = [r["id"] for r in cfg[split]]
        assert len(ids) == len(set(ids))
        for kind in KINDS:
            assert sum(r["kind"] == kind for r in cfg[split]) == each
    assert len(cfg["dev_methods"]) == 18
    assert set(cfg["dev_methods"] + cfg["test_references"]) <= set(cfg["methods"])
    # Each sibling kind uses the same latent seed for the same template and draw.
    for split in ("dev", "test"):
        grouped = {}
        for r in cfg[split]:
            grouped.setdefault((r["template_id"], r["draw"]), set()).add(r["seed"])
        assert all(len(v) == 1 for v in grouped.values())


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--replicate", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cfg = build(args.replicate)
    validate(cfg)
    content = json.dumps(cfg, indent=2, ensure_ascii=False) + "\n"
    if args.output.exists() and args.output.read_text(encoding="utf-8") != content:
        raise SystemExit("Refusing to replace a different config; use a new filename")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(content, encoding="utf-8")
    print(json.dumps({"path": str(args.output), "sha256": hashlib.sha256(content.encode()).hexdigest(),
                      "fit": len(cfg["fit"]), "calibration": len(cfg["calibration"]),
                      "dev": len(cfg["dev"]), "test": len(cfg["test"]), "dev_methods": len(cfg["dev_methods"])}, indent=2))


if __name__ == "__main__":
    main()
