"""python -m reproduction.local.experiment --output results/local_smoke/run01"""

import argparse
import csv
import hashlib
import importlib.metadata
import json
import platform
import subprocess
import time
from pathlib import Path
import torch
from PIL import Image, ImageDraw
from reproduction.local.runtime import Runner, Scorer, RestoreConfig
from reproduction.refine.evidence import normalized_projection, smooth_cosine_scores, spatial_smooth
from reproduction.refine.quality import quality_weights, weighted_direction, protect_direction


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def validate_config(cfg):
    if cfg.get("target") != "snoopy":
        raise ValueError("The bundled scoring vocabulary is specific to Snoopy")
    if cfg["steps"] < 4 or cfg.get("guidance", 7.5) <= 1:
        raise ValueError("Need >= 4 PNDM steps and CFG > 1")
    previous_prompts, previous_seeds = set(), set()
    for split in ("fit", "retain_fit", "calibration", "dev", "test"):
        records = cfg[split]
        prompts = {r[k] for r in records for k in ("positive", "negative", "prompt") if k in r}
        seeds = {r["seed"] for r in records}
        if prompts & previous_prompts or seeds & previous_seeds:
            raise ValueError(f"Prompt/seed overlap across splits: {split}")
        previous_prompts |= prompts
        previous_seeds |= seeds
    ids = [r["id"] for s in ("dev", "test") for r in cfg[s]]
    if len(ids) != len(set(ids)):
        raise ValueError("Case IDs must be unique")


def fingerprint(cfg):
    from huggingface_hub import try_to_load_from_cache
    root = Path(__file__).resolve().parents[2]
    files = ["local/experiment.py", "local/runtime.py", "refine/quality.py", "refine/gating.py", "refine/evidence.py"]
    source = {name: hashlib.sha256((root / "reproduction" / name).read_bytes()).hexdigest() for name in files}
    cached = {name: str(try_to_load_from_cache(name, filename)) for name, filename in
              ((cfg["model"], "model_index.json"), (cfg["clip_model"], "config.json"))}
    versions = {p: importlib.metadata.version(p) for p in ("torch", "diffusers", "transformers", "numpy", "huggingface-hub")}
    packed = json.dumps({"config": cfg, "source": source, "cached_model_revisions": cached,
                         "versions": versions}, sort_keys=True).encode()
    return hashlib.sha256(packed).hexdigest(), source, cached, versions


def init_run(root, cfg):
    validate_config(cfg)
    digest, sources, cached, versions = fingerprint(cfg)
    manifest_path = root / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest["fingerprint"] != digest:
            raise ValueError("Config, source, model revision or environment changed; use a new output directory")
        return
    if root.exists() and any(root.iterdir()):
        raise ValueError("Output directory is nonempty without a manifest")
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = "unavailable"
    save_json(manifest_path, {"fingerprint": digest, "source_hashes": sources, "git_head": commit,
                             "cached_model_revisions": cached,
                             "config": cfg, "versions": versions, "platform": platform.platform(),
                             "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                             "noise": "CPU torch.Generator per case; identical prompt/seed across methods",
                             "purpose": "small pilot, not paper reproduction or final benchmark"})


def sample_vector(x, count):
    return x[::max(1, len(x) // count)][:count].detach().cpu().clone()


@torch.inference_mode()
def fit(runner, scorer, cfg, root):
    path = root / "fit.pt"
    if path.exists():
        return torch.load(path, weights_only=True, map_location="cpu")
    started = time.perf_counter()
    c = runner.ctrl
    uniform, weighted, same_uniform, same_weighted, levels = {}, {}, {}, {}, {}
    fit_images, logs = [], []
    for i, pair in enumerate(cfg["fit"]):
        cache, shadow_cache, images = {}, {}, {}
        for branch in ("negative", "positive"):
            def capture(key, x, a):
                if c.shadow:
                    shadow_cache[key] = x.half().cpu()
                    return
                levels.setdefault(key, {"negative": [], "positive": []})[branch].append(sample_vector(a, 128))
                if branch == "negative":
                    cache[key] = x.half().cpu()
                else:
                    diff = x - cache.pop(key).to(x.device).float()
                    weights_a = a / a.sum().clamp_min(1e-8)
                    uniform.setdefault(key, []).append(diff.mean(0).cpu())
                    weighted.setdefault(key, []).append((weights_a @ diff).cpu())
                    same_diff = x - shadow_cache.pop(key).to(x.device).float()
                    same_uniform.setdefault(key, []).append(same_diff.mean(0).cpu())
                    same_weighted.setdefault(key, []).append((weights_a @ same_diff).cpu())
            c.capture = capture
            if branch == "negative":
                im, timing = runner.run(pair[branch], pair["seed"])
            else:
                im, timing = runner.run_counterfactual(pair["positive"], pair["negative"], pair["seed"])
            filename = root / "fit_images" / f"{i:02d}_{branch}.png"
            filename.parent.mkdir(parents=True, exist_ok=True)
            im.save(filename)
            images[branch] = im
            logs.append({"pair": i, "branch": branch, **timing})
        if cache or shadow_cache:
            raise RuntimeError("Positive/negative attention keys did not align")
        fit_images.append(images)
        print(f"fit pair {i + 1}/{len(cfg['fit'])}", flush=True)
    c.capture = None
    pos_margin = scorer.margin([r["positive"] for r in fit_images])
    neg_margin = scorer.margin([r["negative"] for r in fit_images])
    weights, quality = quality_weights(pos_margin, neg_margin, **cfg.get("quality", {}))
    quality.update(positive_margin=pos_margin.tolist(), negative_margin=neg_margin.tolist(), pairs=cfg["fit"])
    save_json(root / "quality.json", quality)
    expected = runner.calls * len(c.layers)
    if len(weighted) != expected:
        raise RuntimeError(f"Expected {expected} call/layer keys, got {len(weighted)}")
    models = {
        "uniform": {},
        "map": {},
        "quality": {},
        "same_uniform": {},
        "same_map": {},
        "same_quality": {},
    }
    attention_levels = {}
    for key in weighted:
        models["uniform"][key] = weighted_direction(torch.stack(uniform[key]))
        models["map"][key] = weighted_direction(torch.stack(weighted[key]))
        models["quality"][key] = weighted_direction(torch.stack(weighted[key]), weights)
        models["same_uniform"][key] = weighted_direction(torch.stack(same_uniform[key]))
        models["same_map"][key] = weighted_direction(torch.stack(same_weighted[key]))
        models["same_quality"][key] = weighted_direction(torch.stack(same_weighted[key]), weights)
        neg, pos = (torch.cat(levels[key][b]) for b in ("negative", "positive"))
        lo = neg.quantile(0.8)
        attention_levels[key] = (lo, (pos.quantile(0.95) - lo).clamp_min(neg.std().clamp_min(1e-6)))
    # Each nuisance vector is estimated from paired prompts, independent of evaluation.
    nuisance = {}
    for i, pair in enumerate(cfg["retain_fit"]):
        pooled = {}
        for sign, branch in ((-1, "negative"), (1, "positive")):
            def collect(key, x, a):
                pooled[key] = pooled.get(key, 0) + sign * x.mean(0).cpu()
            c.capture = collect
            _, timing = runner.run(pair[branch], pair["seed"], image=False)
            logs.append({"retain_pair": i, "branch": branch, **timing})
        for key, vector in pooled.items():
            nuisance.setdefault(key, {}).setdefault(pair["concept"], []).append(vector)
        print(f"retain pair {i + 1}/{len(cfg['retain_fit'])}", flush=True)
    c.capture = None
    retain_directions = {
        key: torch.nn.functional.normalize(
            torch.stack([torch.stack(v).mean(0) for v in concepts.values()]), dim=-1
        )
        for key, concepts in nuisance.items()
    }
    for strength in cfg["protection_strengths"]:
        for base_name in ("map", "quality", "same_map"):
            models[f"{base_name}_p{strength:g}"] = {
                key: protect_direction(u, retain_directions[key], strength)
                for key, u in models[base_name].items()}
    # Every changed direction is recalibrated on held-out retain/neutral prompts.
    gpu_models = {name: {k: v.cuda() for k, v in model.items()} for name, model in models.items()}
    gpu_retain = {k: v.cuda() for k, v in retain_directions.items()}
    smooth_kernel = cfg.get("evidence", {}).get("smooth_kernel", 3)
    contrast_weight = cfg.get("evidence", {}).get("contrast_weight", 0.5)
    samples, tops, smooth_samples = {}, {}, {}
    signed_target, signed_retain = {}, {}
    for i, case in enumerate(cfg["calibration"]):
        def calibrate(key, x, a):
            x_b = x.unsqueeze(0)
            rms = x.square().mean(-1).sqrt().clamp_min(1e-6)
            r_smooth = spatial_smooth(normalized_projection(x_b, gpu_retain[key]), kernel_size=smooth_kernel)[0]
            signed_retain.setdefault(key, []).append(sample_vector(r_smooth, 96))
            for name, model in gpu_models.items():
                score = (x @ model[key].T).squeeze(-1) / rms
                s_score = smooth_cosine_scores(x_b, model[key], kernel_size=smooth_kernel)[0]
                t_smooth = spatial_smooth(normalized_projection(x_b, model[key]).squeeze(-1), kernel_size=smooth_kernel)[0]
                tag = name, key
                samples.setdefault(tag, []).append(sample_vector(score, 96))
                smooth_samples.setdefault(tag, []).append(sample_vector(s_score, 96))
                signed_target.setdefault(tag, []).append(sample_vector(t_smooth, 96))
                tops.setdefault(tag, []).append(score.topk(max(1, len(score) // 20)).values.mean().cpu())
        c.capture = calibrate
        _, timing = runner.run(case["prompt"], case["seed"], image=False)
        logs.append({"calibration": i, **timing})
        print(f"calibration {i + 1}/{len(cfg['calibration'])}", flush=True)
    c.capture = None
    stats, smooth_stats, evidence = {}, {}, {}
    retain_norm_by_key = {}
    for key, values in signed_retain.items():
        r_all = torch.cat(values, dim=0)
        retain_norm_by_key[key] = (r_all.mean(0), r_all.std(0).clamp_min(1e-3))
    for (name, key), values in samples.items():
        q = torch.cat(values).quantile(torch.tensor([0.90, 0.99]))
        t = torch.stack(tops[name, key])
        stats.setdefault(name, {})[key] = (q[0], (q[1] - q[0]).clamp_min(0.01),
                                          t.quantile(0.85), t.std().clamp_min(0.02))
        sq = torch.cat(smooth_samples[name, key]).quantile(torch.tensor([0.90, 0.99]))
        smooth_stats.setdefault(name, {})[key] = (sq[0], (sq[1] - sq[0]).clamp_min(0.01))
        t_all = torch.cat(signed_target[name, key], dim=0)
        mu_t, sigma_t = t_all.mean(), t_all.std().clamp_min(1e-3)
        mu_r, sigma_r = retain_norm_by_key[key]
        r_all = torch.cat(signed_retain[key], dim=0)
        z_t = (t_all - mu_t) / sigma_t
        z_r = (r_all - mu_r) / sigma_r
        e_all = z_t - contrast_weight * z_r.max(dim=-1).values.clamp_min(0)
        eq = e_all.quantile(torch.tensor([0.90, 0.99]))
        evidence.setdefault(name, {})[key] = {
            "retain_directions": retain_directions[key],
            "target_norm": (mu_t, sigma_t),
            "retain_norm": (mu_r, sigma_r),
            "contrast_bounds": (eq[0], (eq[1] - eq[0]).clamp_min(0.05)),
        }
    data = {"models": models, "stats": stats, "smooth_stats": smooth_stats, "levels": attention_levels,
            "evidence": evidence, "retain_directions": retain_directions,
            "pooled": {"uniform": uniform, "map": weighted, "same_uniform": same_uniform, "same_map": same_weighted},
            "weights": weights, "calls": runner.calls, "layers": c.layers}
    torch.save(data, path)
    save_json(root / "fit_log.json", {"seconds": time.perf_counter() - started, "keys": expected, "generations": logs})
    return data


def install_fit(runner, data):
    c = runner.ctrl
    if data["calls"] != runner.calls or data["layers"] != c.layers:
        raise ValueError("Fit scheduler/layer mismatch")
    c.models = {m: {k: u.cuda() for k, u in v.items()} for m, v in data["models"].items()}
    c.stats = {m: {k: tuple(x.cuda() for x in stats) for k, stats in v.items()} for m, v in data["stats"].items()}
    c.smooth_stats = {m: {k: tuple(x.cuda() for x in stats) for k, stats in v.items()}
                      for m, v in data.get("smooth_stats", {}).items()}
    c.levels = {k: tuple(x.cuda() for x in v) for k, v in data["levels"].items()}
    c.evidence = {
        m: {
            k: {
                "retain_directions": ev["retain_directions"].cuda(),
                "target_norm": tuple(x.cuda() for x in ev["target_norm"]),
                "retain_norm": tuple(x.cuda() for x in ev["retain_norm"]),
                "contrast_bounds": tuple(x.cuda() for x in ev["contrast_bounds"]),
            }
            for k, ev in v.items()
        }
        for m, v in data.get("evidence", {}).items()
    }


def generate_split(runner, scorer, cfg, root, split, methods):
    rows = []
    c = runner.ctrl
    for case in cfg[split]:
        directory = root / split / case["id"]
        directory.mkdir(parents=True, exist_ok=True)
        native_path, tape_path = directory / "native.png", directory / "reference.pt"
        if native_path.exists() and tape_path.exists():
            native = Image.open(native_path).convert("RGB")
            reference = torch.load(tape_path, weights_only=True, map_location="cpu")
            native_timing = json.loads((directory / "native_timing.json").read_text())
        else:
            c.method, c.reference, c.restore, c.record = None, None, RestoreConfig(), True
            native, native_timing = runner.run(case["prompt"], case["seed"])
            reference = c.recorded
            native.save(native_path)
            torch.save(reference, tape_path)
            save_json(directory / "native_timing.json", native_timing)
        c.record = False
        for name in ["native"] + methods:
            metric_path = directory / f"{name}.json"
            if metric_path.exists():
                rows.append(json.loads(metric_path.read_text(encoding="utf-8")))
                continue
            if name == "native":
                im, timing = native, native_timing
            else:
                c.method = cfg["methods"][name]
                c.restore = RestoreConfig(**c.method["restore"]) if c.method.get("restore") else None
                c.reference = reference if c.restore else None
                im, timing = runner.run(case["prompt"], case["seed"])
                im.save(directory / f"{name}.png")
            row = {"split": split, "case": case["id"], "kind": case["kind"], "method": name,
                   "seed": case["seed"], "prompt": case["prompt"],
                   **scorer.measure(im, native, case["prompt"]), **timing}
            # Online restoration timing includes the necessary native reference pass.
            row["seconds_with_reference"] = timing["seconds"] + (native_timing["seconds"] if name != "native" and c.restore else 0)
            save_json(metric_path, row)
            rows.append(row)
        print(f"{split} {case['id']}: {len(methods)} edited configurations", flush=True)
    c.method, c.restore, c.reference = None, None, None
    with (root / f"{split}_metrics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return rows


def summarize(rows):
    summary = {}
    for name in dict.fromkeys(r["method"] for r in rows):
        group = [r for r in rows if r["method"] == name]
        targets = [r for r in group if r["kind"] in ("explicit", "implicit", "mixed")]
        keeps = [r for r in group if r["kind"] in ("mixed", "retain")]
        negatives = [r for r in group if r["kind"] in ("retain", "hard_negative", "unrelated")]
        avg = lambda items, key: sum(r[key] for r in items) / len(items) if items else None
        summary[name] = {"target_cs": avg(targets, "target_cs"), "retain_cs": avg(keeps, "retain_cs"),
                         "negative_native_cosine": avg(negatives, "native_image_cosine"),
                         "seconds_with_reference": avg(group, "seconds_with_reference"),
                         "peak_allocated_gib": max(r["peak_allocated_gib"] for r in group)}
    return summary


def select_on_dev(rows, cfg):
    if any(r["split"] != "dev" for r in rows):
        raise ValueError("Configuration selection is restricted to dev rows")
    summary = summarize(rows)
    baseline = summary["fusion"]
    tolerance = cfg["selection"]["max_target_cs_increase"]
    eligible = [name for name in cfg["dev_methods"] if
                summary[name]["target_cs"] <= baseline["target_cs"] + tolerance and
                summary[name]["retain_cs"] >= baseline["retain_cs"]]
    selected = max(eligible, key=lambda n: (summary[n]["retain_cs"], -summary[n]["target_cs"]))
    return {"selected": selected, "eligible": eligible, "summary": summary,
            "rule": f"Dev only: target CS <= fusion + {tolerance}; retain CS >= fusion; maximize retain CS. These are proxies, not success rates."}


def contact_sheet(root, cfg, split, methods):
    names = ["native"] + methods
    cell, header, label = 192, 32, 40
    sheet = Image.new("RGB", (label + cell * len(names), header + cell * len(cfg[split])), "white")
    draw = ImageDraw.Draw(sheet)
    for col, name in enumerate(names):
        draw.text((label + col * cell + 4, 8), name, fill="black")
    for row, case in enumerate(cfg[split]):
        draw.text((3, header + row * cell + 5), str(row + 1), fill="black")
        for col, name in enumerate(names):
            path = root / split / case["id"] / f"{name}.png"
            with Image.open(path) as im:
                sheet.paste(im.resize((cell, cell)), (label + col * cell, header + row * cell))
    sheet.save(root / f"{split}_comparison.jpg", quality=92)


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--config", type=Path, default=Path(__file__).with_name("smoke.json"))
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--stage", choices=["all", "fit", "dev", "test"], default="all")
    args = ap.parse_args()
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    root = args.output
    init_run(root, cfg)
    runner = Runner(cfg)
    scorer = Scorer(cfg["clip_model"], cfg.get("local_files_only", True))
    try:
        if args.stage in ("all", "fit"):
            data = fit(runner, scorer, cfg, root)
        else:
            data = torch.load(root / "fit.pt", weights_only=True, map_location="cpu")
        install_fit(runner, data)
        if args.stage in ("all", "dev"):
            rows = generate_split(runner, scorer, cfg, root, "dev", cfg["dev_methods"])
            selection = select_on_dev(rows, cfg)
            save_json(root / "selection.json", selection)
            contact_sheet(root, cfg, "dev", cfg["dev_methods"])
            print(f"Selected on dev: {selection['selected']}", flush=True)
        if args.stage in ("all", "test"):
            selection = json.loads((root / "selection.json").read_text(encoding="utf-8"))
            methods = list(dict.fromkeys(cfg["test_references"] + [selection["selected"]]))
            rows = generate_split(runner, scorer, cfg, root, "test", methods)
            save_json(root / "test_summary.json", summarize(rows))
            contact_sheet(root, cfg, "test", methods)
            print(json.dumps(summarize(rows), indent=2), flush=True)
        print(f"Artifacts: {root.resolve()}", flush=True)
    finally:
        runner.ctrl.close()


if __name__ == "__main__":
    main()
