"""Synchronized timings for the Table 5 SD1.4 extraction and generation settings."""

import csv, json, time, os
from pathlib import Path
import torch
from core.utils import init_pipeline_for_image_model, run_image_model
from core.construct_prompts import get_prompts_concrete
from core.controller import CrossAttentionOutputSteering
from core.diffusion_steering import (
    DiffusionModelType,
    diffusion_register_vector_controls_with_hooks,
)
from scripts.diffusion.estimate_steering_vectors import (
    collect_means,
    compute_steering_vectors,
)

ROOT = Path("results/acceptance/timing")


def stamp():
    torch.cuda.synchronize()
    return time.perf_counter()


@torch.inference_mode()
def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    t = stamp()
    p = init_pipeline_for_image_model("sd14")
    p.set_progress_bar_config(disable=True)
    load_seconds = stamp() - t
    run_image_model("sd14", p, "a photo of a dog", 955, "cuda")
    pos, neg = get_prompts_concrete(num=50, concept_pos="snoopy")
    t = stamp()
    a = collect_means(p, "sd14", pos, "cuda")
    t1 = stamp()
    b = collect_means(p, "sd14", neg, "cuda")
    t2 = stamp()
    v = compute_steering_vectors(a, b)
    t3 = stamp()
    torch.save(v, ROOT / "timed_snoopy.pt")
    t4 = stamp()
    old = torch.load(
        "results/sd14/vectors/snoopy.pt", map_location="cuda", weights_only=True
    )
    cs = [
        torch.nn.functional.cosine_similarity(t0, t1, dim=-1).min().item()
        for step in old
        for k in old[step]
        for t0, t1 in zip(old[step][k], v[step][k])
    ]
    info = dict(
        gpu=torch.cuda.get_device_name(),
        physical_gpu=os.environ.get("CUDA_VISIBLE_DEVICES"),
        pytorch=torch.__version__,
        load_seconds=load_seconds,
        positive_seconds=t1 - t,
        negative_seconds=t2 - t1,
        normalize_seconds=t3 - t2,
        save_seconds=t4 - t3,
        extract_seconds=t3 - t,
        positive=pos,
        negative=neg,
        min_cosine_to_original=min(cs),
        vector_count=len(cs),
        scheduler=p.scheduler.__class__.__name__,
        steps=50,
    )
    (ROOT / "extraction.json").write_text(json.dumps(info, indent=2))
    result = []
    for batch in (1, 10):
        for rep in range(5):
            for method in ("base", "casteer") if rep % 2 == 0 else ("casteer", "base"):
                concept = ("snoopy", "mickey")[rep % 2]
                seed = 67100 + rep
                handle = None
                setup = 0.0
                if method == "casteer":
                    s = stamp()
                    ctrl = CrossAttentionOutputSteering(
                        target_concepts=[None],
                        source_concepts=[old],
                        strength=2.0,
                        device="cuda",
                        intermediate_clipping=True,
                        use_first_diffusion_step=False,
                    )
                    handle = diffusion_register_vector_controls_with_hooks(
                        p.unet, ctrl, model_type=DiffusionModelType.from_model("sd14")
                    )
                    setup = stamp() - s
                t = stamp()
                ims = run_image_model(
                    "sd14", p, "a photo of a " + concept, seed, "cuda", num_images=batch
                )
                dt = stamp() - t
                if handle:
                    handle.remove_hooks()
                if rep == 1:
                    ims[0].save(ROOT / f"{method}-{batch}-{concept}.png")
                result.append(
                    dict(
                        batch=batch,
                        rep=rep,
                        warmup=int(rep == 0),
                        method=method,
                        concept=concept,
                        seed=seed,
                        seconds=dt,
                        sec_per_image=dt / batch,
                        setup_seconds=setup,
                    )
                )
    with (ROOT / "generation.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=result[0])
        w.writeheader()
        w.writerows(result)


if __name__ == "__main__":
    main()
