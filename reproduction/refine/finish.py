"""Finish frozen candidates and class generalization checks; never exceed the three chosen GPUs."""

import json, os, subprocess, sys, time
from pathlib import Path
from reproduction.refine.trial import ROOT, CONFIRM


def launch(module, args, gpu, tag):
    f = (ROOT / (tag + ".log")).open("a")
    cmd = [sys.executable, "-um", "reproduction.refine." + module, *map(str, args)]
    p = subprocess.Popen(
        cmd,
        env={**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu)},
        stdout=f,
        stderr=subprocess.STDOUT,
    )
    f.close()
    return p


def waitall(ps):
    for p in ps:
        if p.wait():
            raise RuntimeError("child failed: " + str(p.args))


def parallel(module, split, methods, gpus, tag):
    if not methods:
        return
    waitall(
        [
            launch(
                module,
                [split, *methods, "--worker", i, "--workers", len(gpus)],
                gpu,
                tag + str(gpu),
            )
            for i, gpu in enumerate(gpus)
        ]
    )


def waitfile(p):
    while not p.exists():
        time.sleep(20)


def main():
    waitfile(ROOT / "pilot/selection.json")
    sel = json.loads((ROOT / "pilot/selection.json").read_text())
    while not (ROOT / "confirm/scored.json").exists():
        time.sleep(20)
    extra = [m for m in sel if m not in CONFIRM]
    gs = [4, 5, 6]
    parallel("trial", "confirm", extra, gs, "sd_extra")
    core = list(dict.fromkeys(CONFIRM + sel))
    waitall([launch("metrics", ["confirm", *core], 4, "sd_final_score")])
    from reproduction.refine.metrics import score_table, METRICS
    import pandas as pd

    tab = score_table(pd.read_csv(ROOT / "confirm/scores.tsv", sep="\t"))
    d = tab[METRICS] - tab.loc["map_adaptive", METRICS]
    allbetter = list(d.index[(d < 0).all(axis=1)])
    # Confirm selection stays frozen; label any extra full-scale discovery separately.
    extra_hit = [x for x in allbetter if x not in sel]
    if extra_hit:
        extra_hit = [min(extra_hit, key=lambda x: d.loc[x, "mickey_fid"])]
    transfer = list(
        dict.fromkeys(["base", "map_adaptive", "adaptive", "uniform", *sel, *extra_hit])
    )
    hard = ["base", "map_adaptive", sel[0]]
    (ROOT / "followup.json").write_text(
        json.dumps(
            dict(
                frozen=sel,
                full_scale_exploratory=extra_hit,
                transfer=transfer,
                hard=hard,
            ),
            indent=2,
        )
    )
    hs = launch("metrics", ["hard", *hard], 5, "hard_score")
    fs = launch("metrics", ["confirm", *transfer, "--model", "flux"], 6, "flux_score")
    # While FLUX uses GPUs 4/6, GPU 5 starts unseen preservation prompts.
    hard5 = launch("trial", ["hard", *hard, "--worker", 2, "--workers", 3], 5, "hard5")
    parallel("flux", "confirm", transfer, [4, 6], "flux_transfer")
    waitall(
        [
            launch(
                "trial",
                ["hard", *hard, "--worker", i, "--workers", 3],
                g,
                "hard" + str(g),
            )
            for i, g in enumerate([4, 6])
        ]
    )
    waitall([hard5, hs, fs])
    (ROOT / "finished.json").write_text(
        json.dumps(dict(core=core, hard=hard, transfer=transfer))
    )


if __name__ == "__main__":
    main()
