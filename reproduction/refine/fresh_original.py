"""Score the original steering rule with the exact independent prompts and noises."""
import json
from reproduction.refine.finish import ROOT, launch, waitall, waitfile
from reproduction.refine.repair_finish import gen

def main():
    waitfile(ROOT / "repair_finished.json")
    selected = json.loads((ROOT / "repair_finished.json").read_text())
    models = ["sd", "flux"] if selected["fresh_sd_six"] else ["sd"]
    for model in models:
        methods = ["base", "uniform", "map_adaptive", "fusion", selected["winner"]]
        score = launch("metrics", ["fresh", *methods, "--model", model, "--suffix", "original_scores"],
                       5, "fresh_original_score_" + model)
        gen("trial" if model == "sd" else "flux", model, "fresh", ["uniform"], [4,5,6])
        waitall([score])
    (ROOT / "fresh_original_finished.json").write_text(json.dumps(models))

if __name__ == "__main__":
    main()
