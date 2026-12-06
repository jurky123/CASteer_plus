import json, time
from pathlib import Path

R = Path("results/refine")
if __name__ == "__main__":
    while True:
        lines = [
            "# 多指标实验进度",
            "",
            "已落盘的完整批次才计数。确认集的归档对照另列于 scores.tsv。",
            "",
            "|模型 / 阶段|本轮落盘图像路径数（含等价复用）|已经打分的 组×类别|",
            "|---|---:|---:|",
        ]
        for model, dr in [("sd", R), ("flux", R / "flux")]:
            for split in ("pilot", "confirm", "hard", "aliases", "conflict", "fresh"):
                root = dr / split
                if root.exists():
                    c = sum(
                        1
                        for x in root.glob("*/*/*.json")
                        if x.parent.parent.name != "metrics"
                    )
                    n = 6 if split in ("pilot", "aliases", "conflict") else 10
                    v = len(list((root / "metrics").glob("*.json")))
                    lines.append(f"|{model} {split}|{n * c}|{v}|")
        (R / "STATUS.tmp").write_text("\n".join(lines) + "\n")
        (R / "STATUS.tmp").replace(R / "STATUS.md")
        if (R / "RESULTS.md").exists():
            break
        time.sleep(40)
