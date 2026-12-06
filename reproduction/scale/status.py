"""Build a live ledger from atomically committed batches and completed FID groups."""

import json
import time
from datetime import datetime, timezone
from pathlib import Path

root = Path("results/scale")


def update():
    lines = [
        "# 同规模实验进度",
        "",
        datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "",
        "各列为已落盘图数，每格目标 800 张。最后一列仅在单独 Mickey 的 800 张 FID 已计算后显示。",
        "",
    ]
    for model in ("sd", "flux"):
        d = root / model
        lines += [
            f"## {model}",
            "",
            "|方法|显式|单独 Mickey|隐式|同框|单独 Mickey FID|",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for m in sorted(x for x in d.iterdir() if x.is_dir() and x.name != "metrics"):
            counts = [
                len(list((m / k).glob("*.json"))) * 10
                for k in ("explicit", "preserve", "implicit", "mixed")
            ]
            file = d / "metrics" / f"{m.name}_preserve.json"
            fid = f"{json.loads(file.read_text())['fid']:.2f}" if file.exists() else "—"
            lines.append("|" + "|".join(map(str, [m.name, *counts, fid])) + "|")
        lines.append("")
    p = root / "STATUS.tmp"
    p.write_text("\n".join(lines) + "\n")
    p.replace(root / "STATUS.md")


if __name__ == "__main__":
    while True:
        update()
        if (root / "RESULTS.md").exists():
            break
        time.sleep(45)
