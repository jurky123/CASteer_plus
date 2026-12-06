"""Verify paired outputs and report SD 1.4 results on the scale used in Table 5."""
import csv
import json
from pathlib import Path

from PIL import Image, ImageDraw

root = Path(__file__).resolve().parents[1]
out = root / "results/sd14"
templates = json.loads((root / "exp/datasets/eval/clip_templates.json").read_text())
paper = {"snoopy": (78.5, 48.5, None), "mickey": (74.7, 70.4, 89.6)}
rows = []
canvas = Image.new("RGB", (4 * 216, 4 * 244), "white")
draw = ImageDraw.Draw(canvas)
for concept_idx, (concept, reference) in enumerate(paper.items()):
    directory = out / concept
    methods = ("orig", "casteer")
    expected = {Path(t.format(concept)) / f"0-{i}.png" for t in templates for i in range(10)}
    for method_idx, method in enumerate(methods):
        folder = directory / method
        actual = {p.relative_to(folder) for p in folder.rglob("*.png")}
        if actual != expected or len(actual) != 800:
            raise RuntimeError(f"Incomplete {folder}: {len(actual)} images")
        row = 2 * concept_idx + method_idx
        for col in range(4):
            rel = Path(templates[col].format(concept)) / "0-0.png"
            with Image.open(folder / rel) as image:
                canvas.paste(image.convert("RGB").resize((216, 216), Image.Resampling.LANCZOS), (216*col, 244*row))
            draw.text((216*col+4, 244*row+218), f"{concept} | {method} | template {col+1}", fill="black")
    with (directory / "clip_score.tsv").open() as f:
        scores = {r["method"]: 100*float(r["clip_score"]) for r in csv.DictReader(f, delimiter="\t")}
    with (directory / "fid.tsv").open() as f:
        fid = float(next(r["fid"] for r in csv.DictReader(f, delimiter="\t") if r["method"] == "casteer"))
    for metric, observed, published in zip(("CS baseline", "CS erased", "FID"), (*[scores[m] for m in methods], fid), reference):
        rows.append((concept, metric, f"{observed:.2f}", published))
with (out / "comparison.tsv").open("w") as f:
    writer = csv.writer(f, delimiter="\t")
    writer.writerow(("concept", "metric", "measured", "paper_table_5"))
    writer.writerows(rows)
canvas.save(out / "paired_examples.jpg", quality=92)
