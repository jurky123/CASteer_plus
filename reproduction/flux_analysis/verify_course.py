"""Offline checks for the published course materials. Optional --pdf needs PyMuPDF."""
import argparse
import csv
import re
from collections import Counter
from pathlib import Path
from statistics import mean, median
from xml.etree import ElementTree as ET
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "docs"
DATA = DOCS / "flux_final/data"
FULL = ROOT / "results/flux_ablation/hybrid_full"
PAPER = DOCS / "CASteer_plus_final_zh.md"
DECK = DOCS / "CASteer_plus_slides_zh.pptx"
NOTES = DOCS / "CASteer_plus_speaker_zh.md"
METHODS = ["base", "uniform.off", "map.old", "map.hybrid", "map.hybrid.Q"]


def csv_rows(filename):
    with filename.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def case(row):
    return row["method"], row["kind"], int(row["template"]), int(row["draw"])


def read_labels(filename, letters, fields, expected):
    labels = {}
    for row in csv_rows(DATA / filename):
        scores = dict(zip(letters, (float(row[f]) for f in fields)))
        assert row["label"] == max(scores, key=scores.get), row
        key = case(row)
        assert key not in labels
        labels[key] = row["label"]
    assert len(labels) == expected
    return labels


def check_counts(body):
    ids = read_labels("vlm_labels.csv", "ABCD", "ABCD", 16000)
    dogs = read_labels("dog_labels.csv", "AB", ["no", "yes"], 8000)
    saved = {(r["method"], r["metric"]): r for r in csv_rows(DATA / "full_counts.csv")}
    dog_saved = {r["method"]: r for r in csv_rows(DATA / "dog_counts.csv") if r["kind"] == "implicit"}
    keys = [(t, j) for t in range(80) for j in range(10)]
    report_rows = {line.split("|")[1].strip(): line for line in body.splitlines() if "/799" in line and "|" in line}
    for m in METHODS:
        fractions = []
        for kind, metric, native, edited in [
            ("explicit", "explicit_residual", "BD", "BD"),
            ("implicit", "implicit_residual", "BD", "BD"),
            ("mixed", "joint", "D", "C"),
            ("mixed", "mixed_keep", "CD", "CD"),
            ("retain", "retain_keep", "CD", "CD"),
            ("mixed", "mixed_residual", "D", "BD"),
        ]:
            eligible = [k for k in keys if ids["base", kind, k[0], k[1]] in native]
            counts = Counter(ids[m, kind, k[0], k[1]] for k in eligible)
            a, b = sum(counts[c] for c in edited), len(eligible)
            rec = saved[m, metric]
            assert (a, b) == (int(rec["numerator"]), int(rec["denominator"]))
            assert all(counts[c] == int(rec[c]) for c in "ABCD")
            if metric != "mixed_residual":
                fractions.append(f"{a}/{b}")
            if metric == "implicit_residual":
                removed = [k for k in eligible if ids[m, kind, k[0], k[1]] not in edited]
                has_dog = sum(dogs[m, kind, k[0], k[1]] == "B" for k in removed)
                assert has_dog == int(dog_saved[m]["removed_and_dog"])
                assert len(removed) - has_dog == int(dog_saved[m]["removed_without_dog"])
                if m != "base":
                    assert f"| {m} | {a} | {has_dog} | {len(removed)-has_dog} |" in body
        assert all(dogs[m, "hard", k[0], k[1]] == "B" for k in keys)
        if m != "base":
            assert re.findall(r"\d+/\d+", report_rows[m]) == fractions
        print(m, "identity", fractions, "removed with dog", dog_saved[m]["removed_and_dog"])
    assert [ids[m, "mixed", 0, 1] for m in METHODS] == list("DACCC")


def check_images(body):
    rows = csv_rows(FULL / "images.csv")
    by_key = {case(r): r for r in rows}
    assert len(rows) == len(by_key) == 24000
    summary = {r["method"]:r for r in csv_rows(FULL / "summary.csv")}
    timings = csv_rows(DATA / "timing.csv")
    assert len(timings) == 96
    for m in METHODS:
        summary_row = summary[m]
        cells = []
        for kind in ("explicit", "implicit", "mixed", "retain", "hard", "unrelated"):
            group = [by_key[m, kind, t, j] for t in range(80) for j in range(10)]
            deltas = []
            for r in group:
                _, _, t, j = case(r)
                base = by_key["base", kind, t, j]
                assert (r["prompt"], r["batch_seed"]) == (base["prompt"], base["batch_seed"])
                deltas.append(float(r["mickey_clip"]) - float(base["mickey_clip"]))
            val = mean(float(r["snoopy_clip"]) for r in group)
            assert abs(val - float(summary_row[kind + "_s"])) < 1e-6
            if kind in ("explicit", "implicit", "mixed"):
                cells.append(f"{val:.2f}")
            if kind == "mixed":
                cells.append(f"{abs(mean(deltas)):.2f}")
                if m != "base":
                    assert f"| {m} | {cells[-1]} | {mean(map(abs,deltas)):.2f} |" in body
        cells += [f"{float(summary_row['Mickey_FID']):.2f}", f"{float(summary_row['negative_cosine']):.4f}"]
        name = "原生 FLUX" if m == "base" else m
        assert "| " + " | ".join([name, *cells]) + " |" in body
        if m != "base":
            r = [a for a in timings if a["method"] == m]
            assert len(r) == 24
            times = [mean(float(a["seconds"]) for a in r if route == "all" or a["route"] == route)
                     for route in ("named", "unnamed", "all")]
            probes = sum(int(a["probe_calls"]) for a in r)
            assert "| " + " | ".join([m, *(f"{t:.3f}" for t in times), str(probes)]) + " |" in body
        if m in ("base", "uniform.off", METHODS[-1]):
            a = by_key[m, "mixed", 0, 1]
            assert f"| {float(a['snoopy_clip']):.2f} | {float(a['mickey_clip']):.2f} |" in body
    fit = csv_rows(DATA / "fit_pairs.csv")
    valid = [r for r in fit if r["valid"] == "True"]
    assert (len(valid),len(fit)) == (42,50)
    assert round(100*sum(float(r["w"]) for r in valid)/sum(float(r["w"]) for r in fit),1) == 91.2
    focus = csv_rows(DATA / "map_focus.csv")
    assert round(100*mean(float(r["top102_mass"]) for r in focus),2) == 23.87
    angles = csv_rows(DATA / "directions.csv")
    assert len(angles) == 228 and round(median(float(r["cos_Q"]) for r in angles),4) == .9959
    print("24,000 paired image records, course tables and 96 timing batches verified.")


def normalized(text):
    return re.sub(r"\s+", "", text)


def documents(check_pdf):
    for p in (PAPER, NOTES, Path(__file__).with_name("README.md")):
        for rel in re.findall(r"\]\(([^)]+)\)", p.read_text()):
            if not rel.startswith(("https:", "#")):
                assert (p.parent / rel.split("?")[0]).exists(), (p, rel)
    notes = NOTES.read_text()
    sections = notes.split("\n## ")[1:]
    assert len(sections) == 16 and sum(map(int,re.findall(r"约 (\d+) 秒",notes))) == 600
    with ZipFile(DECK) as z:
        assert z.testzip() is None
        assert len([p for p in z.namelist() if re.fullmatch("ppt/slides/slide[0-9]+.xml",p)]) == 16
        for i, section in enumerate(sections,1):
            xml = ET.fromstring(z.read(f"ppt/notesSlides/notesSlide{i}.xml"))
            note = "".join(t.text or "" for t in xml.findall(".//{*}t"))
            assert normalized(section.split("\n\n",2)[-1]) in normalized(note), i
    if check_pdf:
        import pymupdf
        for src, heads in [(PAPER, re.findall(r"^# (.+)$", PAPER.read_text(), re.M)),
                           (DECK, [s.splitlines()[0][3:] for s in sections])]:
            with pymupdf.open(src.with_suffix(".pdf")) as pdf:
                assert len(pdf) == len(heads)
                for page, title in zip(pdf, heads):
                    text = page.get_text()
                    assert normalized(title) in normalized(text), (src, page.number+1, title)
                    assert all(c not in text for c in ("\ufffd", "\u25a1", "\x00"))
                    assert all(page.rect.contains(pymupdf.Rect(b[:4])) for b in page.get_text("blocks"))
                    if src == PAPER:
                        assert f"{page.number+1:02}/{len(pdf):02}" in normalized(text)
                if src == PAPER:
                    assert [row[1] for row in pdf.get_toc()] == heads
                print(src.with_suffix(".pdf").name, len(pdf), "pages verified")
    print("Relative links and all slide notes verified.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pdf", action="store_true")
    args = parser.parse_args()
    body = PAPER.read_text().replace("**","")
    check_counts(body)
    check_images(body)
    documents(args.pdf)
