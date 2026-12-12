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


def check_sd(body):
    from reproduction.sd_course.summarize import audit
    from reproduction.sd_course.supplement import dataset, verify
    sd = {r["method"]:r for r in audit(dataset("images"))}
    verify()
    titles={"casteer":"原版 CASteer","map.off":"只换 Map","map.off.Q":"Map + Q，无门",
            "map.hybrid":"Map + Hybrid","map.hybrid.Q":"Map + Hybrid + Q",
            "map.hybrid.filter":"Map + Hybrid + 硬筛选"}
    for key, title in titles.items():
        r=sd[key]
        pairs=[("joint","mixed_n"), ("mixed_keep","mixed_m_n"),("explicit_residual","explicit_n"),
               ("explicit_dog_only","explicit_n"),("implicit_residual","implicit_n")]
        cells=[title]+[str(r[k])+"/"+str(r[d]) for k,d in pairs]
        assert "| " + " | ".join(cells) + " |" in body, cells
    for key,title in [("casteer","原版 CASteer"),("map.literal.Q","只用词门"),("map.old.Q","旧门"),("map.hybrid.Q","Hybrid.Q")]:
        r=sd[key]
        cells=[title, f"{r['implicit_residual']}/{r['implicit_n']}", f"{r['implicit_cs']:.2f}",
               f"{r['retain_keep']}/{r['retain_n']}",f"{r['retain_m_mae']:.2f}",
               f"{r['mickey_fid']:.2f}",f"{r['negative_cosine']:.4f}"]
        assert "| " + " | ".join(cells) + " |" in body, cells
    c=[x for x in dataset("conflicts") if x["kind"]=="explicit" and x["method"]=="map.hybrid.Q"
       and x["original_dog"]=="0" and x["new_dog"]=="1"]
    assert (len(c),sum(float(x["delta_cs"])>0 for x in c))==(13,12)
    assert len(dataset("pairs"))==50 and sum(int(x["keep"]) for x in dataset("pairs"))==24
    assert [r["seed"] for r in dataset("noun_summary") if r["seed"] in ("26121402","26121500")]==["26121402","26121500"]
    assert len([r for r in dataset("noun_summary") if r["native"] in "BD"])==7
    for r in dataset("trace_summary"):
        if r["kind"] in ("mixed","retain","unrelated"):
            assert f"{100*float(r['positive_fraction']):.1f}%" in body
    assert all(f"{float(r['mean_s']):.3f}" in body for r in dataset("time_summary") if r["method"] in ("map.old.Q","map.hybrid.Q","casteer"))
    with ZipFile(DOCS / "CASteer_plus_SD_results_zh.xlsx") as book:
        assert book.testzip() is None
        for i,n in enumerate((10,10,5,6,50,1920,16),1):
            sheet=ET.fromstring(book.read(f"xl/worksheets/sheet{i}.xml"))
            assert len(sheet.findall(".//{*}sheetData/{*}row")) == n+4
    import json
    gallery=(DOCS / "CASteer_plus_SD_gallery_zh.html").read_text()
    data=json.loads(gallery.split('id="data">',1)[1].split('</script>',1)[0])
    assert len(data["images"])==1748 and len(data["cases"])==258
    for name in ("images","matched","noun"):
        for row in dataset(name):
            key=f"{row.get('kind','noun')}-{row['template']}-{row['draw']}"
            item=data["cases"][key]
            v=item["results"][row["method"]]
            assert v['label']==row['labels'] and v['dog']==row['dogs'] and item['prompt']==row['prompt']
            assert v['s']==round(float(row['snoopy']),2) and v['m']==round(float(row['mickey']),2)
            assert data['images'][v['image']].startswith("Ukl")
    print("SD verified: 1,920 rows, 1,536 distinct renders, 7 worksheets and 1,748 previews.")


def normalized(text):
    return re.sub(r"\s+", "", text)


def documents(check_pdf):
    for p in (PAPER, NOTES, Path(__file__).with_name("README.md")):
        for rel in re.findall(r"\]\(([^)]+)\)", p.read_text()):
            if not rel.startswith(("https:", "#")):
                assert (p.parent / rel.split("?")[0]).exists(), (p, rel)
    notes = NOTES.read_text()
    sections = notes.split("\n## ")[1:]
    assert len(sections) == 21 and sum(map(int,re.findall(r"约 (\d+) 秒",notes))) == 720
    with ZipFile(DECK) as z:
        assert z.testzip() is None
        assert len([p for p in z.namelist() if re.fullmatch("ppt/slides/slide[0-9]+.xml",p)]) == len(sections)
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
                    assert len(pdf.embfile_names())==8
                    for fn in pdf.embfile_names():
                        p = DOCS / fn if fn.endswith(".xlsx") else (DOCS / "flux_final/figures" / fn if fn.endswith(".jpg") else ROOT / "results/sd_course" / fn)
                        assert pdf.embfile_get(fn)==p.read_bytes(), fn
                print(src.with_suffix(".pdf").name, len(pdf), "pages verified")
    print("Relative links and all slide notes verified.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pdf", action="store_true")
    args = parser.parse_args()
    body = PAPER.read_text().replace("**","")
    check_counts(body)
    check_images(body)
    check_sd(body)
    documents(args.pdf)
