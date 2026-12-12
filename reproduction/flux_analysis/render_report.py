"""Typeset the course report and validate every page before replacing the PDF."""
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

from bs4 import BeautifulSoup
from markdown_it import MarkdownIt
import pymupdf

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "docs"
REPORT = DOCS / "CASteer_plus_final_zh.md"
REPO = "https://github.com/jurky123/CASteer_plus/blob/"
DATA_COMMIT = "8d3f6bbcff935431a19ecce8dfa75e77a305d527"
STYLE = """
@page {size:A4; margin:0}
* {box-sizing:border-box}
html,body{margin:0;padding:0;background:#fff;color:#192f42;font-family:'Noto Sans CJK SC',sans-serif;font-size:10.5pt;line-height:1.6}
section{break-after:page;position:relative;padding:12mm 16mm 18mm;min-height:296.6mm;print-color-adjust:exact;-webkit-print-color-adjust:exact}
section:last-child{break-after:auto}
header,footer{display:flex;justify-content:space-between;align-items:center;font-size:8.3pt;font-weight:500;letter-spacing:.3px;color:#48627a}
header{border-top:3px solid #006e69;padding:2.45mm 0 4.5mm}
header b{color:#006e69;letter-spacing:.6px}
footer{position:absolute;bottom:7.5mm;left:16mm;right:16mm;border-top:1px solid #dbe3e7;padding-top:1.9mm}
footer b{font-family:'DejaVu Sans',sans-serif;letter-spacing:.5pt;color:#006e69}
h1,h2,strong{color:#132f46}
h1{font-size:18.8pt;line-height:1.31;letter-spacing:-.35px;margin:0 0 5mm;font-weight:700}
h2{font-size:12.7pt;line-height:1.45;margin:4.35mm 0 2.25mm;color:#006e69}
p{margin:0 0 3.05mm;text-align:justify;line-break:strict;overflow-wrap:break-word}
article>p:last-child{margin-bottom:0}
blockquote{padding:3mm 4mm;border-left:3px solid #006e69;margin:3mm 0 3.8mm;background:#eef7f5}
blockquote p{margin:0}
code{font: .92em 'DejaVu Sans Mono',monospace;color:#125462;letter-spacing:-.55px}
a{color:#00605c;text-decoration:none}
table{font-size:9.35pt;width:100%;border-collapse:collapse;margin:3mm 0 4mm;line-height:1.46;font-variant-numeric:tabular-nums}
th{color:#fff;background:#19364e;font-weight:600;white-space:nowrap}
td,th{padding:1.55mm 1.6mm;text-align:left}
td{border-bottom:.6px solid #d4e0e5}
tr:nth-child(even){background:#f3f6f8}
tr:has(td:first-child strong){background:#e4f3f0}
td strong{color:#005a56}
figure{margin:3mm auto 1.9mm;display:block;text-align:center}
img{width:100%;margin:0;display:block}
.caption{font-size:8.9pt;line-height:1.48;color:#455b6d;margin-bottom:3.3mm}
em{font-style:normal}
.s1 h1{font-size:21.5pt;margin-bottom:2.7mm;letter-spacing:-.7px}
.s1 article>p:first-of-type{font-size:9.8pt}
.s2 td:first-child,.s3 td:first-child,.s4 td:first-child,.s11 td:first-child,.s19 td:first-child,.s21 td:first-child{white-space:nowrap}
.s7 figure,.s10 figure{width:92%}
.s9 figure{width:91%}
.s16 figure{width:94%}
.s17 figure,.s18 figure{width:90%}
.s11 table,.s12 table,.s13 table,.s18 table,.s19 table,.s21 table,.s23 table{font-size:8.9pt}
.s11 td,.s11 th,.s19 td,.s19 th,.s21 td,.s21 th,.s23 td,.s23 th{padding:1.3mm 1.35mm}
.s19 p,.s20 p,.s21 p,.s22 p,.s23 p{font-size:10.0pt}
.s19 p.caption,.s20 p.caption,.s21 p.caption,.s22 p.caption,.s23 p.caption{font-size:8.5pt}
.s20 figure{width:82%}
.s22 figure{width:87%}
.s23 article>table:first-of-type td:first-child{width:29%}
.s23 article>table:first-of-type tr:has(td:first-child strong){background:#fff}
.s23 article>table:first-of-type tr:nth-child(even){background:#f3f6f8}
.s23 article>table:first-of-type td:nth-child(2){width:27%}
"""
GROUPS = {
    1: "任务定义", 2: "实验设计", 3: "评价方法", 5: "原始方法", 6: "方法改进",
    11: "开发集消融", 12: "正式测试", 14: "结果解读", 16: "案例讨论",
    17: "机制分析", 19: "SD 补充实验", 22: "指标与反例", 23: "总结与复核",
}


def page(md, i, source, total):
    soup = BeautifulSoup(md.render(source), "html.parser")
    title = soup.h1.get_text()
    for a in soup.find_all("a"):
        href = a["href"]
        if href.startswith("https://"):
            continue
        dest = (DOCS / href).resolve()
        if not dest.is_file():
            raise FileNotFoundError(dest)
        rel = dest.relative_to(ROOT).as_posix()
        if rel.startswith(("results/sd_course/", "docs/flux_final/figures/sd_", "docs/CASteer_plus_SD_")):
            a.name = "span"
            del a["href"]
            continue
        version = "main" if rel.startswith("reproduction/") else DATA_COMMIT
        a["href"] = f"{REPO}{version}/{rel}"
    for img in soup.select("img"):
        file = DOCS / img["src"]
        if not file.is_file():
            raise FileNotFoundError(file)
        img["src"] = file.resolve().as_uri()
        img.parent.name = "figure"
    for p in soup.find_all("p"):
        if p.em:
            p["class"] = "caption"
    group = GROUPS[max(k for k in GROUPS if k <= i)]
    model = "SD 1.4" if 19 <= i <= 22 else ("FLUX 与 SD" if i in (1, 5, 23) else "FLUX.1-schnell")
    return title, f"""<section class="s{i}">
      <header><b>CASteer+　 /　 课程项目报告</b><span>{group}　 ·　 {model}</span></header>
      <article>{soup}</article>
      <footer><span>概念擦除　 /　 Snoopy 与 Mickey</span><b>{i:02d}　 /　 {total:02d}</b></footer>
    </section>"""


def make():
    md = MarkdownIt("commonmark").enable("table")
    sections = REPORT.read_text().split("\n---\n")
    pages = [page(md, i, s, len(sections)) for i, s in enumerate(sections, 1)]
    html = "<!doctype html><html lang='zh-CN'><meta charset='utf-8'><title>CASteer+ 课程项目报告</title>"
    html += "<style>" + STYLE + "</style><body>" + "".join(h for _, h in pages) + "</body></html>"
    chrome = shutil.which("google-chrome") or shutil.which("chromium")
    if chrome is None:
        raise RuntimeError("Install Chrome or Chromium to render the report.")
    with tempfile.TemporaryDirectory() as d:
        source = Path(d) / "course.html"
        target = Path(d) / "course.pdf"
        source.write_text(html)
        args = [chrome, "--headless", "--disable-gpu", "--no-pdf-header-footer", "--no-first-run",
                "--disable-background-networking", "--disable-extensions", "--disable-dev-shm-usage",
                "--user-data-dir=" + d + "/profile", "--print-to-pdf=" + str(target), source.as_uri()]
        proc = subprocess.run(args, capture_output=True, text=True, timeout=80)
        if proc.returncode or not target.exists():
            raise RuntimeError(proc.stderr[-1000:])
        with pymupdf.open(target) as doc:
            for i, p in enumerate(doc, 1):
                body = [b for b in p.get_text("blocks") if 49 < b[1] < 784]
                bottom = max((b[3] for b in body), default=0)
                print(f"{i:02}: bottom {bottom:5.1f} pt | {p.get_text()[:47].replace(chr(10), ' ')}")
            if len(doc) != len(pages):
                raise ValueError(f"Expected {len(pages)} pages, got {len(doc)}. Inspect page breaks.")
            for i, p in enumerate(doc, 1):
                if f"{i:02}/{len(doc):02}" not in re.sub(r"\s", "", p.get_text()):
                    raise ValueError(f"Missing footer on page {i}")
            doc.set_toc([[1, title, i] for i, (title, _) in enumerate(pages, 1)])
            doc.set_metadata(dict(title="CASteer+ 课程项目报告｜FLUX 与 SD 中的选择性概念擦除",
                                  subject="文本生成图像中的选择性概念擦除", author="CASteer+"))
            for path in [DOCS / "CASteer_plus_SD_results_zh.xlsx",
                         DOCS / "flux_final/figures/sd_all_mixed.jpg",
                         *(ROOT / "results/sd_course" / f"{k}.csv" for k in
                           ("summary", "images", "paired", "matched_summary", "noun_summary", "trace_summary"))]:
                doc.embfile_add(path.name, path.read_bytes(), filename=path.name)
            doc.save(REPORT.with_suffix(".pdf"), garbage=4, deflate=True)
            print(REPORT.with_suffix(".pdf"))


if __name__ == "__main__":
    make()
