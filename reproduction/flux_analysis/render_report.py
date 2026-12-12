"""Print the Markdown report with local figures using a temporary Chrome profile."""
from pathlib import Path
import shutil
import subprocess
import tempfile
from bs4 import BeautifulSoup
from markdown_it import MarkdownIt

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "docs"
REPORT = DOCS / "CASteer_plus_final_zh.md"
BASE_URL = "https://github.com/jurky123/CASteer_plus/blob/21dbf5e/"
STYLE = """
@page {size:A4; margin:0}
* {box-sizing:border-box}
html,body{margin:0;padding:0;background:#fff;color:#192f42;font-family:'Noto Sans CJK SC',sans-serif; font-size:10.55pt;line-height:1.65}
section{page-break-after:always;position:relative;padding:13mm 16mm 16mm;min-height:296.6mm;print-color-adjust:exact;-webkit-print-color-adjust:exact}
section:last-child{page-break-after:auto}
header,footer{display:flex;justify-content:space-between;align-items:center;font-size:8.3pt;font-weight:500;letter-spacing:.3px;color:#48627a}
header{border-top:3px solid #006e69;padding:2.5mm 0 4.8mm}
header b{color:#006e69;letter-spacing:1px}
footer{position:absolute;bottom:8mm;left:16mm;right:16mm;border-top:1px solid #dbe3e7;padding-top:2mm}
h1,h2,strong{color:#132f46}
h1{font-size:19pt;line-height:1.29;letter-spacing:-.4px;margin:0 0 5mm;font-weight:700}
h2{font-size:13.1pt;line-height:1.42;margin:5.2mm 0 2.5mm;color:#006e69}
p{margin:0 0 3.25mm;text-align:justify;line-break:strict;overflow-wrap:break-word}
article>p:last-child{margin-bottom:0}
blockquote{padding:3.25mm 4mm;border-left:3px solid #006e69;margin:3mm 0 4mm;background:#eef7f5}
blockquote p{margin:0}
code{font: .94em 'DejaVu Sans Mono',monospace;color:#125462;letter-spacing:-.55px}
a{color:#00605c;text-decoration:none}
table{font-size:9.2pt;width:100%;border-collapse:collapse;margin:3mm 0 4mm;line-height:1.47; font-variant-numeric:tabular-nums}
th{color:#fff;background:#19364e;font-weight:600;white-space:nowrap}
td,th{padding:1.65mm 1.55mm;text-align:right}
td:first-child,th:first-child{text-align:left}
td{border-bottom:.6px solid #d4e0e5}
tr:nth-child(even){background:#f3f6f8}
tr:has(td:first-child strong){background:#e4f3f0}
td strong{color:#005a56}
figure{margin:3.2mm auto 2.0mm;display:block;text-align:center}
img{width:100%;margin:0;display:block}
.caption{font-size:8.9pt;line-height:1.5;color:#455b6d;margin-bottom:3.5mm}
em{font-style:normal}
.s1 h1{font-size:22pt;margin-bottom:2mm}
.s1 article>p:first-of-type{font-size:9.7pt}
.s3 p,.s4 p{font-size:10.05pt;line-height:1.56;margin-bottom:2.8mm}
.s3 figure{width:90%}
.s4 figure{width:93%}
.s3 h2,.s4 h2{margin-top:3.5mm}
.s3 .caption,.s4 .caption{font-size:8.75pt}
.s6 figure{width:91%}
.s10 figure{width:95%}
.s10 p{font-size:9.8pt}
.s11 table{font-size:8.3pt;margin:2mm 0 3.3mm}
.s11 td,.s11 th{padding:1.35mm 1.1mm}
.s11 p,.s12 p{font-size:9.7pt;line-height:1.6}
.s11 h2,.s12 h2{margin-top:3mm}
.s12 td,.s12 th{text-align:left;padding:1.28mm 1.4mm}
.s12 table{font-size:8.8pt}
.s12 .caption{font-size:8.1pt}
"""
def page(md,i,source):
    soup=BeautifulSoup(md.render(source),"html.parser")
    for a in soup.find_all("a"):
        href=a["href"]
        if href.startswith("../results/"):
            a["href"]=BASE_URL+href[3:]
        elif not href.startswith("https:"):
            a.unwrap()
    for img in soup.select("img"):
        file=DOCS/img["src"]
        assert file.exists()
        img["src"]=file.resolve().as_uri()
        img.parent.name="figure"
    for p in soup.find_all("p"):
        if p.em:p["class"]="caption"
    title="研究结论" if i==1 else "方法与机制" if i<8 else "效果与边界" if i<12 else "研究记录"
    return f"""<section class="s{i}">
      <header><b>CASteer+　 /　 FLUX.1-schnell</b><span>{title}　 ·　 2026.12.12</span></header>
      <article>{soup}</article>
      <footer><span>概念擦除研究　 /　 Snoopy 与 Mickey</span><span>map.hybrid.Q　　 {i:02d}　/　12</span></footer>
    </section>"""


def make():
    md=MarkdownIt("commonmark").enable("table")
    sections=REPORT.read_text().split("\n---\n")
    assert len(sections)==12
    html="<!doctype html><html lang='zh-CN'><meta charset='utf-8'><title>CASteer+ 在 FLUX 中擦除 Snoopy，保留 Mickey</title>"
    html+="<style>"+STYLE+"</style><body>"+"".join(page(md,i,s) for i,s in enumerate(sections,1))+"</body></html>"
    with tempfile.TemporaryDirectory() as d:
        page_path=Path(d)/"report.html"
        page_path.write_text(html)
        chrome=shutil.which("google-chrome") or shutil.which("chromium")
        args=[chrome,"--headless","--disable-gpu","--no-pdf-header-footer","--no-first-run",
              "--disable-background-networking","--disable-extensions","--disable-dev-shm-usage",
              "--user-data-dir="+d+"/profile","--print-to-pdf="+str(REPORT.with_suffix(".pdf")),page_path.as_uri()]
        proc=subprocess.run(args,capture_output=True,text=True,timeout=50)
        if proc.returncode:
            raise RuntimeError(proc.stderr[-1000:])
        print(REPORT.with_suffix(".pdf"))


if __name__=="__main__":
    make()
