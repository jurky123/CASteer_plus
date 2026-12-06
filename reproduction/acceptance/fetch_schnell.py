"""Get the publisher's FLUX.1-schnell Diffusers files; verify SHA-256."""

import argparse, concurrent.futures, hashlib, json, os, subprocess
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--model", choices=("schnell", "sd35"), default="schnell")
model = parser.parse_args().model
repo, dirname = {
    "schnell": ("black-forest-labs/FLUX.1-schnell", "flux1-schnell"),
    "sd35": ("stabilityai/stable-diffusion-3.5-medium", "sd35-medium"),
}[model]
root = Path("cache") / dirname
root.mkdir(parents=True, exist_ok=True)
meta = root / "file_manifest.json"
if not meta.exists():
    info = json.loads(
        subprocess.check_output(
            [
                "curl",
                "-fsSL",
                f"https://modelscope.cn/api/v1/models/{repo}/repo/files?Revision=master&Recursive=true",
            ]
        )
    )
    entries = [
        f
        for f in info["Data"]["Files"]
        if f["Path"] == "model_index.json"
        or (
            f["Type"] != "tree"
            and f["Path"].split("/")[0]
            in {
                "scheduler",
                "text_encoder",
                "text_encoder_2",
                "tokenizer",
                "tokenizer_2",
                "tokenizer_3",
                "text_encoder_3",
                "transformer",
                "vae",
            }
            and not f["Path"].endswith(".bin")
            and ".fp16" not in f["Path"]
        )
    ]
    meta.write_text(json.dumps(entries, indent=2))
files = json.loads(meta.read_text())


def digest(p):
    with p.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


parts = []
pending = []
for r in files:
    p = root / r["Path"]
    p.parent.mkdir(parents=True, exist_ok=True)
    if p.exists() and digest(p) == r["Sha256"]:
        continue
    source = (
        Path("cache/flux-lite/16b9373dd3d05bc5f125558f5e2b8470fbb873e8") / r["Path"]
    )
    if (
        source.exists()
        and source.stat().st_size == r["Size"]
        and digest(source) == r["Sha256"]
    ):
        os.link(source, p)
        continue
    url = f"https://modelscope.cn/models/{repo}/resolve/{r['Revision']}/{r['Path']}"
    chunks = []
    for a in range(0, r["Size"], 32 * 1024**2):
        b = min(a + 32 * 1024**2, r["Size"]) - 1
        part = Path(str(p) + f".part{a}")
        parts.append((url, a, b, part))
        chunks.append(part)
    pending.append((p, r, chunks))


def fetch(job):
    url, a, b, p = job
    if p.exists() and p.stat().st_size == b - a + 1:
        return
    for attempt in range(3):
        status = subprocess.run(
            [
                "curl",
                "-fsSL",
                "--retry",
                "2",
                "--max-time",
                "160",
                "-r",
                f"{a}-{b}",
                f"{url}?range={a}",
                "-o",
                str(p),
            ]
        )
        if status.returncode == 0 and p.stat().st_size == b - a + 1:
            return
    raise ValueError(p)


with concurrent.futures.ThreadPoolExecutor(14) as pool:
    for i, _ in enumerate(pool.map(fetch, parts)):
        if i % 100 == 0:
            print(i + 1, len(parts), flush=True)
for p, r, chunks in pending:
    tmp = p.with_suffix(p.suffix + ".joining")
    with tmp.open("wb") as dst:
        for part in chunks:
            dst.write(part.read_bytes())
    assert digest(tmp) == r["Sha256"], p
    tmp.replace(p)
    for part in chunks:
        part.unlink()
print("verified", len(files), flush=True)
