"""Fetch the pinned public Diffusers checkpoint, verifying each large file."""

import concurrent.futures
import hashlib
import json
import subprocess
from pathlib import Path

repo = "Freepik/flux.1-lite-8B"
rev = "16b9373dd3d05bc5f125558f5e2b8470fbb873e8"
root = Path("cache/flux-lite") / rev
meta = json.loads(
    subprocess.check_output(
        [
            "curl",
            "-fsSL",
            f"https://huggingface.co/api/models/{repo}/revision/{rev}?blobs=true",
        ]
    )
)


def fetch(f):
    name = f["rfilename"]
    dest = root / name
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size == f["size"]:
        return
    url = f"https://huggingface.co/{repo}/resolve/{rev}/{name}"
    temp = dest.with_suffix(dest.suffix + ".part")
    subprocess.run(["curl", "-fsSL", "--retry", "3", url, "-o", str(temp)], check=True)
    if temp.stat().st_size != f["size"]:
        raise ValueError(name)
    if "lfs" in f:
        with temp.open("rb") as stream:
            assert (
                hashlib.file_digest(stream, "sha256").hexdigest() == f["lfs"]["sha256"]
            ), name
    temp.rename(dest)
    print(name, f["size"], flush=True)


files = [
    f
    for f in meta["siblings"]
    if f["rfilename"] == "model_index.json"
    or f["rfilename"].split("/")[0]
    in {
        "scheduler",
        "text_encoder",
        "text_encoder_2",
        "tokenizer",
        "tokenizer_2",
        "transformer",
        "vae",
    }
]
with concurrent.futures.ThreadPoolExecutor(8) as pool:
    list(pool.map(fetch, files))
