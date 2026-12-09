"""Package current source, instructions and small pilot evidence; exclude weights."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import zipfile

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        raise SystemExit("Archive already exists; choose a new filename")
    files = {}
    for directory in ("reproduction", "tests", "docs", "tools"):
        for path in (ROOT / directory).rglob("*"):
            if path.is_file() and "__pycache__" not in path.parts and path.suffix in (".py", ".json", ".md", ".txt", ".sh", ".patch", ".yml", ".yaml"):
                files["CASteer_plus/" + path.relative_to(ROOT).as_posix()] = path.read_bytes()
    for relative in ("README.md", ".gitignore", ".gitmodules", "core", "scripts", "exp", "imagenet_classes.txt", "baseline/prepare.sh", "baseline/compatibility.patch"):
        path = ROOT / relative
        if path.is_file():
            files["CASteer_plus/" + relative] = path.read_bytes()
    for path in (ROOT / "results/local_smoke/run02").glob("*"):
        if path.is_file() and path.suffix in (".json", ".csv", ".jpg") and path.name != "preview_first3.jpg":
            files["CASteer_plus/" + path.relative_to(ROOT).as_posix()] = path.read_bytes()
    for relative in ("results/scale/RESULTS.md", "results/refine/RESULTS.md", "results/acceptance/environment.json"):
        path = ROOT / relative
        if path.is_file():
            files["CASteer_plus/" + relative] = path.read_bytes()
    for name in ("casteer_plus_review_zh.md", "casteer_plus_improvement_plan_zh.md"):
        path = ROOT.parent / "docs" / name
        if path.exists():
            files["docs/" + name] = path.read_bytes()
    files["START_HERE.md"] = (
        "# CASteer H200 experiment handoff\n\n"
        "Enter CASteer_plus and ask Codex to read docs/CODEX_EXPERIMENT_RUNBOOK_zh.md.\n\n"
        "The package contains current uncommitted source, a complete formal configuration, "
        "a machine-readable protocol, result contracts and local pilot evidence. "
        "The formal multi-GPU runner is NOT implemented yet: the runbook assigns that adaptation "
        "and its checks to the receiving Codex before the formal experiment. "
        "No formal H200 results or model weights are included. "
        "Do not run the 4,800-case configuration through the old smoke --stage all entry point.\n\n"
        "Verify HANDOFF_MANIFEST.json before modifying source. Historical results are excerpts, "
        "not the full upstream archive. Legacy root links may require baseline preparation; "
        "the portable SD runner does not depend on those links.\n"
    ).encode("utf-8")
    manifest = {
        "created_date": "2026-12-09",
        "purpose": "remote Codex instructions and current source; formal execution not performed",
        "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "git_status": subprocess.check_output(["git", "status", "--short"], cwd=ROOT, text=True),
        "archive_paths_are_relative_to_extraction_root": True,
        "files": {name: {"sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)} for name, data in sorted(files.items())},
        "excluded": [".git", "model weights", "fit.pt and reference trajectories", "full historical image archive", "Python environment", "credentials"],
    }
    files["CASteer_plus/HANDOFF_MANIFEST.json"] = (json.dumps(manifest, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, "x", compression=zipfile.ZIP_DEFLATED) as z:
        for name, data in sorted(files.items()):
            z.writestr(name, data)
    with zipfile.ZipFile(output) as z:
        assert z.testzip() is None
        for name, entry in manifest["files"].items():
            assert hashlib.sha256(z.read(name)).hexdigest() == entry["sha256"]
    archive_sha = hashlib.sha256(output.read_bytes()).hexdigest()
    output.with_suffix(output.suffix + ".sha256").write_text(archive_sha + "  " + output.name + "\n", encoding="utf-8")
    print(json.dumps({"archive": str(output), "files": len(files), "bytes": output.stat().st_size,
                      "sha256": archive_sha, "verified": True}, indent=2))


if __name__ == "__main__":
    main()
