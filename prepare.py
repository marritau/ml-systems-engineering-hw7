"""Download portable engines and GGUF files into the disposable .runtime folder."""

import argparse
import hashlib
import json
import shutil
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RUNTIME = ROOT / ".runtime"


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(url):
    request = urllib.request.Request(url, headers={"User-Agent": "hw7-benchmark"})
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.load(response)


def resolve_assets(config, bonus=False):
    assets = []
    for engine, repo, suffix in [
        ("llama", "ggml-org/llama.cpp", "bin-win-cpu-x64.zip"),
        ("ollama", "ollama/ollama", "ollama-windows-amd64.zip"),
    ]:
        tag = config[f"{engine}_tag"]
        release = read_json(f"https://api.github.com/repos/{repo}/releases/tags/{tag}")
        matches = [a for a in release["assets"] if a["name"].endswith(suffix)]
        if len(matches) != 1:
            raise ValueError(f"Cannot identify portable {engine} archive for {tag}")
        asset = matches[0]
        assets.append(
            {
                "path": f"downloads/{asset['name']}",
                "url": asset["browser_download_url"],
                "sha256": (asset.get("digest") or "").removeprefix("sha256:") or None,
                "extract_to": engine,
                "tag": tag,
            }
        )
    model = read_json(
        f"https://huggingface.co/api/models/{config['model_repo']}?blobs=true"
    )
    quants = ["q4_k_m", "q8_0"] if bonus else ["q4_k_m"]
    for quant in quants:
        name = f"qwen2.5-0.5b-instruct-{quant}.gguf"
        info = next(x for x in model["siblings"] if x["rfilename"] == name)
        assets.append(
            {
                "path": f"models/{name}",
                "url": f"https://huggingface.co/{config['model_repo']}/resolve/{model['sha']}/{name}",
                "sha256": info["lfs"]["sha256"],
                "revision": model["sha"],
            }
        )
    return assets


def extract_archive(archive, target):
    target.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as source:
        for member in source.infolist():
            resolved = (target / member.filename).resolve()
            if not resolved.is_relative_to(target.resolve()):
                raise ValueError("Archive contains a path outside its destination")
        source.extractall(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bonus", action="store_true", help="Also download Q8_0")
    args = parser.parse_args()
    config = json.loads((ROOT / "config.json").read_text())
    lock_path = ROOT / "assets.lock.json"
    if lock_path.exists():
        assets = json.loads(lock_path.read_text())
        if args.bonus and not any("q8_0.gguf" in a["path"] for a in assets):
            raise ValueError(
                "Existing lock has no bonus file; decide on bonus before preparation"
            )
    else:
        assets = resolve_assets(config, args.bonus)
        lock_path.write_text(json.dumps(assets, indent=2) + "\n")
    RUNTIME.mkdir(exist_ok=True)
    for asset in assets:
        path = RUNTIME / asset["path"]
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            temporary = path.with_suffix(path.suffix + ".part")
            print(f"Downloading {path.name}", flush=True)
            request = urllib.request.Request(
                asset["url"], headers={"User-Agent": "hw7-benchmark"}
            )
            with (
                urllib.request.urlopen(request, timeout=120) as response,
                temporary.open("wb") as out,
            ):
                shutil.copyfileobj(response, out)
            temporary.replace(path)
        digest = sha256(path)
        if asset["sha256"] and digest != asset["sha256"]:
            raise ValueError(f"Checksum mismatch: {path.name}")
        asset["sha256"] = digest
        if "extract_to" in asset:
            extract_archive(path, RUNTIME / asset["extract_to"])
        lock_path.write_text(json.dumps(assets, indent=2) + "\n")
        print(f"Verified {path.name}", flush=True)
    print("Prepared only. No engine was started.")


if __name__ == "__main__":
    main()
