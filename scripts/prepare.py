"""Download pinned inputs, verify weights, then build GGUFs on the model drive."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

ROOT = Path(os.environ.get("SCALE_MODELS", r"D:\scale_vs_precision\models"))
TAG = "b13171"
SOURCE = ROOT / f"llama.cpp-{TAG}"
BIN = ROOT / "bin" / TAG
MODELS = {
    "1.7B": "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e",
    "4B": "1cfa9a7208912126459214e8b04321603b3df60c",
}
DATASETS = {
    "hellaswag": ("Rowan/hellaswag", "218ec52e09a7e7462a5400043bb9a69a41d06b76", "data/validation-00000-of-00001.parquet"),
    "gsm8k": ("openai/gsm8k", "740312add88f781978c0658806c59bc2815b9866", "main/test-00000-of-00001.parquet"),
}


def metadata(url):
    return json.loads(subprocess.check_output(["curl.exe", "-fsSL", "--retry", "3", url]))


def download(url, path, digest=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        return
    part = path.with_name(path.name + ".partial")
    print("Downloading", path.name, flush=True)
    subprocess.run(["curl.exe", "-fsSL", "--retry", "4", "--connect-timeout", "20",
                    "--speed-limit", "32768", "--speed-time", "45",
                    "-C", "-", "-o", str(part), url], check=True)
    if digest:
        with part.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                part.unlink()
                raise ValueError(f"SHA-256 mismatch for {path}")
    part.replace(path)


def download_tools_and_data():
    gh = "https://github.com/ggml-org/llama.cpp"
    release = metadata(f"https://api.github.com/repos/ggml-org/llama.cpp/releases/tags/{TAG}")
    for asset in release["assets"]:
        if not asset["name"].endswith("win-cuda-12.4-x64.zip"):
            continue
        archive = ROOT / "downloads" / asset["name"]
        download(asset["browser_download_url"], archive, asset["digest"].removeprefix("sha256:"))
        with zipfile.ZipFile(archive) as z:
            BIN.mkdir(parents=True, exist_ok=True)
            for member in z.infolist():
                target = BIN / Path(member.filename).name
                if target.suffix.lower() in {".dll", ".exe"} and not target.exists():
                    with z.open(member) as src, target.open("wb") as dst:
                        shutil.copyfileobj(src, dst)
    archive = ROOT / "downloads" / f"source-{TAG}.zip"
    download(f"{gh}/archive/refs/tags/{TAG}.zip", archive)
    if not SOURCE.exists():
        with zipfile.ZipFile(archive) as z:
            z.extractall(ROOT)
    for task, (repo, revision, filename) in DATASETS.items():
        download(f"https://huggingface.co/datasets/{repo}/resolve/{revision}/{filename}", ROOT / f"{task}.parquet")


def download_models(sizes):
    for size in sizes:
        revision = MODELS[size]
        name = f"Qwen3-{size}"
        repo = f"Qwen/{name}"
        listing = metadata(f"https://huggingface.co/api/models/{repo}/revision/{revision}?blobs=true")
        for file in listing["siblings"]:
            filename = file["rfilename"]
            if "/" in filename or not filename.endswith((".json", ".safetensors", ".txt", ".jinja")):
                continue
            download(f"https://huggingface.co/{repo}/resolve/{revision}/{filename}",
                     ROOT / name / filename, file.get("lfs", {}).get("sha256"))


def convert(sizes):
    for size in sizes:
        name = f"Qwen3-{size}"
        ref = ROOT / f"{name}-BF16.gguf"
        if not ref.exists():
            tmp = ref.with_suffix(".partial.gguf")
            subprocess.run([sys.executable, str(SOURCE / "convert_hf_to_gguf.py"), str(ROOT / name),
                            "--outtype", "bf16", "--outfile", str(tmp)], check=True)
            tmp.replace(ref)
        for fmt in (["Q4_K_M", "Q6_K"] if size == "4B" else ["Q4_K_M"]):
            path = ROOT / f"{name}-{fmt}.gguf"
            if not path.exists():
                tmp = path.with_suffix(".partial.gguf")
                subprocess.run([str(BIN / "llama-quantize.exe"), str(ref), str(tmp), fmt], check=True)
                tmp.replace(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["download", "convert"])
    parser.add_argument("--size", choices=list(MODELS))
    args = parser.parse_args()
    sizes = [args.size] if args.size else MODELS
    if args.action == "download":
        if not args.size:
            download_tools_and_data()
        download_models(sizes)
    else:
        convert(sizes)
