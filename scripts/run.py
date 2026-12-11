"""Run matched examples through a local llama.cpp server, one GGUF at a time."""
import argparse
from contextlib import contextmanager
from decimal import Decimal
import hashlib
import json
import os
from pathlib import Path
import re
import random
import socket
import subprocess
import threading
import time

import pyarrow.parquet as pq
import requests

from prepare import BIN, DATASETS, ROOT, TAG

VARIANTS = ["1.7B-BF16", "1.7B-Q4_K_M", "4B-Q6_K", "4B-Q4_K_M", "4B-BF16"]
COUNTS = {"hellaswag": 10042, "gsm8k": 1319}
SAMPLE_COUNTS = {"hellaswag": 1000, "gsm8k": 400}
SAMPLE_SEED = 42
CONTEXT = 1024
PROJECT = Path(__file__).resolve().parents[1]
RESULTS = Path(os.environ.get("SCALE_RESULTS", PROJECT / "results"))
NUMBER = r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
SERVER_OPTIONS = ("-c", str(CONTEXT), "-np", "1", "--device", "CUDA0", "--fit", "off",
                  "-ctk", "f16", "-ctv", "f16")


def dump(path, obj):
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def prompt_for(task, item):
    if task == "hellaswag":
        options = "\n".join(f"{label}. {s}" for label, s in zip("ABCD", item["endings"], strict=True))
        return f"Choose the most plausible ending. Answer with its letter only.\n\n{item['ctx']}\n{options}"
    return (
        "Solve the problem with brief calculations. End with #### and the final number on its own line.\n"
        "Example: Three boxes each hold five pens. How many pens are there?\n"
        "3 × 5 = 15.\n#### 15\n\n"
        f"{item['question']}"
    )


def score(task, item, answer, truncated):
    answer = answer.strip()
    if task == "hellaswag":
        gold = "ABCD"[int(item["label"])]
        return gold, answer == gold
    gold = item["answer"].rsplit("####", 1)[1].strip().replace(",", "")
    final = re.fullmatch(rf"(?:####[ \t]*)?({NUMBER})", answer.rsplit("\n", 1)[-1].strip())
    valid = final is not None and not truncated
    return gold, valid and Decimal(final[1].replace(",", "")) == Decimal(gold)


def read_jsonl(path, repair=False):
    if not path.exists():
        return []
    # A killed run can leave its final line incomplete. Only newline-terminated
    # records count as committed, so the next run repeats that example.
    with path.open("rb+" if repair else "rb") as f:
        rows = []
        while line := f.readline():
            if not line.endswith(b"\n"):
                if repair:
                    f.seek(-len(line), 1)
                    f.truncate()
                break
            rows.append(json.loads(line))
    return rows


def read_rows(path, repair=False):
    rows = read_jsonl(path, repair)
    if [x["id"] for x in rows] != list(range(len(rows))):
        raise ValueError(f"Broken item sequence in {path}")
    return rows


def gpu_used():
    cmd = ["nvidia-smi", "-i", "0", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]
    return int(subprocess.check_output(cmd, text=True).strip())


@contextmanager
def sample_memory():
    baseline = gpu_used()
    state = {"idle_mib": baseline, "peak_mib": baseline, "samples": 0, "poll_interval_ms": 250}
    cmd = ["nvidia-smi", "-i", "0", "--query-gpu=memory.used", "--format=csv,noheader,nounits", "-lms", "250"]
    sampler = subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True)

    def consume():
        for line in sampler.stdout:
            if line.strip().isdigit():
                state["peak_mib"] = max(state["peak_mib"], int(line))
                state["samples"] += 1

    thread = threading.Thread(target=consume)
    thread.start()
    try:
        yield state
    finally:
        sampler.terminate()
        sampler.wait()
        thread.join()
        sampler.stdout.close()
        if not state["samples"]:
            raise RuntimeError("GPU sampler produced no readings")


@contextmanager
def serve(model, layers, log):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    command = [str(BIN / "llama-server.exe"), "-m", str(model), *SERVER_OPTIONS, "-lv", "4",
               "--api-key", "scale-local", "-ngl", str(layers), "--port", str(port), "--host", "127.0.0.1"]
    with log.open("w", encoding="utf-8") as stream:
        proc = subprocess.Popen(command, stdout=stream, stderr=stream)
        try:
            with requests.Session() as session:
                session.trust_env = False
                session.headers["Authorization"] = "Bearer scale-local"
                for _ in range(600):
                    if proc.poll() is not None:
                        raise RuntimeError(f"Server exited. See {log}")
                    try:
                        if session.get(url + "/health", timeout=2).ok:
                            break
                    except requests.ConnectionError:
                        pass
                    time.sleep(0.5)
                else:
                    raise TimeoutError(f"Server startup timed out. See {log}")
                yield session, url
        finally:
            proc.terminate()
            proc.wait()


def completion_params(task, item):
    prompt = "<|im_start|>user\n" + prompt_for(task, item) + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    params = {"prompt": prompt, "temperature": 0, "seed": 42, "n_predict": 128, "cache_prompt": False}
    if task == "hellaswag":
        params.update(grammar='root ::= [ABCD]', n_predict=1)
    return params


def complete(session, url, task, item, index):
    response = session.post(url + "/completion", json=completion_params(task, item), timeout=180)
    response.raise_for_status()
    data = response.json()
    if data.get("truncated"):
        raise RuntimeError(f"Context overflow on {task} #{index}")
    answer = data["content"]
    limit = data.get("stop_type") == "limit" or data.get("stopped_limit", False)
    gold, correct = score(task, item, answer, limit)
    return dict(id=index, answer=answer, gold=gold, correct=correct,
                prompt_tokens=data["tokens_evaluated"], generated_tokens=data["tokens_predicted"])


def evaluate(session, url, task, items, path, ids, completed, reuse=None):
    evaluated = len(completed)
    with path.open("a", encoding="utf-8") as f:
        for index in ids:
            if index in completed:
                continue
            row = reuse.get(index) if reuse is not None else None
            if row is None:
                row = complete(session, url, task, items[index], index)
                if reuse is not None:
                    row["source"] = "evaluated"
            f.write(json.dumps(row, ensure_ascii=True) + "\n")
            f.flush()
            evaluated += 1
            if evaluated % (100 if reuse is not None else 500) == 0:
                print(task, evaluated, "/", len(ids), flush=True)


def sample_ids():
    rng = random.Random(SAMPLE_SEED)
    return {task: sorted(rng.sample(range(COUNTS[task]), count)) for task, count in SAMPLE_COUNTS.items()}


def check_or_save(path, content):
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != content:
            raise ValueError(f"Existing settings differ in {path}")
    else:
        dump(path, content)


def sample_manifest():
    return dict(seed=SAMPLE_SEED, sampling="Python 3.12 random.Random.sample; HellaSwag then GSM8K",
                revisions={task: source[1] for task, source in DATASETS.items()}, ids=sample_ids())


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def settings(variant, model, layers):
    # A representative input exposes the exact instruction, template and decode options.
    template = {"ctx": "CONTEXT", "endings": ["OPTION"] * 4, "question": "QUESTION"}
    return dict(variant=variant, model_sha256=sha256(model), llama_cpp=TAG, gpu_layers_requested=layers,
                server_options=list(SERVER_OPTIONS),
                tasks={task: dict(dataset=list(DATASETS[task]), request=completion_params(task, template))
                       for task in COUNTS})


def index_rows(rows, ids, path):
    indexed = {row["id"]: row for row in rows}
    if len(indexed) != len(rows) or any(type(i) is not int for i in indexed) or indexed.keys() - set(ids):
        raise ValueError(f"Duplicate or unexpected question IDs in {path}")
    return indexed


def reusable_answers(task, variant, ids, items, current, legacy):
    cached = {}
    for stage in ("full", "pilot"):
        parent = PROJECT / "results" / stage / variant
        path = parent / f"{task}.jsonl"
        if not path.exists():
            continue
        key = path.relative_to(PROJECT).as_posix()
        entry = legacy.get(variant, {})
        legacy_match = entry.get("settings") == current and entry.get("files", {}).get(key) == sha256(path)
        if not legacy_match:
            continue
        for row in read_rows(path):
            index = row["id"]
            if index in ids and index not in cached:
                gold, _ = score(task, items[index], "", False)
                if gold != row["gold"]:
                    raise ValueError(f"Answer key differs for {task} #{index} in {path}")
                cached[index] = dict(row, source=stage)
    return cached


def run(stage, variant):
    out = RESULTS / stage / variant
    out.mkdir(parents=True, exist_ok=True)
    meta = out / "run.json"
    if meta.exists():
        return
    model = ROOT / f"Qwen3-{variant}.gguf"
    layers = 29 if variant == "4B-BF16" else 99
    sampled = stage == "sampled"
    if sampled:
        manifest = sample_manifest()
        check_or_save(out.parent / "sample-ids.json", manifest)
        current = settings(variant, model, layers)
        check_or_save(out / "settings.json", current)
        legacy = json.loads((PROJECT / "scripts" / "legacy-reuse.json").read_text(encoding="utf-8"))
    work = PROJECT / ".work"
    work.mkdir(exist_ok=True)
    log = work / f"{stage}-{variant}.log"
    print(stage, variant, flush=True)
    with sample_memory() as memory, serve(model, layers, log) as (session, url):
        for task, expected in COUNTS.items():
            items = pq.read_table(ROOT / f"{task}.parquet").to_pylist()
            if len(items) != expected:
                raise ValueError(f"Unexpected split size for {task}")
            path = out / f"{task}.jsonl"
            if sampled:
                ids = manifest["ids"][task]
                completed = index_rows(read_jsonl(path, repair=True), ids, path)
                reuse = reusable_answers(task, variant, set(ids) - completed.keys(), items, current, legacy)
                print(f"{variant} {task}: {len(completed)} saved, {len(reuse)} reusable, "
                      f"{len(ids) - len(completed) - len(reuse)} new", flush=True)
            else:
                ids = range(50 if stage == "pilot" else len(items))
                completed = index_rows(read_rows(path, repair=True), ids, path)
                reuse = None
            evaluate(session, url, task, items, path, ids, completed, reuse)
    placement = re.findall(r"offloaded (\d+/\d+) layers to GPU", log.read_text(encoding="utf-8", errors="replace"))
    if not placement:
        raise RuntimeError(f"Could not verify actual placement in {log}")
    bench = subprocess.check_output([str(BIN / "llama-bench.exe"), "-m", str(model), "--device", "CUDA0", "-ngl", str(layers),
                                     "-p", "512", "-n", "128", "-r", "5", "-o", "json"], text=True)
    dump(out / "bench.json", json.loads(bench))
    hardware = subprocess.check_output(["nvidia-smi", "-i", "0", "--query-gpu=name,driver_version,memory.total",
                                        "--format=csv,noheader"], text=True).strip()
    dump(meta, dict(variant=variant, model_bytes=model.stat().st_size, hardware=hardware,
                    gpu_layers=placement[-1], context=CONTEXT, memory=memory))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["pilot", "full", "sampled"])
    parser.add_argument("--variant", choices=VARIANTS)
    args = parser.parse_args()
    if args.stage == "full" and not all((RESULTS / "pilot" / v / "run.json").exists() for v in VARIANTS):
        parser.error("Complete the five pilot configurations first")
    for selected in ([args.variant] if args.variant else VARIANTS):
        run(args.stage, selected)
