"""Validate all item records and render a paired analysis for a completed stage."""
import argparse
import csv
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from run import COUNTS, RESULTS, SAMPLE_COUNTS, VARIANTS, index_rows, read_jsonl, read_rows, sample_manifest

PAIRS = [
    ("4B-Q6_K", "1.7B-BF16"), ("4B-Q4_K_M", "1.7B-BF16"),
    ("1.7B-Q4_K_M", "1.7B-BF16"), ("4B-Q4_K_M", "4B-BF16"),
    ("4B-Q6_K", "4B-BF16"), ("4B-BF16", "1.7B-BF16"),
]


def paired_interval(a, b):
    diff = a - b
    # Sampling paired item IDs with replacement is equivalent to drawing
    # counts of the three possible differences (-1, 0, +1).
    n = len(diff)
    prob = np.bincount(diff + 1, minlength=3) / n
    draws = np.random.default_rng(42).multinomial(n, prob, size=10000)
    lo, hi = np.percentile(100 * (draws[:, 2] - draws[:, 0]) / n, [2.5, 97.5])
    return 100 * diff.mean(), lo, hi


def csv_file(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def report(stage):
    folder = RESULTS / stage
    sampled = stage == "sampled"
    if sampled:
        manifest = json.loads((folder / "sample-ids.json").read_text(encoding="utf-8"))
        if manifest != sample_manifest():
            raise ValueError("Sample IDs do not match the pinned sample")
    scores, keys, metrics, contrast = {}, {}, [], []
    for variant in VARIANTS:
        out = folder / variant
        run = json.loads((out / "run.json").read_text())
        bench = json.loads((out / "bench.json").read_text())
        pp = next(t["avg_ts"] for t in bench if t["n_prompt"] == 512 and t["n_gen"] == 0)
        tg = next(t["avg_ts"] for t in bench if t["n_gen"] == 128 and t["n_prompt"] == 0)
        mem = run["memory"]
        assert mem["samples"] > 0 and mem["peak_mib"] > mem["idle_mib"]
        for task in COUNTS:
            path = out / f"{task}.jsonl"
            if sampled:
                ids = manifest["ids"][task]
                indexed = index_rows(read_jsonl(path), ids, path)
                if indexed.keys() != set(ids):
                    raise ValueError(f"Incomplete sampled IDs in {path}")
                items = [indexed[i] for i in ids]
                if any(r.get("source") not in ("pilot", "full", "evaluated") for r in items):
                    raise ValueError(f"Missing answer provenance in {path}")
                counts = {name: sum(r["source"] == name for r in items) for name in ("pilot", "full", "evaluated")}
                reuse = dict(reused=counts["pilot"] + counts["full"], reused_pilot=counts["pilot"],
                             reused_full=counts["full"], evaluated=counts["evaluated"])
            else:
                items = read_rows(path)
                reuse = {}
            expected = SAMPLE_COUNTS[task] if sampled else (50 if stage == "pilot" else COUNTS[task])
            if len(items) != expected:
                raise ValueError(f"Incomplete {variant} {task}")
            labels = [(r["id"], r["gold"]) for r in items]
            if keys.setdefault(task, labels) != labels:
                raise ValueError("Mismatched item IDs or answer keys")
            for r in items:
                if type(r["correct"]) is not bool or not 0 < r["prompt_tokens"] <= 1024:
                    raise ValueError(f"Invalid item {r['id']}")
                if task == "hellaswag" and r["answer"].strip() not in list("ABCD"):
                    raise ValueError(f"Invalid choice on {r['id']}")
            scores[variant, task] = values = np.array([r["correct"] for r in items], dtype=int)
            metrics.append(dict(variant=variant, task=task, n=len(items), accuracy_pct=100 * values.mean(),
                                model_bytes=run["model_bytes"], peak_mib=mem["peak_mib"],
                                adjusted_mib=mem["peak_mib"] - mem["idle_mib"], gpu_layers=run["gpu_layers"],
                                output_limit_count=sum(task == "gsm8k" and r["generated_tokens"] == 128 for r in items),
                                pp_tokens_s=pp, tg_tokens_s=tg, **reuse))
    for task in COUNTS:
        for a, b in PAIRS:
            delta, lo, hi = paired_interval(scores[a, task], scores[b, task])
            contrast.append(dict(task=task, a=a, b=b, difference_pp=delta, low_pp=lo, high_pp=hi))
    csv_file(folder / "metrics.csv", metrics)
    csv_file(folder / "contrasts.csv", contrast)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), sharey=True)
    for ax, task in zip(axes, COUNTS):
        for m in metrics:
            if m["task"] == task:
                ax.scatter(m["adjusted_mib"], m["accuracy_pct"], label=m["variant"], s=60)
        ax.set(title=task, xlabel="Peak GPU memory above idle (MiB)", ylim=(0, 100))
        ax.grid(alpha=.2)
    axes[0].set_ylabel("Accuracy (%)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=5)
    fig.tight_layout(rect=(0, .10, 1, 1))
    fig.savefig(folder / "accuracy-memory.png", dpi=160)
    plt.close(fig)
    lines = ["# Sampled benchmark results" if sampled else f"# {stage.capitalize()} results", ""]
    if sampled:
        lines.extend([
            "All five configurations used the same 1,000 HellaSwag validation rows and 400 GSM8K test rows. "
            "Rows were sampled without replacement using seed 42 and paired by original row ID. "
            "The paired bootstrap uses 10,000 resamples within each task. [Sample IDs](sample-ids.json)",
            "",
        ])
    lines.extend([
        "| Model | HellaSwag | GSM8K | Weights (GB) | Peak above idle (MiB) | GPU layers | Prompt tok/s | Generation tok/s |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for variant in VARIANTS:
        hs, gsm = [m for m in metrics if m["variant"] == variant]
        lines.append(f"| {variant} | {hs['accuracy_pct']:.2f}% | {gsm['accuracy_pct']:.2f}% | "
                     f"{hs['model_bytes'] / 1e9:.2f} | {hs['adjusted_mib']} | {hs['gpu_layers']} | "
                     f"{hs['pp_tokens_s']:.1f} | {hs['tg_tokens_s']:.1f} |")
    lines.extend(["", "![Accuracy by measured memory](accuracy-memory.png)", "",
                  "## Headline comparison", ""])
    for row in contrast:
        if (row["a"], row["b"]) == PAIRS[0]:
            lines.append(f"- {row['task']}: 4B Q6_K minus 1.7B BF16 was {row['difference_pp']:+.2f} percentage "
                         f"points (paired 95% interval {row['low_pp']:+.2f} to {row['high_pp']:+.2f}).")
    peaks = [next(m["adjusted_mib"] for m in metrics if m["variant"] == v) for v in PAIRS[0]]
    gap = 100 * (max(peaks) / min(peaks) - 1)
    lines.extend(["", f"The adjusted peak memory gap was {gap:.1f}% of the smaller peak. "
                  f"This pair {'met' if gap <= 10 else 'exceeded'} the prespecified 10% tolerance.",
                  "", "GPU layers show the actual placement for evaluation. CPU offload affects the 4B BF16 timing. "
                  "Memory samples cover model loading and evaluation. The throughput columns come from dedicated warmed runs.",
                  "", "## All paired comparisons", "",
                  "| Task | Configuration A | Configuration B | A minus B (pp) | Paired 95% interval (pp) |",
                  "| --- | --- | --- | ---: | ---: |"])
    for row in contrast:
        lines.append(f"| {row['task']} | {row['a']} | {row['b']} | {row['difference_pp']:+.2f} | "
                     f"{row['low_pp']:+.2f} to {row['high_pp']:+.2f} |")
    if sampled:
        lines.extend(["", "## Answer reuse", "",
                      "| Model | Task | From pilot | From partial full run | Evaluated for sample |",
                      "| --- | --- | ---: | ---: | ---: |"])
        for m in metrics:
            lines.append(f"| {m['variant']} | {m['task']} | {m['reused_pilot']} | {m['reused_full']} | {m['evaluated']} |")
        reused = sum(m["reused"] for m in metrics)
        lines.extend(["", f"Reused {reused:,} of {sum(m['n'] for m in metrics):,} answers. "
                      "The sampled runs measured memory and speed again on all five configurations."])
    lines.extend(["", "[Paired comparisons CSV](contrasts.csv) · [Metrics CSV](metrics.csv)"])
    (folder / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["pilot", "full", "sampled"])
    report(parser.parse_args().stage)
