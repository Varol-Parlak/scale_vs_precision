# Scale vs. precision

Does dense Qwen3-4B at Q6_K answer more questions correctly than Qwen3-1.7B at BF16 on an 8 GiB RTX 4060 Laptop GPU? The two artifacts are expected to occupy similar storage. Peak device memory, placement and throughput are empirical outcomes.

In the [sampled benchmark](results/sampled/README.md), 4B Q6_K scored **14.0 percentage points higher on HellaSwag** and **18.5 points higher on GSM8K**. It used 3,482 MiB above idle versus 3,570 MiB for 1.7B BF16. The report includes paired intervals, all five configurations, and the accuracy versus memory plot.

The [pilot report](results/pilot/README.md) includes all five configurations, with 50 examples per task and configuration. The headline pair was within 2.5% in measured memory usage above idle.

The main study uses a fixed sample of **1,000 HellaSwag validation rows and 400 GSM8K test rows**. It draws without replacement using seed 42 and uses the same saved original row IDs for every configuration. The earlier full run was stopped and its local answer files were preserved.

## Protocol

| Original post-trained checkpoint | Weight formats |
| --- | --- |
| Qwen3-1.7B | BF16, Q4_K_M |
| Qwen3-4B | BF16, Q6_K, Q4_K_M |

Convert each pinned original checkpoint to BF16 GGUF and derive each quant from that file using the same llama.cpp release. Preserve native 16-bit reference weights. Fix the context at 1024 tokens, one server slot, FP16 KV cache, greedy decoding and non-thinking mode. Prefer GPU residency. Record actual placement and flag timings for any partially offloaded configuration.

- **HellaSwag.** Use the labeled validation split (10,042 examples). Present the supplied context and all four endings in dataset order and select one letter using constrained greedy decoding. Score exact choice accuracy. This instruction-following evaluation differs from the conventional likelihood-of-ending benchmark.
- **GSM8K.** Use the main test split (1,319 examples). Include one worked example, ask for brief calculations and a final numeric line, and allow up to 128 generated tokens. Compare the final numeric line to the dataset's answer after the last `####`. Count malformed or truncated answers as misses.
- **Pilot.** Use the first 50 examples of each pinned split for all five variants. Verify IDs, score extraction, placement and telemetry before launching the full evaluation. The pilot is a subset of the final evaluation.
- **Performance.** Report absolute and baseline-adjusted sampled peak device memory in MiB, actual GPU layers, model file bytes, and prompt processing and generation tokens per second. Use dedicated warmed fixed-shape benchmarks with 512 prompt tokens and 128 generated tokens, five repetitions. Record device memory sampling cadence. Device-wide samples include other GPU activity.
- **Analysis.** Report per-task sampled accuracy, paired differences in percentage points and percentile 95% intervals from 10,000 paired bootstrap samples (seed 42). Primary contrast is 4B Q6_K minus 1.7B BF16. Also compare each quant to its own BF16 reference, the two BF16 checkpoints, and 4B Q4_K_M to 1.7B BF16. Plot accuracy against measured peak memory. Treat memory footprints as practically matched if their baseline-adjusted peaks differ by at most 10% of the smaller peak.

**Pilot amendment.** The first GSM8K diagnostic on 1.7B BF16 yielded 0/50 exact matches with a direct-answer prompt and a 32-token limit. A numeric-output grammar also produced a floor effect on the diagnostic. The verified pilot and full runs use the same brief worked-example prompt and 128-token limit for all models. The diagnostic rows are excluded from the reported runs.

## Inputs

| Source | Revision |
| --- | --- |
| [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) | `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e` |
| [Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B) | `1cfa9a7208912126459214e8b04321603b3df60c` |
| [HellaSwag](https://huggingface.co/datasets/Rowan/hellaswag) | `218ec52e09a7e7462a5400043bb9a69a41d06b76` |
| [GSM8K](https://huggingface.co/datasets/openai/gsm8k) | `740312add88f781978c0658806c59bc2815b9866` |
| [llama.cpp](https://github.com/ggml-org/llama.cpp/releases/tag/b13171) | `b13171`, Windows CUDA 12.4 x64 |

The local cache is `D:\scale_vs_precision\models`. Git tracks code, protocols, item scores and analysis. The weights and local tools live outside the checkout.

## Reproduce on Windows

Use PowerShell, uv, Python 3.12, curl and an NVIDIA GPU with a CUDA 12.4 compatible driver. Allow about 45 GB of free storage for both originals, five GGUFs, dependencies and tools. Run one evaluation process at a time with other GPU workloads closed. For a fresh replication, set `SCALE_RESULTS` to a new directory. The evaluator resumes newline-terminated item records and skips configurations with a complete run manifest.

```powershell
.\scripts\setup.ps1
$env:SCALE_RESULTS = '.work/replication'
$py = 'D:\scale_vs_precision\models\venv\Scripts\python.exe'
& $py scripts/run.py pilot
& $py scripts/report.py pilot
& $py scripts/run.py sampled
& $py scripts/report.py sampled
```

Each split's zero-based row index is the item ID. The JSONL records contain the model response, answer key, correctness and token counts. Per-configuration manifests record placement and sampled memory. The benchmark JSON contains individual timing repetitions. The report calculates each confidence interval by resampling matched questions within one task.

Sampled outputs live under `results/sampled/`. The runner checks the frozen sample IDs, skips completed IDs, and evaluates missing IDs only. It can import matching answers from the project's pilot and partial full-run files. The [reuse manifest](scripts/legacy-reuse.json) ties those files to verified file hashes, GGUF hashes, dataset revisions and evaluation settings. Each sampled row identifies its source. A replication can run without the local full-run files.
