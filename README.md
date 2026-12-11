# Scale vs. precision

**At roughly 3.5 GiB of GPU memory, does a larger quantized model beat a smaller BF16 model?**

On an 8 GiB RTX 4060 Laptop GPU, **Qwen3-4B Q6_K beat Qwen3-1.7B BF16 by 14.0 percentage points on HellaSwag and 18.5 points on GSM8K**. It used 88 MiB less peak VRAM above idle. Both runs placed all reported layers on the GPU.

[Full sampled report](results/sampled/README.md) · [Paired comparisons](results/sampled/contrasts.csv) · [Frozen question IDs](results/sampled/sample-ids.json)

![Two scatterplots show accuracy versus peak GPU memory above idle for all five configurations on HellaSwag and GSM8K. Both quantized 4B variants score higher than 1.7B BF16 while using less GPU memory.](results/sampled/accuracy-memory.png)

## Results

| Qwen3 configuration | HellaSwag | GSM8K | Peak VRAM above idle | Generation tok/s |
| --- | ---: | ---: | ---: | ---: |
| 1.7B BF16 | 64.2% | 55.00% | 3,570 MiB | 66.9 |
| 1.7B Q4_K_M | 60.1% | 55.25% | 1,324 MiB | 173.9 |
| **4B Q6_K** | **78.2%** | **73.50%** | **3,482 MiB** | **64.7** |
| 4B Q4_K_M | 78.5% | 70.25% | 2,712 MiB | 79.0 |
| 4B BF16 | 78.2% | 75.00% | 6,508 MiB | 16.1 |

- **At similar VRAM, the larger model won on both tasks.** For 4B Q6_K versus 1.7B BF16, the paired 95% interval was +10.7 to +17.3 points on HellaSwag and +14.0 to +23.0 on GSM8K. The memory gap was 2.5%. Generation rates were similar, while 1.7B BF16 processed prompts faster.
- **Stronger compression saved more memory with a measurable math cost.** The 4B Q4_K_M used 24% less VRAM than 1.7B BF16 and scored higher on both tasks. Against its own 4B BF16 reference, it lost 4.75 points on GSM8K (paired 95% interval −8.00 to −1.50).
- **The 4B BF16 speed includes CPU offload.** It ran with 29 of 37 layers on the GPU. All other configurations ran with full layer placement on the GPU. [Measurements and timing data](results/sampled/metrics.csv)

## How the experiment works

Both checkpoints are dense, post-trained models from the same Qwen3 release family. Each quantized variant comes from its own pinned BF16 GGUF. Comparing a quantized model with its own BF16 reference measures the effect of compression. Comparing 4B Q6_K with 1.7B BF16 answers the practical question about what fits in the same memory budget.

- **Questions.** All five configurations used the same 1,000 HellaSwag validation questions and 400 GSM8K test questions, drawn without replacement with seed 42. HellaSwag uses constrained A–D selection. GSM8K uses one worked example and exact numeric scoring with a 128-token generation limit.
- **Inference.** llama.cpp build `b13171`, CUDA 12.4, one server slot, a 1,024-token context, an FP16 KV cache, greedy decoding, and Qwen3 thinking mode disabled.
- **Measurements.** Accuracy differences use 10,000 paired bootstrap resamples of the original question IDs. Peak device VRAM is sampled every 250 ms and reported above the idle baseline. Speed uses five warmed trials with 512 prompt tokens and 128 generated tokens.

These estimates describe this fixed sample, prompts, and runtime. The report includes every answer and its original question ID. It records the source of the 1,311 answers reused from the pilot and partial full run. [Sampled benchmark files](results/sampled) · [50-question-per-task pilot](results/pilot/README.md)

## Reproduce on Windows

Use PowerShell, uv, Python 3.12, curl, and an NVIDIA driver that supports CUDA 12.4. Choose a writable model directory with about 45 GB free. Use a fresh output directory for an independent run or reuse the same output directory to resume.

```powershell
$env:SCALE_MODELS = 'D:\scale_vs_precision\models'
$env:SCALE_RESULTS = '.work/replication'
.\scripts\setup.ps1 -Models $env:SCALE_MODELS
$python = Join-Path $env:SCALE_MODELS 'venv\Scripts\python.exe'
& $python scripts/run.py sampled
& $python scripts/report.py sampled
```

Setup downloads the pinned checkpoints and datasets and creates the GGUFs. The runner uses the frozen original row IDs, checks the evaluation settings when resuming, and evaluates only missing answers. [Input revisions](scripts/prepare.py) · [Reuse manifest](scripts/legacy-reuse.json)
