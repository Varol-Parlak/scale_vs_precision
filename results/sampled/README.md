# Sampled benchmark results

All five configurations used the same 1,000 HellaSwag validation rows and 400 GSM8K test rows. Rows were sampled without replacement using seed 42 and paired by original row ID. The paired bootstrap uses 10,000 resamples within each task. [Sample IDs](sample-ids.json)

| Model | HellaSwag | GSM8K | Weights (GB) | Peak above idle (MiB) | GPU layers | Prompt tok/s | Generation tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1.7B-BF16 | 64.20% | 55.00% | 4.07 | 3570 | 29/29 | 7012.2 | 66.9 |
| 1.7B-Q4_K_M | 60.10% | 55.25% | 1.28 | 1324 | 29/29 | 9564.8 | 173.9 |
| 4B-Q6_K | 78.20% | 73.50% | 3.31 | 3482 | 37/37 | 3621.5 | 64.7 |
| 4B-Q4_K_M | 78.50% | 70.25% | 2.50 | 2712 | 37/37 | 4023.3 | 79.0 |
| 4B-BF16 | 78.20% | 75.00% | 8.05 | 6508 | 29/37 | 1255.0 | 16.1 |

![Accuracy by measured memory](accuracy-memory.png)

## Headline comparison

- hellaswag: 4B Q6_K minus 1.7B BF16 was +14.00 percentage points (paired 95% interval +10.70 to +17.30).
- gsm8k: 4B Q6_K minus 1.7B BF16 was +18.50 percentage points (paired 95% interval +14.00 to +23.00).

The adjusted peak memory gap was 2.5% of the smaller peak. This pair met the prespecified 10% tolerance.

GPU layers show the actual placement for evaluation. CPU offload affects the 4B BF16 timing. Memory samples cover model loading and evaluation. The throughput columns come from dedicated warmed runs.

## All paired comparisons

| Task | Configuration A | Configuration B | A minus B (pp) | Paired 95% interval (pp) |
| --- | --- | --- | ---: | ---: |
| hellaswag | 4B-Q6_K | 1.7B-BF16 | +14.00 | +10.70 to +17.30 |
| hellaswag | 4B-Q4_K_M | 1.7B-BF16 | +14.30 | +11.00 to +17.60 |
| hellaswag | 1.7B-Q4_K_M | 1.7B-BF16 | -4.10 | -6.40 to -1.90 |
| hellaswag | 4B-Q4_K_M | 4B-BF16 | +0.30 | -1.30 to +1.90 |
| hellaswag | 4B-Q6_K | 4B-BF16 | +0.00 | -0.90 to +0.90 |
| hellaswag | 4B-BF16 | 1.7B-BF16 | +14.00 | +10.70 to +17.30 |
| gsm8k | 4B-Q6_K | 1.7B-BF16 | +18.50 | +14.00 to +23.00 |
| gsm8k | 4B-Q4_K_M | 1.7B-BF16 | +15.25 | +10.75 to +20.00 |
| gsm8k | 1.7B-Q4_K_M | 1.7B-BF16 | +0.25 | -4.00 to +4.75 |
| gsm8k | 4B-Q4_K_M | 4B-BF16 | -4.75 | -8.00 to -1.50 |
| gsm8k | 4B-Q6_K | 4B-BF16 | -1.50 | -3.75 to +0.75 |
| gsm8k | 4B-BF16 | 1.7B-BF16 | +20.00 | +15.50 to +24.50 |

## Answer reuse

| Model | Task | From pilot | From partial full run | Evaluated for sample |
| --- | --- | ---: | ---: | ---: |
| 1.7B-BF16 | hellaswag | 0 | 1000 | 0 |
| 1.7B-BF16 | gsm8k | 0 | 227 | 173 |
| 1.7B-Q4_K_M | hellaswag | 7 | 0 | 993 |
| 1.7B-Q4_K_M | gsm8k | 14 | 0 | 386 |
| 4B-Q6_K | hellaswag | 7 | 0 | 993 |
| 4B-Q6_K | gsm8k | 14 | 0 | 386 |
| 4B-Q4_K_M | hellaswag | 7 | 0 | 993 |
| 4B-Q4_K_M | gsm8k | 14 | 0 | 386 |
| 4B-BF16 | hellaswag | 7 | 0 | 993 |
| 4B-BF16 | gsm8k | 14 | 0 | 386 |

Reused 1,311 of 7,000 answers. The sampled runs measured memory and speed again on all five configurations.

[Paired comparisons CSV](contrasts.csv) · [Metrics CSV](metrics.csv)
