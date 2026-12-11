# Pilot results

| Model | HellaSwag | GSM8K | Weights (GB) | Peak above idle (MiB) | GPU layers | Prompt tok/s | Generation tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1.7B-BF16 | 46.00% | 48.00% | 4.07 | 3566 | 29/29 | 7068.7 | 66.8 |
| 1.7B-Q4_K_M | 46.00% | 54.00% | 1.28 | 1324 | 29/29 | 9881.5 | 174.7 |
| 4B-Q6_K | 62.00% | 72.00% | 3.31 | 3480 | 37/37 | 3759.7 | 65.0 |
| 4B-Q4_K_M | 76.00% | 70.00% | 2.50 | 2710 | 37/37 | 4129.5 | 78.8 |
| 4B-BF16 | 68.00% | 78.00% | 8.05 | 6486 | 29/37 | 1165.4 | 16.2 |

![Accuracy by measured memory](accuracy-memory.png)

## Headline comparison

- hellaswag: 4B Q6_K minus 1.7B BF16 was +16.00 percentage points (paired 95% interval +0.00 to +32.00).
- gsm8k: 4B Q6_K minus 1.7B BF16 was +24.00 percentage points (paired 95% interval +10.00 to +38.00).

The adjusted peak memory gap was 2.5% of the smaller peak. This pair met the prespecified 10% tolerance.

GPU layers show the actual placement for evaluation. CPU offload affects the 4B BF16 timing. Memory samples cover model loading and evaluation. The throughput columns come from dedicated warmed runs.

## All paired comparisons

| Task | Configuration A | Configuration B | A minus B (pp) | Paired 95% interval (pp) |
| --- | --- | --- | ---: | ---: |
| hellaswag | 4B-Q6_K | 1.7B-BF16 | +16.00 | +0.00 to +32.00 |
| hellaswag | 4B-Q4_K_M | 1.7B-BF16 | +30.00 | +16.00 to +46.00 |
| hellaswag | 1.7B-Q4_K_M | 1.7B-BF16 | +0.00 | -14.00 to +14.00 |
| hellaswag | 4B-Q4_K_M | 4B-BF16 | +8.00 | -2.00 to +20.00 |
| hellaswag | 4B-Q6_K | 4B-BF16 | -6.00 | -14.00 to +0.00 |
| hellaswag | 4B-BF16 | 1.7B-BF16 | +22.00 | +6.00 to +38.00 |
| gsm8k | 4B-Q6_K | 1.7B-BF16 | +24.00 | +10.00 to +38.00 |
| gsm8k | 4B-Q4_K_M | 1.7B-BF16 | +22.00 | +10.00 to +36.00 |
| gsm8k | 1.7B-Q4_K_M | 1.7B-BF16 | +6.00 | -6.00 to +20.00 |
| gsm8k | 4B-Q4_K_M | 4B-BF16 | -8.00 | -18.00 to +0.00 |
| gsm8k | 4B-Q6_K | 4B-BF16 | -6.00 | -14.00 to +0.00 |
| gsm8k | 4B-BF16 | 1.7B-BF16 | +30.00 | +16.00 to +46.00 |

[Paired comparisons CSV](contrasts.csv) · [Metrics CSV](metrics.csv)
