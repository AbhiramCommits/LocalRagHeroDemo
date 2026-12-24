# Benchmark results

- Generated: `2026-12-24T02:27:22+00:00`
- Host CPU: `x86_64` · OS: `Linux 6.8.0-149-generic` · WSL: `False`
- GPU: present · driver: `/usr/bin/nvidia-smi` · torch CUDA: `12.8`
- Index: None chunks · embeddings `None` (None) · build None s
- Workload: 12 prompts × 3 reps (1 warm-up discarded), max_new_tokens=128

| Config | Status | Model | Device | decode tokens/s per request | total tokens/s | TTFT s (mean) | latency ms (p50 / p95) | peak VRAM (MB) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `extractive_cpu` | measured | extractive-rule-based | cpu | 70012.52 ± 8088.2296 | 40198.581 ± 5605.5152 | — | 0.023 / 0.033 | 453.6 |
| `hf_cpu_fp32` | measured | Qwen/Qwen2.5-0.5B-Instruct | cpu | 23.333 ± 0.4783 | 22.882 ± 0.4743 | 0.1412 ± 0.0044 | 5595.495 / 5908.947 | 453.6 |
| `hf_cuda_fp16` | measured | Qwen/Qwen2.5-0.5B-Instruct | cuda | 51.191 ± 2.1887 | 50.787 ± 2.1197 | 0.0267 ± 0.0005 | 2510.135 / 2859.969 | 1730.7 |
| `hf_cuda_fp16_batch4` | measured | Qwen/Qwen2.5-0.5B-Instruct | cuda | — | 182.513 ± 19.6601 | — | 2546.253 / 3666.75 | 1738.7 |

## Skipped configs

| Config | Reason |
| --- | --- |

