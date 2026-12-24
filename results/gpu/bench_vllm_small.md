# Benchmark results

- Generated: `2026-12-24T02:47:07+00:00`
- Host CPU: `x86_64` · OS: `Linux 6.8.0-149-generic` · WSL: `False`
- GPU: present · driver: `/usr/bin/nvidia-smi` · torch CUDA: `12.8`
- Index: None chunks · embeddings `None` (None) · build None s
- Workload: 12 prompts × 3 reps (1 warm-up discarded), max_new_tokens=128

| Config | Status | Model | Device | decode tokens/s per request | total tokens/s | TTFT s (mean) | latency ms (p50 / p95) | peak VRAM (MB) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `endpoint_vllm_or_nim` | measured | Qwen/Qwen2.5-0.5B-Instruct | remote | 275.754 ± 3.9229 | 266.817 ± 4.3954 | 0.0166 ± 0.0003 | 469.484 / 525.215 | 20470.7 |
| `endpoint_concurrency4` | measured | Qwen/Qwen2.5-0.5B-Instruct | remote | 245.907 ± 3.8678 | 871.881 ± 8.8965 | 0.0222 ± 0.0019 | 533.803 / 570.584 | 20470.7 |

## Skipped configs

| Config | Reason |
| --- | --- |

