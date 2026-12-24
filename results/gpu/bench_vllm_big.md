# Benchmark results

- Generated: `2026-12-24T02:52:51+00:00`
- Host CPU: `x86_64` · OS: `Linux 6.8.0-149-generic` · WSL: `False`
- GPU: present · driver: `/usr/bin/nvidia-smi` · torch CUDA: `12.8`
- Index: None chunks · embeddings `None` (None) · build None s
- Workload: 12 prompts × 3 reps (1 warm-up discarded), max_new_tokens=128

| Config | Status | Model | Device | decode tokens/s per request | total tokens/s | TTFT s (mean) | latency ms (p50 / p95) | peak VRAM (MB) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `endpoint_vllm_or_nim` | measured | Qwen/Qwen2.5-7B-Instruct | remote | 42.911 ± 0.2582 | 42.708 ± 0.2644 | 0.0371 ± 0.0009 | 2992.823 / 3064.353 | 20510.7 |
| `endpoint_concurrency4` | measured | Qwen/Qwen2.5-7B-Instruct | remote | 41.736 ± 0.5262 | 165.097 ± 1.9386 | 0.0528 ± 0.0012 | 3082.154 / 3175.276 | 20510.7 |

## Skipped configs

| Config | Reason |
| --- | --- |

