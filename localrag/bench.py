"""Benchmark harness.

Runs a fixed 12-prompt shop-floor workload (short + long questions, without
retrieved context) and records decode tokens/sec per request, total throughput,
time-to-first-token, p50/p95/mean latency and peak
VRAM (via :class:`~localrag.telemetry.GpuMonitor`), plus the index/embedding build
time. Three repetitions per config after a discarded warm-up; mean ± stdev are
reported. VRAM is what NVML reports for the whole card, so a vLLM server running
on the same GPU counts towards every config.

Configs that the current host cannot support are *skipped* and recorded as
``status="not_measured_on_this_host"`` with the reason — never fabricated.
"""

from __future__ import annotations

import gc
import json
import platform
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

from .backends import ExtractiveBackend, OpenAICompatBackend, TransformersBackend
from .config import Settings, load_settings
from .telemetry import GpuMonitor, is_wsl, nvidia_smi_path, torch_info

CONFIGS = (
    "extractive_cpu",
    "hf_cpu_fp32",
    "hf_cuda_fp16",
    "hf_cuda_fp16_batch4",
    "endpoint_vllm_or_nim",
    "endpoint_concurrency4",
)

# 12 prompts: a mix of short, long, numeric, supersede and refusal questions.
WORKLOAD: list[str] = [
    "What does fault code E-214 mean?",
    "What is the torque spec for the CNC-12 turret clamp bolts?",
    "What is the current torque spec for the CNC-07 spindle clamp bolts, and which document supersedes the manual?",
    "What is the hydraulic accumulator pre-charge for the PRS-02 press?",
    "List the daily PM checks for the CNC-07 machining centre and the coolant concentration window.",
    "What is the current assist-gas pressure for the LASER-02, and how does it differ from the original manual value?",
    "What does fault code E-512 indicate and which asset manuals list it?",
    "What is the inspection interval and pass/fail criterion for hole-position tolerance on the Cell 4 bracket?",
    "What is the wire-feed drive-roll tension for the WELD-06, including any superseding change note?",
    "What safety step is required before removing a way cover on the CNC-07?",
    "What is the warranty period on the LASER-02 chiller?",
    "Summarise the maintenance actions required to bring a cold Cell 4 line back into production, citing the relevant documents.",
]


def _stdev(values: list[float]) -> float | None:
    return round(statistics.pstdev(values), 4) if len(values) > 1 else None


def _pct(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, int(round((pct / 100.0) * (len(s) - 1))))
    return round(s[idx], 3)


def _config_availability(config: str, settings: Settings) -> tuple[bool, str, dict]:
    """Return (available, reason, extra_kwargs) for a bench config."""
    torch = torch_info()
    if config == "extractive_cpu":
        return True, "", {"backend": "extractive"}
    if config == "hf_cpu_fp32":
        if not torch["available"]:
            return False, "torch is not installed", {}
        return True, "", {"backend": "transformers", "device": "cpu"}
    if config == "hf_cuda_fp16":
        if not torch.get("cuda_available"):
            return False, "no CUDA device on this host", {}
        return True, "", {"backend": "transformers", "device": "cuda"}
    if config == "hf_cuda_fp16_batch4":
        if not torch.get("cuda_available"):
            return False, "no CUDA device on this host", {}
        return True, "", {"backend": "transformers", "device": "cuda", "batch": 4}
    if config in ("endpoint_vllm_or_nim", "endpoint_concurrency4"):
        if not settings.endpoint:
            return False, "LOCALRAG_ENDPOINT is not set (no vLLM/NIM server configured)", {}
        concurrency = 4 if config == "endpoint_concurrency4" else 1
        return True, "", {"backend": "openai_compat", "concurrency": concurrency}
    return False, f"unknown config {config}", {}


def _make_backend(config: str, settings: Settings, kwargs: dict) -> object:
    name = kwargs.pop("backend")
    if name == "transformers":
        return TransformersBackend(settings=settings, device=kwargs.get("device", "auto"))
    if name == "openai_compat":
        return OpenAICompatBackend(settings=settings)
    return ExtractiveBackend(settings)


def _run_config(
    config: str,
    settings: Settings,
    repetitions: int,
    warmup: int,
    max_tokens: int,
) -> dict:
    available, reason, kwargs = _config_availability(config, settings)
    if not available:
        return {"status": "not_measured_on_this_host", "reason": reason}

    batch = kwargs.get("batch", 1)
    concurrency = kwargs.get("concurrency", 1)
    backend = _make_backend(config, settings, dict(kwargs))
    if hasattr(backend, "available") and not backend.available:
        return {
            "status": "not_measured_on_this_host",
            "reason": getattr(backend, "load_error", "backend could not be initialised"),
        }

    device = getattr(backend, "device", "cpu")
    model = getattr(backend, "model_id", config)

    # Warm-up (discarded).
    for _ in range(warmup):
        try:
            backend.generate(WORKLOAD[0], max_tokens=max_tokens, stream=True)
        except Exception as exc:  # pragma: no cover
            return {"status": "not_measured_on_this_host", "reason": f"warmup failed: {exc}"}

    groups = [WORKLOAD[i : i + batch] for i in range(0, len(WORKLOAD), batch)]
    rep_tps: list[float] = []
    rep_ttft: list[float] = []
    rep_throughput: list[float] = []
    all_latency: list[float] = []
    errors = 0

    monitor = GpuMonitor()
    with monitor:
        for _rep in range(repetitions):
            tps: list[float] = []
            ttft: list[float] = []
            tokens = 0
            started = time.perf_counter()
            for generations, latencies, failed in _generate_all(
                backend, groups, max_tokens, concurrency
            ):
                errors += failed
                all_latency.extend(latencies)
                for gen in generations:
                    tokens += gen.stats.completion_tokens
                    if gen.stats.tokens_per_s is not None:
                        tps.append(gen.stats.tokens_per_s)
                    if gen.stats.ttft_s is not None:
                        ttft.append(gen.stats.ttft_s)
            rep_throughput.append(tokens / (time.perf_counter() - started))
            if tps:
                rep_tps.append(statistics.fmean(tps))
            if ttft:
                rep_ttft.append(statistics.fmean(ttft))

    def mean_stdev(values: list[float], digits: int) -> dict:
        return {
            "mean": round(statistics.fmean(values), digits) if values else None,
            "stdev": _stdev(values),
        }

    gpu = monitor.summary()
    result: dict = {
        "status": "measured",
        "device": device,
        "model": model,
        "batch": batch,
        "concurrency": concurrency,
        "n_prompts": len(WORKLOAD),
        "n_calls": len(all_latency),
        "errors": errors,
        "tokens_per_s": mean_stdev(rep_tps, 3),
        "throughput_tokens_per_s": mean_stdev(rep_throughput, 3),
        "ttft_s": mean_stdev(rep_ttft, 4),
        "latency_ms": {
            "mean": round(statistics.fmean(all_latency), 3) if all_latency else None,
            "p50": _pct(all_latency, 50),
            "p95": _pct(all_latency, 95),
        },
        "peak_vram_mb": gpu.peak_memory_used_mb,
        "gpu": gpu.as_dict(),
    }
    del backend
    _free_gpu()
    return result


def _generate_all(
    backend: object, groups: list[list[str]], max_tokens: int, concurrency: int
) -> list[tuple[list, list[float], int]]:
    """Run every group; returns (generations, latencies in ms, failed prompts) per group."""

    def one(prompts: list[str]) -> tuple[list, list[float], int]:
        t0 = time.perf_counter()
        try:
            if len(prompts) > 1:
                generations = backend.generate_batch(prompts, max_tokens=max_tokens)
            else:
                generations = [backend.generate(prompts[0], max_tokens=max_tokens, stream=True)]
        except Exception:
            return [], [], len(prompts)
        # Every prompt of a batch waits for the whole batch.
        return generations, [(time.perf_counter() - t0) * 1000.0] * len(prompts), 0

    if concurrency == 1:
        return [one(g) for g in groups]
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        return list(pool.map(one, groups))


def _free_gpu() -> None:
    """Release a finished model so it does not count towards the next config's VRAM."""
    try:
        import torch
    except ImportError:
        return
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# --------------------------------------------------------------------------- #
def run_bench(
    settings: Settings | None = None,
    out: str | Path = "results/benchmarks.json",
    configs: tuple[str, ...] = CONFIGS,
    repetitions: int = 3,
    warmup: int = 1,
    max_tokens: int = 128,
) -> dict:
    settings = settings or load_settings()
    torch = torch_info()

    index_meta = {}
    meta_path = settings.path("index_dir") / "meta.json"
    if meta_path.exists():
        index_meta = json.loads(meta_path.read_text(encoding="utf-8"))

    host = {
        "os": f"{platform.system()} {platform.release()}",
        "platform": platform.platform(),
        "cpu": platform.processor() or platform.machine(),
        "wsl": is_wsl(),
        "nvidia_smi": nvidia_smi_path(),
        "torch": torch,
    }

    results: dict[str, dict] = {}
    for config in configs:
        results[config] = _run_config(config, settings, repetitions, warmup, max_tokens)

    report = {
        "generated_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "workload": {
            "n_prompts": len(WORKLOAD),
            "repetitions": repetitions,
            "warmup_discarded": warmup,
            "max_new_tokens": max_tokens,
        },
        "host": host,
        "index": {
            "chunk_count": index_meta.get("chunk_count"),
            "build_seconds": index_meta.get("build_seconds"),
            "embedding_model": index_meta.get("embedding_model"),
            "embedding_backend": index_meta.get("embedding_backend"),
            "device": index_meta.get("device"),
            "ann_backend": index_meta.get("ann_backend"),
        },
        "configs": results,
    }
    path = Path(out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def write_bench_markdown(report: dict, out: str | Path = "results/benchmarks.md") -> Path:
    path = Path(out)
    path.parent.mkdir(parents=True, exist_ok=True)
    host = report.get("host", {})
    torch = host.get("torch", {})
    idx = report.get("index", {})
    lines = [
        "# Benchmark results",
        "",
        f"- Generated: `{report.get('generated_utc')}`",
        f"- Host CPU: `{host.get('cpu')}` · OS: `{host.get('os')}` · WSL: `{host.get('wsl')}`",
        f"- GPU: {'present' if torch.get('cuda_available') else 'none detected (no CUDA device)'} · "
        f"driver: `{host.get('nvidia_smi') or 'NOT FOUND'}` · torch CUDA: `{torch.get('cuda_version')}`",
        f"- Index: {idx.get('chunk_count')} chunks · embeddings `{idx.get('embedding_model')}` "
        f"({idx.get('embedding_backend')}) · build {idx.get('build_seconds')} s",
        f"- Workload: {report['workload']['n_prompts']} prompts × "
        f"{report['workload']['repetitions']} reps (1 warm-up discarded), "
        f"max_new_tokens={report['workload']['max_new_tokens']}",
        "",
        "| Config | Status | Model | Device | decode tokens/s per request | total tokens/s | "
        "TTFT s (mean) | latency ms (p50 / p95) | peak VRAM (MB) |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for config, r in report["configs"].items():
        if r.get("status") != "measured":
            lines.append(
                f"| `{config}` | not_measured_on_this_host | — | — | — | — | — | — | — |"
            )
            continue
        tps = r["tokens_per_s"]
        ttft = r["ttft_s"]
        lat = r["latency_ms"]

        def spread(m: dict) -> str:
            if m.get("mean") is None:
                return "—"
            return f"{m['mean']} ± {m['stdev']}" if m.get("stdev") is not None else f"{m['mean']}"

        vram = r.get("peak_vram_mb")
        lines.append(
            f"| `{config}` | measured | {r['model']} | {r['device']} | {spread(tps)} | "
            f"{spread(r['throughput_tokens_per_s'])} | {spread(ttft)} | {lat.get('p50')} / {lat.get('p95')} | "
            f"{vram if vram is not None else 'not_measured'} |"
        )
    lines.append("")
    lines.append("## Skipped configs")
    lines.append("")
    lines.append("| Config | Reason |")
    lines.append("| --- | --- |")
    for config, r in report["configs"].items():
        if r.get("status") != "measured":
            lines.append(f"| `{config}` | {r.get('reason')} |")
    lines.append("")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path
