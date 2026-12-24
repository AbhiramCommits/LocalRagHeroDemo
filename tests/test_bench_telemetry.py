"""Benchmark harness and telemetry tests (must degrade gracefully, never raise)."""

from __future__ import annotations

import pytest

from localrag.telemetry import GpuMonitor, host_profile


@pytest.fixture
def no_gpu(monkeypatch):
    """The skip tests must also pass on a machine that has a GPU."""
    from localrag import bench

    info = {**bench.torch_info(), "cuda_available": False}
    monkeypatch.setattr(bench, "torch_info", lambda: info)


def test_gpu_monitor_absent_degrades_without_raising():
    with GpuMonitor() as monitor:
        pass
    summary = monitor.summary()
    assert summary.status in ("measured", "not_measured_on_this_host")
    assert isinstance(summary.as_dict(), dict)


def test_host_profile_reports_real_fields():
    profile = host_profile()
    assert profile.python_version
    assert isinstance(profile.is_wsl, bool)
    assert isinstance(profile.gpus, list)


def test_bench_runs_extractive_config(tmp_path, settings):
    from localrag.bench import run_bench

    report = run_bench(
        settings,
        out=tmp_path / "bench.json",
        configs=("extractive_cpu",),
        repetitions=1,
        warmup=0,
        max_tokens=16,
    )
    result = report["configs"]["extractive_cpu"]
    assert result["status"] == "measured"
    assert result["n_prompts"] == 12
    assert result["tokens_per_s"]["mean"] is not None
    assert (tmp_path / "bench.json").exists()


def test_bench_skips_unsupported_configs(tmp_path, settings, no_gpu):
    from localrag.bench import run_bench

    report = run_bench(
        settings,
        out=tmp_path / "bench.json",
        configs=("hf_cuda_fp16", "hf_cuda_fp16_batch4", "endpoint_vllm_or_nim"),
        repetitions=1,
        warmup=0,
        max_tokens=16,
    )
    for config in ("hf_cuda_fp16", "hf_cuda_fp16_batch4", "endpoint_vllm_or_nim"):
        assert report["configs"][config]["status"] == "not_measured_on_this_host"
        assert report["configs"][config]["reason"]


def test_bench_markdown_renders_skips(tmp_path, settings, no_gpu):
    from localrag.bench import run_bench, write_bench_markdown

    report = run_bench(
        settings, out=tmp_path / "b.json", configs=("extractive_cpu", "hf_cuda_fp16"),
        repetitions=1, warmup=0, max_tokens=16,
    )
    path = write_bench_markdown(report, tmp_path / "b.md")
    text = path.read_text(encoding="utf-8")
    assert "extractive_cpu" in text
    assert "not_measured_on_this_host" in text


def test_batch_config_batches_distinct_prompts():
    from localrag.backends import Generation, GenStats
    from localrag.bench import _generate_all

    seen = []

    class Batched:
        def generate_batch(self, prompts, max_tokens):
            seen.append(prompts)
            return [Generation("x", GenStats(completion_tokens=3)) for _ in prompts]

    results = _generate_all(Batched(), [["a", "b"], ["c", "d"]], 8, 1)
    assert seen == [["a", "b"], ["c", "d"]]
    assert [len(latencies) for _, latencies, _ in results] == [2, 2]
