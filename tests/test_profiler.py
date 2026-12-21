"""Profiler: synchronized breakdown only for the first sync_steps steps; wall-clock throughput over all steps."""
import json
import time

from src.profiling import Profiler


def test_profiler_sync_window_and_wall_throughput(tmp_path):
    prof = Profiler(tmp_path / "profiling", device="cpu", trace_steps=2, sync_steps=3)
    for _epoch in range(2):
        prof.epoch_start()
        for _ in range(4):
            with prof.phase("forward"):
                time.sleep(0.002)
            prof.step_done(tokens=0, samples=8)
    s = prof.close()
    assert s["steps"] == 8 and s["samples"] == 64
    assert s["synchronized_steps"] == 3
    assert s["samples_per_second"] > 0 and s["step_seconds_mean"] > 0
    assert s["phase_seconds_per_step"]["forward"] >= 0.0015
    saved = json.loads((tmp_path / "profiling" / "summary.json").read_text())
    assert saved["throughput_basis"].startswith("wall clock")
    assert (tmp_path / "profiling" / "trace.json").exists()


def test_profiler_telemetry_buffered_and_bounded(tmp_path):
    prof = Profiler(tmp_path / "p", device="cpu", trace_steps=0, max_summary_samples=10)
    prof.utilization = [float(i) for i in range(95)]
    prof._pending = [{"elapsed_seconds": i, "utilization_percent": 50.0} for i in range(7)]
    assert not (tmp_path / "p" / "gpu_utilization.jsonl").exists()
    s = prof.close()
    lines = (tmp_path / "p" / "gpu_utilization.jsonl").read_text().splitlines()
    assert len(lines) == 7 and prof._pending == []
    assert s["gpu_utilization_samples_total"] == 95
    assert len(s["gpu_utilization_samples"]) <= 10
    assert abs(s["gpu_utilization_mean"] - 47.0) < 1e-9


def test_profiler_nvidia_smi_memory_and_util_fields(tmp_path, monkeypatch):
    monkeypatch.setattr("subprocess.check_output", lambda *a, **kw: "87, 40, 12000, 81920\n")
    prof = Profiler(tmp_path / "p_smi", device="cpu", trace_steps=0)
    row = prof._sample_gpu_once("0")
    assert row["utilization_percent"] == 87.0
    assert row["mem_util_percent"] == 40.0
    assert row["mem_used_mb"] == 12000.0
    assert row["mem_total_mb"] == 81920.0
    s = prof.close()
    assert s["gpu_utilization_mean"] == 87.0
    assert s["mem_utilization_mean"] == 40.0
    assert s["gpu_mem_used_mb_max"] == 12000.0
    lines = (tmp_path / "p_smi" / "gpu_utilization.jsonl").read_text().splitlines()
    assert json.loads(lines[0])["mem_used_mb"] == 12000.0
