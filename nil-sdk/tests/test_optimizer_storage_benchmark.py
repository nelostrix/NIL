import importlib.util
from pathlib import Path

import pytest


SCRIPT = Path(__file__).resolve().parents[2] / "scripts/benchmark_optimizer_storage.py"
spec = importlib.util.spec_from_file_location("optimizer_storage_benchmark", SCRIPT)
benchmark = importlib.util.module_from_spec(spec)
spec.loader.exec_module(benchmark)


def test_scratch_benchmark_tracks_both_directions_and_cache_phases(tmp_path):
    size, chunk = 32768, 4096
    report = benchmark.benchmark(tmp_path, size, [chunk], repeats=1, cooldown=0)
    assert report["status"] == "passed" and len(report["passes"]) == 6
    expected = {"sequential-read": (size, 0), "sequential-write": (0, size), "mixed-read-write": (size, size)}
    for row in report["passes"]:
        assert (row["logical_read_bytes"], row["logical_write_bytes"]) == expected[row["pattern"]]
        assert row["aggregate_mib_per_second"] > 0
        assert row["p50_chunk_ms"] <= row["p95_chunk_ms"] <= row["p99_chunk_ms"]
        if row["phase"] == "repeat":
            assert row["cache"] == "immediate_repeat"
    assert not list(tmp_path.iterdir())


def test_nvme_acceptance_cannot_pass_on_an_unknown_device(tmp_path, monkeypatch):
    monkeypatch.setattr(benchmark, "backing_device", lambda _: {"direct_nvme": None})
    result = benchmark.benchmark(tmp_path, 4096, [4096], repeats=1, cooldown=0, require_nvme=True)
    assert result["status"] == "target_blocked" and result["passes"] == []
    with pytest.raises(OSError, match="Short scratch"):
        benchmark.full_transfer(4096, 1)
