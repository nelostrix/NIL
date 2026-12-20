from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
from contextlib import nullcontext
from tempfile import TemporaryFile
from threading import Event
from types import SimpleNamespace

import pytest


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts/benchmark_hybrid_transformer.py"
RECIPE = ROOT / "benchmarks/budgets/hybrid-transformer-smoke.json"
BUDGETS = ROOT / "benchmarks/budgets/hybrid-transformer-local-gate.json"
spec = importlib.util.spec_from_file_location("hybrid_benchmark", SCRIPT)
benchmark = importlib.util.module_from_spec(spec)
spec.loader.exec_module(benchmark)


def test_host_and_file_adam_match_torch_over_multiple_steps(tmp_path):
    torch = pytest.importorskip("torch")
    initial = [torch.linspace(-1, 1, 11), torch.tensor([1.0, -3.0, 2.0])]
    parameters = [[torch.nn.Parameter(value.clone()) for value in initial] for _ in range(3)]
    learning_rate = 0.01
    reference = torch.optim.Adam(parameters[0], lr=learning_rate, foreach=False)
    with TemporaryFile(dir=tmp_path, buffering=0) as scratch:
        ram = benchmark.HostAdam(torch, parameters[1], learning_rate=learning_rate, chunk_elements=4)
        ssd = benchmark.HostAdam(torch, parameters[2], learning_rate=learning_rate,
                                 chunk_elements=4, scratch=scratch)
        for step in range(1, 5):
            for group in parameters:
                for parameter, values in zip(group, initial, strict=True):
                    parameter.grad = values.square() - step / 3
            reference.step()
            ram.step()
            ssd.step()
            for expected, host, disk in zip(*parameters, strict=True):
                torch.testing.assert_close(host, expected, rtol=1e-6, atol=1e-7)
                torch.testing.assert_close(disk, host, rtol=0, atol=0)
        assert ssd.steps == ram.steps == 4
        assert ssd.bytes_read == 3 * 14 * 8
        assert ssd.bytes_written == 4 * 14 * 8
        assert scratch.seek(0, 2) == 14 * 8


@pytest.mark.parametrize("pipeline", [False, True])
def test_all_placements_reach_the_same_validation_gate_from_cli(tmp_path, pipeline):
    pytest.importorskip("torch")
    report = tmp_path / "smoke.json"
    command = [
        sys.executable, "-I", str(SCRIPT), "--recipe", str(RECIPE), "--output", str(report),
        "--cpu-smoke", "--scratch-dir", str(tmp_path), "--scratch-bytes", "1048576",
        "--chunk-elements", "77", "--repeats", "1",
    ]
    if pipeline:
        command.append("--compare-pipeline")
    subprocess.run(command, check=True, cwd=tmp_path, timeout=90)
    evidence = json.loads(report.read_text())
    assert evidence["status"] == "passed"
    assert evidence["compute_device"] == "cpu" and evidence["cpu_smoke"]
    assert "speedup_vs_gpu" not in evidence
    expected_modes = list(benchmark.MODES) + (["ram", "ssd"] if pipeline else [])
    assert [row["mode"] for row in evidence["runs"]] == expected_modes
    if pipeline:
        assert len(evidence["pipeline_parity"]) == 2
        assert all(pair["matched"] for pair in evidence["pipeline_parity"])
    ends = [row["validation"][-1] for row in evidence["runs"]]
    assert len({row["step"] for row in ends}) == 1
    assert [row["loss"] for row in ends] == pytest.approx([ends[0]["loss"]] * len(ends), abs=2e-6)
    assert ends[0]["loss"] <= evidence["target_validation_loss"]
    assert evidence["runs"][-1]["scratch_bytes_read"] > 0
    assert evidence["runs"][-1]["scratch_bytes_written"] > 0
    assert all(row["gpu_peak_allocated_bytes"] is None for row in evidence["runs"])


@pytest.mark.parametrize("device_name", ["cpu", "cuda"])
@pytest.mark.parametrize("file_backed", [False, True])
def test_pipelined_adam_preserves_weights_and_moments(tmp_path, device_name, file_backed):
    torch = pytest.importorskip("torch")
    if device_name == "cuda" and (torch.version.cuda is None or not torch.cuda.is_available()):
        pytest.skip("Requires actual NVIDIA CUDA for stream and event acceptance")
    device = torch.device(device_name)
    initial = [torch.linspace(-1, 1, 11, device=device), torch.tensor([1.0, -3.0, 2.0], device=device)]
    actual, expected = [[torch.nn.Parameter(value.clone()) for value in initial] for _ in range(2)]
    options = {"learning_rate": 0.01, "chunk_elements": 4}
    observed_file = TemporaryFile(dir=tmp_path, buffering=0) if file_backed else nullcontext()
    reference_file = TemporaryFile(dir=tmp_path, buffering=0) if file_backed else nullcontext()

    def objective(parameters, step):
        left, right = parameters
        return ((left[:3] * right + left[-3:]).square().sum()
                + (left - step / 3).square().sum())

    with observed_file as observed, reference_file as reference:
        sync = benchmark.HostAdam(torch, expected, scratch=reference, **options)
        with benchmark.PipelinedHostAdam(torch, actual, device=device, scratch=observed, **options) as pipeline:
            for step in range(1, 5):
                for parameter in (*actual, *expected):
                    parameter.grad = None
                unchanged = [parameter.detach().clone() for parameter in actual]
                pipeline.backward(objective(actual, step))
                for parameter, previous in zip(actual, unchanged, strict=True):
                    torch.testing.assert_close(parameter, previous, rtol=0, atol=0)
                pipeline.step()
                objective(expected, step).backward()
                sync.step()
                for parameter, control in zip(actual, expected, strict=True):
                    torch.testing.assert_close(parameter, control, rtol=0, atol=0)
                if file_backed:
                    observed.seek(0)
                    reference.seek(0)
                    assert observed.read() == reference.read()
                else:
                    torch.testing.assert_close(pipeline.moments, sync.moments, rtol=0, atol=0)
            assert pipeline.steps == sync.steps == 4
            assert pipeline.bytes_read == sync.bytes_read
            assert pipeline.bytes_written == sync.bytes_written


def test_ssd_pipeline_prefetches_the_next_tile_before_update(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    device = torch.device("cpu")
    weights = torch.nn.Parameter(torch.arange(11, dtype=torch.float32))
    with TemporaryFile(dir=tmp_path, buffering=0) as scratch:
        with benchmark.PipelinedHostAdam(torch, [weights], device=device, learning_rate=0.01,
                                         chunk_elements=4, scratch=scratch) as pipeline:
            pipeline.backward(weights.square().sum())
            pipeline.step()
            weights.grad = None
            prefetched = Event()
            original_transfer = pipeline.transfer_moment
            original_update = benchmark.adam_update

            def record_prefetch(index, offset, tensor, *, read):
                original_transfer(index, offset, tensor, read=read)
                if read and index == 1 and offset == 4:
                    prefetched.set()

            def require_lookahead(*args):
                assert prefetched.wait(5), "next SSD tile was not prefetched during the current update"
                original_update(*args)

            monkeypatch.setattr(pipeline, "transfer_moment", record_prefetch)
            monkeypatch.setattr(benchmark, "adam_update", require_lookahead)
            pipeline.backward(weights.square().sum())
            pipeline.step()
            assert pipeline.steps == 2


def test_host_update_starts_inside_backward_without_publishing_weights(monkeypatch):
    torch = pytest.importorskip("torch")
    weights = torch.nn.Parameter(torch.arange(8, dtype=torch.float32))
    previous = weights.detach().clone()
    started = Event()
    original = benchmark.adam_update

    def mark_update(*args):
        started.set()
        original(*args)

    def later_hook(parameter):
        assert started.wait(5), "CPU update did not start while backward was still active"
        torch.testing.assert_close(parameter, previous, rtol=0, atol=0)

    monkeypatch.setattr(benchmark, "adam_update", mark_update)
    with benchmark.PipelinedHostAdam(torch, [weights], device=weights.device, learning_rate=0.01,
                                     chunk_elements=4) as pipeline:
        handle = weights.register_post_accumulate_grad_hook(later_hook)
        try:
            pipeline.backward(weights.square().sum())
            pipeline.step()
        finally:
            handle.remove()
        assert pipeline.steps == 1 and not torch.equal(weights, previous)


def test_ssd_pipeline_stops_before_publishing_after_short_read(tmp_path):
    torch = pytest.importorskip("torch")
    weights = torch.nn.Parameter(torch.arange(9, dtype=torch.float32))
    with TemporaryFile(dir=tmp_path, buffering=0) as scratch:
        with benchmark.PipelinedHostAdam(torch, [weights], device=weights.device, learning_rate=0.01,
                                         chunk_elements=4, scratch=scratch) as pipeline:
            pipeline.backward(weights.square().sum())
            pipeline.step()
            previous = weights.detach().clone()
            weights.grad = None
            scratch.truncate(0)
            pipeline.backward(weights.square().sum())
            with pytest.raises(OSError, match="Short transfer"):
                pipeline.step()
            torch.testing.assert_close(weights, previous, rtol=0, atol=0)
            assert pipeline.steps == 1
            with pytest.raises(RuntimeError, match="complete backward"):
                pipeline.step()


@pytest.mark.parametrize(("step", "loss"), [(8, 0.12), (10, 0.1)])
def test_pipeline_parity_rejects_different_loss_or_target_step(step, loss):
    reference = {"mode": "ssd", "replica": 0, "status": "target_reached", "schedule": "sync",
                 "validation": [{"step": 0, "loss": 2.0}, {"step": 8, "loss": 0.1}]}
    observed = {**reference, "schedule": "pipeline",
                "validation": [{"step": 0, "loss": 2.0}, {"step": step, "loss": loss}]}
    assert not benchmark.pipeline_parity([reference, observed])[0]["matched"]


def test_cuda_target_absence_never_falls_back_to_a_cpu_result():
    torch = pytest.importorskip("torch")
    args = SimpleNamespace(cpu_smoke=False, reference=None)
    backend = SimpleNamespace(device=torch.device, version=SimpleNamespace(cuda=None))
    report = {"runs": []}
    assert benchmark.run(backend, {}, args, report) == 2
    assert report["status"] == "target_blocked" and not report["runs"]


def test_resident_cpu_contract_and_budget_gate_from_cli(tmp_path):
    pytest.importorskip("torch")
    if sys.platform not in ("linux", "darwin"):
        pytest.skip("Requires measured Linux or macOS process peak RSS")
    path = tmp_path / "cpu.json"
    command = [sys.executable, "-I", str(SCRIPT), "--recipe", str(RECIPE), "--output", str(path),
               "--reference", "cpu", "--repeats", "1", "--budgets"]
    subprocess.run([*command, str(BUDGETS)], check=True, cwd=tmp_path, timeout=90)
    report = json.loads(path.read_text())
    assert report["schema_version"] == 2 and report["status"] == "passed"
    row, = report["runs"]
    assert row["mode"] == "resident" and row["budget_violations"] == []
    assert row["process_peak_rss_bytes"] > 0
    recipe = json.loads(RECIPE.read_text())

    corrupted = deepcopy(row)
    corrupted["steps"][0]["scratch_bytes_read"] = 1
    with pytest.raises(ValueError, match="per-step scratch"):
        benchmark.validate_sample(corrupted, recipe, {})

    corrupted = deepcopy(row)
    corrupted["validation"][-1]["loss"] = float("nan")
    with pytest.raises(ValueError, match="validation measurements"):
        benchmark.validate_sample(corrupted, recipe, {})

    no_cgroup = deepcopy(row)
    no_cgroup["cgroup_v2"]["after"] = None
    assert benchmark.validate_sample(no_cgroup, recipe, {"max_cgroup_peak_bytes": 1024}) == [
        {"metric": "max_cgroup_peak_bytes", "limit": 1024, "actual": None}
    ]

    budgets = json.loads(BUDGETS.read_text())
    budgets["limits"]["max_process_peak_rss_bytes"] = 1
    tiny = tmp_path / "tiny-budget.json"
    tiny.write_text(json.dumps(budgets))
    result = subprocess.run([*command, str(tiny)], cwd=tmp_path, timeout=90)
    assert result.returncode == 1
    failed, = json.loads(path.read_text())["runs"]
    assert failed["status"] == "budget_failed"
    assert failed["budget_violations"][0]["metric"] == "max_process_peak_rss_bytes"


def test_cgroup_v2_snapshot_preserves_device_counters_and_missing_values(tmp_path):
    (tmp_path / "memory.peak").write_text("4096\n")
    (tmp_path / "memory.max").write_text("max\n")
    (tmp_path / "memory.stat").write_text("anon 2048\nfile 1024\n")
    (tmp_path / "memory.events").write_text("oom 0\noom_kill 0\n")
    (tmp_path / "cpu.stat").write_text("usage_usec 7\n")
    (tmp_path / "io.stat").write_text("259:0 rbytes=4096 wbytes=8192 rios=1 wios=2\n")
    sample = benchmark.cgroup_snapshot(tmp_path)
    assert sample["memory.peak"] == 4096 and sample["memory.max"] == "max"
    assert sample["memory.current"] is None and sample["memory.stat"]["file"] == 1024
    assert sample["memory.events"]["oom_kill"] == 0 and sample["cpu.stat"]["usage_usec"] == 7
    assert sample["io.stat"]["259:0"]["wbytes"] == 8192


def test_ssd_budget_refuses_before_training(tmp_path):
    torch = pytest.importorskip("torch")
    recipe = benchmark.validate_recipe(json.loads(RECIPE.read_text()))
    with pytest.raises(ValueError, match="optimizer scratch"):
        benchmark.run_mode(torch, recipe, "ssd", device=torch.device("cpu"), scratch_dir=tmp_path,
                           scratch_bytes=1, chunk_elements=77, replica=0)
    assert not list(tmp_path.iterdir())


def test_transformer_prefix_cannot_attend_to_later_tokens():
    torch = pytest.importorskip("torch")
    recipe = benchmark.validate_recipe(json.loads(RECIPE.read_text()))
    torch.manual_seed(recipe["seed"])
    model = benchmark.make_model(torch, recipe, length=4).eval()
    with torch.no_grad():
        logits = model(torch.tensor([[1, 2, 3, 4], [1, 2, 0, 0]]))
    torch.testing.assert_close(logits[0, :2], logits[1, :2])
