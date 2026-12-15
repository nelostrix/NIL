"""Release evidence assembly and report-based performance regression gates."""

import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def _load(name):
    spec = importlib.util.spec_from_file_location(f"nil_test_{name}", ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_release_matrix_evidence_is_target_scoped_and_hashed(tmp_path):
    matrix = _load("release_matrix")
    wheel = tmp_path / "nil_sdk-0.2.1-py3-none-any.whl"
    wheel.write_bytes(b"candidate-wheel")
    payload = matrix.build_evidence(
        version="0.2.1", wheel=wheel, status="passed",
        generated_at="2026-12-11T00:00:00+00:00", source_parity=True,
    )
    assert payload["schema_version"] == 1
    assert payload["sdk_version"] == "0.2.1"
    assert payload["status"] == "passed"
    assert payload["wheel"] == {
        "name": wheel.name,
        "sha256": hashlib.sha256(b"candidate-wheel").hexdigest(),
    }
    assert payload["source_parity"] is True
    assert payload["hardware_verified"] is False
    assert payload["verified_targets"] == [matrix.host_target()]
    assert payload["unverified_targets"] == [
        target for target in matrix.DECLARED_TARGETS if target != matrix.host_target()
    ]


def test_release_target_lists_stay_aligned():
    matrix = _load("release_matrix")
    assemble = _load("assemble_release_evidence")
    assert matrix.DECLARED_TARGETS == assemble.DECLARED_TARGETS


def _evidence(target, *, status="passed", declared=None, version="0.2.1"):
    return {
        "schema_version": 1,
        "sdk_version": version,
        "status": status,
        "host": dict(target),
        "declared_targets": declared or [
            {"os": "linux", "python": "3.12"},
            {"os": "windows", "python": "3.12"},
        ],
        "verified_targets": [target] if status == "passed" else [],
        "source_parity": True,
        "wheel": {"sha256": "a" * 64},
    }


DECLARED = [{"os": "linux", "python": "3.12"}, {"os": "windows", "python": "3.12"}]


def test_release_index_requires_every_declared_target_and_rejects_failures(tmp_path):
    assemble = _load("assemble_release_evidence")
    (tmp_path / "release-evidence-linux.json").write_text(json.dumps(_evidence({"os": "linux", "python": "3.12"})))
    (tmp_path / "release-evidence-windows.json").write_text(json.dumps(_evidence({"os": "windows", "python": "3.12"})))
    index = assemble.build_index(tmp_path, declared_targets=DECLARED)
    assert index["status"] == "passed"
    assert len(index["verified_targets"]) == 2 and index["missing_targets"] == []
    assert index["sdk_version"] == "0.2.1" and index["hardware_verified"] is False

    (tmp_path / "release-evidence-windows.json").unlink()
    incomplete = assemble.build_index(tmp_path, declared_targets=DECLARED)
    assert incomplete["status"] == "failed"
    assert incomplete["missing_targets"] == [{"os": "windows", "python": "3.12"}]
    assert any("missing targets" in error for error in incomplete["errors"])

    (tmp_path / "release-evidence-macos.json").write_text(json.dumps(
        _evidence({"os": "macos", "python": "3.12"}, status="failed")))
    failed = assemble.build_index(tmp_path, declared_targets=DECLARED)
    assert failed["status"] == "failed"
    assert any("status='failed'" in error for error in failed["errors"])


def test_release_index_rejects_mixed_versions(tmp_path):
    assemble = _load("assemble_release_evidence")
    (tmp_path / "release-evidence-linux.json").write_text(json.dumps(_evidence({"os": "linux", "python": "3.12"})))
    (tmp_path / "release-evidence-windows.json").write_text(json.dumps(
        _evidence({"os": "windows", "python": "3.12"}, version="0.2.2")))
    index = assemble.build_index(tmp_path, require_complete=False, declared_targets=DECLARED)
    assert index["status"] == "failed"
    assert any("mixed sdk versions" in error for error in index["errors"])


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        (lambda item: item.update(sdk_version="not-a-version"), "invalid sdk_version"),
        (lambda item: item["wheel"].update(sha256="bad"), "invalid host/wheel identity"),
        (lambda item: item.update(source_parity=False), "source_parity"),
        (lambda item: item.update(verified_targets=[{"os": "windows", "python": "3.12"}]), "does not match host"),
        (lambda item: item.update(verified_targets=[{"os": "unknown", "python": "3.12"}]), "undeclared"),
    ],
)
def test_release_index_rejects_unverified_identity_claims(tmp_path, mutation, message):
    assemble = _load("assemble_release_evidence")
    payload = _evidence({"os": "linux", "python": "3.12"})
    mutation(payload)
    (tmp_path / "release-evidence-linux.json").write_text(json.dumps(payload))

    index = assemble.build_index(
        tmp_path, require_complete=False, declared_targets=DECLARED,
    )

    assert index["status"] == "failed"
    assert any(message in error for error in index["errors"])


def test_performance_gate_respects_direction_tolerance_and_metadata_ignores():
    gate = _load("check_performance_regressions")
    baseline = {
        "schema_version": 1,
        "platform": "test",
        "latency_ms": 100.0,
        "throughput": 1000.0,
        "config": {"samples": 100, "epochs": 3},
    }
    within = gate.compare_reports(
        baseline,
        {"schema_version": 2, "platform": "other", "latency_ms": 105.0,
         "throughput": 980.0, "config": {"samples": 200, "epochs": 5}},
        tolerance=0.10, lower_is_better=[r"latency_ms"], higher_is_better=[r"throughput"],
    )
    assert within["status"] == "passed"
    assert set(within["compared_metrics"]) == {"latency_ms", "throughput"}
    assert {"schema_version", "config.samples", "config.epochs"} <= set(within["ignored"])
    assert "platform" not in within["compared_metrics"]

    regressed = gate.compare_reports(
        baseline,
        {"latency_ms": 130.0, "throughput": 700.0, "config": {"samples": 100, "epochs": 3}},
        tolerance=0.10, lower_is_better=[r"latency_ms"], higher_is_better=[r"throughput"],
    )
    assert regressed["status"] == "failed"
    assert {failure["metric"] for failure in regressed["failures"]} == {"latency_ms", "throughput"}

    missing = gate.compare_reports(
        {"latency_ms": 1.0, "other_ms": 2.0}, {"latency_ms": 1.0}, require_all=True)
    assert missing["status"] == "failed" and missing["missing"] == ["other_ms"]
    assert any(failure["direction"] == "missing" for failure in missing["failures"])
