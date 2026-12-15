"""Tests covering Wave A data, selection, evaluation, interop, lifecycle and dashboard contracts."""
import copy
import json
import subprocess
import sys
from pathlib import Path

import pytest

import nil


def test_data_open_and_stream_corruption_and_buffered_shuffle_resume(tmp_path):
    torch = pytest.importorskip("torch")
    torch.set_num_threads(1)

    source = tmp_path / "data.jsonl"
    rows = [json.dumps({"x": index}) + "\n" for index in range(16)]
    source.write_text("".join(rows), encoding="utf-8")

    # Symlink rejection and max_bytes guard on nil.data.open
    link = tmp_path / "link.jsonl"
    link.symlink_to(source)
    with pytest.raises(ValueError, match="symlink"):
        nil.data.open(link)
    with pytest.raises(ValueError, match="max_bytes"):
        nil.data.open(source, max_bytes=10)

    # Corrupt JSON and non-finite constant rejection in JsonlStream
    corrupt = tmp_path / "corrupt.jsonl"
    corrupt.write_text('{"x": 1}\n{bad-json\n', encoding="utf-8")
    with pytest.raises(ValueError, match="Corrupt JSONL"):
        list(nil.data.jsonl_stream(corrupt))

    nonfinite = tmp_path / "nan.jsonl"
    nonfinite.write_text('{"x": NaN}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="Corrupt JSONL"):
        list(nil.data.jsonl_stream(nonfinite))

    # BufferedShuffleStream bounded reservoir shuffle + exact mid-stream Trainer resume
    def to_pair(record):
        val = torch.tensor([record["x"] / 16.0], dtype=torch.float32)
        return val, val * 2.0

    torch.manual_seed(5)
    base_model = torch.nn.Linear(1, 1)
    opts = dict(
        batch_size=2,
        shuffle=False,
        max_batches_per_epoch=2,
        device="cpu",
        seed=5,
        output_dir=tmp_path / "runs",
    )
    full_stream = nil.data.jsonl_stream(source, to_pair, shuffle_buffer=4, seed=19)
    full = nil.train(copy.deepcopy(base_model), full_stream, epochs=3, **opts)

    first_stream = nil.data.jsonl_stream(source, to_pair, shuffle_buffer=4, seed=19)
    first = nil.train(copy.deepcopy(base_model), first_stream, epochs=1, **opts)
    resumed_stream = nil.data.jsonl_stream(source, to_pair, shuffle_buffer=4, seed=19)
    resumed = nil.train(copy.deepcopy(base_model), resumed_stream, epochs=3, resume=first.checkpoint, **opts)

    assert full.history == resumed.history
    for left, right in zip(full.model.parameters(), resumed.model.parameters()):
        torch.testing.assert_close(left, right, rtol=0, atol=0)

    # Reject tampered buffer exceeding declared buffer_size
    bad_state = resumed_stream.state_dict()
    bad_state["buffer"] = bad_state["buffer"] + [{"x": 99}] * 10
    with pytest.raises(ValueError, match="buffer_size"):
        resumed_stream.validate_state_dict(bad_state)


def test_selection_multi_objective_pareto_and_distributed_worker_recovery(tmp_path):
    pytest.importorskip("sklearn")
    from sklearn.datasets import make_regression

    front = nil.selection.pareto_front(
        [
            {"name": "a", "scores": {"acc": 0.9, "loss": 0.2}},
            {"name": "b", "scores": {"acc": 0.85, "loss": 0.1}},
            {"name": "c", "scores": {"acc": 0.8, "loss": 0.3}},  # dominated by a and b
        ],
        {"acc": "max", "loss": "min"},
    )
    assert [item["name"] for item in front] == ["a", "b"]

    X, y = make_regression(n_samples=40, n_features=3, random_state=7)
    ridge = nil.model("ridge_regression")
    mo = nil.selection.multi_objective(
        ridge,
        X,
        y,
        {"alpha": [0.01, 1.0, 100.0]},
        scoring=["neg_mean_squared_error", "neg_mean_absolute_error"],
        directions={"neg_mean_squared_error": "max", "neg_mean_absolute_error": "max"},
        method="grid",
        max_trials=3,
        cv=2,
        max_fits=6,
    )
    assert mo["fit_count"] == 6 and len(mo["trials"]) == 3 and len(mo["pareto"]) >= 1

    # Distributed search lease claim, expiry recovery and deterministic best selection without sockets
    db_path = tmp_path / "search.sqlite"
    search = nil.selection.distributed_search(
        ridge, X, y, {"alpha": [0.1, 1.0, 10.0]}, storage=db_path, max_trials=3, cv=2, max_fits=6, seed=1
    )
    try:
        stale_trial = search.claim("worker-dead", lease_seconds=0.1)
        assert stale_trial is not None
        search.db.execute("UPDATE trials SET expires = 0 WHERE number = ?", (stale_trial.number,))
        search.db.commit()
        with pytest.raises(RuntimeError, match="lease lost"):
            search.complete(stale_trial, 1.0)
        search.run(ridge, X, y, cv_plan=search.cv_plan, scoring=search.scoring, worker="worker-live")
        rows = search.results()
        assert rows[0]["status"] == "failed" and "expired" in rows[0]["error"].lower()
        assert all(row["status"] == "completed" for row in rows[1:])
        assert search.best()["number"] in {1, 2}
    finally:
        search.close()


def test_evaluation_subgroup_drift_and_multi_seed_reports(tmp_path):
    pytest.importorskip("sklearn")
    np = pytest.importorskip("numpy")

    rng = np.random.default_rng(7)
    X = rng.normal(size=(40, 3))
    y = (2.0 * X[:, 0] - X[:, 1] > 0).astype(int)
    groups = np.array(["a"] * 20 + ["b"] * 20)
    clf = nil.fit(nil.model("logistic_regression", random_state=7), X, y, output_dir=tmp_path)

    sub = nil.inspection.subgroup_report(clf, X, y, groups)
    assert sub["group_count"] == 2
    assert set(sub["groups"]) == {"a", "b"}
    assert "accuracy" in sub["summary"] and sub["summary"]["accuracy"]["spread"] >= 0.0
    assert "causal" in sub["disclaimer"].lower()

    drift = nil.inspection.drift_report(X[:20], X[20:] + 3.0, feature_names=["f0", "f1", "f2"])
    assert drift["feature_count"] == 3 and drift["max_standardized_mean_diff"] > 1.0
    assert drift["max_out_of_range_fraction"] > 0.0
    assert "label shift" in drift["disclaimer"].lower()

    multi = nil.inspection.multi_seed_report(
        lambda seed: {"accuracy": 0.8 + 0.01 * seed},
        [1, 2, 3],
    )
    assert multi["seed_count"] == 3
    assert multi["summary"]["accuracy"]["mean"] == pytest.approx(0.82)
    assert len(multi["per_seed"]) == 3
    with pytest.raises(ValueError, match="at least two"):
        nil.inspection.multi_seed_report(lambda s: {"a": 1.0}, [1])


def test_evaluation_reference_weighting_threshold_and_degenerate_inputs(tmp_path):
    pytest.importorskip("sklearn")
    torch = pytest.importorskip("torch")
    torch.set_num_threads(1)

    # Classical weighted regression and single-sample / single-class degenerate guards
    reg = nil.fit(nil.model("linear_regression"), [[0.0], [1.0], [2.0]], [0.0, 2.0, 4.0], output_dir=tmp_path)
    weighted = nil.evaluate(reg, [[0.0], [2.0]], [1.0, 4.0], sample_weight=[1.0, 3.0])
    # Errors: |1-0|=1 (w=1), |4-4|=0 (w=3) -> MAE = 0.25, MSE = 0.25
    assert weighted["mae"] == pytest.approx(0.25)
    assert weighted["mse"] == pytest.approx(0.25)
    single_row = nil.evaluate(reg, [[1.0]], [2.0])
    assert single_row["r2"] is None and single_row["mae"] == pytest.approx(0.0)
    with pytest.raises(ValueError, match="sample_weight"):
        nil.evaluate(reg, [[0.0], [1.0]], [0.0, 2.0], sample_weight=[0.0, 0.0])

    # Single-class held-out classification sets balanced_accuracy to None instead of raising
    clf = nil.fit(nil.model("logistic_regression"), [[-1.0], [1.0]], [0, 1], output_dir=tmp_path)
    one_class = nil.evaluate(clf, [[-1.0], [-0.5]], [0, 0])
    assert one_class["balanced_accuracy"] is None and one_class["accuracy"] == pytest.approx(1.0)

    # Neural binary threshold at logit=0 and empty loader / non-finite rejection
    class FixedLogitModel(torch.nn.Module):
        def forward(self, x):
            return x

    bce_data = nil.data.tensors(torch.tensor([[-1.0], [0.0], [1.0]]), torch.tensor([[0.0], [1.0], [1.0]]))
    bce_metrics = nil.evaluate(FixedLogitModel(), bce_data, task="binary_classification", device_name="cpu")
    # Logit >= 0 predicts positive: [-1 -> 0, 0 -> 1, 1 -> 1], exact match -> accuracy 1.0, f1_micro 1.0
    assert bce_metrics["accuracy"] == pytest.approx(1.0)
    assert bce_metrics["f1_micro"] == pytest.approx(1.0)
    with pytest.raises(ValueError, match="empty"):
        nil.evaluate(FixedLogitModel(), nil.data.tensors(torch.empty(0, 1), torch.empty(0, 1)), device_name="cpu")


def test_interop_schema_rejection_and_atomic_onnx_export(tmp_path):
    torch = pytest.importorskip("torch")
    onnx = pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    np = pytest.importorskip("numpy")
    torch.set_num_threads(1)

    model = torch.nn.Linear(2, 1)
    out = tmp_path / "model.onnx"
    exported = nil.optimization.export_onnx(
        model,
        torch.randn(1, 2),
        out,
        input_names=["x"],
        output_names=["y"],
        dynamic_axes={"x": {0: "batch"}, "y": {0: "batch"}},
    )
    assert exported.is_file()
    rt = nil.inference.OnnxModel(exported)
    probe = np.ones((4, 2), dtype="float32")
    np.testing.assert_allclose(rt.predict(probe)[0], model(torch.from_numpy(probe)).detach().numpy(), atol=1e-5)

    # Failed ONNX export preserves an existing valid ONNX file intact
    before_bytes = out.read_bytes()
    with pytest.raises(ValueError, match="opset_version"):
        nil.optimization.export_onnx(model, torch.randn(1, 2), out, opset_version=2)
    assert out.read_bytes() == before_bytes
    with pytest.raises(TypeError, match="torch.nn.Module"):
        nil.optimization.export_onnx(object(), torch.randn(1, 2), tmp_path / "bad.onnx")

    # Unrecognized schema rejection preserves classical and native artifacts intact
    c_res = nil.fit(nil.model("linear_regression"), [[0.0], [1.0]], [0.0, 2.0], output_dir=tmp_path / "c_run")
    bundle = nil.save(c_res, tmp_path / "c_bundle")
    manifest = json.loads((bundle / "manifest.json").read_text())
    manifest["schema_version"] = 999
    (bundle / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="Unsupported"):
        nil.load(bundle, trusted=True)
    assert (bundle / "model.joblib").is_file()

    native_path = tmp_path / "native.json"
    nil.native.save(nil.native.Linear(1, 1), native_path)
    native_payload = json.loads(native_path.read_text())
    native_payload["format"] = "nil-native-v999"
    native_path.write_text(json.dumps(native_payload))
    with pytest.raises(ValueError, match="Unsupported"):
        nil.native.load(native_path)
    assert native_path.is_file()


def test_lifecycle_environment_compare_reconcile_and_registry_prune(tmp_path):
    torch = pytest.importorskip("torch")
    torch.set_num_threads(1)

    r1 = nil.Run(tmp_path / "runs", name="a", config={"lr": 0.1})
    env1 = r1.capture_environment()
    assert env1["schema_version"] == 1 and env1["hardware_verified"] is False
    assert (r1.path / "environment.json").is_file()
    r1.status("running")
    r1.log({"loss": 0.5}, 1)
    r1.status("completed")

    r2 = nil.Run(tmp_path / "runs", name="b", config={"lr": 0.01})
    r2.status("running")
    r2.log({"loss": 0.25}, 1)
    r2.status("completed")

    compared = nil.lifecycle.compare_runs([r1.path, r2.path])
    assert compared["config_diffs"] == {"lr": [0.1, 0.01]}
    assert compared["runs"][1]["latest_metrics"]["loss"] == pytest.approx(0.25)

    # Reconcile an unfinished run whose job has terminated
    jobs_dir = tmp_path / "jobs"
    job_dir = jobs_dir / "job-123"
    job_dir.mkdir(parents=True)
    (job_dir / "job.json").write_text(json.dumps({"schema_version": 1, "id": "job-123", "status": "timed_out", "error": "timeout"}))
    r3 = nil.Run(tmp_path / "runs", name="c")
    r3.metadata["execution_job"] = "job-123"
    nil.lifecycle.atomic_json(r3.path / "run.json", r3.metadata)
    reconciled = nil.lifecycle.reconcile_runs(tmp_path / "runs", jobs_root=jobs_dir)
    assert len(reconciled) == 1 and reconciled[0]["status"] == "failed"

    # A completed execution job closes the run as completed rather than failed
    completed_dir = jobs_dir / "job-456"
    completed_dir.mkdir(parents=True)
    (completed_dir / "job.json").write_text(json.dumps({"schema_version": 1, "id": "job-456", "status": "completed"}))
    r4 = nil.Run(tmp_path / "runs", name="d")
    r4.metadata["execution_job"] = "job-456"
    nil.lifecycle.atomic_json(r4.path / "run.json", r4.metadata)
    reconciled = nil.lifecycle.reconcile_runs(tmp_path / "runs", jobs_root=jobs_dir)
    assert len(reconciled) == 1 and reconciled[0]["status"] == "completed"
    assert reconciled[0]["error"] is None
    completed_record = json.loads((r4.path / "run.json").read_text())
    assert completed_record["status"] == "completed" and "error" not in completed_record

    # Registry retention pruning preserves latest keep versions and deletes older versions
    ckpt = tmp_path / "m.pt"
    model = torch.nn.Linear(1, 1)
    nil.training.checkpoint.save(ckpt, model)
    reg = nil.Registry(tmp_path / "reg")
    for _ in range(3):
        reg.register("demo", ckpt)
    removed = reg.prune("demo", keep=1)
    assert removed == [2, 1]
    assert reg.resolve("demo")["version"] == 3
    with pytest.raises(KeyError):
        reg.resolve("demo", version=1)


def test_validation_dashboard_and_passive_onboarding_cli(tmp_path):
    root = Path(__file__).resolve().parents[2]
    dashboard_script = root / "scripts" / "validation_dashboard.py"
    env = {"PYTHONPATH": str(root / "nil-sdk"), "PATH": ""}
    proc = subprocess.run(
        [sys.executable, "-S", str(dashboard_script), "--json"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(proc.stdout)
    assert payload["schema_version"] == 1
    assert payload["workflow_counts"]["total"] >= 1
    assert "actual_cuda_and_multi_gpu_targets" in payload["open_external_gates"]

    # Passive onboarding CLI commands work without optional backends or side effects
    for cmd in (["doctor"], ["models"], ["workflows", "--json"], ["help", "contracts"]):
        cli_proc = subprocess.run(
            [sys.executable, "-S", "-m", "nil", *cmd],
            cwd=tmp_path,
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        assert cli_proc.stdout
