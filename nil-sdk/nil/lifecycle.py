"""Local runs, immutable artifact copies and a transactional version registry."""

import hashlib
import json
import math
import os
import re
import shutil
import sqlite3
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


def _replace_atomic(source,target,*,windows=False):
    # Windows readers may temporarily withhold FILE_SHARE_DELETE. Never publish
    # partial JSON or replace the previous committed record with an empty file.
    if not windows:
        os.replace(source,target);return
    import time
    deadline=time.monotonic()+.5
    while True:
        try:os.replace(source,target);return
        except PermissionError as error:
            if getattr(error,'winerror',None) not in (5,32,33) or time.monotonic()>=deadline:raise
            time.sleep(.01)


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(dir=path.parent, prefix=".nil-")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(value, stream, indent=2, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        _replace_atomic(temp,path,windows=os.name=="nt")
    finally:
        if os.path.exists(temp):
            os.unlink(temp)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _name(value):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,99}", value):
        raise ValueError("Use a name of 1–100 letters, digits, dots, underscores or hyphens")
    return value


class Run:
    """One local run with machine-readable events suitable for IDE consumption."""

    def __init__(self, root: str | Path = "./nil_runs", name: str = "training", config: dict[str, Any] | None = None) -> None:
        self.id = f"run-{uuid.uuid4().hex}"
        self.path = Path(root).resolve() / self.id
        self.path.mkdir(parents=True, exist_ok=False)
        self.metadata = {
            "schema_version": 1,
            "id": self.id,
            "name": name,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "status": "created",
            "config": config or {},
        }
        execution = os.environ.get("_NIL_EXECUTION_DIRECTORY")
        if execution:
            self.metadata["execution_job"] = Path(execution).name
        atomic_json(self.path / "run.json", self.metadata)
        if execution:
            atomic_json(Path(execution) / "runs" / f"{self.id}.json", {"path": str(self.path)})

    def event(self, kind: str, data: dict[str, Any] | None = None, step: int | None = None) -> None:
        record = {
            "type": kind,
            "time": datetime.now(timezone.utc).isoformat(),
            "step": step,
            "data": data or {},
        }
        encoded = json.dumps(record, allow_nan=False)
        with (self.path / "events.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(encoded + "\n")

    def status(self, state: str, **details: Any) -> None:
        if state not in {"created", "running", "completed", "cancelled", "failed"}:
            raise ValueError("Unknown run status")
        self.metadata.update(status=state, **details)
        atomic_json(self.path / "run.json", self.metadata)
        self.event(f"job.{state}", details)

    def log(self, metrics: dict[str, Any], step: int) -> None:
        values = {k: float(v) for k, v in metrics.items()}
        if not all(math.isfinite(v) for v in values.values()):
            raise ValueError("Metrics must be finite numbers")
        self.event("metrics", values, step)

    def artifact(self, source: str | Path, name: str | None = None, **metadata: Any) -> dict[str, Any]:
        source = Path(source)
        if source.is_symlink() or not source.is_file():
            raise ValueError("Artifacts must be regular files, not symlinks")
        name = _name(name or source.name)
        target = self.path / "artifacts" / name
        target.parent.mkdir(exist_ok=True)
        # Exclusive create prevents accidental replacement of a registered artifact.
        try:
            with source.open("rb") as src, target.open("xb") as dst:
                shutil.copyfileobj(src, dst)
        except FileExistsError:
            raise
        except BaseException:
            target.unlink(missing_ok=True)
            raise
        record = {
            **metadata,
            "name": name,
            "path": str(target),
            "sha256": sha256(target),
            "bytes": target.stat().st_size,
        }
        self.event("artifact.created", record)
        return record

    def capture_environment(self) -> dict[str, Any]:
        """Record passive package/platform metadata in environment.json without importing backends."""
        from nil import __version__
        from nil.runtime import capabilities

        manifest = {
            "schema_version": 1,
            "sdk_version": __version__,
            "captured_at": datetime.now(timezone.utc).isoformat(),
            **capabilities(),
        }
        atomic_json(self.path / "environment.json", manifest)
        self.event("environment.captured", {"path": str(self.path / "environment.json"), "sdk_version": __version__})
        return manifest


class Registry:
    """Versioned local file artifacts. No executable model deserialization."""

    def __init__(self, root="./nil_registry"):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.execute("""CREATE TABLE IF NOT EXISTS models (
                name TEXT NOT NULL, version INTEGER NOT NULL, record TEXT NOT NULL,
                PRIMARY KEY(name, version))""")

    def _connect(self):
        return sqlite3.connect(self.root / "registry.sqlite", timeout=30)

    def register(self, name: str, file: str | Path, metadata: dict[str, Any] | None = None) -> dict[str, Any]:
        name = _name(name)
        source = Path(file)
        if source.is_symlink() or not source.is_file():
            raise ValueError("Provide a regular artifact file, not a symlink")
        # Serialize metadata before mutating storage.
        json.dumps(metadata or {}, allow_nan=False)
        target = None
        created = False
        try:
            with self._connect() as conn:
                conn.execute("BEGIN IMMEDIATE")
                version = conn.execute(
                    "SELECT COALESCE(MAX(version),0)+1 FROM models WHERE name=?", (name,)
                ).fetchone()[0]
                target = self.root / "artifacts" / name / str(version) / source.name
                target.parent.mkdir(parents=True, exist_ok=False)
                created = True
                shutil.copyfile(source, target)
                sidecar = Path(str(source) + ".json")
                if sidecar.is_file() and not sidecar.is_symlink():
                    manifest = json.loads(sidecar.read_text())
                    if manifest.get("sha256") != sha256(target):
                        raise ValueError("Source checkpoint manifest does not match artifact")
                    atomic_json(str(target) + ".json", manifest)
                record = {
                    "schema_version": 1,
                    "name": name,
                    "version": version,
                    "path": str(target),
                    "sha256": sha256(target),
                    "bytes": target.stat().st_size,
                    "metadata": metadata or {},
                }
                conn.execute(
                    "INSERT INTO models VALUES (?,?,?)",
                    (name, version, json.dumps(record, allow_nan=False)),
                )
            return record
        except BaseException:
            if created:
                shutil.rmtree(target.parent)
            raise

    def resolve(self, name: str, version: int | None = None) -> dict[str, Any]:
        _name(name)
        with self._connect() as conn:
            if version is None:
                row = conn.execute(
                    "SELECT record FROM models WHERE name=? ORDER BY version DESC LIMIT 1", (name,)
                ).fetchone()
            else:
                row = conn.execute(
                    "SELECT record FROM models WHERE name=? AND version=?", (name, version)
                ).fetchone()
        if row is None:
            raise KeyError(f"No registered model {name!r}, version={version!r}")
        record = json.loads(row[0])
        if sha256(record["path"]) != record["sha256"]:
            raise ValueError("Artifact integrity check failed")
        return record

    def load(self, name: str, model: Any, version: int | None = None) -> Any:
        """Restore a NIL checkpoint into an explicitly constructed native model."""
        from nil.training.checkpoint import load

        record = self.resolve(name, version)
        load(record["path"], model)
        return model

    def prune(self, name: str, *, keep: int = 5) -> list[int]:
        """Remove registered versions older than the newest `keep` versions."""
        name = _name(name)
        if isinstance(keep, bool) or not isinstance(keep, int) or keep < 1:
            raise ValueError("keep must be a positive integer")
        removed: list[int] = []
        target_dirs: list[Path] = []
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            rows = conn.execute(
                "SELECT version, record FROM models WHERE name=? ORDER BY version DESC", (name,)
            ).fetchall()
            stale = rows[keep:]
            for version, payload in stale:
                record = json.loads(payload)
                conn.execute("DELETE FROM models WHERE name=? AND version=?", (name, version))
                removed.append(int(version))
                target_dirs.append(Path(record["path"]).parent)
        for directory in target_dirs:
            if directory.exists() and not directory.is_symlink():
                shutil.rmtree(directory, ignore_errors=True)
        return removed


def _read_run_summary(run_dir: Path) -> dict[str, Any]:
    run_file = run_dir / "run.json"
    if run_dir.is_symlink() or run_file.is_symlink() or not run_file.is_file():
        raise ValueError(f"Invalid run directory: {run_dir}")
    metadata = json.loads(run_file.read_text(encoding="utf-8"))
    if metadata.get("schema_version") != 1:
        raise ValueError(f"Unsupported run schema at {run_dir}")
    latest_metrics: dict[str, float] = {}
    artifacts: list[dict[str, Any]] = []
    events_file = run_dir / "events.jsonl"
    if events_file.is_file() and not events_file.is_symlink():
        for line in events_file.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            event = json.loads(line)
            if event.get("type") == "metrics" and isinstance(event.get("data"), dict):
                for key, value in event["data"].items():
                    if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
                        latest_metrics[key] = float(value)
            elif event.get("type") == "artifact.created" and isinstance(event.get("data"), dict):
                artifacts.append(event["data"])
    return {
        "id": metadata.get("id"),
        "name": metadata.get("name"),
        "status": metadata.get("status"),
        "path": str(run_dir),
        "config": dict(metadata.get("config", {})),
        "latest_metrics": latest_metrics,
        "artifact_count": len(artifacts),
    }


def compare_runs(paths: Iterable[str | Path]) -> dict[str, Any]:
    """Compare schema-1 run metadata, config diffs and latest finite metrics."""
    run_dirs = [Path(item).resolve() for item in paths]
    if len(run_dirs) < 2:
        raise ValueError("compare_runs requires at least two run directories")
    runs = [_read_run_summary(path) for path in run_dirs]
    all_keys = sorted({key for run in runs for key in run["config"]})
    config_diffs = {}
    for key in all_keys:
        values = [run["config"].get(key) for run in runs]
        if len({json.dumps(val, sort_keys=True, default=repr) for val in values}) > 1:
            config_diffs[key] = values
    return {"runs": runs, "config_diffs": config_diffs}


def reconcile_runs(root: str | Path, *, jobs_root: str | Path | None = None) -> list[dict[str, Any]]:
    """Reconcile non-terminal local runs against finished/recovered execution jobs."""
    runs_dir = Path(root)
    if not runs_dir.is_dir():
        raise ValueError("Runs root directory does not exist")
    reconciled: list[dict[str, Any]] = []
    jobs_dir = Path(jobs_root).resolve() if jobs_root is not None else None
    for run_file in sorted(runs_dir.glob("*/run.json")):
        if run_file.is_symlink() or run_file.parent.is_symlink():
            continue
        metadata = json.loads(run_file.read_text(encoding="utf-8"))
        if metadata.get("schema_version") != 1 or metadata.get("status") not in {"created", "running"}:
            continue
        job_id = metadata.get("execution_job")
        new_status = None
        reason = None
        if job_id and jobs_dir is not None:
            job_path = jobs_dir / str(job_id)
            if job_path.is_dir():
                job_record = json.loads((job_path / "job.json").read_text(encoding="utf-8"))
                state = job_record.get("status")
                if state in {"completed", "failed", "timed_out", "cancelled", "interrupted", "resource_limited"}:
                    new_status = {"completed": "completed", "cancelled": "cancelled"}.get(state, "failed")
                    reason = None if new_status == "completed" else (job_record.get("error") or f"Reconciled from execution job {state}")
        elif jobs_dir is None:
            new_status = "failed"
            reason = "Reconciled unfinished local run"
        if new_status is not None:
            update = {"status": new_status, "reconciled_at": datetime.now(timezone.utc).isoformat()}
            if reason is not None:
                update["error"] = reason
            metadata.update(update)
            atomic_json(run_file, metadata)
            reconciled.append({"id": metadata.get("id"), "path": str(run_file.parent), "status": new_status, "error": reason})
    return reconciled


def export_mlflow(result: Any, tracking_uri: str, experiment: str = "nil") -> str:
    """Explicitly export a finished local run to an MLflow file/server backend.

    Calling this function opts into the specified backend's network/storage use.
    No implicit default service, credentials or model deserialization is used.
    """
    from nil.runtime import require

    client = require("mlflow.tracking", "tracking").MlflowClient(tracking_uri=tracking_uri)
    existing = client.get_experiment_by_name(experiment)
    experiment_id = existing.experiment_id if existing else client.create_experiment(experiment)
    remote = client.create_run(experiment_id, tags={"nil.run_id": result.run.id})
    run_id = remote.info.run_id
    try:
        for key, value in result.run.metadata["config"].items():
            client.log_param(run_id, key, value)
        for row in result.history:
            for key, value in row.items():
                if key != "epoch":
                    client.log_metric(run_id, key, float(value), step=row["epoch"])
        client.log_artifacts(run_id, str(result.run.path))
        client.set_terminated(run_id, "FINISHED" if result.status == "completed" else "KILLED")
    except BaseException:
        client.set_terminated(run_id, "FAILED")
        raise
    return run_id
