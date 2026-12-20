"""Estimate standard PD endpoint error from verified STACC simulations only.

The advisor never selects a controller or commands motion. The Studio driver
replays the bundle before handing its bytes to this offline SDK.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import re
import sqlite3
from statistics import mean, median

from nil.lifecycle import Registry, Run, atomic_json, sha256
from nil.robotics.reach import score_reach


NAME = "arm-pd-error"
SCHEMA = "nil.arm-advisor.v1"
IDENTITY = ("engine_version", "stacc_version", "nil_version", "mjcf_sha256")
MAX_MAE_MM = 10.0
MIN_IMPROVEMENT = 0.20


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def _position(target):
    if (not isinstance(target, (list, tuple)) or len(target) != 3 or
            any(type(v) not in (int, float) or not -1e6 <= v <= 1e6 for v in target)):
        raise ValueError("Expected a finite world XYZ target in metres")
    return round(math.hypot(*target[:2]), 5), round(target[2], 5)


def _direction(target):
    # Quantize angle only to handle decimal serialization of XYZ coordinates.
    return str(round(math.degrees(math.atan2(target[1], target[0])) * 10000) % 3600000)


def _features(point, degree):
    r, z = point
    x, y = (r - 0.32) * 10, (z - 0.6) * 5
    return [1, x, y] + ([x*x, x*y, y*y] if degree == 2 else [])


def _estimate(model, point, direction):
    if direction not in model["coefficients"]:
        raise ValueError("Choose one of the calibrated directions")
    if any(not low <= x <= high for (low, high), x in zip(model["bounds_m"], point)):
        raise ValueError("Target outside the calibrated radius or height")
    values = _features(point, model["degree"])
    return max(0.0, math.fsum(a*b for a, b in zip(values, model["coefficients"][direction])))


def _examples(evidence, directional):
    plan, rows = evidence["plan"], evidence["rows"]
    if (evidence["schema"] != "nelo.arm-pilot.v2" or plan["schema"] != "nelo.arm-plan.v1"
            or evidence["passed"] is not True or "conditions" in plan):
        raise ValueError("Require a passing unloaded simulation without obstacles")
    for key in ("rss_sha256", "model_id", "plan_sha256"):
        if not re.fullmatch("[a-f0-9]{64}", evidence[key]):
            raise ValueError("Invalid experiment identity")
    selection, held = plan["selection_m"], plan["held_out_m"]
    targets = selection + held
    if (len(selection) < 12 or len(held) < 8 or len(rows) != len(targets) or len(rows) > 250
            or not 90 <= plan["min_pass_pct"] <= 100):
        raise ValueError("Require at least 12 selection and 8 held-out rows and a 90% pilot gate")
    identity = {key: rows[0][key] for key in IDENTITY}
    if not all(isinstance(v, str) and v for v in identity.values()):
        raise ValueError("Missing simulator or SDK identity")
    samples, seen = [], set()
    for target, row in zip(targets, rows):
        checked = score_reach(row, evidence["model_id"], target)
        if (checked != row or not row["ik_solved"]
                or any(row[key] != value for key, value in identity.items())):
            raise ValueError("Inconsistent score, unsolved target or mixed simulator versions")
        key = tuple(round(x, 6) for x in target)
        if key in seen:
            raise ValueError("Duplicate target")
        seen.add(key)
        samples.append((_position(target), row["trials"][0]["error_m"] * 1000,
                        _direction(target) if directional else "all"))
    n = len(selection)

    def counts(batch):
        return {name: sum(name in row["eligible"] for row in batch) for name in ("pd", "bias_pd")}

    first, second = counts(rows[:n]), counts(rows[n:])
    winner = max(first, key=first.get)
    if (first != evidence["selection"] or second != evidence["held_out"] or winner != evidence["selected"]
            or not first[winner] or second[winner] * 100 < len(held) * plan["min_pass_pct"]):
        raise ValueError("Inconsistent pilot comparison")
    train, test = samples[:n], samples[n:]
    points = {p for p, _, _ in train}
    withheld = {p for p, _, _ in test}
    if points & withheld or len(withheld) < 4:
        raise ValueError("Hold out distinct radius and height pairs, including across azimuths")
    # Only interpolate inside a fully sampled rectangular training grid.
    radii, heights = map(set, zip(*points))
    if len(points) != len(radii) * len(heights) or min(len(radii), len(heights)) < 3:
        raise ValueError("Training requires a complete radius and height grid of at least 3 by 3")
    directions = {d for _, _, d in train}
    if {d for _, _, d in test} != directions or any(
            {p for p, _, ray in train if ray == d} != points
            or {p for p, _, ray in test if ray == d} != withheld for d in directions):
        raise ValueError("Supply a complete training and evaluation grid per direction")
    return identity, train, test


def evaluate(data: bytes, degree=2, *, directional=True):
    """Fit on selection rows only. Compare against two selection-only predictors."""
    import numpy as np

    if type(directional) is not bool or type(degree) is not int or degree not in (1, 2):
        raise ValueError("Choose linear (1) or quadratic (2) features")
    evidence = json.loads(data)
    identity, train, test = _examples(evidence, directional)
    bounds = [[min(col), max(col)] for col in zip(*(p for p, _, _ in train))]
    weights, centers, medians = {}, {}, {}
    for direction in sorted({d for _, _, d in train}):
        group = [(p, v) for p, v, d in train if d == direction]
        design = [_features(p, degree) for p, _ in group]
        labels = [v for _, v in group]
        coef, _, rank, _ = np.linalg.lstsq(design, labels, rcond=None)
        if rank != len(design[0]) or not np.isfinite(coef).all():
            raise ValueError("Cannot fit a finite full-rank error model")
        weights[direction] = coef.tolist()
        medians[direction] = median(labels)
        centers[direction] = {p: median(v for q, v in group if q == p) for p, _ in group}
    model = {
        "schema": SCHEMA, "scope": "offline-simulation", "profile": "pd",
        "dataset_sha256": _digest(data), "implementation_sha256": sha256(__file__),
        "plan_sha256": evidence["plan_sha256"], "rss_sha256": evidence["rss_sha256"],
        "model_id": evidence["model_id"], **identity, "numpy_version": np.__version__,
        "degree": degree, "directional": directional, "coefficients": weights, "bounds_m": bounds,
        "train_count": len(train), "test_count": len(test),
        "gate": {"max_mae_mm": MAX_MAE_MM, "min_improvement": MIN_IMPROVEMENT},
    }
    errors, nearest, constant = [], [], []
    model["evaluation"] = []
    for target, (point, actual, direction) in zip(evidence["plan"]["held_out_m"], test):
        predicted = _estimate(model, point, direction)
        errors.append(abs(predicted - actual))
        examples = centers[direction]
        match = min(examples, key=lambda p: (math.dist(p, point), p))
        nearest.append(abs(examples[match] - actual))
        constant.append(abs(medians[direction] - actual))
        model["evaluation"].append({"target_m": target, "observed_mm": actual, "predicted_mm": predicted,
                                    "nearest_mm": examples[match], "median_mm": medians[direction]})
    mae = mean(errors)
    best = min(mean(nearest), mean(constant))
    model["metrics"] = {"mae_mm": mae, "worst_mm": max(errors), "nearest_mae_mm": mean(nearest),
                        "median_mae_mm": mean(constant), "improvement": 1 - mae / best if best else 0.0}
    model["accepted"] = mae <= MAX_MAE_MM and model["metrics"]["improvement"] >= MIN_IMPROVEMENT
    return model


class ArmAdvisor:
    """Versioned local estimates. The append-only revision log is separate from training."""

    def __init__(self, root):
        self.root = Path(root).resolve()
        self.registry = Registry(self.root / "registry")
        self.db = self.root / "reviews.sqlite"
        with sqlite3.connect(self.db) as db:
            db.execute("""CREATE TABLE IF NOT EXISTS reviews (
                revision INTEGER PRIMARY KEY, version INTEGER, previous INTEGER,
                action TEXT NOT NULL, reviewer TEXT NOT NULL, digest TEXT,
                reviewed_utc TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)""")

    def train(self, data: bytes, degree=2, *, directional=True):
        run = Run(self.root / "runs", NAME, {"degree": degree, "directional": directional, "dataset_sha256": _digest(data)})
        run.status("running")
        try:
            model = evaluate(data, degree, directional=directional)
            (run.path / "dataset.json").write_bytes(data)
            atomic_json(run.path / "advisor.json", model)
            run.log(model["metrics"], step=1)
            record = self.registry.register(NAME, run.path / "advisor.json", {"run_id": run.id})
            run.status("completed", version=record["version"], accepted=model["accepted"])
            return {"run_id": run.id, "version": record["version"], "sha256": record["sha256"],
                    "accepted": model["accepted"], "metrics": model["metrics"]}
        except Exception as exc:
            run.status("failed", error=str(exc))
            raise

    def _resolve(self, version, digest=None, *, recheck=False):
        record = self.registry.resolve(NAME, version)
        if digest is not None and digest != record["sha256"]:
            raise ValueError("Active artifact changed")
        artifact = Path(record["path"]).read_bytes()
        if _digest(artifact) != record["sha256"]:
            raise ValueError("Artifact changed while reading")
        model = json.loads(artifact)
        run_dir = self.root / "runs" / record["metadata"]["run_id"]
        data = (run_dir / "dataset.json").read_bytes()
        if (model["schema"] != SCHEMA or model["implementation_sha256"] != sha256(__file__)
                or model["dataset_sha256"] != _digest(data)
                or json.loads((run_dir / "run.json").read_bytes())["status"] != "completed"):
            raise ValueError("Advisor code, dataset or run changed. Revalidate the experiment.")
        if model["accepted"] is not True or (recheck and evaluate(data, model["degree"], directional=model["directional"]) != model):
            raise ValueError("Advisor failed the held-out gate or could not reproduce its evaluation")
        return model, record["sha256"]

    @staticmethod
    def _current(db):
        db.row_factory = sqlite3.Row
        row = db.execute("SELECT * FROM reviews ORDER BY revision DESC LIMIT 1").fetchone()
        return dict(row) if row else {"revision": 0, "version": None}

    def status(self):
        with sqlite3.connect(self.db) as db:
            state = self._current(db)
        if state["version"] is not None:
            model, _ = self._resolve(state["version"], state["digest"])
            state["metrics"] = model["metrics"]
        return state

    def review(self, action, reviewer, expected_revision, version=None):
        if not isinstance(reviewer, str) or not reviewer.strip() or len(reviewer) > 100:
            raise ValueError("Provide the local reviewer's name")
        with sqlite3.connect(self.db) as db:
            db.execute("BEGIN IMMEDIATE")
            old = self._current(db)
            if type(expected_revision) is not int or old["revision"] != expected_revision:
                raise ValueError("Stale revision. Review the latest status first.")
            if action == "rollback" and version is None and old["revision"]:
                version = old["previous"]
            elif action != "activate" or type(version) is not int or version <= 0:
                raise ValueError("Select an existing version or roll back an existing review")
            if version == old["version"]:
                raise ValueError("That version is already active")
            digest = self._resolve(version, recheck=True)[1] if version is not None else None
            db.execute("""INSERT INTO reviews (revision, version, previous, action, reviewer, digest)
                          VALUES (?, ?, ?, ?, ?, ?)""",
                       (expected_revision + 1, version, old["version"], action, reviewer.strip(), digest))
            return self._current(db)

    def predict(self, data: bytes, target):
        with sqlite3.connect(self.db) as db:
            state = self._current(db)
        if state["version"] is None:
            raise ValueError("No active advisor")
        model, _ = self._resolve(state["version"], state["digest"])
        if _digest(data) != model["dataset_sha256"]:
            raise ValueError("Use the exact experiment reviewed with this advisor")
        point = _position(target)
        direction = _direction(target) if model["directional"] else "all"
        return {"scope": model["scope"], "profile": model["profile"], "version": state["version"],
                "artifact_sha256": state["digest"], "model_id": model["model_id"],
                "mjcf_sha256": model["mjcf_sha256"], "engine_version": model["engine_version"],
                "revision": state["revision"], "dataset_sha256": model["dataset_sha256"],
                "target_m": list(target), "estimated_error_mm": _estimate(model, point, direction),
                "held_out_mae_mm": model["metrics"]["mae_mm"]}
