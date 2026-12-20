"""Estimate standard PD error for a bounded offline review on one frozen model."""
import sqlite3

from .arm_advisor import ArmAdvisor, _digest, _direction, _estimate, _position


def estimate_batch_mm(advisor: ArmAdvisor, data: bytes, targets, *, expected_revision: int):
    """Return one estimate per target, or reject the whole batch if the selection changes."""
    if not isinstance(targets, (list, tuple)) or not 1 <= len(targets) <= 250:
        raise ValueError("Provide 1 to 250 targets")
    with sqlite3.connect(advisor.db) as db:
        state = advisor._current(db)
        if (state["version"] is None or type(expected_revision) is not int
                or state["revision"] != expected_revision):
            raise ValueError("Missing or stale review")
        model, _ = advisor._resolve(state["version"], state["digest"])
        if _digest(data) != model["dataset_sha256"]:
            raise ValueError("Use the exact experiment reviewed with this advisor")
        errors = [_estimate(model, _position(t), _direction(t) if model["directional"] else "all")
                  for t in targets]
        if advisor._current(db)["revision"] != expected_revision:
            raise ValueError("Review changed during batch")
    return errors
