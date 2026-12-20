"""Evaluate evidence from STACC. Pure scoring, no model or actuator access."""
import math
import re


def _finite(v):
    return type(v) in (int, float) and -math.inf < v < math.inf


def _xyz(values):
    return isinstance(values, list) and len(values) == 3 and all(map(_finite, values))


def _valid_trace(trial, pose):
    # STACC exports one world-space sample every 100 ms for two seconds.
    samples = trial.get("trace_txyz")
    if not isinstance(samples, list) or len(samples) != 20:
        return False
    for i, sample in enumerate(samples, start=1):
        if (not isinstance(sample, list) or len(sample) != 4 or not _xyz(sample[1:])
                or not _finite(sample[0]) or not math.isclose(sample[0], i / 10)):
            return False
    return samples[-1][1:] == pose


def _valid_conditions(value):
    if not isinstance(value, dict) or value.keys() - {"payload_kg", "obstacle"}:
        return False
    mass = value.get("payload_kg")
    if not _finite(mass) or not (mass == 0 or 0.001 <= mass <= 100):
        return False
    if "obstacle" not in value:
        return mass > 0
    box = value["obstacle"]
    return (isinstance(box, dict) and set(box) == {"center_m", "size_m"}
            and _xyz(box["center_m"]) and all(abs(x) <= 1e6 for x in box["center_m"])
            and _xyz(box["size_m"]) and all(0.001 <= x <= 100 for x in box["size_m"]))


def score_reach(report, model_id, target_m, conditions=None):
    """Only recommend a controller with matching, settled simulation evidence."""
    if (not isinstance(report, dict) or report.get("schema") != "stacc.reach.v1"
            or ("conditions" in report) != (conditions is not None)
            or (conditions is not None and (not _valid_conditions(conditions)
                or not _valid_conditions(report.get("conditions")) or report["conditions"] != conditions))
            or report.get("mode") != "simulation" or report.get("engine") != "mujoco"
            or report.get("frame") != "world" or report.get("site") != "rss_flange"
            or not re.fullmatch(r"[a-f0-9]{64}", str(report.get("mjcf_sha256")))
            or not re.fullmatch(r"[a-f0-9]{64}", str(model_id))
            or report.get("model_id") != model_id or not _xyz(target_m)
            or not _xyz(report.get("target_m")) or report["target_m"] != target_m
            or report.get("duration_s") != 2 or report.get("hold_s") != 0.1
            or report.get("ramp_s") != 1 or report.get("step_s") != 0.001
            or report.get("tolerance_m") != 0.005 or not _finite(report.get("ik_error_m"))
            or report["ik_error_m"] < 0
            or type(report.get("ik_solved")) is not bool):
        raise ValueError("Missing or mismatched arm simulation evidence")
    trials = report.get("trials")
    expected = ["pd", "bias_pd"] if report["ik_solved"] else []
    if (not isinstance(trials, list) or any(not isinstance(t, dict) for t in trials)
            or [t.get("profile") for t in trials] != expected
            or report["ik_solved"] != (0 <= report["ik_error_m"] <= 0.001)):
        raise ValueError("Incomplete controller comparison")

    accepted = []
    for trial in trials:
        pose = trial.get("achieved_m")
        settled = trial.get("settled_s")
        if (not _xyz(pose) or not _valid_trace(trial, pose) or not _finite(trial.get("error_m"))
                or not math.isclose(math.dist(pose, target_m), trial["error_m"], abs_tol=1e-9)
                or not isinstance(trial.get("violations"), list) or "settled_s" not in trial
                or (settled is not None and (not _finite(settled) or settled < 0))):
            raise ValueError("Invalid measured position, settling time or constraint record")
        # The last 100 ms includes the penultimate exported sample. A reported
        # settling time alone cannot overrule a contradictory trajectory.
        if (not trial["violations"] and trial["error_m"] <= report["tolerance_m"]
                and math.dist(trial["trace_txyz"][-2][1:], target_m) <= report["tolerance_m"] + 1e-12
                and settled is not None and settled <= report["duration_s"] - report["hold_s"] + 1e-9):
            accepted.append(trial)
    # Prefer the first controller to settle, breaking ties by final error.
    winner = min(accepted, key=lambda t: (t["settled_s"], t["error_m"]), default=None)
    return {
        **report, "evaluator": "nil.reach.v1",
        "verdict": "passed" if winner else ("missed" if trials else "no_solution"),
        "recommended": winner["profile"] if winner else None,
        "eligible": [t["profile"] for t in accepted],
    }
