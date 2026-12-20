"""Analytic simulation-style fixtures for evaluation and local review invariants."""
import json
from pathlib import Path

import pytest

from nil.robotics import ArmAdvisor, score_reach
from nil.robotics.arm_advisor import evaluate, NAME


def evidence(bias=0):
    selection = [[r, 0, z] for r in (.2, .3, .4, .5) for z in (.4, .5, .6)]
    test = [[r, 0, z] for r in (.22, .28, .36, .48) for z in (.45, .55)]
    data = dict(schema="nelo.arm-pilot.v2", rss_sha256="b" * 64, model_id="a" * 64,
                plan_sha256="c" * 64, passed=True, selected="bias_pd", selection={"pd": 0, "bias_pd": 12},
                held_out={"pd": 0, "bias_pd": 8}, rows=[],
                plan=dict(schema="nelo.arm-plan.v1", selection_m=selection, held_out_m=test, min_pass_pct=90))
    for index, target in enumerate(selection + test):
        r, _, z = target
        error = .01 + .04*r + .02*z + (bias if index >= len(selection) else 0)
        trials = []
        for profile, delta in [("pd", error), ("bias_pd", .001)]:
            pose = [r, 0, z + delta]
            trials.append(dict(profile=profile, achieved_m=pose, error_m=delta, violations=[],
                               trace_txyz=[[i / 10, *pose] for i in range(1, 21)], settled_s=1.5))
        row = dict(schema="stacc.reach.v1", model_id=data["model_id"], mjcf_sha256="e" * 64,
                   engine="mujoco", mode="simulation", frame="world", site="rss_flange",
                   engine_version="engine", stacc_version="stacc", nil_version="nil",
                   ramp_s=1, step_s=0.001, duration_s=2, hold_s=0.1, tolerance_m=0.005,
                   target_m=target, ik_solved=True, ik_error_m=0.00001, trials=trials)
        data["rows"].append(score_reach(row, data["model_id"], target))
    return data


def dataset(bias=0):
    return json.dumps(evidence(bias)).encode()


def test_held_out_labels_do_not_affect_fit():
    base, altered = evaluate(dataset()), evaluate(dataset(.035))
    assert base["coefficients"] == altered["coefficients"]
    assert base["accepted"] and not altered["accepted"]
    assert base["metrics"]["mae_mm"] < 1e-9
    assert altered["metrics"]["mae_mm"] == pytest.approx(35)


@pytest.mark.parametrize("mutate", [
    lambda r: r.update(passed=False),
    lambda r: r["rows"][3].update(mode="hardware"),
    lambda r: r["rows"][2].update(engine_version="other"),
    lambda r: r["rows"][-1]["trials"][0].update(error_m=0),
    lambda r: r["rows"][-1].update(eligible=["pd"]),
    lambda r: r["plan"].update(conditions={"payload_kg": 1}),
    lambda r: r["plan"]["held_out_m"].pop(),
    lambda r: r["rows"].reverse(),
    lambda r: r["selection"].update(pd=1),
    lambda r: r["plan"]["held_out_m"].__setitem__(0, r["plan"]["selection_m"][0]),
])
def test_reject_corrupt_comparisons(mutate):
    run = evidence()
    mutate(run)
    with pytest.raises(ValueError):
        evaluate(json.dumps(run).encode())


def test_no_azimuth_leakage():
    run = evidence()
    target = [-.2, 0, .4]
    run["plan"]["held_out_m"][0] = target
    row = run["rows"][12]
    row["target_m"] = target
    for trial in row["trials"]:
        pose = [-.2, 0, .4 + trial["error_m"]]
        trial.update(achieved_m=pose, trace_txyz=[[i / 10, *pose] for i in range(1, 21)])
    with pytest.raises(ValueError, match="Hold out distinct"):
        evaluate(json.dumps(run).encode(), directional=False)


def test_review_and_rollback_are_independent_of_registration(tmp_path):
    advisor = ArmAdvisor(tmp_path)
    data = dataset()
    assert advisor.train(data, 1)["version"] == 1
    assert advisor.train(data, 2)["version"] == 2
    assert not advisor.train(dataset(.035))["accepted"]
    assert advisor.status()["version"] is None
    with pytest.raises(ValueError, match="held-out gate"):
        advisor.review("activate", "qa", 0, 3)
    with pytest.raises(ValueError, match="name"):
        advisor.review("activate", " ", 0, 1)
    advisor.review("activate", "qa", 0, 1)
    with pytest.raises(ValueError, match="Stale"):
        advisor.review("activate", "qa", 0, 2)
    advisor.review("activate", "qa", 1, 2)
    assert ArmAdvisor(tmp_path).review("rollback", "qa", 2)["version"] == 1
    assert advisor.status()["revision"] == 3
    assert advisor.predict(data, [.33, 0, .5])["estimated_error_mm"] == pytest.approx(33.2)
    with pytest.raises(ValueError, match="exact experiment"):
        advisor.predict(data + b" ", [.3, 0, .5])
    for target in ([0, .3, .5], [.9, 0, .5], [.3, 0, .75], [True, 0, .5]):
        with pytest.raises(ValueError):
            advisor.predict(data, target)


@pytest.mark.parametrize("corrupt", ["artifact", "dataset"])
def test_tampering_fails_closed_and_disable_still_works(tmp_path, corrupt):
    advisor = ArmAdvisor(tmp_path)
    data = dataset()
    run = advisor.train(data)
    advisor.review("activate", "local", 0, 1)
    path = (Path(advisor.registry.resolve(NAME, 1)["path"]) if corrupt == "artifact"
            else tmp_path / "runs" / run["run_id"] / "dataset.json")
    path.write_bytes(b"{}")
    with pytest.raises(ValueError):
        advisor.status()
    with pytest.raises(ValueError):
        advisor.predict(data, [.3, 0, .5])
    assert advisor.review("rollback", "local", 1)["version"] is None
    with pytest.raises(ValueError, match="No active"):
        advisor.predict(data, [.3, 0, .5])


def test_failed_training_is_logged_and_does_not_register(tmp_path):
    advisor = ArmAdvisor(tmp_path)
    with pytest.raises(ValueError):
        advisor.train(b"invalid")
    assert json.loads(next((tmp_path / "runs").glob("*/run.json")).read_bytes())["status"] == "failed"
    with pytest.raises(KeyError):
        advisor.registry.resolve(NAME)


def test_batch_uses_a_single_reviewed_snapshot(tmp_path, monkeypatch):
    from nil.robotics import arm_batch

    advisor, data = ArmAdvisor(tmp_path), dataset()
    targets = [[.31, 0, .41], [.34, 0, .51], [.43, 0, .47]]
    advisor.train(data)
    advisor.review("activate", "local", 0, 1)
    expected = [advisor.predict(data, t)["estimated_error_mm"] for t in targets]
    assert arm_batch.estimate_batch_mm(advisor, data, targets, expected_revision=1) == expected
    for bad in ([], targets * 84, [*targets, [2, 0, 0]]):
        with pytest.raises(ValueError):
            arm_batch.estimate_batch_mm(advisor, data, bad, expected_revision=1)
    with pytest.raises(ValueError, match="exact experiment"):
        arm_batch.estimate_batch_mm(advisor, data + b" ", targets, expected_revision=1)
    with pytest.raises(ValueError, match="stale"):
        arm_batch.estimate_batch_mm(advisor, data, targets, expected_revision=2)
    original = arm_batch._estimate

    def interrupt(*args):
        monkeypatch.setattr(arm_batch, "_estimate", original)
        advisor.review("rollback", "local", 1)
        return original(*args)

    monkeypatch.setattr(arm_batch, "_estimate", interrupt)
    with pytest.raises(ValueError, match="changed"):
        arm_batch.estimate_batch_mm(advisor, data, targets, expected_revision=1)
