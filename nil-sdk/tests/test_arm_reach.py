import pytest

from nil.robotics import score_reach

MODEL = "a" * 64
TARGET = [0, 0, 0.5]


@pytest.fixture
def evidence():
    def trial(profile, error, settled):
        pose = [0, 0, 0.5 + error]
        return dict(profile=profile, error_m=error, settled_s=settled, violations=[],
                    achieved_m=pose, trace_txyz=[[i / 10, *pose] for i in range(1, 21)])

    return dict(schema="stacc.reach.v1", model_id=MODEL, mjcf_sha256="b" * 64,
                engine="mujoco", mode="simulation", frame="world", site="rss_flange",
                ramp_s=1, step_s=0.001,
                duration_s=2, hold_s=0.1, tolerance_m=0.005, target_m=TARGET, ik_solved=True,
                ik_error_m=0.00001, trials=[trial("pd", 0.002, 1.2), trial("bias_pd", 0.001, 1.5)])


def test_earliest_settled_valid_candidate(evidence):
    assert score_reach(evidence, MODEL, TARGET)["recommended"] == "pd"
    evidence["trials"][0]["violations"] = ["velocity"]
    assert score_reach(evidence, MODEL, TARGET)["recommended"] == "bias_pd"
    evidence["trials"][1]["settled_s"] = 1.99
    assert score_reach(evidence, MODEL, TARGET)["recommended"] is None


@pytest.mark.parametrize("change", [
    {"model_id": "c" * 64}, {"engine": "internal"}, {"mode": "hardware"},
    {"target_m": [0, 0, 1]}, {"ik_solved": False}, {"trials": []}, {"tolerance_m": 1},
    {"ramp_s": 0.5}, {"step_s": 0.01}, {"ik_error_m": -1, "ik_solved": False, "trials": []},
])
def test_incompatible_evidence(evidence, change):
    with pytest.raises(ValueError):
        score_reach({**evidence, **change}, MODEL, TARGET)


def test_mismatched_error(evidence):
    evidence["trials"][1]["error_m"] = 0
    with pytest.raises(ValueError):
        score_reach(evidence, MODEL, TARGET)


@pytest.mark.parametrize("index,value", [(0, 4.0), (1, float("nan")), (3, 0.1)])
def test_bad_trace(evidence, index, value):
    evidence["trials"][0]["trace_txyz"][-1][index] = value
    with pytest.raises(ValueError):
        score_reach(evidence, MODEL, TARGET)


def test_loaded_evidence_must_match_request(evidence):
    case = {"payload_kg": 0.5, "obstacle": {"center_m": [0, 0, 0.5], "size_m": [0.1] * 3}}
    report = {**evidence, "conditions": case}
    assert score_reach(report, MODEL, TARGET, case)["recommended"] == "pd"
    for other in (None, {"payload_kg": 0.5}, {**case, "payload_kg": 0.2}):
        with pytest.raises(ValueError):
            score_reach(report, MODEL, TARGET, other)
    with pytest.raises(ValueError):
        score_reach(evidence, MODEL, TARGET, case)
    for bad in ({"payload_kg": True}, {"payload_kg": -1}, {"payload_kg": 0, "obstacle": {}}):
        with pytest.raises(ValueError):
            score_reach({**evidence, "conditions": bad}, MODEL, TARGET, bad)


def test_early_settling_claim_cannot_hide_a_late_excursion(evidence):
    evidence["trials"][0]["trace_txyz"][-2][2] = 0.08
    assert score_reach(evidence, MODEL, TARGET)["recommended"] == "bias_pd"
    evidence["trials"][1]["violations"] = ["obstacle"]
    assert not score_reach(evidence, MODEL, TARGET)["eligible"]
