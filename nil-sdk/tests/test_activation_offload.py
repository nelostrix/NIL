import copy
import errno
import json
from pathlib import Path

import pytest

import nil

torch = pytest.importorskip("torch")


def options(directory, **limits):
    return nil.optimization.ActivationOffloadConfig(
        directory, **{"max_bytes": 64 * 1024, "min_tensor_bytes": 1, **limits}
    )


def test_offload_cpu_training_and_resume_match_eager_exactly(tmp_path):
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    features = torch.arange(64, dtype=torch.float32).reshape(16, 4) / 64
    dataset = nil.data.tensors(features, features[:, :1] * 2)
    model = torch.nn.Sequential(torch.nn.Linear(4, 16), torch.nn.Sigmoid(), torch.nn.Linear(16, 1))
    config = dict(batch_size=3, accumulation_steps=2, seed=7, device="cpu", output_dir=tmp_path)
    baseline = nil.train(copy.deepcopy(model), dataset, epochs=3, **config)
    first = nil.train(copy.deepcopy(model), dataset, epochs=1,
                      activation_offload=options(scratch), **config)
    continued = nil.train(copy.deepcopy(model), dataset, epochs=3, resume=first.checkpoint,
                          activation_offload=options(scratch), **config)
    assert continued.history == baseline.history
    for name, parameter in continued.model.state_dict().items():
        torch.testing.assert_close(parameter, baseline.model.state_dict()[name], atol=0, rtol=0)
    events = [json.loads(line) for line in (continued.run.path / "events.jsonl").read_text().splitlines()]
    transfers = [row["data"] for row in events if row["type"] == "activation_offload"]
    assert len(transfers) == 2
    for report in transfers:
        assert 0 < report["peak_scratch_bytes"] <= options(scratch).max_bytes
        assert report["written_bytes"] > 0
        assert report["read_bytes"] > 0
    assert not list(scratch.iterdir())


def test_reject_over_budget_and_clean_partial_scope(tmp_path):
    value = torch.ones(8, requires_grad=True)
    with pytest.raises(ValueError, match="scratch budget"):
        with nil.optimization.activation_offload(options(tmp_path, max_files=1)) as usage:
            value.sigmoid()
            assert usage["files"] == 1
            value.sigmoid()
    assert not list(tmp_path.iterdir())
    with pytest.raises(ValueError, match="max_tensor_bytes"):
        with nil.optimization.activation_offload(options(tmp_path, max_tensor_bytes=16)):
            value.sigmoid()
    assert not list(tmp_path.iterdir())
    with pytest.raises(ValueError, match="scratch budget"):
        with nil.optimization.activation_offload(options(tmp_path, max_bytes=48)):
            value.sigmoid()
            value.sigmoid()
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("damage", ["truncate", "same_size"])
def test_corrupt_scratch_refuses_backward(tmp_path, damage):
    value = torch.ones(8, requires_grad=True)
    with pytest.raises(ValueError, match="length|integrity"):
        with nil.optimization.activation_offload(options(tmp_path)) as usage:
            loss = value.sigmoid().sum()
            assert usage["written_bytes"] == 32
            slot = next(tmp_path.glob("nil-activations-*/0"))
            slot.write_bytes(b"\0" * (1 if damage == "truncate" else 32))
            loss.backward()
    assert value.grad is None
    assert not list(tmp_path.iterdir())


def test_reject_in_place_mutation_and_higher_order_gradients(tmp_path):
    value = torch.ones(8, requires_grad=True)
    with pytest.raises(RuntimeError, match="modified in place"):
        with nil.optimization.activation_offload(options(tmp_path)):
            saved = value.sigmoid()
            loss = saved.sum()
            saved.add_(1)
            loss.backward()
    with pytest.raises(ValueError, match="first-order"):
        with nil.optimization.activation_offload(options(tmp_path)):
            torch.autograd.grad(value.sigmoid().sum(), value, create_graph=True)
    assert not list(tmp_path.iterdir())


def test_backward_cannot_read_a_closed_scope(tmp_path):
    value = torch.ones(8, requires_grad=True)
    with nil.optimization.activation_offload(options(tmp_path)):
        loss = value.sigmoid().sum()
    with pytest.raises(RuntimeError, match="inside the activation offload scope"):
        loss.backward()
    assert not list(tmp_path.iterdir())


def test_disk_full_cleans_scratch_before_optimizer_update(tmp_path, monkeypatch):
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    model = torch.nn.Sequential(torch.nn.Linear(2, 2), torch.nn.Sigmoid())
    before = copy.deepcopy(model.state_dict())
    original = Path.open

    def fail_scratch_write(path, mode="r", *args, **kwargs):
        if mode == "xb" and path.parent.parent == scratch:
            raise OSError(errno.ENOSPC, "scratch full", str(path))
        return original(path, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", fail_scratch_write)
    samples = torch.ones(3, 2)
    with pytest.raises(OSError) as error:
        nil.train(model, nil.data.tensors(samples, samples), epochs=1, device="cpu",
                  activation_offload=options(scratch), output_dir=tmp_path)
    assert error.value.errno == errno.ENOSPC
    assert not list(scratch.iterdir())
    for name, parameter in model.state_dict().items():
        torch.testing.assert_close(parameter, before[name], atol=0, rtol=0)
