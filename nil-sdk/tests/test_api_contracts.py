"""Cross-family API, callback, cancellation, serving and extension contracts."""
import json
import threading

import pytest

import nil


def test_training_config_and_trainer_validation_contracts(tmp_path):
    torch = pytest.importorskip("torch")
    torch.set_num_threads(1)

    for bad in ({"seed": True}, {"shuffle": "yes"}, {"device": ""}, {"name": " "}, {"clip_grad_norm": True}):
        with pytest.raises(ValueError):
            nil.TrainingConfig(**bad)

    model = torch.nn.Linear(1, 1)
    with pytest.raises(TypeError, match="Optimizer"):
        nil.Trainer(model, optimizer=object())
    with pytest.raises(TypeError, match="step"):
        nil.Trainer(model, scheduler=object())
    with pytest.raises(TypeError, match="iterable"):
        nil.Trainer(model, callbacks=123)
    with pytest.raises(TypeError, match="callable"):
        nil.Trainer(model, callbacks=[123])

    x = torch.tensor([[0.0], [1.0], [2.0], [3.0]])
    data = nil.data.tensors(x, 2 * x)
    first = nil.train(model, data, epochs=1, batch_size=2, device="cpu", output_dir=tmp_path)
    assert first.checkpoint is not None

    def cancel_immediately(current_model, batch):
        trainer.cancel()
        return torch.nn.functional.mse_loss(current_model(batch[0]), batch[1])

    trainer = nil.Trainer(
        model,
        task=cancel_immediately,
        config=nil.TrainingConfig(epochs=3, batch_size=2, device="cpu", output_dir=tmp_path),
    )
    cancelled = trainer.fit(data, resume=first.checkpoint)
    assert cancelled.status == "cancelled"
    assert cancelled.checkpoint == first.checkpoint


def test_serving_create_server_validation_contracts():
    torch = pytest.importorskip("torch")
    with pytest.raises(TypeError, match="torch.nn.Module"):
        nil.serving.create_server(object(), token="valid-capability-token-123")
    model = torch.nn.Linear(1, 1)
    with pytest.raises(ValueError, match="port"):
        nil.serving.create_server(model, port=True, token="valid-capability-token-123")
    with pytest.raises(ValueError, match="token"):
        nil.serving.create_server(model, token="short")
    with pytest.raises(ValueError, match="max_body_bytes"):
        nil.serving.create_server(model, token="valid-capability-token-123", max_body_bytes=True)


def test_rl_callbacks_cancellation_and_family_error_contracts(tmp_path):
    torch = pytest.importorskip("torch")
    np = pytest.importorskip("numpy")
    pytest.importorskip("gymnasium")
    pytest.importorskip("stable_baselines3")
    torch.set_num_threads(1)

    with pytest.raises(TypeError, match="is_set"):
        nil.rl.offline_fit(
            {"observations": np.zeros((4, 2), dtype="float32"), "actions": np.zeros(4, dtype="int64")},
            action_count=2,
            steps=1,
            output_dir=tmp_path / "offline_bad",
            cancel_event=123,
        )
    with pytest.raises(TypeError, match="is_set"):
        nil.rl.centralized_fit(
            {"a": {"observations": np.zeros((4, 2), dtype="float32"), "actions": np.zeros(4, dtype="int64")}},
            action_counts={"a": 2},
            returns=np.zeros(4, dtype="float32"),
            steps=1,
            output_dir=tmp_path / "central_bad",
            cancel_event="nope",
        )

    offline = nil.rl.offline_fit(
        {"observations": np.zeros((8, 2), dtype="float32"), "actions": np.zeros(8, dtype="int64")},
        action_count=2,
        steps=2,
        batch_size=4,
        output_dir=tmp_path / "offline_ok",
    )
    saved_offline = offline.save(tmp_path / "offline_saved")
    assert saved_offline.exists()

    centralized = nil.rl.centralized_fit(
        {"agent": {"observations": np.zeros((8, 2), dtype="float32"), "actions": np.zeros(8, dtype="int64")}},
        action_counts={"agent": 2},
        returns=np.ones(8, dtype="float32"),
        steps=2,
        batch_size=4,
        output_dir=tmp_path / "central_ok",
    )
    with pytest.raises(TypeError, match="explicit policy mapping"):
        nil.predict(centralized, np.zeros((1, 2), dtype="float32"))
    with pytest.raises(TypeError, match="per-policy"):
        nil.evaluate(centralized, None)
    with pytest.raises(TypeError, match="classical"):
        nil.save(centralized, tmp_path / "unsupported")

    env = nil.rl.make_env("CartPole-v1")
    try:
        agent = nil.rl.create("ppo", env, seed=3, device="cpu", n_steps=16, batch_size=8)
        with pytest.raises(TypeError, match="RL callbacks"):
            nil.rl.train(agent, total_timesteps=16, callback=123, output_dir=tmp_path / "rl_bad")
        steps_seen = []
        result = nil.rl.train(
            agent,
            total_timesteps=16,
            callback=(lambda _locals, _globals: (steps_seen.append(1) or True),),
            output_dir=tmp_path / "rl_ok",
        )
        assert steps_seen and result.actual_steps >= 16
        assert nil.contracts.result_info(result).family == "rl.control"
    finally:
        env.close()


def test_extension_classical_and_neural_lifecycle_without_framework_edits(tmp_path, monkeypatch):
    sklearn_base = pytest.importorskip("sklearn.base")
    sklearn_dummy = pytest.importorskip("sklearn.dummy")
    np = pytest.importorskip("numpy")
    torch = pytest.importorskip("torch")
    torch.set_num_threads(1)
    monkeypatch.setattr(nil.catalog, "_EXTENSIONS", {})

    class CustomMeanRegressor(sklearn_base.RegressorMixin, sklearn_base.BaseEstimator):
        def __init__(self, scale=1.0):
            self.scale = scale

        def fit(self, X, y):
            self.mean_ = float(np.mean(y)) * self.scale
            return self

        def predict(self, X):
            return np.full(len(X), self.mean_, dtype=float)

    class CustomTorchRegressor(torch.nn.Module):
        def __init__(self, width=1):
            super().__init__()
            self.linear = torch.nn.Linear(width, 1)

        def forward(self, x):
            return self.linear(x)

    help_file = tmp_path / "ext_help.md"
    help_file.write_text("# custom_ext\n\n## Usage\n\n## Parameters\n\n## Output\n\n## Requirements\n\n## Limitations\n", encoding="utf-8")

    nil.register_model("custom_mean_reg", CustomMeanRegressor, group="regression", help_path=help_file)
    nil.register_model(
        "custom_dummy_reg",
        lambda strategy="mean": sklearn_dummy.DummyRegressor(strategy=strategy),
        group="regression",
        help_path=help_file,
    )
    nil.register_model("custom_torch_reg", CustomTorchRegressor, group="neural_networks", help_path=help_file)

    classical_model = nil.model("custom_mean_reg", scale=1.0)
    assert isinstance(classical_model, CustomMeanRegressor)
    c_result = nil.fit(classical_model, [[0.0], [1.0]], [2.0, 4.0], output_dir=tmp_path / "c_run")
    assert isinstance(c_result, nil.contracts.SingleModelResult)
    assert isinstance(c_result, nil.contracts.Predictor)
    assert nil.predict(c_result, [[5.0]]).tolist() == [3.0]
    assert nil.evaluate(c_result, [[0.0], [1.0]], [3.0, 3.0])["mse"] == 0.0
    assert nil.contracts.result_info(c_result).family == "classical"

    dummy_result = nil.fit(nil.model("custom_dummy_reg"), [[0.0], [1.0]], [2.0, 4.0], output_dir=tmp_path / "d_run")
    saved_classical = nil.save(dummy_result, tmp_path / "saved_dummy")
    loaded_classical = nil.load(saved_classical, trusted=True)
    assert nil.predict(loaded_classical, [[5.0]]).tolist() == [3.0]

    neural_model = nil.model("custom_torch_reg", width=1)
    x = torch.tensor([[0.0], [1.0], [2.0], [3.0]])
    data = nil.data.tensors(x, 2 * x + 1)
    assert isinstance(data, nil.contracts.MapDataset)
    n_result = nil.train(neural_model, data, epochs=2, batch_size=2, device="cpu", output_dir=tmp_path / "n_run")
    assert isinstance(n_result, nil.contracts.SingleModelResult)
    assert nil.predict(n_result, x, device_name="cpu").shape == (4, 1)
    assert "mse" in nil.evaluate(n_result, data, device_name="cpu")
    info = nil.contracts.result_info(n_result)
    assert info.family == "neural" and info.status == "completed"
    json.dumps(info.to_dict())
