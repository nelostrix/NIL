import copy

import pytest

torch = pytest.importorskip("torch")

from nil import distributed, train
from nil.training import TrainingConfig, checkpoint


def test_compiled_training_preserves_checkpoint_names_and_matches_eager(tmp_path):
    torch.manual_seed(21)
    data = torch.utils.data.TensorDataset(torch.randn(8, 4), torch.randn(8, 2))
    initial = torch.nn.Sequential(
        torch.nn.Linear(4, 4), torch.nn.ReLU(), torch.nn.Linear(4, 2),
    )
    expected = train(copy.deepcopy(initial), data, epochs=2, batch_size=4,
                     device="cpu", output_dir=tmp_path / "eager")
    model = copy.deepcopy(initial)
    first = train(model, data, epochs=1, batch_size=4, device="cpu",
                  compile_backend="aot_eager", compile_regions=("0", "2"),
                  output_dir=tmp_path / "compiled")
    assert first.model is model
    restored = copy.deepcopy(initial)
    checkpoint.restore(checkpoint.read(first.checkpoint), restored)
    result = train(restored, data, epochs=2, batch_size=4, device="cpu",
                   compile_backend="aot_eager", resume=first.checkpoint,
                   output_dir=tmp_path / "resumed")
    assert result.model.state_dict().keys() == initial.state_dict().keys()
    for actual, eager in zip(result.model.parameters(), expected.model.parameters()):
        torch.testing.assert_close(actual, eager)


def test_invalid_compile_settings():
    with pytest.raises(ValueError, match="Inductor"):
        TrainingConfig(compile_backend="aot_eager", compile_threads=2)
    with pytest.raises(ValueError, match="must not overlap"):
        TrainingConfig(compile_backend="inductor", compile_regions=("0", "0.1"))


@pytest.mark.skipif(not torch.distributed.is_gloo_available(), reason="CPU Gloo is unavailable")
def test_compiled_ddp_matches_eager_ddp(tmp_path):
    torch.manual_seed(33)
    model = torch.nn.Linear(4, 2)
    x, y = torch.randn(9, 4), torch.randn(9, 2)
    expected = distributed.train(copy.deepcopy(model), x, y, batch_size=5,
                                 output_dir=tmp_path / "eager")
    result = distributed.train(model, x, y, batch_size=5, compile_backend="aot_eager",
                               output_dir=tmp_path / "compiled")
    for actual, eager in zip(result.model.parameters(), expected.model.parameters()):
        torch.testing.assert_close(actual, eager)


def test_model_defined_losses_train_and_validate_with_structured_batches(tmp_path):
    from nil.training import ModelLoss

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.head = torch.nn.Linear(4, 2)

        def forward(self, inputs, labels):
            prediction = self.head(inputs)
            return {"prediction": prediction, "task": (prediction - labels).square().mean(),
                    "penalty": prediction.abs().mean() / 10}

    model = Model()
    initial = model.head.weight.detach().clone()
    data = [{"inputs": torch.ones(4), "labels": torch.ones(2)} for _ in range(4)]
    result = train(model, data, task=ModelLoss(("task", "penalty")), validation=data,
                   device="cpu", epochs=1, batch_size=2, compile_backend="aot_eager",
                   output_dir=tmp_path)
    assert result.status == "completed"
    assert not torch.equal(initial, model.head.weight)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA hardware is unavailable")
def test_cuda_compiled_training_with_pinned_loader(tmp_path):
    torch.manual_seed(19)
    model = torch.nn.Linear(4, 2)
    data = torch.utils.data.TensorDataset(torch.randn(8, 4), torch.randn(8, 2))
    configuration = {"device": "cuda", "epochs": 1, "batch_size": 4, "pin_memory": True}
    eager = train(copy.deepcopy(model), data, output_dir=tmp_path / "eager", **configuration)
    compiled = train(model, data, compile_backend="inductor", compile_threads=2,
                     output_dir=tmp_path / "compiled", **configuration)
    for actual, expected in zip(compiled.model.parameters(), eager.model.parameters()):
        torch.testing.assert_close(actual, expected)


def test_encoder_decoder_transformer_uses_its_native_loss(tmp_path):
    transformers = pytest.importorskip("transformers")
    config = transformers.T5Config(
        vocab_size=16, d_model=16, d_ff=32, num_layers=1, num_decoder_layers=1,
        num_heads=2, d_kv=8, decoder_start_token_id=0, pad_token_id=0,
        dropout_rate=0.0,
    )
    model = transformers.T5ForConditionalGeneration(config)
    tokens = torch.tensor([2, 3, 1])
    data = [{"input_ids": tokens, "attention_mask": torch.ones_like(tokens),
             "labels": torch.tensor([4, 1, -100])} for _ in range(2)]
    result = train(model, data, task="model_loss", device="cpu", epochs=1,
                   batch_size=2, output_dir=tmp_path)
    assert result.status == "completed"
