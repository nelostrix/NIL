"""Train a model from synthetic data without downloading a dataset or weights."""

import argparse
import tempfile

import nil
import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--compile", choices=("inductor", "aot_eager"))
    parser.add_argument("--output")
    args = parser.parse_args()
    torch.manual_seed(7)
    x = torch.linspace(-1, 1, 128).reshape(-1, 1)
    data = nil.data.tensors(x, 2 * x + 1)
    model = nil.nn.mlp(1, 1, hidden=(16,))
    output = args.output or tempfile.mkdtemp(prefix="nil-training-")
    result = nil.train(
        model, data, device=args.device, compile_backend=args.compile,
        epochs=20, learning_rate=0.04, output_dir=output,
    )
    assert result.status == "completed"
    prediction = result.model(torch.tensor([[0.5]], device=next(model.parameters()).device))
    print(f"Prediction at 0.5: {prediction.item():.3f} (target: 2.0)")
    print(f"Checkpoint: {result.checkpoint}")


if __name__ == "__main__":
    main()
