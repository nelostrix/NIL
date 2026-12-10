"""Measure FP64 Jacobian construction on shallow, rectangular CPU workloads."""

import argparse
import json
import math
from pathlib import Path
import platform
from random import Random
from statistics import median
from time import perf_counter_ns


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("nil", "torch"), required=True)
    parser.add_argument("--mode", choices=("reverse", "forward"), required=True)
    parser.add_argument("--shape", choices=("wide", "tall"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    inputs, outputs = (8, 64) if args.shape == "wide" else (64, 8)
    rng = Random(2026)
    values = [rng.uniform(-.25, .25) for _ in range(inputs)]
    matrix = [[rng.uniform(-.25, .25) for _ in range(outputs)] for _ in range(inputs)]

    if args.backend == "nil":
        import nil
        from nil import native as n

        version = nil.__version__
        x = n.Tensor(values, shape=(inputs,))
        weight = n.Tensor(matrix)

        def model(a):
            return (a @ weight).tanh()

        def step():
            output, (block,) = n.jacobian(model, (x,), mode=args.mode)
            return output.data, block.data
    else:
        import torch

        torch.set_num_threads(1)
        version = str(torch.__version__)
        x = torch.tensor(values, dtype=torch.float64, device="cpu")
        weight = torch.tensor(matrix, dtype=torch.float64, device="cpu")

        def model(a):
            y = (a @ weight).tanh()
            return y, y

        transform = torch.func.jacrev if args.mode == "reverse" else torch.func.jacfwd
        evaluate = transform(model, has_aux=True)

        def step():
            block, value = evaluate(x)
            return value.tolist(), block.tolist()

    for _ in range(3):
        step()
    samples = []
    for _ in range(11):
        start = perf_counter_ns()
        value, block = step()
        samples.append(perf_counter_ns() - start)

    expected = [math.tanh(math.fsum(a * w for a, w in zip(values, column))) for column in zip(*matrix)]
    expected_block = [[w * (1 - y*y) for w in row] for y, row in zip(expected, zip(*matrix))]
    error = max(abs(a - b) for a, b in zip(value, expected, strict=True))
    gradient_error = max(abs(a - b) for row, expected_row in zip(block, expected_block, strict=True)
                         for a, b in zip(row, expected_row, strict=True))
    if max(error, gradient_error) > 1e-12:
        raise ValueError("Jacobian or primal differs from the analytical scalar reference")
    result = {
        "schema_version": 1, "backend": args.backend, "backend_version": version,
        "mode": args.mode, "shape": args.shape, "inputs": inputs, "outputs": outputs,
        "platform": platform.platform(), "python": platform.python_version(),
        "dtype": "float64", "device": "cpu", "max_abs_value_error": error,
        "max_abs_jacobian_error": gradient_error, "median_ns": median(samples), "samples_ns": samples,
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
