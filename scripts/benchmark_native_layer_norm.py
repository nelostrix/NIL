"""Compare FP64 layer normalization and backward on the same CPU fixture."""

import argparse
import gc
import json
import math
from pathlib import Path
import platform
from random import Random
from statistics import median
from time import perf_counter_ns
import tracemalloc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("nil", "composed", "torch"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows, width = 64, 128
    eps = 1e-5
    rng = Random(2026)
    data = [[rng.uniform(-2, 2) for _ in range(width)] for _ in range(rows)]
    direction = [[rng.uniform(-1, 1) for _ in range(width)] for _ in range(rows)]
    if args.backend == "torch":
        import torch

        torch.set_num_threads(1)
        version = str(torch.__version__)
        values = torch.tensor(data, dtype=torch.float64, requires_grad=True)
        seed = torch.tensor(direction, dtype=torch.float64)

        def step():
            result = torch.nn.functional.layer_norm(values, (width,), eps=eps)
            gradient, = torch.autograd.grad(result, values, seed)
            return result.tolist(), gradient.tolist()
    else:
        import nil
        from nil import native as n

        version = nil.__version__
        values = n.Tensor(data, requires_grad=True)
        seed = n.Tensor(direction)

        def step():
            values.zero_grad()
            if args.backend == "nil":
                result = n.layer_norm(values, width, eps=eps)
            else:
                centered = values - values.mean(axis=-1, keepdims=True)
                result = centered / ((centered**2).mean(axis=-1, keepdims=True) + eps)**.5
            result.backward(seed)
            return result.data, values.grad

    for _ in range(3):
        step()
    samples = []
    for _ in range(11):
        start = perf_counter_ns()
        output, gradient = step()
        samples.append(perf_counter_ns() - start)

    error = 0.
    for raw, directions, actual, actual_gradient in zip(data, direction, output, gradient, strict=True):
        mean = math.fsum(raw) / width
        centered = [value - mean for value in raw]
        denominator = math.sqrt(math.fsum(value*value for value in centered) / width + eps)
        normalized = [value / denominator for value in centered]
        average = math.fsum(directions) / width
        correlation = math.fsum(a*b for a, b in zip(normalized, directions)) / width
        expected_gradient = [(g - average - z * correlation) / denominator
                             for g, z in zip(directions, normalized)]
        error = max(error, *(abs(a-b) for a, b in zip(normalized, actual, strict=True)),
                    *(abs(a-b) for a, b in zip(expected_gradient, actual_gradient, strict=True)))
    if error > 1e-12:
        raise ValueError("Layer normalization differs from the analytic scalar reference")

    peak = None
    if args.backend != "torch":
        gc.collect()
        tracemalloc.start()
        try:
            step()
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
    report = {
        "schema_version": 1, "backend": args.backend, "backend_version": version,
        "shape": [rows, width], "dtype": "float64", "device": "cpu",
        "python": platform.python_version(), "platform": platform.platform(),
        "max_abs_error": error, "peak_traced_bytes": peak,
        "median_ns": median(samples), "samples_ns": samples,
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
