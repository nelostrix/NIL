"""Compare the same FP64 directional derivative in forward and reverse mode."""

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
    parser.add_argument("--mode", choices=("native", "reverse", "torch"), required=True)
    parser.add_argument("--kernel", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.kernel and args.mode == "torch":
        parser.error("--kernel applies to native modes")

    shapes = ((32, 24), (24, 16))
    rng = Random(2026)

    def data():
        return [[rng.uniform(-.25, .25) for _ in range(math.prod(shape))] for shape in shapes]

    raw, directions = data(), data()
    if args.mode == "torch":
        import torch

        torch.set_num_threads(1)
        version = str(torch.__version__)
        primals = tuple(torch.tensor(values, dtype=torch.float64, device="cpu").reshape(shape)
                        for values, shape in zip(raw, shapes))
        tangents = tuple(torch.tensor(values, dtype=torch.float64, device="cpu").reshape(shape)
                         for values, shape in zip(directions, shapes))

        def step():
            y, dy = torch.func.jvp(lambda a, b: (a @ b).tanh().sum(dim=0), primals, tangents)
            return y.tolist(), dy.tolist()
    else:
        import nil
        from nil import native as n

        version = nil.__version__
        kernel = n.load_cpu_kernel(args.kernel) if args.kernel else None
        primals = tuple(n.Tensor(values, shape=shape, requires_grad=args.mode == "reverse")
                        for values, shape in zip(raw, shapes))
        tangents = tuple(n.Tensor(values, shape=shape) for values, shape in zip(directions, shapes))

        def model(a, b):
            return a.matmul(b, kernel=kernel).tanh().sum(axis=0)

        if args.mode == "native":
            def step():
                y, dy = n.jvp(model, primals, tangents)
                return y.data, dy.data
        else:
            basis = tuple(n.Tensor([float(i == j) for i in range(shapes[-1][-1])], shape=(shapes[-1][-1],))
                          for j in range(shapes[-1][-1]))

            def step():
                value = model(*primals)
                derivatives = []
                for seed in basis:
                    for primal in primals:
                        primal.zero_grad()
                    value.backward(seed)
                    derivatives.append(math.fsum(
                        gradient * direction
                        for primal, seed_values in zip(primals, directions)
                        for gradient, direction in zip(
                            (item for row in primal.grad for item in row), seed_values, strict=True)
                    ))
                return value.data, derivatives

    for _ in range(3):
        step()
    samples = []
    for _ in range(11):
        started = perf_counter_ns()
        value, derivative = step()
        samples.append(perf_counter_ns() - started)

    import numpy as np

    a, b = [np.asarray(values, dtype=np.float64).reshape(shape) for values, shape in zip(raw, shapes)]
    da, db = [np.asarray(values, dtype=np.float64).reshape(shape) for values, shape in zip(directions, shapes)]
    activated = np.tanh(a @ b)
    reference = activated.sum(axis=0)
    reference_derivative = ((1 - activated**2) * (da @ b + a @ db)).sum(axis=0)
    np.testing.assert_allclose(value, reference, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(derivative, reference_derivative, rtol=1e-10, atol=1e-12)
    report = {
        "schema_version": 1, "mode": args.mode, "compiled_native_kernel": bool(args.kernel),
        "shapes": shapes, "device": "cpu", "dtype": "float64", "backend_version": version,
        "python": platform.python_version(), "platform": platform.platform(),
        "oracle": f"NumPy {np.__version__}", "max_abs_value_error": float(max(abs(value - reference))),
        "max_abs_tangent_error": float(max(abs(derivative - reference_derivative))),
        "samples_ns": samples, "median_ns": median(samples),
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
