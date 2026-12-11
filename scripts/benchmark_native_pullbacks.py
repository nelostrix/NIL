"""Measure equivalent CPU FP64 matmul and einsum with a frozen right operand."""

import argparse
import json
import math
from pathlib import Path
import platform
from random import Random
from statistics import median
from time import perf_counter_ns

from nil import native


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("python", "c", "einsum"), required=True)
    parser.add_argument("--kernel", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if (args.mode == "c") != (args.kernel is not None):
        parser.error("only C mode requires a compiled kernel path")

    rng = Random(2026)
    rows, inner, columns = 48, 32, 24
    left = native.Tensor([rng.uniform(-.25, .25) for _ in range(rows * inner)],
                         shape=(rows, inner), requires_grad=True)
    right = native.Tensor([rng.uniform(-.25, .25) for _ in range(inner * columns)],
                          shape=(inner, columns))
    if args.mode == "einsum":
        contract = lambda: native.einsum("ij,jk->ik", left, right)
    else:
        kernel = native.load_cpu_kernel(args.kernel) if args.kernel else None
        contract = lambda: left.matmul(right, kernel=kernel)

    def step():
        left.zero_grad()
        output = contract()
        output.backward(seed)
        return output

    seed = native.Tensor([1.] * (rows * columns), shape=(rows, columns))
    step()
    step()
    samples = []
    for _ in range(11):
        started = perf_counter_ns()
        output = step()
        samples.append(perf_counter_ns() - started)

    expected_gradient = [math.fsum(row) for row in right.data]
    gradient_error = max(abs(a - b) for row in left.grad for a, b in zip(row, expected_gradient))
    output_error = max(abs(output.data[i][j] - math.fsum(
        left.data[i][p] * right.data[p][j] for p in range(inner)
    )) for i in range(rows) for j in range(columns))
    if max(gradient_error, output_error) > 1e-12 or right.grad is not None:
        raise ValueError("Contraction does not match the scalar reference")
    report = {
        "schema_version": 1,
        "mode": args.mode,
        "platform": platform.platform(),
        "python": platform.python_version(),
        "shapes": [left.shape, right.shape],
        "max_gradient_abs_error": gradient_error,
        "max_output_abs_error": output_error,
        "samples_ns": samples,
        "median_ns": median(samples),
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
