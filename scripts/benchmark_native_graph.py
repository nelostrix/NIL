"""Measure native FP64 graph construction and seeded backward for a short-vector chain."""

import argparse
import json
from pathlib import Path
import platform
from statistics import median
from time import perf_counter_ns

from nil import native as n


def _add(left, right):
    return tuple(a + b for a, b in zip(left, right))


def _add_vjp(seed, inputs, output):
    return seed, None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("builtin", "custom"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    width, depth = 8, 512
    source = n.Tensor(list(range(width)), shape=(width,), requires_grad=True)
    constant = n.Tensor([1.] * width, shape=(width,))
    forward, backward = [], []
    for repetition in range(14):
        source.zero_grad()
        value = source
        start = perf_counter_ns()
        if args.mode == "custom":
            for _ in range(depth):
                value = n.custom_vjp(value, constant, forward=_add, pullback=_add_vjp)
        else:
            for _ in range(depth):
                value = value + constant
        middle = perf_counter_ns()
        value.backward(constant)
        end = perf_counter_ns()
        if repetition >= 3:
            forward.append(middle - start)
            backward.append(end - middle)
        if value.data != tuple(depth + i for i in range(width)) or source.grad != constant.data:
            raise ValueError("Unexpected chain output or gradient")

    report = {
        "schema_version": 1, "mode": args.mode, "width": width, "depth": depth,
        "device": "cpu", "dtype": "float64", "python": platform.python_version(),
        "platform": platform.platform(), "forward_samples_ns": forward,
        "backward_samples_ns": backward, "forward_median_ns": median(forward),
        "backward_median_ns": median(backward),
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
