"""Measure native FP64 graph construction and seeded backward for a short-vector chain."""

import argparse
import gc
import json
from pathlib import Path
import platform
from statistics import median
from time import perf_counter_ns
import tracemalloc

from nil import native as n


def _add(left, right):
    return tuple(a + b for a, b in zip(left, right))


def _add_vjp(seed, inputs, output):
    return seed, None


def _release_memory(width, depth):
    source = n.Tensor(list(range(width)), shape=(width,), requires_grad=True)
    constant = n.Tensor([1.] * width, shape=(width,))
    samples = []
    for _ in range(5):
        source.zero_grad()
        gc.collect()
        tracemalloc.start()
        try:
            root = source
            for _ in range(depth):
                root = root + constant
            root.backward(constant)
            gc.collect()
            retained, peak = tracemalloc.get_traced_memory()
            root.release_graph()
            gc.collect()
            released, _ = tracemalloc.get_traced_memory()
            samples.append({"retained_bytes": retained, "released_bytes": released, "peak_bytes": peak})
        finally:
            tracemalloc.stop()
        if root.data != tuple(depth + i for i in range(width)) or source.grad != constant.data:
            raise ValueError("Graph release changed values or gradients")
    return {
        "schema_version": 1, "mode": "release", "width": width, "depth": depth,
        "device": "cpu", "dtype": "float64", "python": platform.python_version(),
        "platform": platform.platform(), "samples": samples,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("builtin", "custom", "release"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    width, depth = 8, 512
    if args.mode == "release":
        report = _release_memory(width, depth)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        return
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
