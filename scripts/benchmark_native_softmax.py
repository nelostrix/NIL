"""Measure normal-range FP64 normalization and derivatives on the host CPU."""

import argparse
import json
import math
from pathlib import Path
import platform
from random import Random
from statistics import median
from time import perf_counter_ns

from nil import native as n


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("jvp", "vjp"), required=True)
    parser.add_argument("--operation", choices=("softmax", "log-softmax"), default="softmax")
    parser.add_argument("--masked", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    logarithmic = args.operation == "log-softmax"
    if logarithmic and args.masked:
        parser.error("--masked applies only to softmax")
    shape = (64, 128)
    rng = Random(2026)
    size = math.prod(shape)
    raw = [rng.uniform(-4., 4.) for _ in range(size)]
    seeds = [rng.uniform(-1., 1.) for _ in range(size)]
    mask = [i % 5 != 0 for i in range(size)] if args.masked else None
    values = n.Tensor(raw, shape=shape, requires_grad=args.mode == "vjp")
    gradient = n.Tensor(seeds, shape=shape)

    def normalize(x):
        return x.log_softmax() if logarithmic else x.softmax(mask=mask)

    def step():
        if args.mode == "jvp":
            primal, derivative = n.jvp(normalize, (values,), (gradient,))
            return primal.data, derivative.data
        values.zero_grad()
        primal = normalize(values)
        primal.backward(gradient)
        return primal.data, values.grad

    for _ in range(3):
        step()
    samples = []
    for _ in range(11):
        start = perf_counter_ns()
        output, derivative = step()
        samples.append(perf_counter_ns() - start)

    error = 0.
    for row in range(shape[0]):
        start = row * shape[-1]
        positions = range(start, start + shape[-1])
        exps = [math.exp(raw[i]) if mask is None or mask[i] else 0. for i in positions]
        total = math.fsum(exps)
        probabilities = [value / total for value in exps]
        weighted = math.fsum(p * seeds[i] for p, i in zip(probabilities, positions))
        if logarithmic:
            normalized = [raw[i] - math.log(total) for i in positions]
            if args.mode == "vjp":
                seed_sum = math.fsum(seeds[i] for i in positions)
                expected = [seeds[i] - p * seed_sum for p, i in zip(probabilities, positions)]
            else:
                expected = [seeds[i] - weighted for i in positions]
        else:
            normalized = probabilities
            expected = [p * (seeds[i] - weighted) for p, i in zip(probabilities, positions)]
        error = max(error, *(abs(a - b) for a, b in zip(output[row], normalized)),
                    *(abs(a - b) for a, b in zip(derivative[row], expected)))
    if error > 1e-12:
        raise ValueError("Softmax or its directional derivative differs from the scalar reference")
    result = {
        "schema_version": 1, "mode": args.mode, "operation": args.operation, "shape": shape, "masked": args.masked,
        "dtype": "float64", "device": "cpu", "platform": platform.platform(),
        "python": platform.python_version(), "max_abs_error": error,
        "median_ns": median(samples), "samples_ns": samples,
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
