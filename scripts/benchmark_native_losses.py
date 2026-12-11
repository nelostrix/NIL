"""Measure native FP64 logit loss and backward in a fresh Python process."""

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
    parser.add_argument("--loss", choices=("binary", "categorical"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rng = Random(2026)
    width, rows = 128, 128
    data = [[rng.uniform(-8., 8.) for _ in range(width)] for _ in range(rows)]
    logits = native.Tensor(data, requires_grad=True)
    if args.loss == "binary":
        targets = native.Tensor([[float(rng.randrange(2)) for _ in range(width)]
                                 for _ in range(rows)])
        loss_fn = native.binary_cross_entropy
    else:
        targets = [rng.randrange(width) for _ in range(rows)]
        loss_fn = native.cross_entropy

    samples = []
    for index in range(14):
        logits.zero_grad()
        started = perf_counter_ns()
        loss = loss_fn(logits, targets)
        loss.backward(2.)
        if index >= 3:
            samples.append(perf_counter_ns() - started)

    if args.loss == "binary":
        pairs = [(x, y) for row, labels in zip(data, targets.data) for x, y in zip(row, labels)]
        expected_loss = math.fsum(math.log1p(math.exp(x)) - x * y for x, y in pairs) / len(pairs)
        expected_gradients = [(2. / len(pairs)) * (1. / (1. + math.exp(-x)) - y) for x, y in pairs]
    else:
        exps = [[math.exp(x) for x in row] for row in data]
        totals = [math.fsum(row) for row in exps]
        expected_loss = math.fsum(math.log(totals[i]) - data[i][label]
                                  for i, label in enumerate(targets)) / rows
        expected_gradients = [(2. / rows) * (term / total - (j == label))
                              for row, total, label in zip(exps, totals, targets)
                              for j, term in enumerate(row)]
    actual_gradients = (element for row in logits.grad for element in row)
    loss_error = abs(loss.item() - expected_loss)
    gradient_error = max(abs(a - b) for a, b in zip(actual_gradients, expected_gradients, strict=True))
    if max(loss_error, gradient_error) > 1e-12:
        raise ValueError("Loss or gradient differs from the scalar reference")
    report = {
        "schema_version": 1, "loss": args.loss, "shape": [rows, width], "device": "cpu",
        "dtype": "float64", "python": platform.python_version(), "platform": platform.platform(),
        "samples_ns": samples, "median_ns": median(samples), "loss_abs_error": loss_error,
        "max_gradient_abs_error": gradient_error,
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
