"""Measure reproducible native CPU decoder training, with optional C matmul."""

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
    parser.add_argument("--kv-heads", type=int, help="Number of key/value heads (default: all query heads)")
    parser.add_argument("--kernel", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    vocab, width, length, heads, layers, batch = 16, 24, 8, 4, 2, 2
    rng = Random(2026)
    sequences = [[rng.randrange(vocab) for _ in range(length + 1)] for _ in range(batch)]
    tokens = [row[:-1] for row in sequences]
    targets = [row[1:] for row in sequences]
    kv_heads = heads if args.kv_heads is None else args.kv_heads
    model = n.CausalLM(
        vocab, width, heads, kv_heads=kv_heads, max_length=length, layers=layers, tie_weights=True, seed=7,
    )
    solver = n.Adam(model.parameters(), lr=.008)
    kernel = n.load_cpu_kernel(args.kernel) if args.kernel else None
    initial = n.cross_entropy(model(tokens, kernel=kernel), targets).item()

    def step():
        solver.zero_grad()
        value = n.cross_entropy(model(tokens, kernel=kernel), targets)
        value.backward(retain_graph=False)
        solver.step()
        return value.item()

    for _ in range(3):
        step()
    samples, losses = [], []
    for _ in range(11):
        start = perf_counter_ns()
        losses.append(step())
        samples.append(perf_counter_ns() - start)
    final = n.cross_entropy(model(tokens, kernel=kernel), targets).item()
    if not math.isfinite(final) or final >= initial or solver.steps != 14:
        raise ValueError("The decoder failed the finite learning check")
    report = {
        "schema_version": 2, "kernel": "c-matmul" if kernel else "python",
        "vocab": vocab, "width": width, "length": length, "heads": heads, "kv_heads": kv_heads, "layers": layers,
        "batch": batch, "parameters": sum(tensor.numel() for tensor in model.parameters()),
        "dtype": "float64", "device": "cpu", "platform": platform.platform(),
        "python": platform.python_version(), "initial_loss": initial, "final_loss": final,
        "median_ns": median(samples), "losses": losses, "samples_ns": samples,
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
