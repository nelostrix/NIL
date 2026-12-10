"""Measure native GRU scan timing and traced Python backward allocations."""

import argparse
import gc
from hashlib import sha256
import json
from pathlib import Path
import platform
from random import Random
from struct import pack
from time import perf_counter_ns
import tracemalloc

from nil import native as n
from nil._native_tensor import unpack


def digest(values):
    flat = unpack(values)[1]
    return sha256(pack(f'<{len(flat)}d', *flat)).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--steps', type=int, choices=(12, 144), required=True)
    parser.add_argument('--kernel', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    batch, features, hidden = 4, 4, 8
    rng = Random(51)
    inputs = n.Tensor([rng.uniform(-1., 1.) for _ in range(batch * args.steps * features)],
                      shape=(batch, args.steps, features), requires_grad=True)
    seed = n.Tensor([rng.uniform(-1., 1.) for _ in range(batch * args.steps * hidden)],
                    shape=(batch, args.steps, hidden))
    model = n.GRUCell(features, hidden, seed=17)
    leaves = [inputs, *model.parameters()]
    kernel = n.load_cpu_kernel(args.kernel) if args.kernel else None

    def forward():
        for leaf in leaves:
            leaf.zero_grad()
        return model.scan(inputs, kernel=kernel)[0]

    timings = []
    for iteration in range(9):
        start = perf_counter_ns()
        output = forward()
        middle = perf_counter_ns()
        output.backward(seed, retain_graph=False)
        if iteration >= 2:
            timings.append(dict(forward_ns=middle - start, backward_ns=perf_counter_ns() - middle))
    output_digest = digest(output.data)
    gradient_digests = [digest(leaf.grad) for leaf in leaves]
    del output
    allocations = []
    for _ in range(2):
        output = forward()
        gc.collect()
        tracemalloc.start()
        try:
            output.backward(seed, retain_graph=False)
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        if digest(output.data) != output_digest or [digest(leaf.grad) for leaf in leaves] != gradient_digests:
            raise ValueError('Repeated GRU backward changed values or gradients')
        allocations.append(peak)
        del output
    report = dict(platform=platform.platform(), python=platform.python_version(), dtype='float64',
                  kernel='c-matmul' if kernel else 'python', batch=batch, steps=args.steps,
                  features=features, hidden=hidden, warmups=2, timings=timings, backward_peak_bytes=allocations,
                  output_sha256=output_digest, gradient_sha256=gradient_digests)
    args.output.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
