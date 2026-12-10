"""Measure native attention recomputation, memory and first-order parity."""

import argparse
import gc
import json
import math
from pathlib import Path
import platform
from random import Random
from time import perf_counter_ns
import tracemalloc

from nil import native as n
from nil._native_tensor import unpack


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--kernel', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    kernel = n.load_cpu_kernel(args.kernel) if args.kernel else None
    rng = Random(7709)
    batch, heads, kv_heads, length, width, tile_rows = 2, 4, 2, 64, 4, 8

    def tensor(shape, requires_grad=True):
        return n.Tensor([rng.uniform(-1., 1.) for _ in range(math.prod(shape))],
                        shape=shape, requires_grad=requires_grad)

    q = tensor((batch, heads, length, width))
    k = tensor((batch, kv_heads, length, width))
    v = tensor(k.shape)
    seed = tensor(q.shape, False)

    def run(tiled, trace=False):
        for operand in (q, k, v):
            operand.zero_grad()
        if trace:
            gc.collect()
            tracemalloc.start()
        try:
            start = perf_counter_ns()
            output = n.grouped_query_attention(q, k, v, causal=True, kernel=kernel,
                                               tile_rows=tile_rows if tiled else None)
            middle = perf_counter_ns()
            live_forward = tracemalloc.get_traced_memory()[0] if trace else None
            output.backward(seed, retain_graph=False)
            end = perf_counter_ns()
            peak = tracemalloc.get_traced_memory()[1] if trace else None
        finally:
            if trace:
                tracemalloc.stop()
        measurement = dict(forward_ns=middle - start, backward_ns=end - middle,
                           forward_live_bytes=live_forward, peak_bytes=peak)
        values = output._flat + tuple(x for tensor in (q, k, v) for x in unpack(tensor.grad)[1])
        return measurement, values

    cases = {mode: dict(timing=[], memory=[]) for mode in ('dense', 'tiled')}
    reference = run(False)[1]
    max_error = 0.
    for repetition in range(10):
        traced = repetition >= 7
        for mode in (list(cases) if repetition % 2 == 0 else list(reversed(cases))):
            sample, values = run(mode == 'tiled', trace=traced)
            pairs = list(zip(reference, values, strict=True))
            if not all(math.isclose(a, b, rel_tol=1e-11, abs_tol=1e-12) for a, b in pairs):
                raise ValueError('Tiled attention diverged from dense values or gradients')
            max_error = max(max_error, max(abs(a - b) for a, b in pairs))
            if repetition >= 2:
                cases[mode]['memory' if traced else 'timing'].append(sample)
    report = dict(platform=platform.platform(), python=platform.python_version(), dtype='float64',
                  kernel='c-matmul' if kernel else 'python', batch=batch, heads=heads, kv_heads=kv_heads,
                  length=length, width=width, tile_rows=tile_rows, warmups=2,
                  max_abs_error=max_error, cases=cases)
    args.output.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
