"""Measure native FP64 convolution time and workspace on a fixed fixture."""

import argparse
import gc
from hashlib import sha256
import json
import math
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
    parser.add_argument('--fixture', choices=('matched', 'large'), required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--kernel', type=Path)
    args = parser.parse_args()
    if args.fixture == 'matched':
        input_shape, weight_shape, groups = (2, 6, 30, 28), (8, 3, 3, 3), 2
    else:
        input_shape, weight_shape, groups = (4, 16, 32, 32), (16, 16, 3, 3), 1
    batch, _, height, width = input_shape
    out_channels = weight_shape[0]
    output_shape = (batch, out_channels, height, width)
    rng = Random(217)

    def random_tensor(shape, requires_grad):
        values = [rng.randrange(-4, 5) for _ in range(math.prod(shape))]
        return n.Tensor(values, shape=shape, requires_grad=requires_grad)

    inputs = random_tensor(input_shape, True)
    weight = random_tensor(weight_shape, True)
    bias = random_tensor((out_channels,), True)
    seed = random_tensor(output_shape, False)
    parameters = (inputs, weight, bias)
    kernel = n.load_cpu_kernel(args.kernel) if args.kernel else None

    def forward():
        return n.conv2d(inputs, weight, bias, padding=1, groups=groups, kernel=kernel)

    def clear_gradients():
        for parameter in parameters:
            parameter.zero_grad()

    timings, allocations = [], []
    for step in range(10):
        clear_gradients()
        start = perf_counter_ns()
        output = forward()
        middle = perf_counter_ns()
        output.backward(seed, retain_graph=False)
        end = perf_counter_ns()
        if step >= 3:
            timings.append({'forward_ns': middle - start, 'backward_ns': end - middle})
    checksums = {'output': digest(output.data), 'gradients': [digest(p.grad) for p in parameters]}
    del output
    for _ in range(3):
        clear_gradients()
        gc.collect()
        tracemalloc.start()
        try:
            output = forward()
            saved_forward, forward_peak = tracemalloc.get_traced_memory()
            output.backward(seed, retain_graph=False)
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        if digest(output.data) != checksums['output'] or [digest(p.grad) for p in parameters] != checksums['gradients']:
            raise ValueError('Repeated convolution produced different values or gradients')
        allocations.append(dict(after_forward_bytes=saved_forward, forward_peak_bytes=forward_peak, peak_bytes=peak))
        del output
    report = {
        'fixture': args.fixture, 'kernel': 'c-matmul' if kernel else 'python',
        'input_shape': input_shape, 'weight_shape': weight_shape, 'output_shape': output_shape, 'groups': groups,
        'full_patch_elements': batch * height * width * groups * math.prod(weight_shape[1:]),
        'python': platform.python_version(), 'platform': platform.platform(), 'dtype': 'float64',
        'warmups': 3, 'timings': timings, 'allocations': allocations, 'checksums': checksums,
    }
    args.output.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
