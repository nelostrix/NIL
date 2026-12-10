"""Compare two explicit NIL FP64 CPU kernels under the same Python workload."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
from random import Random
from statistics import median
from struct import pack
import subprocess
import sys
from time import perf_counter_ns


_SHAPES = (
    (1, 32, 24), (16, 8, 24), (17, 37, 31), (96, 64, 48),
    (128, 128, 128), (256, 256, 256), (256, 256, 23), (3, 2048, 1),
)


def digest(values):
    return sha256(pack(f'<{len(values)}d', *values)).hexdigest()


def worker(path):
    from nil import native as n
    from nil._native_tensor import unpack

    kernel = n.load_cpu_kernel(path)
    cases = {}
    for rows, depth, columns in _SHAPES:
        rng = Random(317)
        left = tuple(rng.uniform(-1., 1.) for _ in range(rows * depth))
        right = tuple(rng.uniform(-1., 1.) for _ in range(depth * columns))
        samples = []
        for iteration in range(38):
            start = perf_counter_ns()
            result = kernel.matmul(left, right, rows, depth, columns)
            if iteration >= 7:
                samples.append(perf_counter_ns() - start)
        cases[f'{rows}x{depth}x{columns}'] = dict(times_ns=samples, output_sha256=digest(result))

    rows, depth, columns = (96, 64, 48)
    rng = Random(931)
    left = n.Tensor([rng.uniform(-1., 1.) for _ in range(rows * depth)],
                    shape=(rows, depth), requires_grad=True)
    right = n.Tensor([rng.uniform(-1., 1.) for _ in range(depth * columns)],
                     shape=(depth, columns), requires_grad=True)
    seed = n.Tensor([rng.uniform(-1., 1.) for _ in range(rows * columns)], shape=(rows, columns))
    timings = []
    for iteration in range(12):
        left.zero_grad()
        right.zero_grad()
        start = perf_counter_ns()
        result = left.matmul(right, kernel=kernel)
        result.backward(seed, retain_graph=False)
        if iteration >= 3:
            timings.append(perf_counter_ns() - start)
    cases['tensor-fwd-vjp-96x64x48'] = dict(
        times_ns=timings, output_sha256=digest(unpack(result.data)[1]),
        gradients_sha256=[digest(unpack(leaf.grad)[1]) for leaf in (left, right)],
    )
    print(json.dumps(cases))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', type=Path)
    parser.add_argument('--kernel', type=Path, required=True)
    parser.add_argument('--trials', type=int, default=5)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        worker(args.kernel)
        return
    if args.baseline is None or args.output is None or not 1 <= args.trials <= 20:
        parser.error('--baseline, --output and 1–20 trials are required')

    root = Path(__file__).resolve().parents[1]
    env = {**os.environ}
    source_checkout = (root / 'nil-sdk/nil/__init__.py').is_file()
    if source_checkout:
        env['PYTHONPATH'] = str(root / 'nil-sdk')
    invocation = [sys.executable] + (['-S'] if source_checkout else []) + [__file__, '--worker']
    kernels = {'baseline': args.baseline.resolve(), 'current': args.kernel.resolve()}
    runs = {name: [] for name in kernels}
    for repeat in range(args.trials):
        order = list(kernels) if repeat % 2 == 0 else list(reversed(kernels))
        for name in order:
            command = invocation + ['--kernel', str(kernels[name])]
            runs[name].append(json.loads(subprocess.check_output(command, env=env, text=True)))
    for name, reference in runs['baseline'][0].items():
        expected = {key: value for key, value in reference.items() if key.endswith('sha256')}
        medians = {}
        for mode, trials in runs.items():
            cases = [run[name] for run in trials]
            for case in cases:
                if {key: value for key, value in case.items() if key.endswith('sha256')} != expected:
                    raise ValueError(f'{mode} {name} changed output or gradient bytes')
            medians[mode] = median(median(case['times_ns']) for case in cases)
        print(name, *(round(value / 1e3, 3) for value in medians.values()),
              round(medians['baseline'] / medians['current'], 3))
    paths = [Path(__file__), *(root / 'nil-sdk/nil' / name for name in
             ('_native_tensor.py', '_native_cpu.py', '_kernels/cpu.c'))]
    report = dict(schema_version=1, platform=platform.platform(), python=platform.python_version(),
                  dtype='float64', device='cpu', warmups={'kernel': 7, 'tensor': 3},
                  files_sha256={str(path.resolve().relative_to(root)): sha256(path.read_bytes()).hexdigest()
                                for path in paths if path.is_file()},
                  kernel_metadata={name: json.loads(path.with_suffix(path.suffix + '.json').read_text())
                                   for name, path in kernels.items()}, runs=runs)
    args.output.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
