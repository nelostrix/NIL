"""Measure native prefix-branch retention and cached continuation time."""

import argparse
import gc
from hashlib import sha256
import json
from pathlib import Path
from struct import pack
from time import perf_counter_ns
import tracemalloc

from nil import native as n


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--kernel', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    kernel = n.load_cpu_kernel(args.kernel) if args.kernel else None
    batch, prefix, suffix = 2, 40, 12
    model = n.CausalLM(16, 12, 4, max_length=prefix + suffix, layers=2, kv_heads=2, seed=31)
    tokens = [[(3 * position + row) % 16 for position in range(prefix + suffix)] for row in range(batch)]
    partial = [row[:prefix] for row in tokens]
    samples, memory, digests = [], [], []
    for repetition in range(8):
        started = perf_counter_ns()
        _, shared = model.decode(partial, kernel=kernel)
        prefill = perf_counter_ns() - started
        cache, logits, timings = shared, [], []
        for position in range(prefix, prefix + suffix):
            started = perf_counter_ns()
            values, cache = model.decode([row[position:position + 1] for row in tokens], cache, kernel=kernel)
            timings.append(perf_counter_ns() - started)
            logits.extend(values._flat)
        if repetition >= 2:
            samples.append(dict(prefill_ns=prefill, token_ns=timings))
        if repetition >= 5:
            del cache, values
            gc.collect()
            tracemalloc.start()
            try:
                branches = [model.decode([[index % 16], [(index + 1) % 16]], shared, kernel=kernel)
                            for index in range(24)]
                gc.collect()
                retained, peak = tracemalloc.get_traced_memory()
            finally:
                tracemalloc.stop()
            memory.append(dict(retained_bytes=retained, peak_bytes=peak))
            logits.extend(entry for values, _ in branches for entry in values._flat)
            digests.append(sha256(pack(f'<{len(logits)}d', *logits)).hexdigest())
            del branches
    if len(set(digests)) != 1:
        raise ValueError('Repeated decode outputs differ')
    report = dict(batch=batch, prefix=prefix, suffix=suffix, branches=24, samples=samples,
                  branch_allocations=memory, output_sha256=digests[0])
    args.output.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
