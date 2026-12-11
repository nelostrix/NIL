"""Measure native FP64 prefix recomputation against cached decoding."""

import argparse
import gc
import json
import math
from pathlib import Path
import platform
from time import perf_counter_ns
import tracemalloc

from nil import native as n
from nil._native_decode import _inference


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--kernel', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    kernel = n.load_cpu_kernel(args.kernel) if args.kernel else None
    batch, prefix, suffix, heads, kv_heads = 2, 40, 16, 4, 2
    model = n.CausalLM(16, 12, heads, max_length=prefix + suffix, layers=2, kv_heads=kv_heads, seed=31)
    tokens = [[(3 * position + row) % 16 for position in range(prefix + suffix)] for row in range(batch)]

    def run(cached, measure_memory=False):
        cache = None
        timings, logits = [], []
        for stop in range(prefix, prefix + suffix + 1):
            last = stop == prefix + suffix
            if measure_memory and last:
                gc.collect()
                tracemalloc.start()
            start = perf_counter_ns()
            if cached:
                begin = 0 if cache is None else stop - 1
                values, cache = model.decode([row[begin:stop] for row in tokens], cache, kernel=kernel)
            else:
                with _inference():
                    values = model([row[:stop] for row in tokens], kernel=kernel)
            timings.append(perf_counter_ns() - start)
            if measure_memory and last:
                _, peak = tracemalloc.get_traced_memory()
                tracemalloc.stop()
            logits.extend(row[-1] for row in values.data)
        return dict(prefill_ns=timings[0], token_ns=timings[1:],
                    logits=[value for row in logits for value in row],
                    peak_last_token_bytes=peak if measure_memory else None,
                    cache_elements=cache.elements if cache is not None else 0)

    raw = {'recompute': [], 'cached': []}
    errors = []
    for trial in range(6):
        measurements = {}
        for mode in (list(raw) if trial % 2 == 0 else list(reversed(raw))):
            measurements[mode] = run(mode == 'cached', measure_memory=trial == 5)
        reference, cached = (measurements[mode].pop('logits') for mode in raw)
        paired = list(zip(reference, cached, strict=True))
        if not all(math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-12) for a, b in paired):
            raise ValueError('Cached logits diverged from recomputed logits')
        errors.append(max(abs(a - b) for a, b in paired))
        for mode in raw:
            raw[mode].append(measurements[mode])
    final_length = prefix + suffix
    report = dict(schema_version=1, cpu=platform.processor(), platform=platform.platform(),
                  python=platform.python_version(), dtype='float64', kernel='c-matmul' if kernel else 'python',
                  batch=batch, prompt_length=prefix, continuation_length=suffix, heads=heads, kv_heads=kv_heads,
                  final_score_elements={'recompute': batch * heads * final_length**2,
                                        'cached': batch * heads * final_length},
                  raw=raw, max_logit_error=errors)
    args.output.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
