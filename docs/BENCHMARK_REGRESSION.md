# Performance regression evidence

Performance acceptance is report-based. A benchmark command, its exact host,
backend versions and raw JSON stay with the result. The comparison gate never
invents a baseline, never averages away a failed target and never promotes an
unrun device.

## Compare two reports

```sh
python scripts/check_performance_regressions.py \
  docs/benchmarks/2026-12-10-native-tiled-attention.json \
  ./current/native-tiled-attention.json \
  --tolerance 0.10 \
  --lower-is-better 'ms|seconds|latency|rss|memory|bytes|size' \
  --higher-is-better 'throughput|tokens_per|samples_per|accuracy|speedup' \
  --require-all \
  --output ./current/regression.json
```

The gate walks finite numeric leaves. Metadata such as schema versions,
timestamps, commits, seeds, Python/platform labels and sample/epoch counts is
ignored by default. Additional paths can be ignored with `--ignore REGEX`.

- `--lower-is-better`: fail when the current value exceeds
  `baseline * (1 + tolerance)`.
- `--higher-is-better`: fail when the current value falls below
  `baseline * (1 - tolerance)`.
- Neither direction: fail on absolute relative drift above tolerance.
- `--require-all`: fail when a baseline metric is absent from the current report.

A failed comparison exits non-zero and writes the offending metric names,
baseline/current values and relative changes.

## Hardware classes stay separate

| Class | Evidence |
| --- | --- |
| Modern CPU | Recorded benchmark JSON with host label, CPU, Python and commit |
| Constrained modern host | Separate low-resource profile and resource limits |
| Physical older PC | External acceptance on the actual machine and OS/ISA |
| CUDA / ROCm / Metal | Explicit device runs with driver/runtime versions |
| Multi-GPU / multi-host | Communication, scaling and failure evidence per topology |

A modern-host low-resource run does not replace a physical older-PC test. A CPU
benchmark does not replace a GPU benchmark. A storage-size reduction does not
certify a compute speedup.

## Reproducible workflow

1. Build or install the candidate.
2. Run the declared benchmark command and retain its raw JSON.
3. Compare against the same benchmark from the previous accepted candidate on
   the same hardware class and with the same input sizes.
4. Attach the comparison JSON to the release evidence.
5. Report missing targets explicitly; do not fill them with source inspection.

The release evidence assembler and rollback policy are documented in
[releasing](RELEASING.md).
