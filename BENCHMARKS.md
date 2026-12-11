# NIL/Stacc performance evidence

## December 10, 2026 CPU FP64 comparison

Apple M5 arm64, 16 GiB unified memory, macOS 27.2.1 (26B131), CPython 3.12.16
and Apple clang 21.0.0 for the NIL C extension. The reference environments
used NumPy 2.5.5. Raw samples, versions, compiler metadata, source hashes
and numerical errors are in the [machine-readable report](docs/benchmarks/2026-12-10-fp64-cpu.json).
The matching NIL source snapshot is commit `434074b`.

Both programs use predetermined inputs from seed 2026. Matmul computes
mean squared output from 96×64 and 64×48 matrices. The MLP computes mean
squared output after two matrix products and tanh, with shapes 48×32,
32×48 and 48×16. Each timed step runs forward and first-order backward
for all inputs. Input construction and optimizer updates are outside
the timed step.

Each backend/workload ran in a fresh process with FP64 CPU tensors, one
reported first step, three warmups and seven timed steps. JAX uses
`value_and_grad` without explicit whole-function JIT. Its first step
includes normal primitive setup. MLX and JAX synchronize before the
timer stops. Thread environment requests are recorded. PyTorch and
TensorFlow set their exposed CPU thread controls to one. Runtime-internal
thread pools can differ. The NumPy oracle validates the loss and every
gradient component after timing and RSS capture.

| Backend | Setup ms | First matmul step ms | Median matmul step ms | Median MLP step ms | Matmul peak RSS MiB |
|---|---:|---:|---:|---:|---:|
| NIL Python 0.2.1 | 2.18 | 45.427 | 45.208 | 17.587 | 25.4 |
| NIL C matmul 0.2.1 | 14.50 | 5.029 | 4.985 | 2.266 | 29.8 |
| PyTorch 2.15.0 | 612.49 | 19.812 | 0.034 | 0.049 | 207.2 |
| TensorFlow 2.22.0 | 1781.22 | 6.487 | 0.428 | 0.368 | 366.4 |
| JAX 0.12.1 | 416.83 | 97.116 | 0.575 | 0.723 | 177.2 |
| MLX 0.32.5 | 34.85 | 3.946 | 0.095 | 0.074 | 40.5 |

Setup includes import, backend configuration and input construction.
RSS is peak process memory before the reference comparison. The NIL C
path improved NIL's median step by **9.07×** for matmul and **7.76×** for
the MLP. All four external frameworks had lower steady-state step
times on these workloads. Both NIL paths used less process RSS in this
measurement. The 12 configurations passed the oracle at rtol 1e-10 and
atol 1e-12. Larger batches, compiled modes, accelerators and
time-to-quality require separate comparisons.

The independent five-process NIL benchmark measured **8.96×** for its
matmul forward/backward workload. The original causal-attention example at `434074b`
trained for 40 steps with `python -S`. Loss went from 1.3860 to 6.36e-8
on its deterministic synthetic training set.

## Reproduce

Run each command in an isolated environment with its explicitly installed
backend and NumPy for the oracle. Use a fresh output directory for the C build.

```sh
export PYTHONPATH=nil-sdk
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
python -c 'from nil import native; print(native.build_cpu_kernel("/tmp/nil-cpu-kernel"))'
python scripts/benchmark_native_reference.py --backend nil --workload matmul --output /tmp/nil.json
python scripts/benchmark_native_reference.py --backend nil --workload matmul \
  --kernel /tmp/nil-cpu-kernel/_nil_cpu_kernels.cpython-312-darwin.so --output /tmp/nil-c.json
python scripts/benchmark_native_reference.py --backend torch --workload matmul --output /tmp/torch.json
PYTHONPATH=nil-sdk python -S nil-sdk/examples/native_attention.py
```

Repeat with `--workload mlp` and with `--backend tensorflow`, `jax` or
`mlx` in their respective environments. Use the path printed by the
build command when the Python ABI or operating system differs.

## FP64 storage prototype

On the same Apple M5 host, the prototype materialized 256, 8,192 and
100,000 native-endian doubles from identical contiguous bytes. It compared
the current tuple representation with a Python `array('d')` and an isolated
C extension that owns its allocation and exports a read-only CPython
buffer. Timings are medians of seven repeats. Retained bytes are new
allocations observed by `tracemalloc` with the input already held outside
tracing. They exclude RSS, shared floats in existing tensors and allocator
reservations.

| Owner, 100,000 values | Retained KiB | Ingest µs | Export µs | Python sum µs |
|---|---:|---:|---:|---:|
| Tuple of floats | 3,122.7 | 665.8 | 203.4 | 141.0 |
| Python array | 830.2 | 9.6 | 9.0 | 587.2 |
| CPython extension | 781.3 | 9.0 | 9.0 | 587.5 |

Both typed owners passed identical byte round trips and strided read-only
view lifetime checks. Python iteration over the typed buffers boxed
values and took about 4.2× as long as summing the tuple. The extension
saved about 49 KiB over the array at 100,000 values. This microbenchmark
covers raw representation and copies. Tensor construction from Python lists,
autograd, compiled kernels, end-to-end RSS and cross-platform acceptance
remain follow-up measurements.

```sh
python benchmarks/prototypes/measure_fp64_storage.py --output /tmp/nil-storage.json
```

[Raw measurements and source hashes](docs/benchmarks/2026-12-10-fp64-storage.json)

## Frozen-operand matmul and contraction

On the same host, each step computed a 48×32 by 32×24 product and the
left-operand VJP with an all-ones seed. Each mode ran in three fresh
processes with two warmups and 11 timed steps per process. Results are the
median of the three process medians. The C runs shared an identical
compiled extension. Each process checked the result and gradient against
scalar sums.

| Execution | Before pullback fix, ms | After pullback fix, ms |
|---|---:|---:|
| C matmul | 0.510 | 0.437 |
| Python matmul | 5.669 | 3.875 |
| Python einsum | — | 61.094 |

Skipping the frozen operand's pullback reduced this step's median time by
14% in C and 32% in Python. The generalized reference contraction incurs
additional index and gradient work. Use matmul for this pattern when
throughput matters.

```sh
PYTHONPATH=nil-sdk python scripts/benchmark_native_pullbacks.py \
  --mode einsum --output /tmp/nil-einsum.json
```

Run `--mode python` for Python matmul and `--mode c --kernel <binary>` for
compiled matmul. Set `PYTHONPATH` to an exported `434074b` source tree for
the baseline. [Raw samples, host details and source hashes](docs/benchmarks/2026-12-10-fp64-pullbacks.json)

## Native logit losses

On Apple M5, each timed step evaluated a mean loss on a 128×128 FP64
logit tensor and backpropagated a seed of 2. Inputs used seed 2026 and
logits in [-8, 8]. Each mode ran in five fresh `python -S` processes,
with three warmups and 11 timed steps each. The table uses the median
of the process medians. The baseline was commit `f083465`. Each process
verified the loss and every gradient against an independent scalar
calculation after timing.

| Loss | Before, ms | After, ms |
|---|---:|---:|
| Binary cross-entropy | 5.918 | 5.864 |
| Categorical cross-entropy | 12.074 | 4.376 |

The direct categorical pullback was **2.76× faster** on this workload.
Binary timings were effectively unchanged. The Decimal saturation tests
exercise margins and seed magnitudes outside the timing workload.

```sh
PYTHONPATH=nil-sdk python -S scripts/benchmark_native_losses.py \
  --loss categorical --output /tmp/nil-categorical.json
```

[Raw samples and source hashes](docs/benchmarks/2026-12-10-fp64-losses.json)

## Custom VJP and graph validation

The Apple M5 test constructs a chain of 512 additions on an eight-element
FP64 vector and times forward construction and seeded backward separately.
Each mode ran in five fresh `python -S` processes, with three warmups and
11 timed runs per process. The table uses the median of the process
medians. Each step checks the final tensor and the initial leaf gradient.
The custom callback adds two same-shape tuples directly; the built-in
path supports general broadcasting.

| Execution | Forward ms | Backward ms |
|---|---:|---:|
| Built-in before, `34e8d2f` | 3.758 | 0.665 |
| Built-in with commit validation | 3.834 | 0.672 |
| Custom exact-shape callback | 2.315 | 1.480 |

A preliminary implementation with an unconditional post-backward scan
raised built-in backward time from 0.667 to 0.743 ms on this chain.
The current path repeats the scan only after an assignment. The
custom backward time includes callback dispatch and exact-shape validation.

```sh
PYTHONPATH=nil-sdk python -S scripts/benchmark_native_graph.py \
  --mode custom --output /tmp/nil-custom-graph.json
```

[Raw samples and source hashes](docs/benchmarks/2026-12-10-fp64-graph.json)

## Native forward-mode directional derivatives

On Apple M5, each step differentiated a 32×24 by 24×16 matrix product
followed by tanh and a reduction to 16 outputs. Both operands had active
tangents. Reverse-mode baselines reused one graph and ran a backward
sweep for each output coordinate, then projected each gradient onto the
input direction. PyTorch used eager `torch.func.jvp` on CPU.

Each mode ran in five fresh processes, with three warmups and 11 timed
steps per process. The table shows the median of process medians.
NumPy independently checked every output and tangent component.

| Execution | Median step, ms |
|---|---:|
| NIL Python forward mode | 2.268 |
| NIL Python reverse sweeps | 24.551 |
| NIL explicit C matmul, forward mode | 0.606 |
| NIL explicit C matmul, reverse sweeps | 6.354 |
| PyTorch eager forward mode | 0.042 |

Forward-mode propagation took about one tenth of the time of NIL's
reverse sweeps for this 16-output workload. PyTorch remained faster
on the matched CPU case. Output size, active directions and operation
mix affect the tradeoff.

```sh
PYTHONPATH=nil-sdk python scripts/benchmark_native_jvp.py \
  --mode native --output /tmp/nil-jvp.json
```

Add `--kernel <binary>` to exercise the explicit C kernel. Use `--mode
reverse` or `--mode torch` for the other comparisons.
[Raw samples, correctness checks and source hashes](docs/benchmarks/2026-12-10-fp64-jvp.json)

## Softmax derivative stability and last-axis execution

The CPU benchmark used 64×128 FP64 logits in [-4, 4] and directions in
[-1, 1]. The masked case excludes every fifth element. A timed step
includes softmax and either its seeded backward pass or the complete
native JVP. Each mode ran in five fresh `python -S` processes. Results
are median process medians after three warmups and 11 steps per
process. The baseline was commit `a8d96a9`. Each run verified outputs
and derivatives against an independent scalar calculation.

| Workload | Before, ms | After, ms |
|---|---:|---:|
| Softmax VJP | 5.946 | 3.364 |
| Masked softmax VJP | 5.938 | 3.126 |
| Softmax JVP | 7.499 | 5.105 |
| Masked softmax JVP | 7.693 | 4.950 |

Representing last-axis groups as contiguous ranges removed general
index mapping work from this workload. The separate Decimal tests
verify extreme directions outside the timing distribution.

```sh
PYTHONPATH=nil-sdk python -S scripts/benchmark_native_softmax.py \
  --mode jvp --masked --output /tmp/nil-softmax.json
```

[Raw samples and source hashes](docs/benchmarks/2026-12-10-fp64-softmax.json)

## Log-softmax derivative stability

This Apple M5 benchmark uses the same 64×128 normal-range FP64
fixture as softmax. Each step evaluates log-softmax and either its
seeded backward pass or its complete native JVP. Each mode ran in
five fresh `python -S` processes, with three warmups and 11 timed
runs per process. The table reports the median of the process
medians. Every process checked the result against an independent
scalar reference. The baseline was commit `b7ce1c1`.

| Path | Before, ms | After, ms |
|---|---:|---:|
| Log-softmax VJP | 3.121 | 3.501 |
| Log-softmax JVP | 4.899 | 5.194 |

The finite-range and cancellation checks add about 12% to this VJP
step and 6% to the JVP step. An initial implementation measured
4.122 ms and 5.892 ms. The normal-range path and contiguous slices
reduced that overhead while keeping the extreme-case checks.
The existing 128×128 categorical cross-entropy fixture measured
4.218 ms before sharing the normalizer and 4.187 ms afterward.

```sh
PYTHONPATH=nil-sdk python -S scripts/benchmark_native_softmax.py \
  --operation log-softmax --mode jvp --output /tmp/nil-log-softmax.json
```

[Raw samples and source hashes](docs/benchmarks/2026-12-10-fp64-log-softmax.json)

## Functional Jacobians

The Apple M5 benchmark materializes a full FP64 Jacobian for
`tanh(x @ W)`. The wide case has 8 inputs and 64 outputs. The tall
case has 64 inputs and 8 outputs. Each backend and mode ran in
five fresh processes with three warmups and 11 measured steps
per process. The table reports medians of process medians. All
paths include the primal and validate each Jacobian entry against
the analytic derivative.
The measured NIL implementation is recorded in commit `94b6691`.

| Backend and mode | Wide, ms | Tall, ms |
|---|---:|---:|
| NIL forward | 0.984 | 4.612 |
| NIL reverse | 2.940 | 0.448 |
| PyTorch eager forward | 0.091 | 0.091 |
| PyTorch eager reverse | 0.079 | 0.078 |

Using the shorter sweep dimension made NIL's wide case about three
times faster and its tall case about ten times faster. PyTorch had
lower latency on both cases. Existing NIL built-in backward on the
512-operation chain measured 0.671 ms before and 0.686 ms after
sharing its traversal with the functional reverse transform.

```sh
PYTHONPATH=nil-sdk python scripts/benchmark_native_jacobian.py \
  --backend nil --mode reverse --shape tall --output /tmp/nil-jacobian.json
```

[Raw samples and source hashes](docs/benchmarks/2026-12-10-fp64-jacobian.json)

## Explicit graph release

In five Apple M5 runs, a retained 512-operation FP64 chain held a
median of 1,028,128 bytes in Python allocations after backward. With
the output still held, releasing its saved graph reduced the median
to 896 bytes. Both the output and leaf gradient stayed identical.
These measurements cover the chain's reachable Python allocations
reported by `tracemalloc` after collection. Separately retained
roots keep their shared graph allocations.

```sh
PYTHONPATH=nil-sdk python -S scripts/benchmark_native_graph.py \
  --mode release --output /tmp/nil-graph-release.json
```

[Raw samples and source hashes](docs/benchmarks/2026-12-10-native-graph-release.json)

## Native layer normalization

This Apple M5 fixture applies non-affine normalization and one
backward pass to 64×128 FP64 inputs. All paths use the same
inputs, directions, population variance and epsilon. Each ran in
five fresh processes with three warmups and 11 timed steps per
process. Values and gradients were checked against an analytic
scalar reference.

| Execution | Median latency, ms | Peak traced Python allocations, bytes |
|---|---:|---:|
| NIL fused LayerNorm | 4.370 | 1,205,412 |
| NIL composed tensor operations | 20.732 | 3,313,524 |
| PyTorch FP64 CPU | 0.143 | — |

On this workload, the native primitive ran **4.74× faster** than the
NIL composition and reduced peak traced Python allocations by **64%**.
PyTorch had lower latency. Allocation tracing was performed outside
timed steps and covers Python allocations for the two NIL paths.

```sh
PYTHONPATH=nil-sdk python scripts/benchmark_native_layer_norm.py \
  --backend nil --output /tmp/nil-layer-norm.json
```

[Raw samples and source hashes](docs/benchmarks/2026-12-10-fp64-layer-norm.json)

## Native causal decoder training

The Apple M5 workload ran a two-layer tied decoder with 10,384 FP64
parameters, four heads, width 24 and two sequences of length eight.
Each measured step includes decoder forward, categorical loss, backward
and Adam. Both paths ran in five fresh `python -S` processes with
three warmups and 11 timed steps per process. The table reports the
median of process medians.

| CPU path | Median step, ms | Initial loss | Loss after 14 steps |
|---|---:|---:|---:|
| Python | 50.121 | 2.91208 | 0.23223 |
| Explicit C matmul | 27.329 | 2.91208 | 0.23223 |

Explicit C matmul made this decoder training step **1.83× faster**.
Loss traces agreed within the reported run tolerance. The benchmark
uses fixed synthetic training sequences. It covers execution latency
and learning on that batch.

```sh
PYTHONPATH=nil-sdk python -S scripts/benchmark_native_causal_lm.py \
  --output /tmp/nil-decoder.json
```

Pass `--kernel` with a locally built CPU extension for the C run.
[Raw samples and source hashes](docs/benchmarks/2026-12-10-fp64-causal-lm.json)

## Native grouped-query decoder training

The same Apple M5 FP64 decoder workload ran with four query heads and
either four, two or one key/value heads. All cases used explicit C
matmul, the same batch and seed, and the same optimizer settings.
Six fresh Python 3.12 processes per case each ran three warmups and
11 timed steps. The run order rotated across cases. The table reports
the median of process medians.

| Key/value heads | Parameters | Median step, ms | Initial loss | Loss after 14 steps |
|---:|---:|---:|---:|---:|
| 4 | 10,384 | 27.089 | 2.91208 | 0.23223 |
| 2 | 9,184 | 25.068 | 3.04389 | 0.29717 |
| 1 | 8,584 | 23.737 | 2.91136 | 0.32990 |

One key/value head reduced parameter count by 17.3% and median step
time by 12.4% on this fixture. The layouts implement different models
and achieved different training losses. Sequence length eight leaves
the quadratic score allocation small. Peak memory and held-out model
quality were outside this measurement.

```sh
PYTHONPATH=nil-sdk python -S scripts/benchmark_native_causal_lm.py \
  --kv-heads 1 --kernel /path/to/_nil_cpu_kernels.so --output /tmp/nil-grouped.json
```

[Raw samples and source hashes](docs/benchmarks/2026-12-10-fp64-grouped-attention.json)

## Native synthetic CNN training

The Apple M5 CPU ran a 74-parameter FP64 CNN with two convolutional
layers, ReLU, spatial mean and cross-entropy. Each run trained on
12 synthetic 6×6 images for 30 Adam steps using the same starting
parameters and batch. It evaluated on 24 separate images. PyTorch
2.15.0 used one intra-op and one inter-op thread. All runs used
Python 3.12.16 and macOS 27.2.1. Measurements include forward,
loss, backward and Adam. The table reports the median of six process
medians after discarding five warmup steps per process.

| CPU implementation | Median training step, ms | Final training loss | Held-out accuracy |
|---|---:|---:|---:|
| NIL Python | 12.237 | 0.01350 | 22/24 |
| NIL explicit C matmul | 8.760 | 0.01350 | 22/24 |
| PyTorch FP64, one thread | 0.086 | 0.01350 | 22/24 |

All 30 loss samples per run agreed within 1e-10 absolute error.
The held-out predictions agreed for every image. C dispatch reduced
NIL step time by about 28%. PyTorch remained about 102× faster than
the C matmul path on this small workload. The NIL path still materializes
patches and runs graph operations and Adam in Python. Peak memory
and performance on representative vision models remain open.

```sh
python scripts/benchmark_native_cnn.py --trials 6 \
  --kernel /path/to/_nil_cpu_kernels.so --output /tmp/nil-cnn.json
```

[Raw samples and source hashes](docs/benchmarks/2026-12-10-fp64-native-cnn.json)

## Native convolution workspace tiling

The matched test used FP64 input `(2, 6, 30, 28)`, eight 3×3 filters,
two groups, symmetric padding of one and seeded backward. Both
implementations used the same explicit C matmul extension on Apple M5
with macOS 27.2.1 and Python 3.12.16. Each of five fresh processes per
case discarded three warmups and measured seven iterations. Allocation
passes ran separately, with fixture tensors already allocated.

| Matched fixture | Forward + backward, ms | Traced bytes after forward | Peak traced bytes |
|---|---:|---:|---:|
| Full patch materialization at `94b569f` | 49.371 | 8,386,656 | 16,036,344 |
| Tiled patches | 21.829 | 565,856 | 3,028,512 |

The table reports the median of process medians. Peak traced allocation
fell by 81.1%, and the step was 2.26× as fast. These allocation figures
cover `tracemalloc` and do not represent process RSS. Outputs and all
three seeded gradients had identical digests on the integer-valued
FP64 fixture.

A second test used input `(4, 16, 32, 32)` with sixteen 3×3 filters.
Its 589,824-entry equivalent patch matrix exceeded the old cap. With
tiling, it ran in 117.268 ms at a peak of 9,375,308 traced bytes.
Its output and gradients also matched a PyTorch FP64 run exactly.

```sh
PYTHONPATH=nil-sdk python -S scripts/benchmark_native_conv_workspace.py \
  --fixture matched --kernel /path/to/_nil_cpu_kernels.so --output /tmp/nil-conv-tiles.json
```

To reproduce the older matched run, point `PYTHONPATH` at the SDK
from `94b569f` while running the same benchmark script. Use
`--fixture large` for the larger run.
[Raw samples, checksums and source hashes](docs/benchmarks/2026-12-10-fp64-conv-workspace.json)

## Native recurrent sequence training

On Apple M5, an FP64 recurrent classifier recovered an early bit after
five noisy steps. Each model ran 40 Adam updates on 16 sequences and
evaluated on 32 separately generated sequences. Each NIL layout and
its PyTorch counterpart used the same parameters, batches and
optimizer settings. PyTorch 2.15.0 used a one-layer sequence module
with one intra-op and one inter-op thread. The table reports the
median of five process medians on macOS 27.2.1 and Python 3.12.16.
Each process discarded five warmup updates. Timed work includes
forward, categorical loss, backward and Adam.

| Model | Parameters | NIL Python, ms | NIL with C matmul, ms | PyTorch, ms | Final training loss |
|---|---:|---:|---:|---:|---:|
| GRU | 306 | 21.756 | 18.338 | 0.328 | 0.00003496 |
| LSTM | 402 | 25.074 | 20.711 | 0.317 | 0.00009496 |

Loss traces agreed within 1e-9 absolute error. Every run predicted
all 32 held-out labels. PyTorch was approximately 56× faster than NIL
with C matmul on the GRU workload and 65× faster on the LSTM workload.
NIL still performs the gating, state traversal and graph operations
in Python. This benchmark covers one small constructed task.

```sh
python scripts/benchmark_native_recurrent.py --trials 5 \
  --kernel /path/to/_nil_cpu_kernels.so --output /tmp/nil-recurrent.json
```

[Raw samples and source hashes](docs/benchmarks/2026-12-10-fp64-native-recurrent.json)

## Native indexed scan backward

The Apple M5 comparison used a four-sequence FP64 GRU batch with four
input features, eight hidden units and explicit C matmul. Each case
ran in four fresh Python 3.12.16 processes on macOS 27.2.1. Each
process discarded two warmups and timed seven forward and seeded
backward passes. Allocation samples used `tracemalloc` started
after constructing the forward graph.

| Steps | Implementation | Forward, ms | Backward, ms | Peak traced bytes in backward |
|---:|---|---:|---:|---:|
| 12 | `e0f492c` | 7.147 | 2.277 | 598,000 |
| 12 | Indexed pullbacks | 5.931 | 1.658 | 139,536 |
| 144 | `e0f492c` | 85.506 | 77.155 | 6,902,576 |
| 144 | Indexed pullbacks | 71.053 | 19.452 | 1,533,632 |

The table reports medians of per-process medians. At 144 steps,
backward was 3.97× as fast and peak traced allocation during
backward fell by 77.8%. The allocation metric excludes the forward
graph and measures traced Python allocations. Both implementations
produced byte-identical outputs and input and parameter gradients
on the measured fixtures.

```sh
PYTHONPATH=nil-sdk python -S scripts/benchmark_native_scan_backward.py \
  --steps 144 --kernel /path/to/_nil_cpu_kernels.so --output /tmp/nil-scan.json
```

Use `--steps 12` for the shorter fixture. Point `PYTHONPATH` at the
SDK from `e0f492c` to reproduce the baseline with the same script.
[Raw samples, checksums and source hashes](docs/benchmarks/2026-12-10-fp64-scan-backward.json)

## Native FP64 CPU matmul tiling

Both ABI 1 kernels were explicitly built on Apple M5 with Apple
Clang 21.0.0 and the same default flags, including
`-ffp-contract=off`. The baseline source was `58ff280`. Both
binaries ran through the same SDK on Python 3.12.16 and macOS 27.2.1.
Each kernel ran in six fresh processes with alternating order.
Direct calls used seven warmups and 31 timed calls per shape. The
tensor fixture used three warmups and nine timed forward and seeded
backward passes. Results are medians of per-process medians.

| Fixture (rows × inner × columns) | Baseline, µs | Updated, µs |
|---|---:|---:|
| 1 × 32 × 24 | 2.167 | 0.709 |
| 16 × 8 × 24 | 3.479 | 2.875 |
| 17 × 37 × 31 | 10.979 | 7.167 |
| 96 × 64 × 48 | 87.041 | 51.874 |
| 128 × 128 × 128 | 368.416 | 246.958 |
| 256 × 256 × 256 | 2,583.584 | 1,491.416 |
| 256 × 256 × 23 | 536.145 | 363.667 |
| 3 × 2,048 × 1 | 22.980 | 8.333 |
| Tensor forward and seeded backward, 96 × 64 × 48 | 2,421.396 | 2,364.750 |

The updated path includes both tiled arithmetic and faster packing
of Python float operands. Output digests and the tensor gradient
digests were byte-identical. Direct 256×256 matmul was 1.73× as fast.
The full tensor fixture saw a 2.3% lower median. In a separate
profile of that fixture, recursive numeric validation in
`unpack` accounted for the greatest cumulative time.

```sh
python scripts/benchmark_native_matmul_tiles.py \
  --baseline /path/to/old/_nil_cpu_kernels.so \
  --kernel /path/to/new/_nil_cpu_kernels.so \
  --trials 6 --output /tmp/nil-cpu-matmul.json
```

[Raw samples, checksums and compiler metadata](docs/benchmarks/2026-12-10-fp64-matmul-tiles.json)

## Native FP64 flat numeric validation

Five fresh Python 3.12.16 processes per revision ran each workload
on Apple M5 with macOS 27.2.1. Both revisions used the same explicit
C matmul binary and the same fixtures, with alternating revision
order. The baseline was `6d4037b`. The table reports medians of
process medians after discarding each fixture's warmup iterations.

| Fixture | Baseline, ms | Updated, ms | Median time reduction |
|---|---:|---:|---:|
| Tensor matmul forward and seeded backward, 96 × 64 × 48 | 2.351 | 1.507 | 35.9% |
| Synthetic CNN training step | 4.378 | 3.964 | 9.5% |
| Synthetic GRU training step | 12.937 | 10.797 | 16.5% |
| Two-layer causal decoder training step | 26.912 | 20.015 | 25.6% |

The explicit matmul result and both input gradients had identical
byte digests. The model loss traces and recorded predictions
matched exactly. These are bounded FP64 workloads on one CPU.

Reproduce a single process by running the corresponding command
with `PYTHONPATH` pointing at the SDK from either revision.
Use the same compiled C extension for both revisions.

```sh
PYTHONPATH=nil-sdk python -S scripts/benchmark_native_matmul_tiles.py --worker --kernel /path/to/kernel.so
PYTHONPATH=nil-sdk python -S nil-sdk/examples/native_cnn.py --kernel /path/to/kernel.so
PYTHONPATH=nil-sdk python -S nil-sdk/examples/native_recurrent.py --cell gru --kernel /path/to/kernel.so
PYTHONPATH=nil-sdk python -S scripts/benchmark_native_causal_lm.py --kernel /path/to/kernel.so --output /tmp/nil-decoder.json
```

[Raw samples, source hashes and exact result checks](docs/benchmarks/2026-12-10-fp64-flat-validation.json)

## Native checkpoint publication latency

On Apple M5, saving a 722,975-byte two-layer decoder checkpoint
with Adam state took a median of 10.190 ms with staged publication,
compared with 9.867 ms at `ad05ae5`. The measured increase was
0.323 ms. Both measurements include JSON serialization.
Five fresh Python 3.12.16 processes per revision alternated
execution order on macOS 27.2.1. Each process discarded three
warmups and timed 12 saves to new paths in its local temporary
directory. The results are medians of per-process medians.
[Fixture, raw samples and source hashes](docs/benchmarks/2026-12-10-native-artifact-sync.json)

## Native sequence trainer update latency

On Apple M5, the native sequence trainer and an equivalent manual
loop trained the same small grouped-query decoder over shuffled
minibatches with Adam and step decay. Both used Python 3.12.16
on macOS 27.2.1 and the native Python path. Five fresh processes
per implementation alternated order. Each process ran 45 updates
and discarded the first five for timing.

The median of process medians was 2.485 ms with the trainer and
2.479 ms with the manual loop. Loss traces and final serialized
model and optimizer state digests matched exactly. These timings
cover the update loop on this fixture.
[Fixture, samples and source hashes](docs/benchmarks/2026-12-10-native-sequence-trainer.json)

## Mixed-length native sequence training

On Apple M5, the mixed-length trainer and a manual unpadded loop
used the same grouped-query decoder, nine sequences of lengths
one through six, shuffled batches of three and SGD. The manual
loop runs the decoder separately on each sequence and weights
its loss by token count. Each implementation ran in five fresh
Python 3.12.16 processes with alternating order on macOS 27.2.1.
Each process timed 31 updates after five warmups.

The median of process medians was 7.215 ms for the padded trainer
and 6.493 ms for the unpadded loop. Padding increased time by
11.1% on this fixture. Maximum absolute differences were about
4.44e-16 for losses and 2.22e-16 for final parameters. The test
covers the native Python path on this small mixed-length fixture.
[Fixture, raw samples and source hashes](docs/benchmarks/2026-12-10-native-variable-sequence.json)

## Native decoder length bucketing

On Apple M5, a grouped-query decoder trained on 13 sequences of
lengths 2–20 using batches capped at three and SGD. Both policies
used the native Python path and processed all 123 real tokens per
epoch. Five fresh processes per policy alternated order on macOS
27.2.1 with Python 3.12.16. Each process timed five epochs after
one warmup. Results are medians of process medians.

| Batching policy | Epoch time, ms | Token slots including padding | Dense score slots per head |
|---|---:|---:|---:|
| Global shuffle | 65.180 | 196 | 3,256 |
| Length bucketing | 46.783 | 140 | 1,978 |

Length bucketing reduced median epoch time by 28.2% and
token slots by 28.6% on this fixture. The batching policies
group examples differently. This benchmark measures execution and
padding on the same dataset.
[Fixture, raw samples and source hashes](docs/benchmarks/2026-12-10-native-length-buckets.json)

## Native decoder key/value cache

On Apple M5, a two-layer FP64 decoder processed two 40-token
prompts and 16 subsequent tokens per stream. Both paths used
explicit C matmul and disabled autograd. Five fresh Python 3.12.16
processes on macOS 27.2.1 each alternated the execution order across
six repetitions. Timing excludes the first warmup and the last
allocation-traced repetition.

| CPU path | Prefill, ms | Median continuation token, ms | Final score elements per layer | Last-token peak traced bytes |
|---|---:|---:|---:|---:|
| Dense prefix recomputation | 35.094 | 46.922 | 25,088 | 4,051,512 |
| Key/value cache | 35.134 | 2.180 | 448 | 232,272 |

Cached continuation was about 21.5× as fast on this fixture.
Last-token peak traced allocations fell by 94.3%. The trace began
after building the prefix cache and excludes its retained storage.
The final cache held 2,688 FP64 elements across both layers.
All measured logits matched exactly.

```sh
PYTHONPATH=nil-sdk python -S scripts/benchmark_native_decoder_cache.py \
  --kernel /path/to/_nil_cpu_kernels.so --output /tmp/nil-decoder-cache.json
```

[Raw samples and source hashes](docs/benchmarks/2026-12-10-native-decoder-cache.json)

## Native decoder shared cache pages

On Apple M5, both revisions used the same explicit C matmul binary,
an FP64 two-layer grouped-query decoder, and two 40-token prompts.
Each of five fresh Python processes per revision warmed up twice,
then measured prefill and 12 one-token continuations. Separate
traces measured retaining 24 one-token branches from a shared
prompt. The trace began after allocating the prefix cache.

| Cache storage | Prefill, ms | Continuation token, ms | Retained traced bytes for branches | Peak traced bytes |
|---|---:|---:|---:|---:|
| Contiguous at `a4ffde6` | 35.085 | 2.153 | 1,705,264 | 2,109,432 |
| Shared 16-token pages | 35.135 | 1.002 | 246,064 | 718,404 |

On this fixture, paging cut continuation latency by 53.5% and
retained traced branch allocations by 85.6%. The measured
logits were byte-identical. This allocation measure excludes the
shared prompt and records traced Python allocations.

```sh
PYTHONPATH=nil-sdk python -S scripts/benchmark_native_paged_cache.py \
  --kernel /path/to/_nil_cpu_kernels.so --output /tmp/nil-paged-cache.json
```

Use the SDK from `a4ffde6` on `PYTHONPATH` for the baseline.
[Raw samples and source hashes](docs/benchmarks/2026-12-10-native-paged-cache.json)

## Native query-tiled training attention

On Apple M5, FP64 causal grouped attention used a batch of two,
four query heads, two key/value heads, 64 tokens and head width
four. The tiled version used eight query rows per tile. Both
versions used the same explicit C matmul binary. Each of five
fresh processes alternated execution order, discarded two warmups
and recorded five timed forward and seeded backward passes.
Three separate traces per process measured Python allocations
with the inputs already allocated.

| Attention path | Forward and backward, ms | Traced bytes retained after forward | Peak traced bytes |
|---|---:|---:|---:|
| Dense | 32.144 | 6,451,832 | 9,632,384 |
| Query tiles with recomputation | 64.006 | 180,176 | 628,364 |

Tiling reduced peak traced allocation by 93.5% on this fixture.
The forward and backward pass took about twice as long.
The largest absolute output or gradient difference was
7.50e-16. This measures the attention primitive with a supplied
gradient seed.

```sh
PYTHONPATH=nil-sdk python -S scripts/benchmark_native_tiled_attention.py \
  --kernel /path/to/_nil_cpu_kernels.so --output /tmp/nil-tiled-attention.json
```

[Raw samples and source hashes](docs/benchmarks/2026-12-10-native-tiled-attention.json)

## Native sequence trainer with tiled attention

On Apple M5, matched dense and tiled runs trained a single-layer
FP64 grouped-query decoder with Adam, two 40-token sequences per
batch and the same explicit C matmul kernel. The tiled trainer
used eight query rows per tile. Five fresh processes per mode
alternated order. Each ran two warmups, five timed training
updates and three separately traced updates.

| Attention policy | Median training update, ms | Peak traced bytes |
|---|---:|---:|
| Dense | 23.179 | 5,411,376 |
| Query tiles | 34.459 | 1,893,004 |

Tiling reduced peak traced allocation by 65.0% on this fixture.
Median update time increased by 48.7%. Loss traces were identical.
The largest final parameter difference was 7.71e-12 in a
near-zero key bias. The benchmark checks final parameters with
an absolute tolerance of 2e-11 and relative tolerance of 1e-11.
Same-mode checkpoint resumes are tested separately for byte equality.
[Fixture, raw samples and source hashes](docs/benchmarks/2026-12-10-native-tiled-trainer.json)

## Open benchmark gates

CNN/ResNet, representative Transformer and language-model convergence,
independently reproduced memory results, compiled modes, accelerator
utilization and older-PC acceptance are tracked in the
[engineering checklist](docs/project/TODO.md#nilstacc-engineering-program).
