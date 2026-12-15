# NIL/Stacc engineering log

## December 13, 2026 — Wave A search and release evidence hardening

- Preflight deterministic numeric grids against `max_trials` before allocating
  stepped values or Cartesian combinations. Preflight sklearn `ParameterGrid`
  cardinality before converting it to a list, including oversized length errors.
- The release evidence assembler now requires a valid SDK version, verified
  source parity, a SHA-256 wheel digest, and a host identity that matches every
  declared verified target. Undeclared, malformed, mismatched and duplicate
  target claims produce a failed index instead of being counted as accepted.
- Updated the release-evidence fixture to include the host identity emitted by
  the real matrix verifier. `git diff --check` passed. Focused tests and full
  phase acceptance have not been run, so these implementation items remain open.

## December 10, 2026 — Baseline and native correctness

- Audited NIL and STACC at `f02ba20` and `ac58188`. The NIL baseline passed
  1,303 tests with 64 skips. The scoped STACC run with MuJoCo and FastAPI
  installed passed 84 tests and failed five cases using Linux shared-memory
  fixture paths on macOS. C++ syntax and Rust unit/documentation checks
  passed. [Audit](FRAMEWORK_AUDIT.md)
- Repaired division VJPs at extreme magnitudes and finite means that
  previously overflowed. Added first-order VJP seeds and made native
  dtype/device metadata read-only. Decimal and randomized Torch
  comparisons cover the regressions.
- Reused the existing C extension on Apple Silicon and verified explicit
  dispatch, parity, invalid input checks and concurrent calls. Native
  gather, mask and attention primitives train a small dependency-free
  causal model.
- The macOS source suite passed 1,329 tests with 53 skips. The focused
  native suite passed 81 tests. CPU FP64 comparisons ran against
  PyTorch, TensorFlow, JAX and MLX with numerical validation.
  [Benchmark methodology and measurements](BENCHMARKS.md)
- Built the SDK from a clean source snapshot and verified the bundle manifest
  and byte-for-byte source parity. The wheel installed offline with no
  runtime dependencies. Outside the checkout, the installed native C kernel
  returned exact forward and backward results, and the installed example
  trained to a loss of 6.36e-8 on its synthetic data.
- Fixed the STACC channel fixture on `codex/stacc-portable-channel-tests`.
  The tests now use an isolated file on the current OS. All 43 focused
  channel, runtime and software-safety tests ran successfully on macOS
  with MuJoCo and FastAPI. The test change leaves runtime transport
  behavior intact. [STACC channel fixture](../stacc/stacc-sdk/tests/test_rt_channel.py)

### Storage design decision

The bounded FP64 prototype measured roughly 830 KiB for a Python-owned
array and 781 KiB for an extension-owned buffer at 100,000 values. The
same input materialized as a tuple took about 3,123 KiB in traced
allocation. Both typed representations incurred a roughly 4.2× penalty
in the Python-only sum. [Benchmark methodology and raw evidence](BENCHMARKS.md#fp64-storage-prototype)

- **Recommended option.** Use a private Python-owned typed array for CPU
  storage, and provide read-only buffer borrows to compiled kernels.
  This retains the compiler-free install path and provides a buffer
  boundary that C and C++ code can consume. Keep writable allocation private.
- **Alternative.** Use extension-owned CPU storage for direct allocation
  and a native lifetime boundary. This would need supported binary builds
  or an explicit build step. The representation prototype measures its
  incremental CPU memory benefit. GPU and device lifetimes require
  separate evidence.

The first integration should prototype FP64 without changing defaults.
Require overflow-safe stride and offset checks, shared versioning for
any aliased writes, and values retained for backward. Carry existing
constructor and serialization behavior through parity tests. Evaluate
kernel and reference runtime performance, whole-process RSS, interop
and failure handling before proposing a default change. Ownership,
public aliasing and dtype promotion await approval.

## December 10, 2026 — Contraction and pullback correctness

- The C matmul path raised an overflow from the constant operand's unused
  derivative at `1e308 @ 0` with an output seed of 2. Both Python and C now
  skip the frozen operand's pullback. On the scoped benchmark, C time declined
  from 0.510 to 0.437 ms and Python time from 5.669 to 3.875 ms.
- Native log, exp, sigmoid and tanh pullbacks preserve tiny derivatives
  when input or seed scaling made previous results vanish or overflow.
  Decimal reference tests include subnormal inputs and saturated activations.
- Added experimental `nil.native.einsum` with diagonals, ellipses, shared
  label broadcasting, multiple operands and seeded VJPs. Randomized Torch
  comparisons, finite differences, graph mutation and failure atomicity
  are covered. The contraction remains a bounded Python implementation.
  [Performance evidence](BENCHMARKS.md#frozen-operand-matmul-and-contraction)
- The macOS suite passed 1,353 tests with 53 skips. The final targeted
  native, workflow and help tests passed 122 tests, including two added
  after the full run had collected its tests.
- Reproduced the next cancellation defect at a correct-class margin of 40.
  BCE rounds its loss and gradient to zero. Categorical cross-entropy also
  rounds its loss and correct-class gradient to zero while retaining the
  wrong-class gradient. Preserve the tail of the loss and its seeded VJP in
  the next numerical cycle.

## December 10, 2026 — Stable logit losses

- Repaired binary and categorical loss cancellation without changing the
  reduction shape, constant-target contracts or dependencies. At a margin
  of 40, the corrected-class loss and gradient magnitude are about 4.25e-18.
- Fused the categorical loss and backward pass into a single graph node.
  The scoped native benchmark measured 4.376 ms versus 12.074 ms at
  `f083465`. Binary cross-entropy measured 5.864 ms versus 5.918 ms.
  [Benchmark evidence](BENCHMARKS.md#native-logit-losses)
- Decimal references verify 17 cases covering saturated logits, soft
  targets, rank-three batches, scalar and subnormal seeds, and stale
  parent mutation. A batch with one oversized logit gap now succeeds
  when its mean is finite.
- The macOS SDK suite passed 1,372 tests with 53 skips. A clean offline
  install verified the extreme losses and the causal attention example
  with no external numerical packages. Another 87 focused tests passed
  against the installed wheel using the comparison tools in the test
  environment.
- Evaluated the existing private VJP hook before exposing a custom-op
  API. A callback can mutate a saved leaf after the version preflight
  and still commit stale gradients. The public design needs immutable
  saved values, declared parents and a final version check after
  user callbacks.

## December 10, 2026 — Custom operators and gradient commits

- Added experimental `nil.native.custom_vjp` for first-order CPU FP64
  graphs. It passes immutable inputs, seeds and results to callbacks and
  validates contributions against declared input shapes. Added
  `Tensor.detach()` as an independent constant copy.
- Both private hook regressions now fail before gradient commit. A
  callback cannot route a contribution to an undeclared parent or use a
  stale saved leaf after assignment. The new API rejects nested backward
  and nonfinite incoming seeds and outputs. Gradient failure tests
  verify that valid accumulated gradients are preserved.
- An unconditional second graph scan added about 11% to the measured
  built-in backward time. Checking whether any assignment occurred
  reduced the final comparison to 0.665 versus 0.672 ms. A custom chain
  took 1.480 ms for backward, including callback validation.
  [Graph benchmark](BENCHMARKS.md#custom-vjp-and-graph-validation)
- Randomized finite differences validated a custom radial gate's
  input and center gradients. NIL's native Adam learned the center
  from an independent target, with no external numerical packages.
  In 90 steps, mean squared error fell from 0.20447 to 2.05e-5 and the
  learned center reached 0.6413 against the target 0.65.
- The SDK installed offline and the analytical callback example worked
  in isolated Python. All 35 custom VJP and loss-tail tests passed
  against the clean installed wheel. The full macOS SDK suite passed
  1,390 tests with 53 skips.

## December 10, 2026 — Native forward differentiation

- Added experimental `nil.native.jvp`. It follows the eager operation
  path once with exact-shape tangent inputs. Existing reverse gradients
  stay intact. Dense operators, sparse COO/CSR algebra, contractions,
  native losses and masked attention have forward rules. The explicit
  CPU C matmul kernel is available for both primal and tangent products.
- Added optional custom pushforward callbacks to `custom_vjp`.
  Unsupported rules, readout of active values, tensor mutation and
  nested differentiation raise during the forward pass.
- Verified forward derivatives using finite differences, reverse
  duality, exact sparse and C examples and PyTorch forward mode.
  The first-order API returns one output Tensor and one tangent Tensor.
- For the scoped 16-output case, C-backed forward mode measured
  0.606 ms against 6.354 ms for C-backed reverse sweeps and 0.042 ms
  for PyTorch forward mode. [Benchmark evidence](BENCHMARKS.md#native-forward-mode-directional-derivatives)
- Reproduced a residual standalone softmax precision issue in both
  differentiation modes. Logits of [-800, 0] with a direction or seed
  of [1e308, 0] return zero gradients where Decimal gives
  approximately ±3.668e-40. The limit is documented and tracked.
- An offline clean install ran both Python and explicit C directional
  derivatives with only NIL installed. All 29 forward-mode and custom
  derivative tests passed against the wheel. The full macOS suite
  passed 1,401 tests with 53 skips.

## December 10, 2026 — Stable softmax derivatives

- Fixed the softmax underflow reproduction in forward and reverse mode.
  A zero stored probability now contributes a representable derivative
  when weighted by a large direction. Masked elements contribute
  exactly zero throughout both derivative calculations.
- Validated the shared derivative with Decimal for opposing large
  directions, cancellation across tied logits, aggregated subnormals
  and masked non-last axes. A local high-precision calculation handles
  severe cancellation or a mixture of nearly maximal and subnormal
  directions. It runs with isolated rounding and trap settings.
- Reused contiguous ranges for last-axis softmax groups. On the
  normal-range 64×128 CPU case, masked VJP fell from 5.938 ms to
  3.126 ms and masked JVP from 7.693 ms to 4.950 ms.
  [Benchmark evidence](BENCHMARKS.md#softmax-derivative-stability-and-last-axis-execution)
- The related extreme log-softmax tail was independently reproduced.
  A dominant log probability rounds to zero at a margin of 40, and
  equal logits reject a representable zero VJP when both seed entries
  are 1.7e308. Shared log normalization and a scaled complementary
  VJP reproduced the expected values in a standalone probe. Integration
  and forward-mode verification remain open.
- The clean wheel preserved the original finite derivative in isolated
  Python. All 32 softmax, attention and forward-mode tests passed
  against that installed wheel. The full macOS SDK suite passed
  1,417 tests with 53 skips.

## December 10, 2026 — Stable log-softmax normalization

- Unified categorical cross-entropy and log-softmax normalization.
  In the original margin-40 case, the largest log probability is now
  about -4.248e-18. The margin-800 seeded derivatives recover the
  approximately 3.668e-40 terms, and the equal-logit VJP returns zeros
  for two equal 1.7e308 seed entries.
- Added range-aware seed scaling, direct complementary derivatives and
  an isolated Decimal fallback for severe cancellation. Log-softmax
  keeps shifted row state for differentiation and computes its
  probabilities when used. The pure forward path retains no derivative
  state. Last-axis reads and writes use contiguous slices.
- The Decimal regression suite covers arbitrary axis groups, exact and
  subnormal results and atomic failure. A separate 480-direction
  stress run stayed within the stated tolerance on the verified cases.
- On the matched 64×128 workload, the VJP ran in 3.501 ms against
  3.121 ms before, and the JVP ran in 5.194 ms against 4.899 ms.
  [Timing and correctness evidence](BENCHMARKS.md#log-softmax-derivative-stability)
- An offline wheel install verified the three original failures in
  isolated Python. All 64 focused installed tests passed, and the
  full macOS SDK suite passed 1,432 tests with 53 skips.
- A Jacobian preflight matched forward columns and reverse rows for a
  broadcast model with 2×4 and 2×2 input blocks, preserving both
  original leaf gradients. Public Jacobian assembly remains open.

## December 10, 2026 — Functional VJPs and Jacobians

- Added experimental `nil.native.vjp` and `nil.native.jacobian`.
  The reverse path reuses the existing graph traversal and never
  commits into caller gradients. Captured tensors participate as
  fixed values, and a weak activity set tracks only the explicit
  inputs and their descendants within each transform.
- Added reverse row sweeps, forward basis columns, natural-rank or
  flattened blocks, deterministic primal validation and a
  100,000-element combined output budget.
- Verified forward and reverse Jacobian blocks against PyTorch and
  standalone VJPs. Additional tests cover capture pruning, actual C
  kernels, sparse values, duplicate positional tensors, custom VJP
  compatibility, failure boundaries and graph collection.
- On the CPU benchmarks, forward mode reduced NIL's wide workload
  from 2.940 to 0.984 ms. Reverse mode reduced the tall workload
  from 4.612 to 0.448 ms. PyTorch had lower latency in both cases.
  [Benchmark evidence](BENCHMARKS.md#functional-jacobians)
- The macOS source suite passed 1,445 tests with 53 skips. The clean
  offline wheel verified both transforms in isolated Python and
  passed another 42 focused tests.

## December 10, 2026 — Explicit native graph release

- Added root-local `release_graph()` and opt-in
  `backward(retain_graph=False)`. Results keep their values. A
  successful backward releases its root only after gradient commit,
  and a failed backward can retry. Leaves and default retention
  keep their previous behavior.
- Tested shared intermediates, reinsertion with `detach()`,
  released-tensor rejection by optimizers and graph collection.
  Another 60 randomized shared-branch graphs matched analytic gradients
  and rejected dependent backward after their shared intermediate was released.
  A 512-operation chain released from 1,028,128 to 896 bytes in
  median traced allocations while its output remained live.
  [Memory benchmark](BENCHMARKS.md#explicit-graph-release)
- The full macOS suite passed 1,452 tests with 53 skips. A clean
  offline wheel ran the shared-branch example in isolated Python
  and passed 49 focused tests.
- Reproduced variance overflow when composing layer normalization
  for the input [1e308, -1e308]. A scale-aware forward probe returned
  the expected [1, -1]. The scaled formulas also matched PyTorch
  values and JVPs to 1e-12 for two normalized trailing axes.
  Native normalization and its derivative rules remain open in Phase 3.

## December 10, 2026 — Native layer normalization

- Added functional `layer_norm` and trainable `LayerNorm` for CPU
  FP64. The primitive uses scaled population variance over trailing
  axes and a shared JVP/VJP. Exact centering and local high precision
  handle cancellation, including a representable radial derivative
  at a variance near 1e300.
- Integrated affine and non-affine layers with Sequential and native
  JSON model state. Verified exact resumed Adam updates and rejection
  of an incompatible epsilon, shape or affine configuration.
- The documented PyTorch affine weight migration matched native
  inference. Adding LayerNorm after the toy attention residual reduced
  synthetic training loss from 1.41258 to 0.000335 in 40 native steps.
  A separate 100-row extreme-direction stress run matched Decimal
  or rejected out-of-range derivatives.
- On the 64×128 CPU fixture, fused normalization took 4.370 ms against
  20.732 ms for the equivalent composition. Peak traced Python
  allocations fell from 3,313,524 to 1,205,412 bytes. PyTorch ran in
  0.143 ms. [Benchmark evidence](BENCHMARKS.md#native-layer-normalization)
- The macOS source suite passed 1,464 tests with 53 skips. A clean
  offline install passed 36 focused tests and exercised extreme
  normalization and checkpoint loading in isolated Python.

## December 10, 2026 — Native causal decoder and parameter ownership

- Added explicit named parameter and child registration through
  `nil.native.Module`. Traversal preserves first registration order
  and deduplicates shared leaves and modules. Linear and LayerNorm
  retain their established parameter order and JSON schemas.
  A Sequential checkpoint from `fc987b1` resumed with identical
  model parameters and Adam state after another update.
- Added a stacked decoder with masked attention, pre-normalized
  residual blocks, tied output option, explicit C matmul, and guarded
  parameter and axis budgets. Verified tied and untied logits and
  gradients against a PyTorch FP64 composition.
- Added exact Adam and SGD sequence checkpoint continuation.
  A fresh-process 5+7 split produced the exact bytes of 12
  uninterrupted deterministic steps. The 40-step CLI reached
  0.001186 training loss and 100% training-batch accuracy.
- C matmul reduced the scoped decoder training step from 50.121 to
  27.329 ms with equivalent loss traces.
  [Benchmark evidence](BENCHMARKS.md#native-causal-decoder-training)
- Another 20 randomized configurations preserved exact causal
  prefixes. A grouped-query reshape/broadcast preflight matched the
  expanded-head PyTorch values and VJPs. The public grouped-query
  operator remains open.
- A clean offline install exercised training and checkpoint load
  in isolated Python and passed 26 focused tests. The full macOS SDK
  suite passed 1,473 tests with 53 skips.

## December 10, 2026 — Native grouped-query attention

- Added grouped-query attention through broadcast matmul, with causal
  and noncausal PyTorch value, VJP and JVP comparisons.
- Reduced key/value projection width in grouped CausalLM blocks.
  Verified exact Adam continuation from a version 2 grouped checkpoint.
  A version 1 checkpoint from `8c5757a` produced byte-identical
  parameters and optimizer state after resuming on the new code.
- One key/value head reduced parameters from 10,384 to 8,584 and
  median step time from 27.089 ms to 23.737 ms on the Apple M5
  synthetic decoder fixture.
  [Benchmark evidence](BENCHMARKS.md#native-grouped-query-decoder-training)
- The full macOS SDK suite passed 1,479 tests with 53 skips.
  A clean offline install trained and restored a grouped decoder
  in isolated Python and passed 32 focused tests.

## December 10, 2026 — Native 2D convolution

- Added differentiable CHW/NCHW convolution with ordinary, grouped and
  depthwise filters. The shared native matmul path supports explicit
  C dispatch in forward and backward. PyTorch comparisons verify
  values and first-order JVPs and VJPs under stride, padding and dilation.
- Added parameter ownership and versioned Conv2d checkpoints, with exact
  Sequential continuation for Adam and SGD. Verified stale graph rejection
  and incompatible configuration checks.
- Trained a two-layer native CNN with no numerical dependencies. It reached
  22/24 held-out synthetic predictions. The Apple M5 median step fell
  from 12.237 ms in Python to 8.760 ms with C matmul. The matched
  PyTorch result was 0.086 ms. Tiled lowering and optimized convolution
  remain open. [Benchmark evidence](BENCHMARKS.md#native-synthetic-cnn-training)
- The full macOS SDK suite passed 1,487 tests with 53 skips. The
  clean offline wheel passed 40 focused tests and reproduced the
  CNN's held-out result in isolated Python.

## December 10, 2026 — Bounded native convolution workspace

- Replaced full convolution patch allocation with tiles. Backward
  recomputes patch indices and values, so the saved graph does not
  retain the full patch matrix. Both tensor matmul and convolution
  continue to use the same Python and explicit C matrix multiplication.
- Verified group, stride and dilation parity across tile boundaries,
  first-order JVPs and VJPs, compensation across cancelling tile
  partials, and atomic gradient accumulation when a later tile fails.
  An additional seeded run matched PyTorch in 50 randomized
  forward and backward configurations using both CPU paths.
  An Adam checkpoint from `94b569f` resumed to a byte-identical result
  across five further updates on the small compatibility fixture.
- On Apple M5 the matched peak traced allocation fell from 16,036,344
  to 3,028,512 bytes. Forward plus backward fell from 49.371 to
  21.829 ms. The formerly rejected large fixture matched PyTorch
  values and seeded gradients exactly.
  [Benchmark evidence](BENCHMARKS.md#native-convolution-workspace-tiling)
- The full macOS SDK suite passed 1,491 tests with 53 skips.
  The clean offline wheel passed 44 focused tests and exercised
  isolated forward and backward beyond the old patch cap.

## December 10, 2026 — Native GRU and LSTM

- Added gated recurrent steps and batch-first scans using native
  projections, stable activations and explicit state. The input
  projection batches all timesteps into one matrix product.
- Verified PyTorch parity for hidden sequences, final states and
  first-order JVPs and VJPs. Chunk handoff preserves full-sequence
  gradients. Independent complementary GRU gates preserve small
  update tails. Versioned cell checkpoints resume native Adam and SGD
  exactly.
- Trained both cells without numerical dependencies on a synthetic
  delayed-bit task. Each classified 32/32 held-out sequences.
  Explicit C matmul reduced step time to 18.338 ms for GRU and
  20.711 ms for LSTM. PyTorch measured 0.328 and 0.317 ms,
  respectively. [Benchmark evidence](BENCHMARKS.md#native-recurrent-sequence-training)
- The full macOS SDK suite passed 1,502 tests with 53 skips.
  The clean offline wheel passed 55 focused tests and reproduced
  both classifiers' held-out results in isolated Python.

## December 10, 2026 — Indexed reverse-mode accumulation

- Added built-in indexed pullbacks for slices and permutations.
  Overlapping branches merge into one destination buffer, and
  the reverse sweep releases consumed intermediate cotangents.
  Contiguous indexing uses a range instead of materializing an
  index list. Public gradients retain their dense shapes.
- Verified overlapping slices, repeated backward, functional VJP
  and Jacobian. GRU and LSTM checkpoints from `e0f492c` produced
  byte-identical model and Adam state after five further updates.
- On the 144-step GRU, backward measured 19.452 ms against
  77.155 ms at the prior revision. Peak traced allocations during
  backward fell from 6,902,576 to 1,533,632 bytes. The 12-step and
  144-step fixtures had identical output and gradient digests.
  [Benchmark evidence](BENCHMARKS.md#native-indexed-scan-backward)
- The full macOS SDK suite passed 1,503 tests with 53 skips.
  The offline wheel passed 99 focused tests and reproduced both
  recurrent classifiers' held-out results.

## December 10, 2026 — Tiled native FP64 CPU matmul

- Added 4×8 accumulator tiles to the ABI 1 C matrix product and
  kept the original reduction order for tiled and remainder outputs.
  Operand packing now snapshots sequence references before numeric
  conversion, with direct extraction for ordinary Python floats.
- Verified exact serial FP64 agreement at tile boundaries and
  under mixed magnitudes. Both compiled revisions produced
  byte-identical outputs and tensor VJPs on the measured fixtures.
- On Apple M5, a direct 256×256 matrix product fell from 2.584 ms
  to 1.491 ms. The tensor forward and backward fixture fell from
  2.421 ms to 2.365 ms. Profiling placed recursive `unpack` ahead of
  the compiled operation in cumulative time.
  [Benchmark evidence](BENCHMARKS.md#native-fp64-cpu-matmul-tiling)
- The full macOS SDK suite passed 1,509 tests with 53 skips.
  The clean offline wheel passed 118 focused tests, including
  local compilation and byte-exact FP64 kernel checks.

## December 10, 2026 — Single-pass native flat validation

- Flat built-in integer and float arrays now use one validation
  and copy pass. Native tensor output and staged gradients benefit
  from the same path. Invalid accumulated gradients still abort
  before any leaf is updated.
- Compared 2,500 seeded mixed and nested inputs against the
  previous revision. Shapes, values and errors matched. Regression
  tests cover signed zero, subnormals, copy isolation and successful
  backward retry after overflow.
- With the same Apple M5 C matmul binary, median tensor forward and
  backward time fell 35.9%. Median CNN, GRU and causal decoder
  step times fell 9.5%, 16.5% and 25.6%, respectively. Recorded
  gradients, loss traces and predictions matched exactly.
  [Benchmark evidence](BENCHMARKS.md#native-fp64-flat-numeric-validation)
- The full macOS SDK suite passed 1,511 tests with 53 skips.
  The offline wheel passed 156 focused tests and reproduced
  both recurrent classifiers' held-out results.

## December 10, 2026 — Exclusive native checkpoint publication

- Model, tensor and sparse JSON saves now stage and sync the complete
  payload before publishing a new destination. Verified historical
  byte compatibility for a trained decoder with Adam, an FP64 tensor
  and a CSR matrix.
- Tested abrupt process exit before publication, retry, file and
  directory sync failures, and an existing dangling symlink.
  Twelve independent writers produced one complete artifact with
  no staging directories left behind.
- Verified the POSIX path on macOS. The Windows rename path and
  filesystem-specific power-loss behavior remain open.
- The full macOS suite passed 1,518 tests with 53 skips, and
  the offline wheel passed 177 focused tests. The matched decoder
  save took 10.190 ms with staging and 9.867 ms before it.
  [Benchmark evidence](BENCHMARKS.md#native-checkpoint-publication-latency)

## December 10, 2026 — Native minibatch and scheduler continuation

- Added `nil.native.SequenceTrainer` for deterministic shuffled
  CausalLM minibatches with Adam or SGD and step decay. Its
  checkpoint verifies the supplied rows and explicit kernel and
  reconstructs the next minibatch from completed updates. A failed
  optimizer update can retry the same batch at the same rate.
- Verified exact losses, model state and optimizer state against a
  manual loop. A fresh-process 5+7 resume produced the exact
  checkpoint bytes of 12 uninterrupted updates. The legacy model
  checkpoint from `b30268f` also resumed byte for byte.
- On Apple M5, the trainer and manual loop measured 2.485 and
  2.479 ms per update. The full macOS suite passed 1,523 tests
  with 53 skips. The offline wheel passed 182 focused tests
  and reproduced isolated process restart.
  [Benchmark evidence](BENCHMARKS.md#native-sequence-trainer-update-latency)

## December 10, 2026 — Mixed-length native decoder minibatches

- Paired token and target rows may have different lengths across
  examples. Training pads on the right, selects real-token logits
  and averages over real targets. Verification covered each
  parameter gradient against an unpadded reference. Twenty seeded
  cases exercised both Python and explicit C matmul.
- A fresh-process mixed-length 5+7 update run matched the
  uninterrupted checkpoint byte for byte. A rectangular
  checkpoint from `73c48c4` also resumed byte for byte.
- The Apple M5 padded fixture took 7.215 ms per update versus
  6.493 ms for separate unpadded sequences. Length-based batching
  remains open. The full macOS suite passed 1,525 tests with 53
  skips. The offline wheel passed 184 focused tests and reproduced
  both rectangular and mixed-length resumes in isolated Python.
  [Benchmark evidence](BENCHMARKS.md#mixed-length-native-sequence-training)

## December 10, 2026 — Deterministic length-bucketed decoder training

- Added opt-in length bucketing to the native sequence trainer.
  The shuffled sequence order is sorted stably by length, then
  full batches are shuffled. The short remainder stays last.
  Budget checks use each bucket's padded dimensions.
- Across 300 randomized epochs, bucketing visited every example
  exactly once and used no more padded slots than global shuffle
  on those fixtures. Unit tests cover a dataset whose longest row
  fits only in the short bucket.
- Verified bit-for-bit fresh-process continuation of both legacy
  shuffled checkpoints and new length-bucketed checkpoints.
- On the Apple M5 fixture, bucketing reduced token slots from
  196 to 140 and median epoch time from 65.180 to 46.783 ms.
  The full macOS suite passed 1,527 tests with 53 skips.
  The offline wheel passed 186 focused tests and reproduced
  all three sequence checkpoint examples in isolated Python.
  [Benchmark evidence](BENCHMARKS.md#native-decoder-length-bucketing)

## December 10, 2026 — Native cached decoder inference

- Added causal chunk decoding with absolute positions and reusable
  grouped key/value snapshots. Prefix branches remain independent.
  Reusing a cache with another model, changed parameters, a different
  batch size or a different kernel raises an error.
- Tested dense parity for tied and untied models with one, two and
  four key/value heads, including multi-token chunks and 30 seeded
  randomized chunk schedules. A three-stream, 100-token case
  succeeded in chunks despite exceeding its dense score budget.
- The full macOS suite passed 1,533 tests with 53 skips. The
  offline SDK passed 192 focused tests and verified cached logits
  against dense inference in isolated Python.
- With the same C matmul path on Apple M5, cached continuation
  took 2.180 ms per token against 46.922 ms for dense prefix
  recomputation. All matched logits were exact.
  [Benchmark evidence](BENCHMARKS.md#native-decoder-keyvalue-cache)

## December 10, 2026 — Shared key/value cache pages

- Completed cache pages are immutable and shared across continuation
  branches. Appending copies at most one incomplete prefix page.
  Continuation scores transposed keys by page and packs one value
  matrix per key/value stream.
- On Apple M5, continuation fell from 2.153 to 1.002 ms per token.
  Retaining 24 branches used 246,064 traced bytes compared with
  1,705,264 bytes previously. This trace excludes the prompt cache.
  Output digests matched exactly.
  [Benchmark evidence](BENCHMARKS.md#native-decoder-shared-cache-pages)
- The full macOS SDK suite passed 1,534 tests with 53 skips.
  The offline SDK passed 193 focused tests and verified cached
  logits against dense inference.

## December 10, 2026 — Recomputed training attention

- Added opt-in query tiling to native grouped attention and
  `CausalLM`. The operation keeps its operands and replays each
  tile during backward using native matmul and softmax.
- Verified causal and noncausal JVPs and VJPs with grouped heads,
  broadcast inputs, aliased operands and explicit C dispatch.
  A separate extreme-value probe preserved a representable
  softmax tail gradient and exercised the forward work limit.
- Trained a three-stream decoder batch above the dense score
  limit. The full macOS SDK suite passed 1,539 tests with 53
  skips. The offline bundle passed 198 focused tests and ran
  a tiled update in isolated Python.
- Peak traced allocation fell from 9,632,384 to 628,364 bytes
  on the matched Apple M5 attention fixture. Forward and backward
  took 64.006 ms with tiling and 32.144 ms in the dense path.
  [Benchmark evidence](BENCHMARKS.md#native-query-tiled-training-attention)

## December 10, 2026 — Tiled attention in the native sequence trainer

- Added opt-in `attention_tile_rows` to `SequenceTrainer`. Batch
  preflight uses the selected attention mode and the padded shape
  of each length group. A tiled three-stream batch trained and
  resumed above the dense score limit.
- Version 3 checkpoints preserve tile size and batching mode with
  the existing dataset, optimizer, cursor, rate and kernel checks.
  Fresh-process restarts matched uninterrupted checkpoint bytes
  for both earlier dense formats and for the tiled format.
- On Apple M5, the full tiled training update used 1,893,004 peak
  traced bytes versus 5,411,376 for dense and took 34.459 ms
  versus 23.179 ms. The matched loss traces were identical.
  The full macOS suite passed 1,542 tests with 53 skips. The
  offline wheel passed 201 focused tests and reproduced all
  four training restart examples in isolated Python.
  [Benchmark evidence](BENCHMARKS.md#native-sequence-trainer-with-tiled-attention)

## December 11, 2026 — SDK contract audit, callback/cancellation validation and extensions

- Audited public model, data, result, config, error, callback, cancellation,
  capability, serving and extension contracts against [SDK contracts](docs/SDK_CONTRACTS.md).
- Fixed `nil.contracts.result_info` so native outcomes for `Conv2d`, `GRUCell`,
  `LSTMCell` and custom `nil.native.Module` subclasses are accepted alongside
  `nil.native` wrappers, and validated native `history`/`steps` payloads.
- Added explicit `TypeError` guidance in `nil.predict` and `nil.evaluate` for
  `CentralizedResult` and native models/results, `batch_size` validation in
  `nil.evaluate`, upfront model checks in `nil.native.fit` and `nil.native.save`,
  and upfront model/port/token/body-size validation in `nil.serving.create_server`.
- Hardened `TrainingConfig` (`seed`, `shuffle`, `device`, `name`, boolean
  `clip_grad_norm`), `Trainer` (`optimizer`, `scheduler`, `callbacks`, and
  preserving `resume` as `result.checkpoint` on mid-epoch cancellation),
  `nil.rl.train` (`callback` tuple/type validation), and upfront `cancel_event`
  validation in `nil.rl.offline_fit` and `nil.rl.centralized_fit`, plus
  `OfflineResult.save`.
- Added passive `PIL` and `sb3_contrib` discovery to `nil.runtime.capabilities()`,
  resolved and validated `help_path` in `nil.register_model`, added Python 3.10+
  type hints across public contract/catalog/training/inference/evaluation/
  persistence/serving/coverage/runtime modules, and documented intentional
  family differences in [SDK contracts](docs/SDK_CONTRACTS.md) and offline help.
- Completed remaining software-verifiable Wave A deliverables across Areas 6,
  11, 12, 26, 28, 30, 31 and 32:
  - Hardened `nil.data.open` (symlinks, `max_bytes`), `JsonlStream` (corrupt JSON,
    non-finite constants, symlinks, state validation), and added
    `BufferedShuffleStream` (`nil.data.jsonl_stream(..., shuffle_buffer=..., seed=...)`)
    with bounded memory and exact mid-stream `Trainer` checkpoint resume.
  - Added `nil.selection.pareto_front`, `nil.selection.multi_objective`, and
    optional `pruner="median"` in `nil.selection.bayesian` (pruner requires
    `optuna`), plus type hints across `validation.py`, `selection.py`, and
    `training/search.py`.
  - Added `nil.inspection.subgroup_report`, `drift_report`, and
    `multi_seed_report` with non-causal/non-label-shift disclaimers, plus
    reference/weighting/threshold/degenerate evaluation tests.
  - Staged `nil.optimization.quantization.export_onnx` atomically with upfront
    `TrainingResult` unwrapping, `opset_version >= 9`, symlink rejection and
    schema-rejection verification across artifact formats.
  - Added `Run.capture_environment()`, `nil.lifecycle.compare_runs()`,
    `reconcile_runs()`, and `Registry.prune()`.
  - Updated [module reference](docs/MODULE_REFERENCE.md), added passive
    [validation dashboard](scripts/validation_dashboard.py), and verified offline
    wheel build, source parity, install, upgrade and uninstall via
    `scripts/verify_core_install.py`.

## December 11, 2026 — Residual Wave A software closure and evidence gates

- Fixed `nil.lifecycle.reconcile_runs`: a run whose execution job reports
  `completed` now reconciles to `status="completed"` without an error record.
  Only failed/timed-out/interrupted/resource-limited jobs become `failed`;
  cancelled jobs remain `cancelled`. Added a completed-job regression case.
- Extended `nil.selection.distributed_search` with `method="grid"` and
  multi-metric scoring on the shared SQLite ledger. Trials persist score maps,
  `search.pareto()` returns the non-dominated front, `search.best()` remains
  single-metric, and `search.fit_count` reports reserved fold fits for every
  persisted attempt. Existing random-search databases keep their on-disk
  definition; the `scores` column is added additively.
- Added concurrent-worker tests for deterministic grid restart, failed-trial
  budget consumption, exact reserved fit accounting and fold-local pipeline
  preprocessing under real worker processes.
- Added `scripts/release_matrix.py`, `scripts/assemble_release_evidence.py` and
  `.github/workflows/sdk-release.yml`: the release matrix records only the
  OS/Python target that ran, hashes the wheel/previous wheel, and the assembler
  refuses to mark missing or mixed-version targets as passed.
- Added `scripts/check_performance_regressions.py`, a report-based gate with
  direction-aware tolerances, default metadata ignores and explicit missing
  metric failures. Added [release evidence and rollback](docs/RELEASING.md) and
  [performance regression evidence](docs/BENCHMARK_REGRESSION.md).
- Verification: distributed-search, Wave A contract and release-tooling tests
  passed; the release matrix verifier built the 0.2.1 wheel, checked source
  parity, installed it offline, exercised uninstall and wrote passed evidence
  for macOS/Python 3.12. Other OS/Python targets, hardware classes and
  package-index publication remain externally unverified.

## December 13, 2026 — Release/search regression checks and host acceptance

- Added regressions proving oversized stepped and categorical grids are rejected
  before candidate materialization, and release evidence rejects malformed
  versions/hashes, unverified source parity and declared/host target mismatches.
- Fixed SQLite WAL initialization retry on supported Python builds without
  `sqlite_errorcode`; lock/busy errors now use a bounded message-based fallback.
  This resolved concurrent worker startup failures under Python 3.10.
- Focused selection/release/distributed-search suite: **26 passed**. Full suite
  using the documented root invocation: **1,362 passed, 125 skipped**.
- Built wheels from both project roots. A clean Python 3.10 environment installed
  the root wheel without dependencies; isolated import and CLI help succeeded.
  The two build roots still emit different metadata: the README descriptions and
  license representation differ, and only the repository-root wheel contains a
  license file. Keep the repository root as the release build path until this is
  deliberately unified or the nested path is documented as a separate build.
- `scripts/release_matrix.py` could not complete on this host: its internal
  temporary-venv `ensurepip` call failed before wheel installation. The direct
  clean-venv installation succeeded. Cross-OS/Python matrix runs, hardware
  acceptance and publication remain open.
