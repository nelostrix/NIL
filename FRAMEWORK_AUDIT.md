# NIL and STACC framework audit

Baseline captured December 10, 2026 at NIL `f02ba20` and sibling STACC
`ac58188`. NIL's active checkout includes the experimental SSH worker. The
offload and external DDP code in PR #29 is a separate candidate and does
not count as baseline support. This audit covers the two checked-out
repositories and the NIL-facing Studio boundary.

## Scope and evidence

- Inventoried all 584 tracked NIL paths and 236 tracked STACC paths. Traced
  each subsystem below through its public entry points, implementation,
  build metadata, tests and documentation. Agent skill IR, STACC RSS/RIR and
  NIL numerical execution have separate roles.
- **NIL baseline:** 1,303 passed and 64 skipped on Apple M5 arm64, macOS
  27.2.0 kernel, CPython 3.12.16, NumPy 2.5.5, Torch 2.15.0, scikit-learn
  1.9.1 and ONNX Runtime 1.32.0. The skips include unavailable optional
  dependencies, CUDA, Linux and Windows kernel tests. The Linux C
  extension path was also skipped by the baseline on this Mac.
- **STACC baseline:** selected core, RIR, RSS/codegen, shared-channel and
  runtime-safety tests from a clean archive returned 81 passed, five
  failed and three skipped. Two failures required missing MuJoCo.
  Three used a Linux `/dev/shm` fixture on macOS. The C++17 controller
  example passed a compiler syntax check. The Rust runtime passed two
  unit tests and one documentation test. No robot was actuated.
- Source review identifies an implemented code path. Tests and measured
  runs establish verification only for their exercised configurations.
  Historical claims and alpha workflow rows retain their stated limits.

## Numerical core

| Finding and code | Baseline classification and evidence | Severity and impact | Resolution, dependency and complexity |
|---|---|---|---|
| Dense storage and metadata in [`_native_tensor.py`](nil-sdk/nil/_native_tensor.py), `Tensor`, `checked_shape`, `strides` | **Partially implemented.** Owned tuples hold nonempty rank 0–8 FP64 CPU values with row-major strides and a 100,000-element cap. Legacy scalar/row construction is tested. Metadata could be reassigned so a CPU tensor reads as CUDA, as confirmed in a reproduction. | High. Device labels can mislead callers and profilers. Python objects and eager tuple rebuilding limit capacity. | Enforce the existing CPU/FP64 metadata contract first. Evaluate typed-buffer ownership before changing layout. Low for the metadata fix, high for a storage migration. |
| Indexing and shape operations in [`_native_tensor.py`](nil-sdk/nil/_native_tensor.py), `__getitem__`, `reshape`, `permute`, `broadcast_shape` | **Partially implemented.** Integer/slice/ellipsis, negative axes and trailing broadcasting have deterministic tests. Slices and permutations create owned contiguous outputs. Zero-copy views, noncontiguous storage, empty axes and advanced indexing are missing. | High for memory-heavy and attention workloads. | Specify bounds, lifetime, alias/version sharing and copy rules before introducing strided views. Depends on explicit storage ownership. High. |
| Dense ops and reductions in [`_native_tensor.py`](nil-sdk/nil/_native_tensor.py), `_binary`, `matmul`, `mean`, `log_softmax` | **Partially implemented.** Batched/vector matmul, elementwise math and axis reductions have finite-difference and Torch parity in `test_native_nd.py`. `mean([1e308, 1e308])` fails at baseline despite a representable result. General contraction/einsum is missing. | High. Valid FP64 calculations can fail. | Use a stable mean and test axis/shape behavior. Add contractions after public shape and storage rules are stable. Low for reduction, high for general contraction. |
| Numerical types in [`_native_tensor.py`](nil-sdk/nil/_native_tensor.py), `Tensor.__init__`, `unpack` | **Missing beyond FP64.** Built-in ints are converted to FP64 and bool/complex inputs are refused. No native FP32, FP16, BF16, INT8/16/32/64, boolean or complex storage or promotion. Torch adapter dtypes belong to Torch. | High. Precision, memory and accelerator coverage are constrained. | Approve dtype, promotion and accumulation rules with typed storage. FP32 first after FP64 reference coverage. High. |
| Sparse algebra in [`_native_sparse.py`](nil-sdk/nil/_native_sparse.py), `SparseCOO`, `SparseCSR` | **Fully implemented and verified for the declared subset.** Tests cover duplicate coalescing, empty sparse matrices, sparse–dense multiplication, gradients, bounds and serialization. Sparse–sparse, broader formats and sparse optimizers are missing. | Medium. Dense allocation is bounded and explicit. | Reuse COO/CSR and add operators only with use-case-specific gradient and densification budgets. Medium–high. |
| Reverse-mode engine in [`_native_tensor.py`](nil-sdk/nil/_native_tensor.py), `Tensor.backward`, `_op_flat`, `assign` | **Partially implemented.** Dynamic first-order reverse-mode and leaf accumulation work. The graph checks leaf mutation and stages all leaf updates. At baseline division backward raises for `1e-200 / 1e-200` with constant denominator, and reports 0 for the representable denominator gradient of `1e308 * (1 / b)` at `b=1e155`. | Critical. The second defect can silently produce an incorrect update. | Replace the quotient VJP and test dynamic range and no partial gradients on failure. Low. |
| Autodiff extension and lifecycle in [`_native_tensor.py`](nil-sdk/nil/_native_tensor.py), `_op`, `backward` | **Partially implemented.** Scalar-seeded VJPs live in private closures. Saved values and parents stay reachable while the result is retained. No public custom-gradient protocol, explicit vector seed at baseline, JVP, higher-order graph, Jacobian/Hessian or graph release API. | High for research. Retained graphs can hold storage and live leaf references. | Add an opt-in seed compatible with existing backward, then design a public custom-op protocol and saved-state lifecycle. Higher derivatives require graph-producing derivative rules. Low for seed, high for lifecycle and higher order. |
| Native layers and optimizers in [`native.py`](nil-sdk/nil/native.py), `Linear`, `Sequential`, `SGD`, `Adam`, `fit` | **Fully implemented and verified for the scoped CPU subset.** Tanh/ReLU/Linear, shape-matched losses and transactional optimizer steps have numerical parity, learning and resume tests. No native convolution, embeddings, attention, normalization, recurrent cells or general module registration. | High. Modern models cannot train entirely on the native engine. | Build reusable module/parameter ownership and primitives before native CNN or Transformer layers. Depends on storage and autograd contracts. High. |
| Architecture ecosystem in [`nn/__init__.py`](nil-sdk/nil/nn/__init__.py), [`graphs.py`](nil-sdk/nil/graphs.py), [`generative/__init__.py`](nil-sdk/nil/generative/__init__.py), [`rl/_control.py`](nil-sdk/nil/rl/_control.py) | **External-framework dependent.** `nil.nn` exposes Torch modules, examples cover CNN/GRU/LSTM/Transformer, graph and some RL workflows. Hugging Face/PEFT and SB3 adapters execute external engines. No dedicated native diffusion, VAE, GAN, GQA, SSM/liquid or MoE stack. | High if independent modern model training is the goal. | Keep working adapters. Verify a native dense classifier and then a small native sequence model end to end. Depends on native primitives and stable checkpoints. High. |

## Runtime and product surfaces

| Subsystem and code | Baseline classification and evidence | Severity and impact | Resolution, dependency and complexity |
|---|---|---|---|
| CPU and C++ interoperability in [`_native_cpu.py`](nil-sdk/nil/_native_cpu.py), [`_kernels/cpu.c`](nil-sdk/nil/_kernels/cpu.c) | **Partially implemented.** Pure Python CPU works on the ARM host. One optional CPython C extension implements float64 GEMM/VJP, releases the GIL and converts Python sequences. Build is gated to Linux at baseline. No general C++ tensor ABI. | High performance/portability constraint. Crossing the boundary copies inputs and outputs. | Exercise the existing C kernel on Apple Silicon before any new dispatch layer. Maintain explicit backend selection and keep the C++ robotics ABI distinct. Medium. |
| GPU hardware in [`runtime.py`](nil-sdk/nil/runtime.py), `device`, [`scripts/accept_gpu.py`](scripts/accept_gpu.py) | **Missing natively; external-framework dependent in Torch workflows.** `device("auto")` explicitly selects by backend availability, explicit unavailable CUDA/MPS fails; shipped GPU acceptance is for actual CUDA Torch tests. There is no owned CUDA, Metal, ROCm, transfer/synchronization API or allocator. `xcrun --find metal` failed on this host. | High. Selecting Torch/MPS or CUDA provides no evidence of owned GPU kernels. | Approve a native device/storage interface before accelerator implementation. Require explicit refusal for unsupported operations and validate a real Apple Metal and NVIDIA target. High and hardware-dependent. |
| Compiler in [`training/_compile.py`](nil-sdk/nil/training/_compile.py), [`compilation/pipeline.py`](nil-sdk/nil/compilation/pipeline.py) | **External-framework dependent** for tensor compilation. Inductor/AOT-eager delegate to Torch. Skill `IntermediateRepresentation` and graph scheduling are for tools. Treating those also as a tensor IR would be **redundant** and semantically incorrect. NIL has no tensor IR, pass pipeline, specialization, tuning or AOT ABI. | High at scale. Tool fusion does not optimize device kernels. | First specify replayable eager op semantics and a small capture IR. Compare a minimal native lowering path against MLIR/LLVM using executable prototypes before choosing a toolchain. High and approval-gated. |
| Memory in [`_native_tensor.py`](nil-sdk/nil/_native_tensor.py), [`optimization/_checkpointing.py`](nil-sdk/nil/optimization/_checkpointing.py), [`optimization/profiling.py`](nil-sdk/nil/optimization/profiling.py) | **Partially implemented.** Native storage is Python-owned with bounds. Torch can recompute Sequential activations, accumulate gradients and use scoped AMP/INT8. CPU inference profiling exists. Disk activation offload is preview PR #29. No native allocators, reuse, lifetime plan, device pools, fragmentation or transfer profiling. | High for capacity. Inference footprint and scratch bytes cannot certify training peak memory. | Establish peak RSS, allocation and explicit copy baselines, then design native storage counters and lifetime tests. High; actual device profiling needs provisioned hardware. |
| Training in [`native.py`](nil-sdk/nil/native.py), [`training/trainer.py`](nil-sdk/nil/training/trainer.py), [`training/checkpoint.py`](nil-sdk/nil/training/checkpoint.py) | **Partially implemented.** Native `fit` supports full-batch bounded loops and manual optimizer persistence; `Trainer` uses Torch for precision, callbacks, accumulation and checkpoint generations. Verified CPU loader/RNG continuation and rollback are scoped to documented combinations. | High. Native and Torch training capabilities differ substantially. | Preserve both paths. Add a native, bounded resume example before introducing a general native trainer. Depends on stable optimizer/tensor state. Medium. |
| Distributed in [`distributed.py`](nil-sdk/nil/distributed.py), [`_sharded.py`](nil-sdk/nil/_sharded.py), [`remote.py`](nil-sdk/nil/remote.py) | **External-framework dependent and partial.** Same-host CPU Gloo DDP/FSDP uses Torch with bounded finite datasets. SSH job dispatch at this checkout passed real loopback. External DDP/activation offload are in PR #29, outside this baseline. Multi-machine, tensor/pipeline parallelism and elastic recovery lack acceptance. | High for scale, lower than single-device correctness. | Keep rank-zero/immutable commit semantics. Provision two machines and test failure before claiming multi-host; postpone broader parallelism until the single-device contract is stable. High and target-dependent. |
| Data in [`data/__init__.py`](nil-sdk/nil/data/__init__.py), [`data/_stream.py`](nil-sdk/nil/data/_stream.py), [`datasets.py`](nil-sdk/nil/datasets.py), [`training/_loaders.py`](nil-sdk/nil/training/_loaders.py) | **Partially implemented.** Typed JSONL snapshots, digests and bounded continuation have tests. Torch supplies worker loaders, optional pinning and prefetch; exact resume requires declared loader/source contracts. No native asynchronous pipeline. | Medium. Throughput and recoverability depend on data and backend. | Preserve file fingerprints and committed offsets. Measure native staged loading before adding multiprocessing or device prefetch. Medium–high. |
| Interoperability in [`inference.py`](nil-sdk/nil/inference.py), [`optimization/quantization.py`](nil-sdk/nil/optimization/quantization.py), [`generative/__init__.py`](nil-sdk/nil/generative/__init__.py) | **Partially implemented and external-framework dependent.** Torch adapter consumes original modules. ONNX export and ORT execution pass scoped tests. Hugging Face model/adapter save and safetensors support depend on upstream libraries. No general Torch-to-native, TensorFlow, JAX, DLPack or zero-copy NumPy conversion. TensorFlow discovery in `runtime.capabilities` is metadata. | High adoption cost. A constructor or installed package cannot establish conversion. | Define explicit copied conversion with dtype/layout refusal and numerical reports; implement one native Linear mapping before general import. DLPack depends on owned storage and device lifetime. Medium–high. |
| Debugging and Studio in [`observability/events.py`](nil-sdk/nil/observability/events.py), [`observability/debugger.py`](nil-sdk/nil/observability/debugger.py), [`contracts.py`](nil-sdk/nil/contracts.py), [`lifecycle.py`](nil-sdk/nil/lifecycle.py) | **Partially implemented.** Agent traces and events, run records, finite-loss/gradient checks and schema-1 result summaries exist. No native per-op time/memory, graph inspection or gradient/activation distributions for Studio. | Medium–high for differentiation and user debugging. | Extend versioned run/events contracts with structured native diagnostics, then connect Studio as a consumer. Depends on reliable op identity and timing. Medium–high. |
| Deployment in [`serving.py`](nil-sdk/nil/serving.py), [`_serving.py`](nil-sdk/nil/_serving.py), [`_gateway.py`](nil-sdk/nil/_gateway.py), [`persistence.py`](nil-sdk/nil/persistence.py) | **Partially implemented.** Trusted CPU inference, isolation, TLS/mTLS and native JSON persistence have scoped tests. Classical joblib and serving factories use documented trust boundaries. Public serving, batch/streaming SLOs and native model interchange are open. | High for production commitments. | Preserve local failure and authorization contracts. Define an actual managed deployment, access policies and workload SLOs before widening claims. High and target-dependent. |
| Packaging, docs and release in [`pyproject.toml`](pyproject.toml), [`docs/SDK_CONTRACTS.md`](docs/SDK_CONTRACTS.md), [`docs/WORKFLOWS.md`](docs/WORKFLOWS.md), [`scripts/verify_core_install.py`](scripts/verify_core_install.py) | **Verified for the declared alpha package scope.** Base install and help are passive and dependency-free. Installed-wheel verification checks source parity. Some older docs, including the agent-oriented codebase map, describe historic APIs/releases. | Medium. Users may infer more coverage from constructor names or old documents. | Use the capability inventory and versioned contracts as the current release boundary. Keep historical reports dated and rerun exact release profiles. Low–medium. |
| STACC boundaries in [`runtime.py`](../stacc/stacc-sdk/stacc/server/runtime.py), [`rt_channel.py`](../stacc/stacc-sdk/stacc/server/rt_channel.py), [`stacc_runtime.hpp`](../stacc/stacc-sdk/bindings/cpp/stacc_runtime.hpp), [`rss/codegen.py`](../stacc/stacc-sdk/stacc/rss/codegen.py) | **Partially implemented; broken baseline portability test path.** RSS/RIR, spatial calculations, control, and process clients are robotics APIs. C++/Rust clients speak a robotics protocol, not a tensor ABI. Linux-specific shared-memory fixture paths failed on macOS. | High for a robotics integration claim. Crossing the boundary is not proof of physical safety or hard-real-time behavior. | Keep STACC as the robotics runtime. Make transport platform requirements explicit and run cross-language integration against an isolated simulator before physical tests. Depends on target OS and simulator. Medium–high. |
| STACC perception in [`ObjectDetector`](../stacc/stacc-sdk/stacc/ai/vision.py) | **External-framework dependent with a fallback defect.** Explicit Torch/ONNX requests can route to OpenCV when no model is supplied, and missing imports can select OpenCV. This was found by tracing the branch. | High. A selected model/backend can change without a typed error. | Define a strict backend/model contract for existing callers before changing robotics application behavior. Add unavailable-model and explicit-device tests. Medium, separate STACC change. |

## First implementation gate

Fix the verified numerical defects and independently check derivative results
before touching the storage architecture. Next, compile the existing C kernel
for a measured Apple CPU workload while preserving explicit dispatch. Keep
tensor storage ABI, dtype promotion and compiler decisions separate. Broader
designs require an explicit implementation choice before any breaking migration.

## First-cycle verification

The native division, reduction and metadata defects above were repaired
after the baseline. The focused native suite passed 81 tests, including
seeded VJPs, attention, gather and the Apple Silicon C build. The macOS
source regression passed 1,329 tests with 53 explicit skips.
The clean installed wheel also built and ran the native C kernel and
trained the toy attention model without third-party numerical libraries.

Installing MuJoCo and FastAPI in a separate STACC environment removed
the dependency failures. The selected STACC set then passed 84 tests
and failed five Linux shared-memory path cases on macOS. The follow-up
replaced the hard-coded test path with a pytest temporary file, matching
the existing file-backed mmap API. On macOS, all 43 tests across channel,
runtime and safety suites passed, including both MuJoCo simulation
modes. Physical-device and target real-time acceptance remain open.

See the [engineering log](ENGINEERING_LOG.md) for the decision boundary
and [benchmarks](BENCHMARKS.md) for measured latency, memory and accuracy.
The isolated storage prototype measures retained allocation, byte copy
cost and Python iteration. The runtime still uses tuples pending approval
of storage ownership and validation of end-to-end kernel integration.

## Follow-up numerical verification

`Tensor.matmul` now skips unrequested derivatives on the explicit C and
Python paths. `Tensor.log`, `exp`, `sigmoid` and `tanh` have seeded Decimal
regressions for saturation and underflow. Bounded CPU FP64 contractions
now exist in [`_native_einsum.py`](nil-sdk/nil/_native_einsum.py), with
randomized Torch parity and finite-difference tests. Optimized contraction
planning and empty dense dimensions remain open.

Further numerical finding in [`native.py`](nil-sdk/nil/native.py):
`binary_cross_entropy` and `cross_entropy` lose the finite loss and target
gradient at a correct-class margin of 40. Status is **broken for the
saturated case**. High impact for heavily weighted objectives. Use a
stable tail formulation and seeded high-precision tests in the existing
FP64 loss implementation. No storage changes are required. Medium complexity.

### Follow-up resolution

The cancellation defect in the two mean losses is fixed and verified.
The binary loss adds the small positive correction after computing the
target-dependent margin. Categorical cross-entropy computes a shifted
normalizer and its direct pullback, including a finite mean across rows
with an individually oversized logit gap. The Decimal regressions
exercise soft labels, subnormal seeded gradients, tied peaks and
multiple losing classes whose combined contribution is representable.
[Loss regressions](nil-sdk/tests/test_native_loss_tails.py)

### Custom operators

The previous private graph path allowed a pullback to mutate a saved
tensor or target an undeclared leaf before gradient commit. Both
reproductions now raise, and the experimental `nil.native.custom_vjp`
validates exact operand shapes, finite contributions and callback
reentrancy. `Tensor.detach()` is verified with weak references to the
source graph. Status is **implemented and verified for first-order FP64
CPU callbacks on Apple Silicon**. Shared graph release, JVPs, higher-order
derivatives and other hardware targets remain open.
[Custom VJP tests](nil-sdk/tests/test_native_custom_vjp.py)

### Forward derivatives

Experimental `nil.native.jvp` propagates a tangent through the eager
FP64 CPU path in one execution. Dense and sparse tensor operators,
contractions, mask-aware attention and native losses propagate tangents.
Custom operators can supply a separate forward derivative rule.
The Apple Silicon evidence includes finite differences, PyTorch
forward-mode comparison, reverse-mode duality and the actual optional
C kernel. Explicit graph release, forward-over-reverse and full
Jacobian and Hessian APIs remain open.
[Forward-mode tests](nil-sdk/tests/test_native_jvp.py)

The standalone `Tensor.softmax` derivative rounds to zero in both
directions for logits `[-800, 0]` and input direction or output seed
`[1e308, 0]`. Decimal gives a nonzero magnitude of about `3.668e-40`.
Status is **broken at this FP64 underflow boundary**. Weighted exponent
terms are needed in the shared softmax derivative. The issue can affect
extreme seeded objectives and is independent of storage ownership.

The standalone softmax defect is fixed and verified in both modes with
Decimal references, including masked axes and combined subnormal
contributions. Last-axis groups use contiguous ranges, eliminating
their general indexing map. The separate `Tensor.log_softmax` still
loses representable terms when its stored probability underflows.
For logits [-800, 0] and seed [0, 1e308], its VJP returns zeros while
the reference gives approximately [-3.668e-40, 3.668e-40].
At a margin of 40 the dominant log probability rounds to zero.
Equal logits with seed [1.7e308, 1.7e308] also overflow the VJP's
intermediate sum even though the correct result is zero.
[Softmax regression tests](nil-sdk/tests/test_native_softmax_tails.py)

### Log-softmax follow-up

The three reproduced log-softmax failures now pass on Apple Silicon.
Log-softmax and categorical cross-entropy share a shifted log
normalizer that retains the dominant log-probability tail. Log-softmax
scales the VJP sum before multiplication and uses the complementary
mass at a dominant class. Both derivative modes preserve weighted
tails and raise for genuinely unrepresentable derivatives. Independent
Decimal checks cover both adjoints, shaped axis groups and an
unchanged gradient after failed accumulation.
[Log-softmax regressions](nil-sdk/tests/test_native_log_softmax_tails.py)

### Functional first-order transforms

Experimental `nil.native.vjp` and `nil.native.jacobian` now return a
detached primal and derivatives for explicit input positions. They
reuse NIL's reverse and forward rules. Reverse Jacobian assembly
records once, preserves caller gradients, and releases the recording
after the result returns. The two modes agree with PyTorch on the
tested CPU FP64 case. Shape, storage and nested differentiation
limits remain explicit. Hessians, arbitrary nested value trees and
graph-preserving higher derivatives remain open.
[Functional derivative tests](nil-sdk/tests/test_native_jacobian.py)

### Explicit graph lifetime

Native backward retains its graph by default. `Tensor.release_graph()`
and `backward(..., retain_graph=False)` now release the result's saved
edges. A released intermediate remains distinct from an optimizer
leaf. Shared-branch tests cover a sibling surviving release of a
different root, dependent backward rejecting a released intermediate,
and retry after a failed accumulation. User-defined saved-state
protocols and higher-order graph ownership remain open.
[Graph release tests](nil-sdk/tests/test_native_graph_release.py)

### Native layer normalization

Native FP64 layer normalization now has a functional API and an affine
layer integrated with Sequential, SGD, Adam and native JSON state.
The scaled variance and centered derivative avoid overflow for the
reproduced large inputs. Tests compare values and both derivative
modes against high-precision and PyTorch references, and verify
exact checkpoint continuation. Scope is CPU FP64 with nonempty
trailing axes. Mixed precision and accelerator kernels remain open.
[Layer normalization tests](nil-sdk/tests/test_native_layer_norm.py)

### Native decoder training and sequence checkpoints

The new bounded native CausalLM has owned token and position
embeddings, layered causal attention, feed-forward residuals and
optional weight tying. Named module traversal deduplicates shared
parameters. PyTorch composition tests verify tied and untied logits
and every parameter gradient. Adam and SGD resume exactly on the
same batch stream, including a byte-identical fresh-process example.
The JSON format stores model plus optimizer. Native saves stage
and sync the file before exclusively publishing it. macOS tests
cover competing writers, abrupt process exit and sync failures.
The in-memory native sequence trainer resumes its shuffled minibatch
cursor and step decay with exact loss traces and checkpoint bytes.
Mixed-length batches use causal right padding and a mean over real
targets. An independent unpadded reference verifies parameter
gradients. Padding still consumes activation and attention space.
Length bucketing reduces that cost by grouping rows with similar
lengths. Exact restart and the legacy shuffled checkpoint path
are verified. Token-budget batching remains open.
Streaming data cursors, further schedulers, filesystem-specific power-loss
validation, persistent decoding caches, accelerator execution and
held-out model quality remain open.
[Native decoder tests](nil-sdk/tests/test_native_causal_lm.py)

### Cached causal decoder inference

`CausalLM.decode` retains per-layer grouped key/value tensors.
Chunked output matches dense decoding within the FP64 test
tolerance. Model ownership, weight changes, batch size and kernel
identity are checked before reuse. The score tensor grows with
the chunk times the context, enabling some batches beyond the
dense score budget. Completed key/value pages now share storage
across prefix branches. The configured length and aggregate cache
budgets still apply. Cache export remains open.
[Cached decoding tests](nil-sdk/tests/test_native_decode.py)

### Query-tiled training attention

The native grouped attention operator can execute one query tile
at a time without retaining score or softmax intermediates for
backward. **Implemented and verified for scoped CPU FP64 execution.**
First-order gradients recompute tile probabilities with shared native
matmul and softmax kernels. Causal tiles exclude keys beyond the
last query in the tile. Tests cover causal and noncausal first-order
derivatives, broadcasts, aliases, softmax tails, and training batches
whose dense scores exceed the tensor cap. The conservative work
bound still counts the full key sequence.
The native sequence trainer records tile size and batching policy
in its training checkpoint. Tiled key reductions and fused
accelerator kernels remain open.
[Tiled attention tests](nil-sdk/tests/test_native_tiled_attention.py)

### Native grouped-query attention

**Fully implemented and verified for bounded CPU FP64 tensors.**
`nil.native.grouped_query_attention` shares key/value heads through
broadcast matmul. PyTorch expanded-head comparisons cover causal and
noncausal forward results and first-order derivatives. The decoder's
narrower key/value projections reduce parameters. Equal-head checkpoints
preserve their existing format and continuation behavior. Grouped
checkpoints use a second version with explicit head metadata.
Dense score allocation still limits context length. Fused attention
and incremental key/value caching require separate memory and execution
work.
[Grouped attention tests](nil-sdk/tests/test_native_grouped_attention.py)

### Native 2D convolution

**Fully implemented and verified for the scoped CPU FP64 contract.**
`nil.native.conv2d` and `Conv2d` in
[`_native_convolution.py`](nil-sdk/nil/_native_convolution.py) lower
ordinary, grouped and depthwise cross-correlation to native batched
matmul. Forward, JVP and VJP tests match PyTorch, and exact optimizer
continuation works in native Sequential models. Tiled lowering
removes the full patch allocation and recomputes tile data in backward.
The output and operation-count limits still restrict larger vision
workloads. CPU packing and scatter overhead remain optimization
targets. Accelerator and mixed-precision execution depend on the
typed device-storage work.
[Convolution tests](nil-sdk/tests/test_native_conv2d.py)

### Native gated recurrent execution

**Fully implemented and verified for single-cell CPU FP64 steps and
bounded unidirectional scans.** `GRUCell` and `LSTMCell` in
[`_native_recurrent.py`](nil-sdk/nil/_native_recurrent.py) own weights
and biases, accept explicit state and use native tensor autodiff.
PyTorch comparisons cover gate layouts, batched and unbatched hidden
sequences, final states and first-order derivatives. Carrying state
across chunks preserves gradients, and the built-in cell formats
restore native Adam and SGD checkpoints. The eager implementation
retains an unrolled forward graph. Indexed pullbacks now accumulate
timestep gradients without filling a projection-sized buffer for
each view, and consumed intermediate cotangents are reclaimed.
A fused recurrent operation would require a separate backward
workspace design and performance evidence. Device support depends
on the typed storage and accelerator work.
[Recurrent tests](nil-sdk/tests/test_native_recurrent.py)

### Native reverse-mode workspace

Ordinary slicing and permutation in
[`_native_tensor.py`](nil-sdk/nil/_native_tensor.py) return private
indexed gradient contributions because their index mappings are
unique. The reverse pass merges them into the same dense gradient
buffer used by neighbouring branches. Repeated gathers still reduce
their duplicate indices with the existing rule. Only accumulated
leaf gradients survive the reverse sweep, and graph retention remains
controlled by the public backward API. Tests cover overlapping
slices, dense branches, repeated backward, functional VJP and
Jacobian. Forward graph storage, higher-order differentiation and
accelerator memory allocation remain open.
[Native shape and gradient tests](nil-sdk/tests/test_native_nd.py)

### Native CPU matrix product kernel

The ABI 1 CPython extension in
[`cpu.c`](nil-sdk/nil/_kernels/cpu.c) packs numeric operands into
private FP64 buffers and releases the GIL during multiplication.
It now snapshots the operand sequences before converting generic
Python numerics and uses row and column tiles for eligible shapes.
Tiled and remainder loops preserve per-output reduction order under
the default compiler flags. This improves the explicit CPU path
without depending on NumPy or a vendor library. Python graph
overhead, typed tensor buffers and real-device acceptance on
additional architectures remain open.
[Native kernel tests](nil-sdk/tests/test_native_cpu.py)

### Native FP64 numeric validation

`unpack` in [`_native_tensor.py`](nil-sdk/nil/_native_tensor.py)
validates and copies flat built-in integer and float arrays without
per-scalar recursive shape inference. The shared path serves
native operation output, user input, tensor assignment and staged
leaf gradient validation. Nested shapes, the element budget and
transactional gradient commit retain their existing contracts.
Tests cover signed zero, subnormals, copy isolation, ragged inputs,
and a late gradient overflow with a successful retry. Compact
typed storage and strided views remain separate work.
[Native tensor tests](nil-sdk/tests/test_native_nd.py)
