# NIL AI framework master TODO

Updated December 20, 2026. This is the single source of truth for active NIL TODOs.
It includes the 32-area capability map, CPU/NVMe work, GPU runtime and CUDA
competitiveness, research milestones, and detailed phase acceptance gates. Legacy
checklist paths now point here. Unchecked items do not imply that no code exists;
audit implementation and evidence before adding more code or dependencies.

## Roadmap index

- [32-area capability backlog](#capability-backlog--all-32-areas)
- [Native CPU/NVMe training](#native-cpu-and-nvme-training-workstream)
- [GPU runtime and CUDA competitiveness](#gpu-runtime-and-cuda-competitiveness-roadmap)
- [Efficient learning and compact intelligence](#efficient-learning-and-compact-intelligence-roadmap)
- [Detailed engineering phase acceptance](#detailed-engineering-phase-acceptance-ledger)

The historical evidence remains in the dated sections below; current status lives
in these consolidated checklists.

## NIL/Stacc engineering program

The [native CPU and NVMe training backlog](TODO.md#native-cpu-and-nvme-training-workstream) specifies the
implementation order, code paths, and acceptance gates for the independent
CPU runtime, SSD optimizer offload, and later framework and TPU support.
The [hybrid Transformer comparison](TODO.md#hybrid-training-comparison)
tracks CUDA-resident, CPU/RAM, and NVMe-backed optimizer runs at matched validation
loss.

Use this checklist for the 14-phase program. Evidence and severity are in
[FRAMEWORK_AUDIT.md](../../FRAMEWORK_AUDIT.md). Record each completed cycle in
[ENGINEERING_LOG.md](../../ENGINEERING_LOG.md). Close a phase after its remaining
acceptance gates pass on the stated targets.

### Phase 0 — Audit

- [x] Inventory both repositories and trace the runtime, native bindings, public APIs and tests.
- [x] Record the macOS NIL baseline, scoped STACC failures and C++/Rust binding evidence.
- [x] Reproduce numerical failures and select fixes before changing the architecture.
- [x] Repair STACC's channel test fixture and verify the macOS simulation paths.

### Phase 1 — Tensors and numerical correctness

- [x] Verify FP64 CPU shapes, broadcasting, reductions, batched matmul and sparse–dense algebra.
- [x] Repair finite mean and loss overflow, protect device/dtype metadata and exercise gather.
- [x] Validate and copy flat FP64 values without recursive scalar shape inference. Verify malformed inputs, copies and atomic overflow rejection.
- [x] Measure FP64 storage and copy overhead in equivalent tuple, Python-buffer and extension-owned prototypes.
- [x] Keep owned contiguous row-major storage as the contract: reshape, permutation
  and slicing copy; no mutable views or user-supplied strides. Verified by the
  native ND copy-safety and stale-graph tests. Benchmark before any storage-default change.
- [ ] Implement FP32, explicit promotion and device-storage contracts. Test FP16/BF16, integers, boolean and complex types as their backend implementations land.
- [x] Add bounded FP64 Einstein summation with diagonals, ellipses, broadcasting and randomized forward/VJP parity.
- [x] Define empty-dimension semantics as rejected input across constructors and operations; regression coverage pins zero-sized shapes and empty inferred arrays to this boundary.
- [ ] Benchmark optimized contraction planning.

### Phase 2 — Native autodiff

- [x] Repair extreme-value division VJPs and add public output seeds to first-order backward.
- [x] Repair extreme-value activation pullbacks and skip unnecessary compiled matmul pullbacks.
- [x] Preserve saturated BCE and categorical cross-entropy loss tails and seeded pullbacks. Verify loss and gradient cancellation against high-precision arithmetic.
- [x] Add experimental public custom VJPs and an independent detached tensor copy.
- [x] Protect the gradient commit boundary against a custom pullback that mutates a saved tensor or returns undeclared, wrong-shaped or nonfinite contributions.
- [x] Add true forward-mode JVPs for native dense and sparse primitives, losses, attention and custom pushforwards. Verify them against finite differences, reverse duality and PyTorch forward mode.
- [x] Preserve representable seeded softmax derivatives when the underlying probabilities underflow. Verify unmasked and masked cases against a high-precision reference.
- [x] Preserve extreme-margin log-softmax values and seeded derivatives, including finite VJPs whose seed sum would overflow. Share normalization with categorical cross-entropy.
- [x] Add non-mutating functional VJPs and full first-order Jacobians with explicit forward and reverse modes. Verify layout, graph release, captured constants and numerical parity.
- [x] Add explicit graph release and opt-in post-backward release. Verify shared branches, retry and allocation lifetime.
- [x] Accumulate unique-index slice and permutation pullbacks directly and reclaim consumed intermediate cotangents.
- [ ] Specify user-defined reusable saved state and higher-order graph ownership.
- [ ] Add higher-order derivatives and Hessians. Test accumulation, mutation and graph release against references.

### Phase 3 — Native model engineering

- [x] Train a small dependency-free causal-attention example using native gather, masked softmax and scaled dot-product attention.
- [x] Add FP64 native layer normalization, affine parameters, gradient parity and exact optimizer checkpoint continuation.
- [x] Add explicit native module/parameter ownership and deterministic CausalLM checkpoint continuation with Adam and SGD.
- [x] Publish native checkpoint JSON exclusively after staging and file sync. Verify interrupted and competing writes on macOS.
- [x] Resume a native decoder's deterministic shuffled minibatch cursor and step-decay state across processes, with dataset and execution checks.
- [x] Train and resume mixed-length decoder batches using causal right padding and a token-weighted loss.
- [x] Add opt-in deterministic length bucketing with batch-specific budget checks and exact restart.
- [x] Support tiled attention in `SequenceTrainer`, with tile-aware batch checks and exact resume of the execution configuration.
- [ ] Extend checkpoint resume to streaming datasets and additional schedulers. Validate power-loss behavior and publication on additional filesystems and Windows.
- [x] Build native causal self-attention decoder blocks with pre-normalization, learned positions and optional output weight tying.
- [x] Add native grouped-query attention with first-order derivatives, C matmul dispatch and resumable grouped decoder checkpoints.
- [x] Add cached causal decoder inference with exact chunk offsets, reusable prefix branches and explicit cache budgets.
- [x] Build native grouped and depthwise 2D convolution, verify gradients and checkpoints, and train a dependency-free synthetic CNN.
- [x] Stream convolution patches through bounded tiles, recompute tiles in backward and verify execution beyond the old patch cap.
- [x] Add native GRU and LSTM steps and scans. Verify explicit state handoff, first-order derivatives, checkpoint continuation and a dependency-free sequence classifier.
- [ ] Add cross-attention blocks and other convolution dimensions. Extend recurrent execution with fused, stacked, bidirectional and variable-length workloads.
- [ ] Add graph, state-space/liquid, diffusion, AE/VAE/GAN, MoE and RL recipes after their native primitives have parity and learning tests.

### Phase 4 — Hardware and kernels

- [x] Compile and verify the existing CPU C matmul/VJP on Apple Silicon; preserve Linux build compatibility.
- [x] Tile native C FP64 matmul and verify byte-identical reductions, boundary handling and measured Apple Silicon speed.
- [x] Build and install the clean macOS SDK wheel offline. Verify installed C execution and dependency-free attention training.
- [ ] Verify declared x86 and ARM targets with fresh wheels, then benchmark typed-buffer dispatch and host kernels.
- [ ] Approve and implement device discovery, allocation, transfers, synchronization and explicit dispatch. Accept Metal and CUDA on real hardware, then ROCm and extensions.

### Phase 5 — Tensor compiler

- [ ] Benchmark a small capture/replay prototype and compare native lowering with LLVM/MLIR before selecting a toolchain.
- [ ] Verify IR equivalence, folding, DCE, CSE, fusion, shape/layout specialization and memory scheduling.
- [ ] Measure AOT/JIT and tuning separately from steady-state execution. Keep eager debugging.

### Phase 6 — Memory

- [x] Bound the cached decoder score workspace by chunk length times context length. Measure retained cache and decode workspace separately.
- [x] Share immutable key/value pages across decoder branches. Measure branch memory and continuation latency.
- [x] Recompute query-tiled attention during backward. Verify grouped and broadcast gradients, memory, and decoder training above the dense score budget.
- [x] Skip wholly future key columns in causal query tiles and use direct first-order tile rules. Check softmax tails, broadcast and alias gradients, and compiled CPU execution.
- [x] Bound native convolution's patch workspace and recompute patches in backward. Measure retained and peak allocations against the previous native implementation.
- [ ] Expose native storage and transfer statistics. Prioritize lifetime/reuse, pooling and fragmentation measurements.
- [ ] Extend activation checkpointing and training attention beyond query tiling. Validate accumulation, precision, quantization and optimizer-state compression as distinct numerical contracts.
- [ ] Verify CPU/GPU/disk offload and memory-aware batching on chosen hardware. Keep scratch, host RAM and device memory budgets distinct.

### Phase 7 — Observability

- [ ] Define structured operation and training events consumable independently of Studio.
- [ ] Add nonfinite, shape, gradient/activation/parameter distributions, dead-unit and attention diagnostics.
- [ ] Measure operation time, memory, utilization and placement, with an explicit unexpected-fallback event.

### Phase 8 — Interoperability

- [ ] Establish copied tensor and weight mapping with dtype/layout refusal and round-trip reports.
- [ ] Add scoped PyTorch, TensorFlow, ONNX, NumPy, safetensors and Hugging Face conversions.
- [ ] Add DLPack once storage/device ownership is stable, and validate dataset migration and unsupported operators.

### Phase 9 — Developer experience

- [ ] Stabilize the public tensor, operator, kernel and runtime APIs before extending the high-level training and export API.
- [ ] Complete type hints, offline help, migration examples and actionable device, shape and dtype errors.

### Phase 10 — Distributed and production

- [ ] Accept declared data-parallel/sharded workloads on actual hosts with committed recovery.
- [ ] Add tensor/pipeline strategies and rollout only after single-device correctness and memory gates.
- [ ] Verify reproducibility, model versioning, serving, batching and streaming on a chosen production target.

### Phase 11 — Competitive benchmarking

- [x] Publish a matched CPU FP64 matmul/MLP baseline with PyTorch, TensorFlow, JAX and MLX.
- [x] Measure native decoder training with explicit C matmul and compare full, two-head and single-head key/value projections on the same CPU fixture.
- [x] Publish a matched FP64 synthetic CNN training comparison against one-thread PyTorch on Apple Silicon.
- [x] Compare FP64 GRU and LSTM sequence training with one-thread PyTorch under matched initialization, examples and optimizer settings.
- [ ] Add representative CNN/ResNet/Transformer and research workloads with accuracy, peak memory and repeated-host convergence.
- [ ] Measure JIT/AOT and steady-state separately, then collect CPU/GPU utilization on real targets.

### Phase 12 — Commercial architecture

- [ ] Design optional collaboration, orchestration and governance above the open computational core.
- [ ] Validate adoption and costs with representative researchers, independent developers and enterprise teams before offering paid features.

### Phase 13 — NELO Studio

- [ ] Publish versioned views/events for graphs, tensors, gradients, memory, datasets and experiments.
- [ ] Test Studio as a consumer for debugging, deployment, robotics and RL while keeping the SDK independent.

**Next engineering decision:** approve the typed storage ownership and public
alias contract using the [FP64 prototype evidence](../../BENCHMARKS.md#fp64-storage-prototype).
The [engineering log](../../ENGINEERING_LOG.md#storage-design-decision)
describes both options and the requirements for a migration.

## Completion contract and architecture

- [x] Publish a versioned supported-workflow matrix: API, input/output schema,
  native/integration status, backend versions, OS/device, limits and evidence.
- [x] Define the stable SDK release boundary against that matrix, including the
  intentionally unsupported combinations. Do not infer worldwide AI coverage from
  constructor counts, adapters or the length of this backlog.
- [x] Label each declared capability as implemented, validated, experimental,
  integration-only, target-blocked or unsupported; distinguish these in CLI/help.
- [x] Define independent-engine milestones separately from unified SDK coverage.
  Optional backend APIs do not imply NIL-owned numerical execution.

Evidence for these bounded foundation deliverables: [workflow inventory](../WORKFLOWS.md),
[SDK contracts/release criteria](../SDK_CONTRACTS.md), `nil workflows --json`,
`nil help coverage` and `nil help contracts`. Stable release criteria are defined;
NIL is still alpha. The inventory includes experimental workflows for retrieval,
planning, statistics, learning, media, graphs and SSH experiment workers.
Each advertised target needs installed-wheel acceptance.
[2026-11-24 validation](../benchmarks/2026-11-24-framework.json): all nine base
platform jobs and ten backend jobs passed; full SDK: 1,253 passed with 46 optional skips.

Permanent constraints: base installation adds only nil-sdk; imports start no model
loads/downloads, compilation, processes or services. Backends, accelerators, model
weights and specialist modules are explicit opt-ins. Keep shallow public modules,
shared contracts and private implementation helpers. Each public module/model
needs offline help.md. Preserve measured low-resource budgets and existing APIs.

For every task below, close the checkbox only after publishing the supported API,
runnable example/help, meaningful correctness/learning tests, persistence/recovery
checks where relevant, resource measurements, exact tested versions/targets and
known failures. Record commands and raw evidence. A skip is not target acceptance;
compilation or an exposed backend symbol alone does not establish workflow coverage.

## Existing validated scope to preserve

- [x] NIL-only offline wheel installation, passive imports and bundled help:
  [installation contract](../INSTALLATION.md).
- [x] Bounded nonempty rank0–8 CPU float64 tensors/autograd, ND SGD/Adam,
  COO/CSR and explicit Linux and Apple Silicon C matmul/VJP.
  [Native scope](../NATIVE_ENGINE.md)
- [x] Documented optional classical/specialized workflows and persistence:
  [classical guide](../CLASSICAL_ML.md), [specialized limits](../CLASSICAL_SPECIALIZED.md).
- [x] Scoped CPU neural, offline/online RL integrations, masked parallel collection,
  centralized-value AWR and declared simulator continuation: [DL/RL](../NEURAL_RL.md).
- [x] Pinned134.5M pretrained CPU inference, LoRA/adapter reload and INT8 weight
  storage within actual2GiB/no-swap limits: [pretrained evidence](../PRETRAINED_CPU.md).
- [x] Base Linux/macOS/Windows Python3.10–3.12 and declared minimum/current backend
  profiles: [compatibility evidence](../BACKEND_COMPATIBILITY.md).
- [x] Current-host one-CPU/1GiB/no-swap small workloads; physical old-PC acceptance
  remains open: [hardware evidence](../HARDWARE_ACCEPTANCE.md).
- [x] Managed single-tenant CPU TLS service reference with bounded execution and
  lifecycle checks; public deployment remains open: [deployment scope](../DEPLOYMENT.md).

These checks certify their documented subsets, not the full categories below.

## Execution order for the expanded roadmap

| Wave | Priority and area IDs | Exit gate |
| --- | --- | --- |
| A | Stable SDK/data/evaluation/release contracts: 1, 6, 11, 12, 26, 28, 30–32 | Published coverage matrix, stable contracts, reproducible installed examples and compatibility policy |
| B | Independent execution/training/scale: 2–5, 9, 10, 24, 25 | Measured CPU improvements and actual acceptance for each declared accelerator/distributed target |
| C | Broader common AI workflows: 7, 8, 13–20 | Real datasets/environments, held-out evaluation, artifacts and declared resource/quality limits |
| D | Production serving and trust boundaries: 27, 29 | Acceptance on a chosen deployment with authorization, failure recovery and workload SLO evidence |
| E | Specialist extensions: 21–23 and optional domains | Independently scoped plugins with validated user workloads; no mandatory core dependencies |

Current user priority: establish research readiness for efficient training,
address-based cross-computer execution, explicit RAM/SSD offload and compact
intelligence. Follow the [ordered research TODO](TODO.md#efficient-learning-and-compact-intelligence-roadmap) and
[capability audit](../RESEARCH_READINESS.md) before claiming larger-model readiness.
The first foundation and classification deliverables remain complete; this does
not close every Wave A gate, all computer-vision work or the research program.

Within each wave, inventory and repair existing paths before expansion. Hardware
or deployment gates can remain blocked while unrelated software work proceeds.
New specialist rows are optional extension scope, not prerequisites for every SDK
release. Revisit priorities using actual supported user workloads.

## Research program and previously requested workflows

The [research TODO](TODO.md#efficient-learning-and-compact-intelligence-roadmap) covers recursive computation, adaptive
thinking, external knowledge, low-bit execution, neuro-symbolic tools,
distillation and alternative architectures; it also tracks cross-computer
orchestration, configurable memory/storage budgets, measurement and scale gates.
It preserves the seven requested incomplete workflow areas: 14, 20, 22, 23, 16, 17, 21.
A small custom-model smoke does not complete these areas. The first full study
is approximately 1M versus 10M parameters; 10–20B versus 100B–1T remains a research
target requiring resources and per-task evidence, not a promised capability.

## Capability backlog — all 32 areas

### 1. Consistent public API — Wave A

- [x] Add backend-neutral structural dataset/predictor/result protocols and
  schema-1 metadata for native, classical, neural and online/offline/centralized
  RL outcomes. Accept neural TrainingResult directly in predict/evaluate and
  verify mode restoration, errors and real outcome families.
- [x] Ship passive workflow discovery, metadata-only availability, CLI and offline
  help; verify NIL-only packaging and no backend/process/network work during discovery.

- [x] Audit model/data/result/config/error contracts across fit/train/predict,
  evaluate, persistence and serving; document intentional task-specific differences.
- [x] Stabilize callbacks, cancellation, progress and capability reporting; validate
  compatible behavior across native execution and declared optional backends.
- [x] Define extension/registration interfaces, type hints and compatibility tests
  so adding a model does not require edits throughout the framework.

### 2. Numerical foundation — Wave B

- [ ] Expand beyond the bounded float64 subset: declared float32/float16/bfloat16,
  integer/bool semantics, conversions, promotion, overflow and numerical guarantees.
- [ ] Specify/test zero-sized tensors, advanced indexing, concatenation/stacking,
  additional reductions and linear algebra; retain existing scalar/vector behavior.
- [ ] Expand sparse formats/operators only with explicit storage, coalescing,
  gradient and densification budgets; document owned-storage/view rules.

### 3. Automatic differentiation — Wave B

- [ ] Define a supported custom differentiable-operator interface and independent
  gradient-checking utilities rather than depending on private graph internals.
- [ ] Add declared higher-order gradients, vector/Jacobian products and Hessian
  workflows with finite-difference/reference tests and memory limits.
- [ ] Validate accumulation, retained/reused graphs and mutation behavior across
  every newly supported operator/dtype/device combination.

### 4. Efficient execution — Wave B

- [ ] Expand optimized CPU coverage beyond explicit matmul/VJP: elementwise work,
  reductions, convolution, normalization and attention where benchmarks justify it.
- [ ] Define graph capture/compilation, fusion, reusable plans and memory planning
  with explicit fallbacks, cache ownership and cold/warm compilation budgets.
- [ ] Track import latency, end-to-end wrapper overhead, throughput and peak memory;
  publish wins and regressions across small and representative larger workloads.

### 5. Hardware support — Wave B

- [ ] Define and implement selected accelerator backends/device transfers,
  synchronization, allocation ownership and unsupported-operation errors.
- [ ] Accept real CUDA/other chosen devices, precision combinations and process-tree
  cleanup; validate hard GPU containment separately from allocator preferences.
- [ ] Run actual older-PC/OS/ISA tests and publish usable workload limits; current
  resource-constrained modern-host results remain a separate evidence class.

### 6. Data system — Wave A

- [x] Audit typed datasets, schemas, preprocessing, transforms and provenance;
  publish modality-specific data contracts and reusable validation rules.
- [x] Extend memory-bounded streaming, caching, batching, shuffling and parallel
  loading to declared out-of-RAM datasets with corruption/backpressure tests.
- [x] Broaden exact iterator/sampler/offset resume and schema migrations; explicitly
  scope prefetch, external broker and model-state transaction boundaries.

### 7. Classical machine learning — Wave C

- [ ] Inventory actual end-to-end support for linear/generalized linear, tree/
  ensemble/boosting, kernel, neighbor and probabilistic estimator families.
- [ ] Audit clustering, mixtures, dimensionality/manifold reduction, feature
  selection and anomaly workflows against the shared SDK contract.
- [ ] Close matrix gaps in weighting, sparse/multioutput data, preprocessing,
  streaming and persistence; label integrations separately from native algorithms.

### 8. Specialized machine learning — Wave C

- [ ] Extend forecasting to declared multivariate, hierarchical, irregular-time,
  state-space/ARIMA and covariate cases with leakage-safe backtests.
- [ ] Expand collaborative/neural recommendation and ranking beyond current scoped
  baselines; validate retrieval, cold starts and feedback assumptions.
- [ ] Scope advanced survival, spatial, imbalanced and online-learning extensions;
  publish assumptions and real-data validation for each added method.

### 9. Deep-learning building blocks — Wave B

- [ ] Map backend-provided versus NIL-owned dense/convolutional/recurrent/attention,
  embedding, normalization, graph and pooling layers.
- [ ] Expand independent layers, losses, initializers, optimizers, schedules and
  regularization with numerical gradients, serialization and measured kernels.
- [ ] Test supported combinations of shapes, masks, dtypes, stateful layers and
  custom modules; do not advertise an alias as independent implementation.

### 10. Training engine — Wave B

- [ ] Audit custom objectives, accumulation, clipping, mixed precision, callbacks,
  early stopping and reproducibility across all declared task families.
- [ ] Broaden resumable execution and recovery for additional data-loader,
  optimizer/scheduler and asynchronous job configurations.
- [ ] Validate real accelerator training, failure/cancellation and resource budgets;
  retain exact definitions of epoch/update/rollout continuation boundaries.

### 11. Model selection — Wave A

- [x] Publish a common leakage-safe pipeline/search contract for grouped, temporal,
  nested and other declared validation strategies.
- [x] Extend budgeted multi-objective selection and distributed tuning with a
  deterministic grid sampler and persisted per-trial metric maps on the
  same-host SQLite ledger; expose Pareto fronts and reserved fit accounting.
- [ ] Verify Optuna TPE/pruning runtime and multi-host/distributed tuning on
  provisioned targets beyond the accepted same-host worker contract.
- [x] Verify deterministic recovery, failed-trial budget consumption, reserved
  fit accounting and fold-local preprocessing under actual concurrent worker
  processes.

### 12. Evaluation and uncertainty — Wave A

- [x] Inventory metrics for each supported task and add independent reference,
  weighting, threshold, aggregation and degenerate-input tests.
- [x] Extend calibration, uncertainty, conformal and model-explanation workflows
  with documented statistical assumptions and leakage guards.
- [x] Define robustness, drift, subgroup and multi-seed comparison reports;
  distinguish measured coverage from unsupported conditional/causal claims.

### 13. Language-model workflows — Wave C

- [ ] Expand pinned pretrained/tokenizer coverage to declared generation,
  embeddings, classification, extraction and summarization architectures.
- [ ] Broaden fine-tuning/adapters/preference optimization, long contexts and
  generation controls with matching checkpoint/tokenizer/processor recovery.
- [ ] Accept larger actual checkpoints on provisioned hardware, recording data,
  quality, memory, latency and numerical failures; preserve opt-in downloads.

### 14. Retrieval and RAG — Wave C

- [ ] Audit existing memory/retrieval components and define ingestion/chunking,
  embedding index, hybrid search and reranking interfaces.
- [ ] Add provenance, incremental updates, access-aware retrieval and index/schema
  migration with bounded storage and restart/recovery behavior.
- [ ] Publish retrieval and grounded-answer evaluation on declared datasets;
  expose index/backend requirements as explicit integrations.

### 15. Computer vision — Wave C

- [x] Add the local classification subset: bounded lazy image decoding, EXIF/RGB/
  alpha/resize semantics, shared train/test classes, CNN training, held-out metrics,
  JSON preprocessing/label manifest and checkpoint inference. Validate file failures,
  exact reload and real 1000/300 handwritten-digit split (89.33% held-out accuracy).
  [Image guide and measured limits](../VISION.md).

- [ ] Define end-to-end classification, detection, segmentation, tracking, OCR and
  image-retrieval contracts beyond existing construction/training examples.
- [ ] Add image transforms/augmentation, labels, pretrained weights/processors and
  task metrics with consistent artifact packaging.
- [ ] Validate representative real datasets, export and serving paths; scope image
  generation under the generative workflows rather than duplicate engines.

### 16. Speech and audio — Wave C

- [ ] Define waveform/sample-rate/channel, spectrogram, feature and alignment
  contracts; add bounded preprocessing and augmentation.
- [ ] Add declared recognition, synthesis, speaker and classification workflows
  with local/pinned models and task-specific metrics.
- [ ] Validate streaming/chunk boundaries, latency, resume and export on actual
  audio data and selected devices.

### 17. Video and multimodal AI — Wave C

- [ ] Define video sampling/timestamp, multimodal processor and aligned-label
  contracts with bounded decoding and data loading.
- [ ] Add declared image/text/audio/video input-output workflows and test absent,
  corrupt, variable-length and missing-modality behavior.
- [ ] Validate training, inference and processor/model artifact compatibility
  on representative tasks and documented hardware.

### 18. Generative modeling — Wave C

- [ ] Inventory autoregressive support and scope optional diffusion, autoencoder,
  adversarial and other generative-model families according to actual demand.
- [ ] Standardize conditioning, reproducible sampling, checkpoint/resume and
  model/processor packaging across declared families.
- [ ] Add meaningful quality/diversity, numerical and resource evaluation;
  distinguish functional generation from useful model quality.

### 19. Reinforcement learning — Wave C

- [ ] Audit the declared discrete/continuous, vector, recurrent/masked, replay and
  offline algorithm matrix before adding another overlapping implementation.
- [ ] Extend beyond discrete CQL/fixed offline centralized AWR where required:
  continuous offline RL, online centralized multi-agent and variable populations.
- [ ] Broaden exact simulator continuation only for explicit environment/wrapper/
  algorithm contracts and test real learning, recovery and multiple seeds.

### 20. Agents and planning — Wave C

- [ ] Audit existing tools, memory, agent state and planning/search components;
  align them with shared execution, configuration and artifact contracts.
- [ ] Standardize structured outputs, permissions, bounded retries/tool budgets,
  cancellation and deterministic trace/replay where supported.
- [ ] Add task-level evaluations and recovery tests with real tool/environment
  boundaries; distinguish stored traces from demonstrated task competence.

### 21. Graph learning — Wave E

- [ ] Define graph data, sparse storage, sampling and batching contracts before
  adding node/edge/graph prediction and link-prediction workflows.
- [ ] Add selected message-passing, heterogeneous-graph and embedding integrations
  with independent parity, leakage-safe splits and documented memory limits.
- [ ] Validate actual graph-learning datasets, artifacts and target backends.

### 22. Probabilistic and causal modeling — Wave E

- [ ] Inventory existing uncertainty/probabilistic utilities and scope Bayesian
  inference, probabilistic programs and causal graph extensions separately.
- [ ] Add selected treatment-effect/counterfactual workflows with explicit
  identification assumptions, diagnostics and appropriate reference tests.
- [ ] Publish numerical/statistical validation and failure limits rather than
  presenting predictive accuracy or attribution as causal evidence.

### 23. Other learning regimes — Wave E

- [ ] Scope self-supervised, semi-supervised, active, transfer and few-shot
  workflows using existing training/data abstractions where possible.
- [ ] Audit existing continual/evolution/memory work; add forgetting, transfer,
  stream-order and recovery evaluation for supported continual-learning methods.
- [ ] Add selective-labeling/data-efficiency comparisons on held-out workloads;
  report limitations and independently scoped optional dependencies.

### 24. Distributed and large-model systems — Wave B

- [ ] Accept real multi-GPU/multi-host data, tensor and pipeline parallel execution
  for explicitly chosen strategies and network topologies.
- [ ] Extend distributed checkpoints, sharding/offload and worker failure recovery
  beyond the current accepted CPU/same-world contracts.
- [ ] Publish measured communication, memory, scaling and resume behavior;
  GPU tests, driver/runtime versions and rank failures require actual targets.

### 25. Compression and inference optimization — Wave B

- [ ] Expand the model/device/fidelity matrix for existing dynamic and weight-only
  INT8; preserve failed configurations and caller ownership tests.
- [ ] Add selected static quantization/calibration, QAT, lower-bit formats,
  pruning and distillation only against declared model/backend contracts.
- [ ] Measure accuracy, serialized size, resident/peak memory and actual latency
  independently; storage reduction does not certify a compute speedup.

### 26. Model interoperability — Wave A

- [x] Audit artifact schemas, safe/trusted serialization, processor/tokenizer
  packaging, architecture manifests and version compatibility.
- [x] Expand tested import/export and ONNX cases, including dynamic shapes,
  recurrent/cache state and unsupported graph/operator diagnostics.
- [x] Add format/version migration, integrity, partial-publication and roundtrip
  checks without silent data, dtype or model-semantic changes.

### 27. Serving — Wave D

- [ ] Preserve the validated managed single-tenant reference and define the chosen
  public/multi-tenant serving target before broadening its acceptance claim.
- [ ] Scope batch/online/streaming inference, batching, warmup, concurrency,
  deadlines, version routing and rollback with resource/model boundaries.
- [ ] Validate authorization/revocation, quotas, monitoring, recovery and actual
  workload reliability on the deployment host; local TLS tests are separate.

### 28. Experiment lifecycle — Wave A

- [x] Audit runs, metrics, artifacts, lineage, registries and tracking integrations
  against a stable shared schema and clear local/remote ownership.
- [x] Add reproducible environment manifests, comparison and model/data promotion
  with explicit retention, migration and failure-recovery policies.
- [x] Test restart/reconciliation across the supported training, search and serving
  workflows without enabling unsolicited remote tracking or background services.

### 29. Security and privacy — Wave D

- [ ] Audit credential handling, artifact integrity, executable/trusted-code
  boundaries and access policies for the actual supported workflows.
- [ ] Add declared tenant isolation, authorization/revocation and audit behavior
  with deployment-specific tests and explicit process/device resource policies.
- [ ] Scope optional differential privacy/federated learning as separate modules;
  validate their threat models and numerical/privacy guarantees before advertising.

### 30. Developer experience — Wave A

- [x] Audit all public APIs against offline help.md, runnable installed examples,
  reference documentation, typing and actionable error messages.
- [x] Stabilize extension interfaces, diagnostics and migration guides with a
  shallow public module tree and shared utilities instead of duplicate wrappers.
- [x] Add onboarding checks for representative low-resource, backend and device
  configurations; preserve deterministic opt-ins and readable capability reports.

### 31. Release engineering — Wave A

- [x] Publish API stability/versioning/deprecation and supported-Python/backend
  policies; define the release candidate acceptance checklist.
- [x] Add a reproducible release-matrix verifier and CI matrix covering declared
  OS/Python targets, with source/wheel parity, offline dependency resolution,
  upgrade/uninstall checks and target-scoped evidence.
- [ ] Run and accept the release matrix on every declared OS/Python target and
  retain the passing evidence per version.
- [x] Define versioned artifact/evidence assembly with rollback/migration
  guidance and an explicit package-index publication gate.
- [ ] Publish the accepted wheel and evidence to the permanent package index.

### 32. Validation infrastructure — Wave A

- [x] Map each advertised workflow to numerical references, real learning tests,
  data provenance, multiple seeds and persistence/fault/resource acceptance.
- [x] Add a report-based performance-regression gate with direction-aware
  tolerances, missing-metric failures and separate hardware-class evidence.
- [ ] Record accepted performance baselines on physical older machines and
  actual CPU/GPU targets; modern-host evidence remains a separate class.
- [x] Maintain a release dashboard of passing/failed/skipped/blocked combinations,
  with exact commands, versions and raw reports; never turn missing targets green.

## Optional specialist extension backlog — Wave E

- [ ] Scientific ML and differential-equation workflows: define solver/gradient,
  stability, physical constraints and reference-validation contracts.
- [ ] Robotics/control extensions: audit current modules; select actual simulators,
  control loops and hardware interfaces with bounded execution and safety ownership.
- [ ] Symbolic reasoning, rules, constraint solving and neural-symbolic interfaces:
  select concrete user tasks and formal correctness/reference checks.
- [ ] Evolutionary/gradient-free/multi-objective optimization: audit current
  evolutionary/search utilities and fill justified gaps without duplicate engines.
- [ ] Domain-specific/federated/privacy extensions: declare data, evaluation,
  governance and optional dependency boundaries per supported application.

## Current external acceptance blockers

- [ ] Provision actual supported GPU targets for operators, precision, distributed
  training/sharding and device-specific aggregate memory containment.
- [ ] Obtain an identified physical older PC; run the same published workloads
  and record CPU/ISA/RAM/OS provenance and backend-wrapper overhead.
- [ ] Select larger model/architecture/data/resource targets; the accepted134.5M
  CPU checkpoint does not certify billion-scale, long-context or all quantizers.
- [ ] Select and provision a public/multi-tenant deployment target and its
  authorization/revocation policy and workload reliability budgets.

Prior hardware availability was explicitly limited to this modern CPU host;
current low-resource tests and the accepted pretrained CPU case remain valid.
No new release, feature, hardware result or implementation is claimed by this
roadmap update. Wave A software contracts for Areas 1, 6, 12, 26, 28 and 30
plus the software-verifiable portions of Areas 11, 31 and 32 are verified against
[SDK contracts](../SDK_CONTRACTS.md); Optuna TPE/pruning runtime, multi-host
tuning, full multi-OS release acceptance/publication, physical older-PC, GPU and
public-deployment gates remain open.

<details>
<summary>Earlier checklist and dated validation records (historical)</summary>

The records below are preserved from the preceding implementation batches. Their
checkboxes and target availability describe those batches; use the master backlog
above and the current detailed phase acceptance gates for present planning and status.

## Validated foundation (existing work)

- [x] Dependency-free base installation, offline help and lazy backend loading.
  Gate: clean offline wheel installation adds only nil-sdk; build verifier passes.
- [x] Classical preprocessing, weighted single/multilabel/multioutput evaluation,
  fold-local validation, resampling, bounded grid/random/TPE search, nested CV,
  conformal intervals/sets, supervised streaming checkpoints and JSONL snapshots.
  Gate: native extended/full suite on sklearn 1.4.2 and 1.9.1; CPU XGBoost 3.4.1
  pipeline roundtrips. Evidence: docs/CLASSICAL_ML.md and SDK_IMPLEMENTATION_REPORT.md.
- [x] Existing core/neural baseline. Gate: 876 passed, 12 optional skips in the
  torch environment; full classical environment 978 passed, four optional skips.
  These counts describe the preceding batch, not unimplemented features below.

## 1. Shared execution safety and recovery — Linux core validated

- [x] POSIX owned-worker execution with automatic wall timeout, cancellation,
  bounded logs, thread settings and durable terminal status.
  Gate: real process success/error/timeout/cancel tests; child cleanup and bounded
  output tests; source and installed-wheel execution checks.
- [x] Linux address-space caps with explicit platform capability reporting.
  Gate: a real allocation fails within the cap; parent remains usable; no claim
  of aggregate RSS/GPU memory containment.
- [x] Recover dead-worker records without signalling unrelated/reused PIDs and
  reconcile registered Run status. Gate: interrupted/finished outcome recovery,
  native classical and DL worker/checkpoint tests.
- [x] Independent watchdog after client death. Gate: actual client-kill tests
  with a detached stdlib supervisor, deadline enforcement, descendant cleanup,
  failed Run reconciliation and successful result recovery after client SIGKILL.
- [x] Last-valid-checkpoint recovery during interrupted DL publication.
  Gate: actual writer-process cancellation, commit fault injection and reload.
- [ ] Windows/macOS containment acceptance and aggregate process/GPU memory quotas.
  Gate: platform-specific process-tree and resource tests on actual target hosts.
- [ ] Representative scale/old-PC benchmarks with latency, peak RSS and workload
  definitions. Gate: reproducible benchmark report on documented hardware.

## 2. Deep learning correctness and training coverage

- [x] Audit/test gradient accumulation, uneven batches, cancellation and exact
  epoch-boundary optimizer/scheduler/RNG resume before expanding training.
- [x] AMP/autocast implementation with saved GradScaler state, unscale-before-clip
  and finite gradient guards; CPU bf16 training and exact epoch resume validated.
- [ ] CUDA fp16/bf16 acceptance on actual GPU hardware, including overflow/scale
  adaptation and resume parity. Gate: GPU tests, not CPU stand-ins.
- [x] Robust resumable checkpoint publication, environment/schema checks and
  rejection before state mutation for incompatible resumes.
- [x] Standard supervised DL task coverage: regression, multiclass, binary and
  multilabel; documented custom segmentation/sequence/multitask step contracts.
  Gate: native loss/metric parity, shape/masking tests and tiny actual training runs.
- [x] CNN, recurrent and Transformer construction/examples using optional native
  torch modules. Gate: forward/backward, convergence sanity and checkpoint roundtrips.
- [x] DataLoader/sampler resume contracts, iterable/streaming datasets and bounded
  worker/prefetch/pinned-memory controls. Gate: actual two-worker RNG parity,
  loader/sampler generator and epoch restoration, exact bounded JSONL offsets,
  source/contract rejection before mutation and explicit refusal of unsafe
  persistent-worker/iterable-prefetch cases. See training/data help.md for scope.
- [ ] DDP CPU/GPU training, rank-safe callbacks/checkpointing and worker failure
  recovery. Gate: real multi-process parity and interruption tests.
- [x] Scoped CPU DDP: two actual Gloo ranks, uneven global-batch parity, observer
  callbacks, exact epoch resume and previous checkpoint recovery on rank failure.
  GPU DDP acceptance remains part of the unchecked parent gate.
- [ ] FSDP/large-model sharding and activation checkpointing. Gate: measured
  memory behavior and distributed save/load on supported hardware.
- [x] Scoped CPU FSDP: actual two-rank partitioning, serial parity, native
  local model/optimizer/RNG shards, exact same-world resume and publication/rank
  fault recovery. GPU and large-model acceptance remains unchecked.
- [x] CPU Sequential activation checkpointing: saved-tensor byte reduction,
  exact gradient parity and training/checkpoint reload. FSDP stays open.
- [x] Generative/LoRA, quantization and export compatibility matrix. Gate: actual
  tiny-model evaluation, ONNX/runtime parity and documented hardware limits.

## 3. Reinforcement learning coverage and correctness

- [x] Audit existing RL: agent action weights/reward signals must not be described
  as full environment-training PPO/CQL implementations.
- [x] Correct terminal/truncation-aware returns and GAE, bounded replay, replay-local
  RNG ownership and serialization. Gate: hand-calculated numeric and boundary tests.
- [x] Gymnasium environment training/evaluation API with explicit episode/step
  budgets, seeding, action/observation checks and separate evaluation environments.
- [x] Verified optional backend integrations for PPO/A2C/DQN/SAC/TD3/DDPG and HER;
  distinguish integrations from native implementations. Gate: real discrete and
  continuous environment learning, save/load, replay/normalization resume tests.
- [x] Offline RL and neural imitation learning (not action-frequency tables).
  Gate: dataset schema/mask tests and reproducible held-out learning checks.
- [x] Vectorized/recurrent/masked/multi-agent RL contracts. Gate: episode boundary,
  recurrent-state reset, action-mask and actual multi-agent environment tests.
- [x] RL checkpoint/environment-state/replay/RNG continuation and cancellation.
  Gate: deterministic supported-environment resume and explicit unsupported cases.
- [x] Multi-seed learning benchmarks with confidence intervals and real baselines.
  Gate: publish measured results; a smoke test is not a learning-quality claim.

## 4. Classical and specialized workflows — scoped acceptance

- [x] Optional LightGBM/CatBoost adapters and native CPU pipeline acceptance.
- [x] Forecasting: lag/horizon models, date features and rolling-origin backtests.
- [x] Ranking: query-group validation and held-out NDCG/MAP metrics.
- [x] Recommendation: sparse baselines/retrieval, bounded top-k and cold starts.
- [x] Survival: event/time schema, censoring-aware training and held-out metrics.
- [x] Bounded SHAP with transformed feature names and sparse/dense safeguards.
- [x] Typed dataset snapshots, schema evolution and transactional stream offsets.
- [x] Same-host distributed random-search quotas, stale-worker recovery and deterministic sampler continuation.
- [x] Advanced uncertainty: known-ratio weighted, simultaneous multioutput, exchangeable-block and fixed-group methods,
  each with its own assumptions and statistical acceptance.

Each item here needs native functional/parity tests, failure tests, persistence
where applicable, help.md, import isolation and an installed-wheel example.

Acceptance scope and statistical/resource limits: docs/CLASSICAL_SPECIALIZED.md.
Current source suite: 1026 passed, eight unrelated optional skips. Final installed
specialized suite outside the source tree: 30 passed, zero skips. The complete
installed --full example passes actual LightGBM/CatBoost pipeline reloads, ranking,
survival and the generic workflows. Clean offline base installation adds only
nil-sdk; 186 Python sources match the wheel and 101 help guides are bundled.
These close the nine stated workflow milestones, not every algorithm or
advanced variant in each field. Native engines remain explicit integrations.

## 5. Independent engines and production acceptance

- [x] Define the supported NIL-native numerical subset and benchmark target;
  implement/test it independently before claiming engine-free training.
- [x] Expand native autodiff/tensors/operators/optimizers with numerical gradient
  checks, sparse/dtype/device behavior and published compatibility coverage.
- [ ] Production serving, concurrency/backpressure, observability and compatibility
  matrices. Gate: load/fault/security tests and deployment documentation.
- [x] Local service building block: isolated trusted CPU worker, bounded threads/
  admission, hard inference deadlines, crash restart, authenticated metrics and
  actual concurrent HTTP/fault/auth tests. External production acceptance stays open.
- [ ] Complete hardware/OS/Python/backend matrix and reproducible release checks.

## Completion evidence

After each completed item record the implementation, exact test command/results,
platform/backend versions and remaining limits here before ticking its box.

### Earlier full validation (before specialized ML batch) — 2026-11-21

- Full CPU neural/RL environment: **924 passed, 14 optional/hardware skips**.
- Full classical environment: **990 passed, seven optional skips**.
- Focused current DL matrix: **24 passed, one real CUDA skip**.
- Native control integration: **12 passed**; pure RL helpers: **51 passed**.
- Commands: `PYTHONPATH=nil-sdk OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python
  -m pytest nil-sdk/tests -q` in each existing environment; focused files named
  below. Metadata parity, Python syntax and whitespace checks pass.
- `python scripts/verify_neural.py --rl --cuda` exits **2** on this CPU-only
  host. CUDA/other-platform/distributed/quality gates stay unchecked.
- These are separate backend environments, not a summed universal coverage score.

### Installed-wheel validation — 2026-11-21

The offline build verifier installs only nil-sdk in a fresh environment, resolves
help/lazy APIs and executes a real stdlib worker. The wheel is also installed in
both development environments without adding dependencies. Extracted CNN, LSTM,
Transformer and PPO examples all pass from /tmp with PYTHONPATH unset, including
checkpoint/policy reloads. A fresh installed-wheel owned RL job trains, saves and
returns a policy bundle that reloads successfully. Bundle hashes, 86 help guides,
metadata parity, Python syntax and whitespace checks pass. The checklist and
NEURAL_RL guide ship in the review bundle. This validates these paths, not the
remaining unchecked GPU/distributed/independent-engine items.

### Execution core — 2026-11-21

Implemented nil.execution and registered-run reconciliation. Native process
acceptance in the classical environment: eight passed, one torch-dependent test
skipped. Execution + help/catalog checks in the torch environment: 20 passed,
two sklearn-dependent skips. Tests use actual timeout/cancelled processes,
descendant cleanup, a 192 MiB virtual-address cap rejecting a 512 MiB allocation,
bounded logs/payloads, PID-identity recovery, sklearn fitting and torch training
with checkpoint reload. Commands: `PYTHONPATH=nil-sdk python -m pytest
nil-sdk/tests/test_execution.py -q` in each existing environment. The bundle build
also passes a clean NIL-only install and a real installed-wheel stdlib worker.
Linux/Python 3.12 tested. At this earlier checkpoint independent supervision
was still open; it is completed in the later batch below. Other-platform/GPU
quotas remain open; virtual address space is not aggregate RSS.

### DL correctness, CPU AMP and checkpoint recovery — 2026-11-21

`PYTHONPATH=nil-sdk python -m pytest nil-sdk/tests/test_dl_correctness.py
nil-sdk/tests/test_development_sdk.py nil-sdk/tests/test_quick_development.py -q`
passes 41 tests, skips six optional checks (one actual CUDA check and existing
optional backend checks), with torch 2.15.0+cpu / Python 3.12 on Linux. Validated
native mean/sum loss parity across uneven microbatches, weighted/ignored CE,
binary/multilabel learning and metric parity, convolutional segmentation masks,
exact bf16 dropout resume, incompatible-resume rejection before state mutation,
and actual process cancellation during checkpoint publication followed by recovery
of the last committed generation. File-commit fault injection and explicit
one-generation rollback also pass. AMP CUDA code exists but hardware acceptance
is deliberately unchecked. Checkpoint model structure/environment checks are
additive; legacy valid version-1 files remain loadable. Arbitrary custom step,
loader, callback, cross-device and distributed continuation are not implied.

### RL numeric correctness and neural control integration — 2026-11-21

Pure RL helper/legacy acceptance: 51 passed with `PYTHONPATH=nil-sdk python -m
pytest nil-sdk/tests/test_rl.py nil-sdk/tests/test_rl_correctness.py -q`.
This catches analytic termination/truncation bootstrap behavior, no advantage
leakage across episodes, replay ordering/overflow/local RNG restoration and the
value-gradient update using old rather than already-updated hidden weights.
Agent updates now use ordered rollouts and honest advantage_weights naming.

Native control: `PYTHONPATH=nil-sdk OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python
-m pytest nil-sdk/tests/test_rl_control.py -q` passes 12 tests on SB3 2.9.2,
Gymnasium 1.4.0, torch 2.15.0+cpu, NumPy 2.5.4, Python 3.12/Linux. All six
algorithms actually update parameters, save/load and continue counters; off-policy
replay and VecNormalize statistics roundtrip. PPO/DQN learn a deterministic
discrete reward preference and SAC improves a tiny continuous-action reward.
HER trains and restores on a goal environment. Tests also cover cancellation,
collection rounding, replay-array preflight, tampering, evaluation RNG/mode
restoration, bounded evaluation, an owned RL worker returning a validated policy
bundle, and rejection of training/evaluation env reuse. Root nil.predict/evaluate
also dispatch to native RL without unrelated backend loading.
These are functional regression cases, not broad multi-seed quality benchmarks.
Arbitrary simulator-state continuation, offline/recurrent/masked/multi-agent RL
and GPU validation remain unchecked.

### DL architecture and token-weighted objective checks — 2026-11-21

Expanded `test_dl_correctness.py`: 24 passed, one actual CUDA skip on CPU. Added
CNN/LSTM/Transformer forward/backward/learning and exact state-dict roundtrips
through examples/deep_workflows.py, plus causal-LM gradient parity across unequal
unmasked shifted-token counts. Fixed generator-valued MLP hidden widths being
consumed during validation. Exact momentum/StepLR/plateau-scheduler continuation,
custom two-head objective parity, environment rejection, optimizer ownership and
parameter-order rejection also pass. Tiny constant-input learning checks prove the path
executes, not architectural quality or benchmark performance.


## 2026-11-21 batch evidence and unavailable acceptance targets

Of the next five requested items, detached supervision and the documented
loader/streaming contract are implemented and validated. Actual client SIGKILL
acceptance runs in separate OS processes. Loader tests run real Torch workers,
not mocked batches. Full environment runs: classical 992 passed/8 optional skips;
Torch/RL 931 passed/14 optional skips, followed by final loader/execution checks
17 passed/1 optional sklearn skip. Neural/RL preflight acceptance: 130 passed,
7 explicit optional/platform skips. The rebuilt bundle passes clean offline installation with normal dependency
resolution, adding only nil-sdk. All 172 Python sources match the wheel and all
bundle manifest hashes pass. Installed-wheel loader/execution checks outside
the source tree: 17 passed/1 optional sklearn skip; installed JSONL resume
example passes exact history/weight parity.

The other three gates remain open: this Linux Ryzen 3 7320U host has no CUDA
GPU and is not a ten-year-old PC. Its cgroup v2 memory controller exists, but
the session hierarchy is root-owned without delegated write access; no tested
aggregate memory quota is available. Windows/macOS targets are absent. Current
host benchmark raw samples/report are in docs/benchmarks/2026-11-21-*.json/.md;
these are evidence of measured workloads, not certification of older hardware.


## Classical/specialized acceptance — 2026-11-21

Completed the nine scoped items in section 4. New modules: boosting, forecasting,
ranking, recommendation, survival and datasets; expanded inspection, selection
and uncertainty. The catalog exposes 54 constructors in ten shallow groups with
101 help guides. Root/nested project metadata match and base dependencies remain
empty. Both existing development installations use the rebuilt regular wheel;
no new backend was installed into the secondary Torch environment.

Source full acceptance: 1026 passed/8 optional skips. Specialized preflight with
actual LightGBM/CatBoost/lifelines: 166 passed/one unrelated neural skip at that
checkpoint, followed by the expanded full suite. Final installed tests: 30 passed,
zero skips, with PYTHONPATH removed and cwd outside the source tree. The installed
specialized_workflows.py --full example passes every included workflow. The
clean offline resolver adds only nil-sdk and verifies passive imports, missing
backend messages, offline help and a real stdlib execution job. Native versions
and known advanced limits are recorded in docs/CLASSICAL_SPECIALIZED.md.


Final minimum-backend matrix: 67 passed/12 explicit optional-backend skips on
sklearn 1.4.2 / NumPy 1.26.4. Full installed specialized acceptance uses actual
LightGBM/CatBoost/lifelines in the current environment and passes 30/30 tests.
All nine section-4 boxes are checked; 14 other NIL-wide items remain open.


## CPU completion batch — 2026-11-22

Seven of the preceding 14 broad open items now meet their scoped gates. Seven
remain open: other-OS/aggregate quotas, representative old-PC scale acceptance,
CUDA AMP, GPU DDP, FSDP sharding, external production-serving acceptance and the
complete OS/hardware/Python/backend matrix. CPU DDP, activation checkpointing
and local serving have separately checked validated subsets.

- Native subset: independent CPU float64 dense reference Tensor/autodiff,
  Linear/Sequential/activations, MSE/stable BCE, SGD momentum/decay, plain JSON
  model/optimizer state. Finite-difference and Torch parity checks; unsupported
  sparse/dtype/device inputs reject explicitly. Five fresh Python -S children
  meet the published benchmark target without importing numerical backends.
- Offline RL: actual held-out discrete/continuous neural imitation and masked
  fitted-Q baseline, terminal/truncation tests, exact optimizer/target/RNG resume.
- Structured RL: native recurrent/masked policy train/save/load/evaluate,
  vector terminal observations and independent multi-agent neural learning.
  Masked multi-agent combination and centralized critics remain unsupported.
- Simulator state: exact supported CPU DQN/ordinary replay with explicit raw
  state protocol and standard file-free Monitor; cancellation at committed
  collection boundaries; unsafe/unsupported cases refused. Identical learn-call
  schedules required, not arbitrary simulator resume.
- Learning-quality gate: five PPO seeds, actual random-policy baseline and
  bootstrap CI over seed means. Tiny bandit only: 1.000 vs 0.532, paired 95% CI
  [0.444,0.492]. Raw measurements in docs/benchmarks/2026-11-22-rl-quality.json.
- CPU generative/export matrix: local GPT2 held-out perplexity/reload, actual
  LoRA update/merge/safetensors/generation, dynamic INT8 Linear, MLP/CNN/LSTM
  ONNX runtime parity. No downloads, GPU or universal operator support claim.

Full-suite runs in this batch: classical **1034 passed, 15 optional skips**;
neural/RL **967 passed, 13 optional/hardware skips**. Final numerical guards add
explicit matmul-output and normalized offline-storage budget tests: **14 passed**
in the focused native/offline suite after those changes. Installed acceptance
from outside the source tree passes **26 tests**, with one source-bootstrap test
intentionally deselected because Python -S cannot resolve an installed package.
Its dependency-free training/JSON path is separately exercised by the clean-wheel
verifier and installed example. The installed --neural --ddp example passes
independent training/persistence, neural imitation/root inference and actual
two-rank CPU training. Backend versions, compatibility cells, exact
commands, serving deployment contract and remaining limitations are documented in
[docs/CPU_COMPLETION.md](../CPU_COMPLETION.md). Base dependencies remain empty;
optional rl-contrib/generative/export backends were installed only explicitly
into the existing neural development environment.


Distribution: 194 Python sources match the wheel, 103 bundled help.md guides,
manifest hashes pass and fresh offline dependency resolution adds only nil-sdk.
Both existing development environments use the regular rebuilt wheel, with no
automatic backend additions. The wheel is approximately 476 KiB.

Commands: `PYTHONPATH=nil-sdk OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m
pytest nil-sdk/tests -q` separately in each backend environment (HF_HUB_OFFLINE=1
and TRANSFORMERS_OFFLINE=1 for neural). Installed checks use `env -u PYTHONPATH
python -I -m pytest` on extracted test files from a directory outside the source
tree. `python scripts/build_sdk_bundle.py --output /home/us/.nelo/nil-cleanup-artifacts`
rebuilds and verifies the dependency-free distribution. Exact new test files:
test_native_engine.py, test_distributed_training.py, test_neural_compatibility.py,
test_offline_neural_rl.py, test_rl_structured.py, test_rl_snapshot.py and
test_isolated_serving.py. Upstream quantization/export deprecations and tracing
warnings remain documented compatibility limits, not suppressed failures.


Final installed numerical acceptance after the normalized-storage budget fix:
**13 passed, one source-bootstrap deselection**. The installed --neural example
passes again. No additional dependency was installed during either wheel update.


## Ordered follow-on: phases 1–2 — 2026-11-22

The nine-phase follow-on is [detailed phase acceptance ledger](#detailed-engineering-phase-acceptance-ledger). Seven broad parent acceptance
gates above remain open. Phase 1 software adds opt-in Linux summed process-group
RSS enforcement with typed resource_limited status, peak/limit evidence, Run
reconciliation and cleanup that survives client exit. It is a sampled guard,
not a hard memory ceiling. Default jobs do not scan procfs.

The separate cgroup-v2 aggregate-memory implementation requires explicit
delegation, enforces memory.max/swap=0/group OOM, attaches before input
deserialization and uses cgroup.kill. Local missing-delegation preflight fails
closed before user code. Real kernel OOM/new-session cleanup tests remain open
and skipped without an explicitly delegated target; this host's required-kernel
acceptance report exits 2. Windows/macOS/GPU memory acceptance is also still open.

Phase 2 software defines small/medium workloads and small-profile latency/RSS
budgets, bounded fresh-process samples and structured failure reports. Small
classical/neural profiles pass declared budgets; medium baselines run successfully
without enforced thresholds. Three samples per case record raw timing and peak
RSS, actual host/backend versions and NIL/native Ridge wrapper fit overhead.
Every report keeps old_pc_acceptance=false; no older target has been tested.

Focused initial execution/resource/runner/help acceptance: 24 passed/three skips.
Full classical source suite after registered-Run resource-limit acceptance:
**1045 passed, 17 optional/target skips**. Neural and installed acceptance follows
below. Evidence and reproduction commands:
[docs/benchmarks/2026-11-22-phases-1-2.md](../benchmarks/2026-11-22-phases-1-2.md).

Full CPU neural/RL source suite: **979 passed, 15 optional/target skips**. Both
full environments pass with actual resource-limit/Run tests; skips include the
two intentionally unaccepted real-cgroup tests. No GPU or delegated-kernel pass
is inferred from these runs.


Final installed acceptance for phases 1–2: **20 passed/three explicit skips**
(two unconfigured delegated-kernel tests, one unrelated Torch test absent in the
classical environment). The installed stdlib execution runner passes all five
requested checks outside the source tree. Full source suites remain classical
1045/17 skips and neural 979/15 skips. Clean offline dependency resolution adds
only nil-sdk and executes the new RSS path. Source/wheel parity covers 195 Python
files and 103 help guides; both development environments use the rebuilt wheel
without adding dependencies. All bundle hashes pass. The approximately 478 KiB
wheel, phase list, runners, budget files and measured reports are bundled.


## Sharding and target acceptance implementation — 2026-11-22

Implemented optional fixed-world CPU FSDP through nil.distributed.train(strategy=
'fsdp'), bounded model/data preflight and explicit trusted native-shard resume.
Rank-zero export/callbacks gather full parameters temporarily. Actual local shard
counts, serial/global-batch parity, exact momentum/RNG resume, rank failure and
manifest-publication failure recovery pass. Hash tampering and data/world
changes reject before training; hung DDP ranks are terminated within a deadline.

Focused sharding/DDP/acceptance-runner suite: **12 passed**. Full CPU neural/RL
source suite: **985 passed/20 skips** (five new actual-CUDA tests are unrun here).
GPU runner records real device/driver/runtime requirements and rejects this host
with exit 2; no GPU pass is claimed. Nine-cell base platform/Python and manual
trusted self-hosted GPU CI definitions are written, not remotely executed.
At that earlier checkpoint Windows containment was unsupported; its CI scope
was base-package installation/refusal. The later Windows implementation batch
below replaces that scope with required native containment tests.

Scope, commands and limits: docs/benchmarks/2026-11-22-sharding-gates.md.
The detailed phase acceptance ledger distinguishes the now-validated CPU FSDP software from open GPU,
large-model, other-OS and production target acceptance.


Full classical source acceptance: **1046 passed, 19 optional/target skips**.
Full neural/RL source acceptance: **985 passed, 20 optional/target skips**.
Final bounded-input/help/runner checks validate complex-input rejection and
the public FSDP documentation after the full-suite runs.


Installed initial acceptance outside the source tree: **12 passed**, and the
installed --fsdp example passes actual two-rank training and checkpoint export.
Final recovery handling also permits exporting an already-completed shard epoch
without another optimizer update; the resumable manifest stays at its original
location and the full export is written to the requested new output directory.
The rebuilt distribution is revalidated for that final path below.


Final rebuilt-wheel recovery acceptance outside the source tree: **3 passed**,
including zero-update export of a completed epoch with a valid resumable manifest
reference. Initial installed sharding/DDP/runner suite passed 12 tests; the FSDP
example also passed. Both development environments use the final regular wheel
without adding dependencies. Clean offline installation adds only nil-sdk;
196 Python sources match and 103 help guides remain bundled. Installed offline
help does not load Torch/NumPy/sklearn. CI YAML parses, but no remote jobs were
executed. Hardware/OS/large-model acceptance remains open as listed above.


## Windows owned process-tree implementation — 2026-11-22

Implemented native Windows Job Object execution with standard-library ctypes and
CPython _winapi, preserving a NIL-only base installation. Workers are created
suspended, assigned before resume and run with an explicit stdio handle list.
No unowned fallback or breakaway is permitted. A detached supervisor retains the
noninheritable kill-on-close job handle; cleanup terminates the owned tree and
waits for zero active processes on success/error/timeout/cancel. Process creation
times support read-only identity-safe recovery. Transient Windows reader-sharing
errors get a bounded atomic-journal retry preserving the last committed record.

Portable launch/failure and journal tests plus Linux execution/resource/help:
**31 passed, three explicit skips**. Final classical full suite: **1056 passed,
29 optional/target skips**. Full neural/RL run before the final bounded journal
retry: **992 passed, 29 optional/target skips**; targeted checks cover final changes.
Required Windows acceptance correctly refuses this Linux host with exit 2.
Ten actual Windows kernel tests are present and remain unrun; the three Windows
Python CI cells now run them and the required Windows stdlib runner. No remote
workflow has been dispatched. This closes the Windows implementation task, not
Windows platform acceptance. Details: docs/WINDOWS_EXECUTION.md.

Remaining implementation: production deployment; broader independent numerical
engine; advanced RL/model coverage; device-specific GPU quotas. Remaining target
acceptance: Windows/macOS and release/backend matrix, delegated Linux cgroups,
old-PC performance, actual CUDA/two-GPU DDP/FSDP and large-model memory behavior.


Final Windows launch review uses creation-time PROC_THREAD_ATTRIBUTE_JOB_LIST
plus suspended startup and membership verification. This closes the documented
create-then-assign orphan window. Windows 10+/Server 2016+ is required; native
acceptance remains pending. No fallback to older unowned process creation exists.


Final creation-time launch contracts/help/runner checks: **20 passed**. Installed
Linux execution/resource/portable-Windows contracts outside the source tree:
**26 passed, three explicit skips**. Installed stdlib execution acceptance passes
including successful/timeout child cleanup and the RSS guard. Fresh offline
installation adds only nil-sdk. Both development environments use the rebuilt
regular wheel; 197 Python sources match and 103 help guides are bundled.
Native Windows acceptance is still unrun; ten real-kernel cases and three Windows
CI cells require a target host. The Linux --require-windows report fails with
exit 2, so portable test success is not mistaken for Windows certification.

## Managed observability, installed profiles and native multiclass — 2026-11-23

- [x] Add opt-in atomic service metrics snapshots, final drained status and private
  runtime directory in the systemd template; no monitoring dependency or new thread.
- [x] Validate descriptor-based regular/private token files, reject FIFO/final
  symlink on POSIX, validate bounded printable distinct capabilities before model
  loading, refuse output/input path collisions and sanitize CLI failures.
- [x] Authenticated metrics and real signal-lifecycle acceptance: 19 focused tests
  passed. Counts advance and drained connection/inflight counts are zero; sample
  bodies, credentials and configuration contents are absent from observable output.
- [x] Add installed backend verifier and four minimum/current Linux/Python3.12 CI
  cells. All four passed at c03b20f: classical 67/69 tests plus two examples each;
  Torch2.6/2.15 CPU 52 tests plus three architecture examples each; zero skips.
  Report: ../benchmarks/2026-11-23-backend-matrix.json. Workflow45115748766.
- [x] Index all nine passing base-platform build artifacts, digests and expiry at
  c03b20f: ../benchmarks/2026-11-23-platform-artifacts.json. Workflow45115748776.
  Verification artifacts are retained by CI; no stable tag/release was published.
- [x] Add independent-engine row-wise softmax/log-softmax, stable categorical loss,
  transactional Adam, typed JSON optimizer dispatch and ownership/order checks.
  Existing SGD/MSE/BCE defaults remain. Native finite-difference, Torchfloat64,
  real learning, exact continuation and no-site-package checks: 18 passed.
- [x] Benchmark five fresh `python -S` native multiclass processes: 90x2, 3 classes,
  100 Adam steps; final CE0.00696, accuracy1.0, median fit0.101s, median RSS17.65MiB.
  Current Ryzen3 7320U host only; ../benchmarks/2026-11-23-native-multiclass.json.
- [x] Full neural/RL development-environment regression after implementation:
  1026 passed, 30 explicit optional/platform/device skips in102.03s.

Commands: `PYTHONPATH=nil-sdk python -m pytest nil-sdk/tests -q` in the neural
backend env; focused tests test_service_credentials/test_tls_gateway/test_tls_inference
and test_native_engine/test_native_multiclass. `python scripts/accept_backends.py
--profile classical|torch --output PATH` requires a regular installed wheel and
explicit backends; copies tests/examples, never SDK source, to isolated scratch.
`PYTHONPATH=nil-sdk python scripts/benchmark_native.py --workload multiclass
--output report.json` records the independent workload without optional imports.

Remaining: actual GPU quotas/AMP/distributed/sharded target tests, identified old-PC
acceptance, ND/sparse/compiled/device numerical engine, advanced RL/model learning
coverage, other optional-backend platform combinations and public-ingress review.
The managed Linux reference and declared backend profiles passed; this does not
certify all possible deployments, models or optional dependency combinations.

Final native installed acceptance at 7fc1943: hosted backend run45116372373 passes
all four cells; both Torch2.6/2.15 profiles now pass70 tests and all three installed
examples, zero skips. Base run45116372289 passes all nine OS/Python cells including
NIL-only multiclass training. Local final wheel passes70 Torch/native/service and
67 minimum-classical tests plus examples outside the checkout. All199 packaged
Python sources match the workspace; ZIP manifest hashes verify. Base offline
resolver installs nil-sdk alone. The local verifier additionally rejects editable
metadata and checks that the imported package belongs to the installed distribution.

## Requested low-resource hardware checks — 2026-11-23

User confirmed separate GPU and older-PC targets are unavailable and requested
low-resource checks here. Actual inventory: Ryzen3 7320U/7GiB, Radeon610M,
CPU-only Torch2.15, no CUDA/HIP runtime, no configured GPU runners.

- [x] Add a kernel-verified low-resource gate using installed isolated workers;
  fail before workloads if memory/swap/CPU/task policy is missing or too loose.
- [x] Check numerical outcomes as well as time/RSS: native MSE<1e-6, Ridge RMSE<.05,
  and two finite decreasing neural losses. Fast incorrect results cannot pass.
- [x] Run core, classical and neural small profiles, three fresh samples per case,
  each in a new real CPUQuota100%/MemoryMax1GiB/no-swap/TasksMax64 user unit.
  All pass; final kernel peaks30.17/121.12/239.35MiB; zero OOM kills, zero swap use.
- [x] Portable policy/functional/refusal regressions:21 passed in1.25s in the
  classical environment. Full raw samples and exact reproduction are in
  ../HARDWARE_ACCEPTANCE.md and ../benchmarks/2026-11-23-low-resource-*.json.
- [x] Record actual GPU preflight failure with adapter/runtime diagnostics; no
  unrun CUDA tests or CPU checks are reported as GPU acceptance.
- [ ] Actual older-PC and CUDA/two-GPU acceptance: hardware remains unavailable;
  current-host throttling does not certify old ISA/cache/storage or GPU behavior.

Commands used systemd-run --user --wait --pipe --collect with the above limits,
explicit existing backend interpreters and scripts/accept_low_resource.py.
No permanent service, global controller change, driver or backend installation.
The selected fallback is completed; actual target gates remain open in the detailed phase acceptance ledger.

Final harness retains one self-contained report per profile and removes temporary
child outputs. Repeated actual-unit acceptance passes all three profiles again;
final portable checks:21 passed in3.64s in the Torch environment. Raw reports
contain kernel policy/counters and all benchmark samples without duplicate log
files in the repository. Earlier diagnostics remain under workspace artifacts.

## Phase8 CPU engine and Phase9 RL extensions — 2026-11-23

- [x] Preserve the original rank2 API and model archives while adding explicit
  nonempty rank0–8 shapes/strides, owned reshape/permutation/slicing, trailing
  broadcasting, axis reductions, batched/vector matmul and shape-preserving grads.
- [x] Extend stable losses and transactional SGD/Adam to scalar/vector/ND leaves;
  add bounded plain-JSON tensor persistence and exact optimizer-state continuation.
- [x] Implement explicit COO/CSR, duplicate/coalescing gradients, sparse×dense,
  bounded densification, empty sparse matrices, storage/coordinate guards and JSON.
- [x] Build NIL-owned C matmul/VJP only on explicit request, with local compiler/
  header preflight, active ABI/binary digest checks, exclusive publication and no
  numerical library dependency. Core install/import never builds/loads a binary.
- [x] Measure five fresh processes/backend:96x64 @64x48 forward+backward, numerical
  parity and RSS; observed7.29x for this workload only. Raw report:
  ../benchmarks/2026-11-23-native-cpu-kernels.json. Not universal/old-PC performance.
- [x] Add masked parallel collection, per-agent spaces/terminal masks, authoritative
  terminal observations, recurrent lifecycle and RNG/mode restoration on failures.
- [x] Add discrete CQL-style log-sum-exp conservative Q updates, recorded-action/
  OOD contracts, masks and exact same-data/config checkpoint continuation.
- [x] Add separately scoped offline centralized-value AWR with joint critic/local
  discrete actors, explicit aligned rows/team returns, bounds and exact update resume.
- [x] Extend supported exact protocol-environment continuation to CPU PPO/A2C
  completed rollout/update boundaries. No recurrent/continuous/wrapper guarantee.
- [x] Run three-seed real learning gates for discrete FrozenLake CQL, two-CartPole
  offline centralized AWR, continuous MountainCar imitation, contextual masked PPO
  and recurrent CartPole PPO. All paired bootstrap lower bounds exceed zero.
  Source/replay/scaling/algorithm limits: ../NEURAL_RL.md and raw
  ../benchmarks/2026-11-23-rl-coverage.json. No remote data/model download.

Validation: full neural/RL development suite **1098 passed,30 explicit skips** in
106.66s. Final focused engine/RL checks after ABI/terminal guards:
**86 passed** in4.86s, including actual C compilation and independent numerical/
Torch parity. Earlier full run predates the final two added guard regressions;
the final focused run covers them. No skipped case counts as target acceptance.
Commands use PYTHONPATH=nil-sdk and the explicit neural backend interpreter:
`python -m pytest nil-sdk/tests -q`; focused native_* plus RL contract tests;
`python scripts/benchmark_rl_coverage.py --output report.json` (cases selectable).
Use `nil.native.build_cpu_kernel(new_directory)` then
`python scripts/benchmark_native_kernels.py --kernel PATH --output report.json`.

Remaining target work: actual GPU kernels/quotas/AMP/distributed/sharding, physical
older-PC behavior, larger pretrained/LoRA/quantization/export workload coverage,
public-ingress deployment/security/workload acceptance, and untested optional
backend/platform combinations. ND/CPU algebra and the declared RL extensions are
implemented; zero-sized tensors, universal acceleration, arbitrary MARL/simulator
continuation and broad unseen-task quality are not implied by these checkmarks.

Additional declared CPU model/data gate: bundled digits MLP held-out accuracy0.9667,
dynamic INT8 and ONNX parity checks; separate-document local causal training,
LoRA frozen-base validation and merged local reload. All pass in5.87s on the
current host with no downloads. Raw source/data hashes, versions and limits:
../benchmarks/2026-11-23-model-coverage.json and ../NEURAL_RL.md.
Large downloaded pretrained architectures and realistic large-model/device memory
remain unrun; these small cases do not close that target gate.

Hosted verification at aa3bfb8: all nine base-platform cells pass (run45143679690),
all ten expanded backend cells pass (run45143679440), full SDK CI passes
(run45143679678). Backend scope: minimum/current classical on Linux/macOS/Windows
Python3.12, plus minimum/current CPU Torch and RL on Linux/Python3.12. This is
acceptance of declared profiles; other extras/platform/precision combinations
remain separate gates. Final scalar/vector implicit-operand regression also
passes66 native engine tests after this hosted snapshot.

Final hosted snapshot761ca07 passes base45145136514 (9cells),
backend45145136494 (10cells) and full SDK45145136525. Final offline bundle build
verifies NIL-only dependency resolution; all203 Python sources match its wheel,
C source is bundled without native binaries, and ZIP hashes verify. Language
corpus SHA256s still match the benchmark's exact train/held-out files. The current
ND core/native profile passes a fresh actual one-CPU/1GiB/no-swap/64-task unit
again, peak32.6MiB. Runtime code was published only to the approved verification
branch; no main-branch merge or permanent service/release deployment occurred.

## Pinned external pretrained CPU follow-on — 2026-11-23

- [x] Resolve and explicitly prepare SmolLM2-135M safetensors at immutable revision
  93efa2f097d58c2a74874c7e644dbc9b0cee75a2; verify271,971,074 downloaded bytes and
  file SHA256s outside the repository/distribution. No new backend package installed.
- [x] Fix model/tokenizer revision/cache/auth forwarding and strictly boolean
  download opt-in. Default remains offline with remote model code disabled.
- [x] Remove redundant second model clone from dynamic quantization; preserve
  caller mode/state/ownership and add explicit subtree exclusions/per-channel Linear.
- [x] Record dynamic-activation INT8 fidelity failure without relaxing +0.5 NLL.
- [x] Implement explicit CPU Linear INT8 per-channel weight storage with FP32
  per-operation dequantization; no persistent FP32 cache or speedup/QAT claim.
- [x] Real134,515,008-parameter inference, deterministic generation,230,400-parameter
  LoRA/eight updates, unchanged frozen weights and adapter-only reload pass.
- [x] Weight-only INT8 passes: NLL+0.147897, state220,317,635 bytes versus538,060,032
  FP32 parameter bytes. Dynamic activation per-channel variant remains failed.
- [x] All three stages pass in actual CPUQuota100%/MemoryMax2GiB/no-swap/TasksMax128
  unit: peak1,719,111,680 bytes, zero OOM kills and zero swap, wall41.47s.
- [x] Add bounded explicit checkpoint preparation, digest verification, parent-owned
  scratch cleanup and fail-closed numerical/policy reports; no install/import downloads.

Contract and previous neural compatibility tests:14 passed in4.24s. Full source,
installed-wheel and hosted validation are recorded below when complete. Raw report
(including failed dynamic variant), exact data limits and primary source attribution:
../PRETRAINED_CPU.md and ../benchmarks/2026-11-23-pretrained-135m.json.
Eight short evaluation windows are functional/numerical checks, not a general
language benchmark. Billion/GPU/other architecture/public deployment/physical old-PC
acceptance remains target-dependent and unchecked. Weight artifacts remain only
under workspace artifacts/nil/models; the SDK bundles code/help/reports, not models.

Pretrained follow-on installed acceptance: same three stages pass from regular
site-packages NIL under actual2GiB/no-swap/one-CPU limits, kernel peak
1,705,091,072 bytes, zero OOM kills, wall44.61s. The current raw report records
that installed run and retains the failed dynamic configuration. Installed
Torch/native/service/preparation profile:131 passed, zero skips, three examples.
Full neural/RL source suite:1110 passed/30 explicit skips in119.76s; final
preparation/loading/quantization guards:13 passed. The full run predates the three
new preparation regressions and final complex-dtype rejection; focused checks
and hosted tests cover the final guard paths. No mandatory dependency changed.

Final pretrained snapshot93d8937 passes base45151221151 (9cells),
backend45151221178 (10cells) and full SDK45151221134. All204 Python sources match
the regular wheel; ZIP hashes and updated documentation links verify. Fresh
base installation still adds nil-sdk alone, with no model or compiled payload.
The actual pretrained snapshot stays outside the distribution. Final runtime
updates were published only on the already approved verification branch.

</details>

---

## Native CPU and NVMe training workstream

### NIL native CPU and NVMe training backlog

Start here for the independent training runtime. This is the implementation queue for CPU and NVMe work in the [master backlog](TODO.md). The [runtime design](CPU_NVME_DESIGN.md) defines the invariants and the [runbook](CPU_NVME_RUNBOOK.md) defines the evidence required to close each milestone.

### First release boundary

Train one decoder-only Transformer from a pinned local dataset using NIL-owned CPU kernels. Ship a RAM-only mode and an NVMe mode that puts Adam's two moment arrays on disk. Both modes load a committed checkpoint, resume from the same sample, and export a model that runs on a fresh NIL install. Use a single Linux x86-64 host and a local NVMe filesystem as the first acceptance target. Keep Apple Silicon as a development target and add supported wheel targets after verifying each one.

In the first storage mode, weights, gradients, and the active computation must fit in RAM. The measurable capacity win is a model whose **complete training state** exceeds the RAM cap but whose active state fits. Parameter streaming is a separate milestone for models whose weights or gradients exceed RAM. Performance claims name the workload, training precision, CPU, storage, and GPU comparison hardware.

### Staffing and dependencies

| Milestone | Planning range | Main dependency |
| --- | --- | --- |
| M0 baseline and recipe | 1–2 engineer-weeks | Linux CPU/NVMe machine and a small reproducible dataset |
| M1 native FP32 training | 6–12 engineer-weeks | C/kernel and numerical testing expertise |
| M2 optimizer offload | 3–6 engineer-weeks | Working native optimizer and access to a measured NVMe target |
| M3 recovery and beta release | 3–6 engineer-weeks | Installed-wheel CI and repeated Linux fault and soak runs |
| M4 beyond the first RAM envelope | 2–6 engineer-months for one additional scale target | Profiles establishing how much state and traffic can be eliminated |
| M5 initial framework and TPU interoperability | 2–6 engineer-months for one supported graph and TPU target | Stable execution boundary, provisioned TPU, and compiler/runtime expertise |

These are planning ranges for the scoped deliverables. Re-estimate after M0. Dataset and benchmark work can overlap with CPU implementation. Start checkpoint schema and crash testing alongside the first file-backed optimizer so recovery requirements shape the implementation.

### Existing code and gaps

| Area | What to reuse | Gap to close |
| --- | --- | --- |
| CPU tensors and autodiff | [FP64 eager tensor and gradient engine](../../nil-sdk/nil/_native_tensor.py), [CPU matmul extension](../../nil-sdk/nil/_kernels/cpu.c), [storage prototype](../../benchmarks/prototypes/measure_fp64_storage.py) | Contiguous typed storage through the whole hot path, FP32 kernels, allocation budgets, and prebuilt wheels |
| Training | [Native models and optimizers](../../nil-sdk/nil/native.py), [SequenceTrainer](../../nil-sdk/nil/_native_sequence.py), [tiled attention](../../nil-sdk/nil/_native_attention.py) | Streaming dataset, fixed-memory training step, chunked optimizer updates, and budget-aware scheduling |
| Input | [Dataset manifests](../../nil-sdk/nil/datasets.py), [Torch-backed JSONL streams](../../nil-sdk/nil/data/_stream.py) as behavior references | Backend-free token shards, split manifests, and resumable cursor with bounded cache and shuffle |
| Storage and recovery | [Native artifact publication](../../nil-sdk/nil/_native_artifact.py), [sequence resume tests](../../nil-sdk/tests/test_native_sequence.py) | Binary shards, bounded I/O, storage budgets, durable manifests, recovery, and large-artifact export |
| Evidence | [Native CPU benchmarks](../../BENCHMARKS.md), [Linux resource acceptance](../../scripts/accept_low_resource.py), [wheel verifier](../../scripts/verify_core_install.py) | Matched training benchmarks, actual NVMe and page-cache evidence, and a release-candidate test from a wheel |
| Portability | [Runtime device selection](../../nil-sdk/nil/runtime.py), [Torch compilation adapter](../../nil-sdk/nil/training/_compile.py) as integration references | Owned native device and executable contracts, graph import, and a verified TPU backend |

### M0 — Establish the baseline

- [x] **CPU-01 · Pin the development target and training recipe.** The [versioned smoke recipe](../../benchmarks/budgets/native-decoder-smoke.json) pins a synthetic token cycle, disjoint sequence lengths, model, optimizer, shuffle seed, and held-out loss threshold. The [FP64 report](../benchmarks/native-decoder-fp64-baseline.json) identifies the Apple M5 development host. Linux x86-64 with local NVMe is the release target. Provisioning that host and pinning a real licensed corpus remain CPU-03 and CPU-11 acceptance work.
- [x] **CPU-02 · Repeat the existing native evidence.** A fresh offline wheel passed install/uninstall verification. Eager and C-matmul FP64 runs passed the loss and byte-identical resume gates. The [FP64 report](../benchmarks/native-decoder-fp64-baseline.json) includes per-step forward, backward and optimizer timings, plus the existing matmul benchmark against its NumPy oracle.
- [ ] **CPU-03 · Characterize the disks and baselines.** Local work is complete. The [CPU-03 evidence](../benchmarks/cpu-03-local-storage-and-references.json) contains 36 bounded sequential and mixed APFS passes at two chunk sizes and three fresh-process PyTorch CPU decoder runs at the pinned loss threshold. The direct Linux NVMe and matched CUDA probes returned `target_blocked`. Run those same probes on the target hardware to close the gate.
- [x] **CPU-04 · Land the benchmark report contract.** The [decoder runner](../../scripts/benchmark_hybrid_transformer.py) reports stage timings, raw repetitions, logical scratch bytes per step, process peak RSS, and Linux cgroup v2 snapshots when available. The [pinned budget](../../benchmarks/budgets/hybrid-transformer-local-gate.json) ties acceptance to the recipe, finite ordered validation results, correct I/O accounting, throughput, elapsed time, and resource limits. The [contract report](../benchmarks/cpu-04-decoder-contract.json) records 18 passing local trials and a live Linux cgroup collector check. Tests cover missing or malformed evidence and budget failures. [Acceptance procedure](CPU_NVME_RUNBOOK.md#gate-the-decoder-benchmark)

**Exit gate** — One reproducible recipe, a checked FP64 baseline, and a recorded test host and storage profile. Reports distinguish hardware measurements from estimates.

### M1 — Own the CPU training hot path

- [x] **CPU-05 · Add contiguous, owned FP32 storage for the matrix path.** [`Tensor(dtype='float32')`](../../nil-sdk/nil/_native_tensor.py) uses owned four-byte buffers, checks narrowing and shapes, and round-trips through the existing tensor archive. Tested copies, finite values, mutation versions, and bounded shape acceptance. FP64 remains the default.
- [x] **CPU-06 · Accept compiled FP32 matrix forward and backward.** The [C kernel](../../nil-sdk/nil/_kernels/cpu.c) computes rank-2 matmul, both pullbacks, and gradient accumulation directly on buffers. [Native CPU tests](../../nil-sdk/tests/test_native_cpu.py) cover FP64-reference parity, FP32 rounding, tails, shared leaves, invalid buffers and transactional failure. The Apple M5 compiled path passed from a fresh wheel.
- [x] **CPU-07 · Land the decoder operator set.** [The FP32 decoder](../../nil-sdk/nil/native.py) runs embedding gather/scatter, layout, residuals, `tanh`, normalization, dense or tiled causal attention, and cross-entropy with first-order backward. The [decoder tests](../../nil-sdk/tests/test_native_causal_lm.py) cover mixed-length loss masking, tied and untied heads, parameter restore, and all parameter gradients. The [runbook](CPU_NVME_RUNBOOK.md#verify-the-fp32-decoder-against-fp64) records scope, memory needs and matched FP64 tolerances.
- [x] **CPU-08 · Bound the step's temporary allocations (logical native-storage gate).** `CausalLM.estimate_training_bytes()` accounts for parameters, gradients, optimizer state, layer activations, attention workspace and queued token IDs. `SequenceTrainer(memory_budget_bytes=...)` rejects before dataset copies or forward work. Backward releases its graph; attention tiling bounds score workspace. Native optimizer updates retain staging buffers to preserve all-or-nothing commits. The [CPU-08 report](../benchmarks/cpu-08-memory-preflight.json) records outside-process peak RSS for four smoke workloads. RSS is reported separately because interpreter and runtime overhead varies by host; this gate is not a whole-process RAM guarantee.
- [x] **CPU-09 · Keep optimizer updates native and chunkable.** Adam now supports uniform FP32 and FP64 leaves, global clipping before staged updates, bias correction, weight decay, checkpointed step count and bounded chunk loops. Tests compare multiple FP32 updates and moments against FP64 and Torch FP32 references within tolerance, and verify optimizer resume. The FP32 CausalLM path still requires its explicit compiled CPU kernel.
- [x] **CPU-10 · Feed token shards without a framework import.** [`TokenShardDataset`](../../nil-sdk/nil/data/native_tokens.py) reads versioned JSONL shards with tokenizer ID, split, vocabulary, sequence/token counts and per-shard SHA-256. It validates all rows before use and streams one row at a time through a deterministic bounded shuffle buffer. [`SequenceTrainer`](../../nil-sdk/nil/_native_sequence.py) checkpoints the manifest digest and reconstructs its sample cursor from seed and completed steps; existing in-memory inputs remain supported. Integrity, fresh-process dependency-free import, deterministic resume and failed-update cursor tests pass.
- [x] **CPU-11 · Pass a full RAM training run.** [`benchmark_native_shards.py`](../../scripts/benchmark_native_shards.py) trains the pinned shard recipe with the compiled FP32 path, validates and exports/reloads the model, and records the kernel and recipe hashes. It reached loss 0.06428791 versus 0.06428793 in FP64, had no fallback entries, and measured 1.09× faster steps than the recorded compiled FP64 reference. Raw report: [CPU-11 shard run](../benchmarks/native-decoder-shard-fp32.json).

**Exit gate** — Fresh-wheel native CPU training learns on held-out data and exports a reloadable model. The reference and compiled CPU paths have explicit parity tests.

### M2 — Train with optimizer state on NVMe

- [x] **CPU-12 · Calculate capacity before allocating.** [`plan_capacity`](../../nil-sdk/nil/_native_offload.py) accounts for aligned moment files, five chunk buffers, RAM training estimate, checkpoint/staging generations and explicit headroom. `FileBackedAdam` requires RAM/disk limits and rejects before creating scratch. It exposes the plan and observed logical/allocated file high-water marks.
- [x] **CPU-13 · Add a synchronous file-backed optimizer store.** [`FileMomentStore`](../../nil-sdk/nil/_native_offload.py) uses two private 4 KiB-aligned FP32 moment files, checked positioned I/O with complete short-read/write loops, fsync, disk-space preflight and exclusive directory ownership. It calls `posix_fallocate` where available and records `ftruncate` otherwise; Linux reservation behavior still needs the CPU-16 host check. `FileBackedAdam` uses it while resident Adam remains supported.
- [x] **CPU-14 · Update one chunk at a time.** `FileBackedAdam` computes global clipping before tiled updates, uses bounded read/update arrays, synchronously writes both moment tiles and weights, then advances its step after flush. Any partial failure poisons the optimizer and trainer; recovery loads the previous complete checkpoint and discards scratch. Tests match resident Adam over three updates, cover a one-element final tile, and inject a mid-update storage failure to verify cursor rollback and checkpoint recovery.
- [x] **CPU-15 · Add bounded I/O overlap (hybrid benchmark scope).** [`benchmark_hybrid_transformer.py`](../../scripts/benchmark_hybrid_transformer.py) compares synchronous and pipelined Adam, uses bounded queues and reusable tiles, waits for tile I/O before reuse, and drains worker futures before completing an update. CPU parity and ordering are covered by [`test_hybrid_transformer_benchmark.py`](../../nil-sdk/tests/test_hybrid_transformer_benchmark.py) and the [pipeline smoke report](../benchmarks/hybrid-transformer-pipeline-smoke.json). This does not implement overlap in the independent native CPU/NVMe runtime; that remains a separate CPU-15 follow-up.
- [ ] **CPU-16 · Demonstrate a genuine capacity win.** Under the same Linux cgroup RAM cap with swap disabled, run both storage modes on one recipe. RAM-only must fail preflight with the required bytes. NVMe must reach the agreed loss target within memory and disk budgets. Capture file-backed memory and actual device I/O so a warm page cache cannot stand in for storage.
- [ ] **CPU-17 · Set operational limits.** The current native store has free-space preflight, exclusive scratch-directory ownership, full-transfer loops, and cleanup, but acceptance still needs injected slow/short/disk-full/cancel failures, competing-writer and failure-cleanup tests, sustained-write projections, and explicit per-run disk/log limits. Linux device write-rate evidence remains part of the hardware run.

**Exit gate** — One useful run succeeds under a measured RAM cap because it uses NVMe. A separate both-fit comparison reports the throughput cost or benefit of offload.

### Hybrid training comparison

This workstream uses Torch/CUDA to establish a reference for one causal Transformer while NIL's independent CPU runtime proceeds through CPU-08 and CPU-09. Keep GPU forward/backward identical across modes. Change optimizer placement and require each run to reach the same held-out loss threshold. [Benchmark procedure](CPU_NVME_RUNBOOK.md#run-the-hybrid-transformer-comparison)

- [x] **HYB-01 · Pin the first comparison recipe.** The [smoke recipe](../../benchmarks/budgets/hybrid-transformer-smoke.json) fixes the decoder, inputs, seed, batch order, evaluation cadence, and held-out loss target. The runner can also consume larger rectangular pretokenized train/validation splits.
- [x] **HYB-02 · Add three optimizer placements and validate the update boundary.** The [reference runner](../../scripts/benchmark_hybrid_transformer.py) uses fused Torch Adam for CUDA-resident training and a synchronous, bounded CPU Adam updater for RAM or file-backed moments. CPU tests check both host modes against Torch Adam across multiple updates and compare all three at the same loss target. Record the runtime and Linux scratch block device for CUDA runs.
- [ ] **HYB-03 · Publish the first CUDA and NVMe benchmark.** Use one named Linux NVIDIA host with a direct NVMe volume and a larger pinned local dataset. Run at least three fresh starts per placement. Publish time and useful tokens to validation target, peak GPU and host RAM, process and device I/O, and measured storage stalls. Record insufficient-memory cases as capacity results.
- [x] **HYB-04 · Implement bounded overlap and CPU parity.** The [pipeline implementation](../../scripts/benchmark_hybrid_transformer.py) queues completed leaf gradients from backward, stages them through two pinned CUDA buffers, and prefetches the next SSD moment tile on a separate worker. CPU Adam updates a host weight shadow until the backward stream barrier, then publishes weights before the next forward pass. The [CPU report](../benchmarks/hybrid-transformer-pipeline-smoke.json) records six identical paired validation histories. Tests cover identical optimizer state, ordering, and failed scratch reads. **Hardware acceptance remains open** until real CUDA/NVMe parity and a timeline confirm overlap. Dataset input prefetch remains a separate optimization. [Pipeline procedure](CPU_NVME_RUNBOOK.md#compare-pipelined-and-synchronous-optimizer-updates)
- [ ] **HYB-05 · Compare against tuned baselines at both-fit and limited-memory settings.** Include tuned GPU-resident Torch/CUDA and one established CPU/NVMe optimizer offload baseline. Use matched data, precision, batch, stop threshold, and evaluation cadence. Report measured GPU idle time, time to quality, peak tier usage, and optional energy or cost independently. Claim a speedup only for the tested setup.
- [ ] **HYB-06 · Move the selected policy into NIL's native runtime.** Reuse the buffer and recovery contracts from CPU-09 through CPU-19, implement an NVIDIA device backend, and gate asynchronous or automatic tier placement on real hardware and checkpoint recovery tests.

**HYB-03 and HYB-04 hardware status** — The paired CUDA invocation exited with `target_blocked` before any trial on the Apple M5 host. GitHub reported zero repository-level self-hosted runners. Organization runner visibility requires additional permissions. The [preflight report](../benchmarks/hybrid-transformer-nvidia-nvme-preflight.json) records the exact runner, recipe, and blocked result. Keep both gates open until a Linux NVIDIA host and direct NVMe scratch volume are available.

### M3 — Make interruption and releases routine

- [x] **CPU-18 · Publish binary checkpoints.** `SequenceTrainer.save_binary()` writes bounded little-endian FP64 shards and an exclusive versioned manifest containing model/optimizer formats, tensor shapes and lengths, shard digests, data identity, resumable cursor, seed-derived shuffle configuration, committed step, and execution config. `SequenceTrainer.load()` accepts both binary directories and legacy JSON files. Corrupt/truncated shard detection and exact optimizer/model continuation have a focused self-check in `test_native_sequence.py`. Export inference weights independently with the existing `nil.native.save(model, path)` API; it serializes model state without optimizer scratch.
- [ ] **CPU-19 · Prove recovery at every write boundary.** Test kill/restart before and after each commit, missing or truncated shard, corrupt manifest, low disk, cancellation, and a competing writer. Require the last committed generation to remain usable. Verify exact resume in the declared deterministic configuration and tolerance-based resume where documented. Record process-kill and physical power-loss evidence independently.
- [ ] **CPU-20 · Ship one user-facing workflow.** Extend [offline native help](../../nil-sdk/nil/_help/native/help.md) and build a runnable local example for prepare, preflight, train, inspect, resume, evaluate, export, and inference. Include minimal fixtures and an operator runbook for tuning, moving checkpoints, errors, retention, and safe cleanup.
- [ ] **CPU-21 · Verify installed wheels and release evidence.** Add the compiled kernel to eligible wheels through the [package configuration](../../pyproject.toml) and update [wheel verification](../../scripts/verify_core_install.py) to allow and validate the intended binary on those targets. Test fresh install, unsupported ISA/platform handling, migration, uninstall, and an offline run with no ML framework imports. Apply the [release process](../RELEASING.md) to the exact tested wheel.
- [ ] **CPU-22 · Run the soak and publish the support matrix.** Exercise repeated resume, retention, and steady-state writes over a declared long run. Publish quality, end-to-end timing, I/O and memory raw reports for each accepted OS/ISA/filesystem/device. Ship the CPU/NVMe beta after the declared targets meet the gates.

**Exit gate** — A clean install completes and recovers the training pipeline using the documented RAM and disk limits.

### M4 — Scale the working set and performance

- [ ] **CPU-23 · Tune end-to-end throughput.** Use profile evidence to rank SIMD or matrix instructions, threading, NUMA locality, attention workspace, queue depth, cache retention, and kernel fusion. Compare compile/setup cost and steady-state throughput. Add BF16 with declared accumulation and optimizer precision only after FP32 acceptance.
- [ ] **CPU-24 · Support weights or gradients that exceed RAM.** Prototype one streamed decoder block and measure reuse across microbatches and backward. Specify residency, recomputation, stale-write protection, shard scheduling, and global update semantics before scaling. Admit the feature only if a real model exceeds the earlier active-RAM envelope and still passes the time-to-quality gate.
- [ ] **CPU-25 · Scale one axis at a time.** Increase model size, sequence length, or token budget in separate trials. Prove a meaningful cost, memory, or speed result on a named CPU/GPU pair at matched quality. Add extra CPU targets and multi-host execution only after single-host measurements establish where the bottleneck lies.

### M5 — Make it a runtime across frameworks and TPUs

For the broader single-GPU backend and CUDA-competitiveness path, see the ordered [GPU runtime roadmap](TODO.md#gpu-runtime-and-cuda-competitiveness-roadmap). This section tracks the narrower executable/StableHLO/TPU milestones.

- [ ] **CPU-26 · Define a native executable boundary.** Specify buffers, devices, layouts, moves, executable inputs/outputs, synchronization, error reporting, and lifetime. Lower the existing CPU recipe from a small fixed-shape graph and compare outputs, gradients, updates, and memory with eager mode.
- [ ] **CPU-27 · Execute a declared StableHLO subset.** Publish one versioned training-step artifact with explicit weights, optimizer state, loss and gradients or updates. Exercise it with an external producer and list supported operations and shape constraints. Reject unsupported operations at load. Publish equivalence tests and end-to-end compile/run timings.
- [ ] **CPU-28 · Bring up one real TPU target through PJRT.** Pin plugin and ABI versions, test device discovery and transfers, then run a forward, backward and optimizer step and a checkpoint continuation on physical hardware. Track host RAM/NVMe traffic and TPU HBM separately. Measure host-to-device transfer and time-to-quality.
- [ ] **CPU-29 · Accept framework compatibility per recipe.** Test one JAX or PyTorch/XLA-produced graph through the NIL execution boundary. Add a second producer only after the first recipe is stable. Document what's supported across each training graph, pre/postprocessing, artifacts and device, including version and numerical differences.

#### Kernel performance work

Keep the Python API, model definition, validation, and training orchestration. Move profiled elementwise and matrix work behind the existing native extension boundary; use C or C++ based on implementation fit, not as a performance claim by itself. Every item uses the pinned recipe, records raw stage timings and peak memory, and passes existing numerical and exact-resume gates. Compare compiled and reference paths on the same host and report compile/setup separately from steady-state training.

- [ ] **CPU-30 · Pin a stage-level performance baseline.** Profile forward, backward, optimizer, data, checkpoint, and total step on the existing native decoder recipe in FP64 reference and compiled FP32 paths. Record parameters, tokens, CPU, compiler/build flags, kernel selection, median and tail latency, and peak RSS. Use profiling evidence to order later kernel work.
- [ ] **CPU-31 · Keep dense tensors native through matmul and gradients.** Remove repeated Python-list conversion from the hot compiled path and add native-buffer matmul plus both backward products for supported dtypes. Preserve checked shape, finite-value and overlap validation. Require output, gradient and training-loss parity, exact resume, and a measured end-to-end gain against CPU-30.
- [ ] **CPU-32 · Fuse native Adam updates.** Move clipping, moment updates, bias correction and parameter writes into a bounded compiled operation with staged all-or-nothing publication. Cover RAM Adam first and retain chunked file-backed behavior. Require multi-step parity with the reference optimizer, failure atomicity, bounded working memory, and an end-to-end gain on the pinned recipe.
- [ ] **CPU-33 · Compile remaining measured decoder hotspots.** Add attention/softmax, normalization and cross-entropy kernels only where CPU-30 profiles show material Python or allocation cost after CPU-31/32. Keep the Python reference for parity. Require per-op and whole-step speed reports, gradient parity, finite/error-path coverage, and no regression on the pinned supported shapes.

### First implementation PR

CPU-01, CPU-02, and CPU-05 through CPU-10 are complete for the local development slice. CPU-03 still needs real Linux NVMe measurements. CPU-08's logical storage estimate and process RSS have distinct meanings, as recorded in its runbook section.

Post each change with the issue ID, changed modules, reproduction command, report location and remaining gates. The order above is architectural, with recovery design beginning alongside the first mutable storage prototype. Estimates should follow the first measured training and I/O profiles. Treat full CPU/TPU portability and complete framework replacement as separate release tracks with their own target lists.

---

## GPU runtime and CUDA competitiveness roadmap

### NIL GPU runtime and CUDA competitiveness roadmap

This roadmap defines a practical path from NIL's native CPU runtime to GPU training. It targets a useful, reliable NIL-owned runtime interface and measured workload competitiveness. It does **not** assume NIL can replace NVIDIA's CUDA ecosystem or match every CUDA workload. CUDA-level portability, tooling, and performance are separate long-term goals.

### Success criteria

Before implementation, choose one workload and one GPU target. For that workload, success means:

- A fresh NIL install runs training and inference without users rewriting their model around a different framework API.
- Forward values, gradients, optimizer updates, checkpoint continuation, and validation quality meet declared tolerances against a trusted reference.
- The benchmark reports time to the same quality target, steady-state throughput, peak device and host memory, startup/compile time, transfer traffic, and failures.
- The GPU path beats the NIL CPU path on at least one declared workload, and its gap to a tuned CUDA framework baseline is published without generalizing beyond the tested hardware and recipe.
- Unsupported operations or hardware fail clearly before training, with no silent CPU fallback on a path declared as GPU execution.

### Stage 0 — Pick the target and narrow the claim

- [ ] Choose one hardware vendor and one physical GPU target. Record model, VRAM, host CPU/RAM, interconnect, driver, OS, compiler/runtime versions, and power limits.
- [ ] Choose one training recipe already supported by NIL: model, data, tokenizer, sequence length, batch, precision, optimizer, seed, evaluation set, and quality threshold.
- [ ] Establish a trusted reference run in a mature framework on the same GPU. Record raw repeated runs and time to the fixed quality target.
- [ ] Separate three claims in reports: model fits and runs, model trains faster than NIL CPU, and performance compares favorably with a tuned CUDA framework.
- [ ] Decide whether the first target is NVIDIA CUDA, AMD ROCm, or another vendor runtime. Do not claim one backend represents all GPUs.

**Gate:** Frozen recipe and reproducible reference report; hardware and software versions recorded.

### Stage 1 — Define NIL's GPU boundary

- [ ] Specify device identity, owned buffers, dtype, shape, strides, layout, allocation lifetime, host/device transfer, stream/queue, event, synchronization, and error contracts.
- [ ] Define which operations are asynchronous and where an API call guarantees completion. Prevent buffer reuse or checkpoint publication before consumers finish.
- [ ] Specify unsupported-operation behavior, device loss, out-of-memory behavior, and cleanup after failed work.
- [ ] Add backend discovery and capability reporting without importing a heavyweight framework on the CPU-only path.
- [ ] Keep the backend interface small: allocate/free, copy, launch, synchronize, query capabilities, and report errors. Avoid a general compiler IR until one fixed graph needs it.

**Gate:** Interface document and CPU mock/reference contract tests; no vendor implementation required yet.

### Stage 2 — Bring up one GPU backend

- [ ] Add an optional backend package/build that does not break CPU-only installs.
- [ ] Initialize the device, allocate and release buffers, copy host-to-device and device-to-host, launch a trivial kernel, synchronize, and report device identity.
- [ ] Test non-contiguous and invalid buffers, repeated allocation, concurrent streams/queues if supported, out-of-memory, cancellation, and device errors.
- [ ] Prove CPU-only import and use do not load the GPU runtime or require a GPU SDK.
- [ ] Add a clean-install check on the exact supported wheel and an explicit unsupported-platform error.

**Gate:** Small end-to-end executable runs on physical hardware from a clean install and returns correct data.

### Stage 3 — Implement the first training kernel set

Implement only operations used by the chosen recipe. Keep CPU reference operations for comparison.

- [ ] Dense matrix multiply and its two gradient products with supported layouts, dtype, and accumulation rules.
- [ ] Elementwise add, residual, activation, and gradient accumulation.
- [ ] Reduction, normalization, and cross-entropy forward/backward.
- [ ] Embedding gather/scatter and token-loss masking if the selected recipe needs them.
- [ ] Attention forward/backward, first using a bounded correct implementation, then a tiled/fused kernel after profiling.
- [ ] Add fused optimizer update only after separate kernels are correct and profiling shows launch or memory traffic warrants fusion.
- [ ] Validate finite values, overflow, index bounds, shape limits, aliasing, and output-buffer writes at the trust boundary.

**Gate:** Per-operator output and gradient parity against the NIL CPU reference, boundary tests, sanitizer/debug checks where available, and repeatable kernel timings.

### Stage 4 — Execute a complete training step

- [ ] Run forward, loss, backward, optimizer update, and evaluation on GPU for one fixed-shape recipe.
- [ ] Keep parameters and optimizer state resident where possible; make every host/device transfer explicit and count bytes.
- [ ] Define deterministic mode, random-number ownership, reduction order, accumulation precision, non-finite behavior, and acceptable nondeterminism.
- [ ] Verify multiple optimizer updates and compare model quality, not only a single operator result.
- [ ] Add synchronization only at real dependencies; avoid global device barriers in the hot path.
- [ ] Reject an unsupported operator before the first update. Report every kernel and fallback selected.

**Gate:** Same validation threshold as reference, gradients and updates within declared tolerances, and successful exact or documented tolerance-based continuation.

### Stage 5 — Add memory planning and checkpoint safety

- [ ] Estimate parameter, gradient, optimizer, activation, workspace, staging, and checkpoint memory before allocations.
- [ ] Bound temporary buffers and reuse them only after recorded device events complete.
- [ ] Handle GPU out-of-memory without advancing the committed training step or corrupting the last checkpoint.
- [ ] Save model, optimizer, cursor, RNG, execution config, backend/kernel versions, and data identity. Validate all metadata before restoring.
- [ ] Test interruption around every checkpoint publication boundary and recovery from missing, truncated, and corrupt data.
- [ ] Export inference weights separately from training optimizer state and verify load on a clean install.

**Gate:** Resource plan is respected; interrupted runs recover at the last committed step and continue under the declared numerical policy.

### Stage 6 — Measure and tune end-to-end

- [ ] Benchmark several fresh runs after warmup; publish raw samples and median/tail time per step and time to the quality target.
- [ ] Separate install, compilation, graph setup, data loading, transfer, forward, backward, optimizer, evaluation, and checkpoint time.
- [ ] Record GPU utilization, peak VRAM, host RAM, transfer bytes, kernel launches, and idle/stall time using vendor tools.
- [ ] Compare first with NIL CPU, then with a tuned mature framework using identical data, precision, batch, seed policy, and target quality.
- [ ] Optimize the largest measured bottleneck: kernel fusion, tiling, layout, launch count, transfer overlap, or precision. Keep a change only if whole-step results improve without violating parity or memory gates.
- [ ] Publish negative results and regressions as well as wins. Do not extrapolate beyond the tested model, device, and software versions.

**Gate:** Reproducible end-to-end report with a declared advantage over NIL CPU on the target workload and an honest measured comparison to the tuned reference.

### Stage 7 — Make the backend usable

- [ ] Provide a minimal example for device selection, training, evaluation, save, resume, and inference.
- [ ] Document supported operations, shapes, dtypes, devices, numerical differences, known limits, and troubleshooting.
- [ ] Add backend diagnostics that show device, selected kernels, memory plan, transfers, and checkpoint generation.
- [ ] Add wheel/CI coverage for each explicitly supported OS, architecture, driver/runtime combination. Keep unsupported combinations explicit.
- [ ] Run a long training/resume soak and record device resets, leaks, memory growth, checkpoint reliability, and sustained performance.

**Gate:** Another developer can install, run, interrupt, resume, and reproduce the accepted recipe using only the documented workflow.

### Stage 8 — Expand carefully

- [ ] Add another model family only after its full training graph is specified and profiled.
- [ ] Add mixed precision only with explicit accumulation, optimizer precision, overflow handling, parity, and quality gates.
- [ ] Add multi-GPU communication only after one GPU is stable; specify collectives, topology, synchronization, failure, and restart semantics.
- [ ] Add a second vendor backend only through the same interface and with its own physical hardware evidence.
- [ ] Consider graph capture or a compiler/IR after fixed-shape profiling shows dispatch overhead is material and the graph boundary is stable.
- [ ] Reassess whether a proprietary compiler/runtime is justified by concrete workloads; avoid recreating drivers, debuggers, profilers, libraries, and a general compiler stack without sustained engineering resources.

**Gate:** Each added target independently passes correctness, reliability, and performance acceptance. No backend inherits another backend's performance claim.

### Parallel track — CPU/NVMe capacity

Continue the [CPU/NVMe backlog](TODO.md#native-cpu-and-nvme-training-workstream) independently. Its goal is to train under constrained RAM by using storage tiers; it is not a substitute for GPU compute and does not establish CUDA competitiveness. Measure time to quality and capacity separately.

### What would make NIL CUDA-like?

A small vendor backend can make NIL a GPU-using framework. CUDA-like breadth is much larger: compiler/toolchain, device runtime, numerical libraries, kernel ecosystem, profilers/debuggers, packaging, multi-GPU collectives, hardware support, and years of tuning. Treat that as a separate multi-year program with explicit staffing, target hardware, and compatibility policy. The first meaningful success is one dependable NIL GPU training recipe with transparent measurements.

---

## Efficient learning and compact intelligence roadmap

### NIL efficient-learning and compact-intelligence TODO

Updated 2026-11-24. Status is acceptance-based. Research hypotheses and hardware
requests remain open until measured evidence exists. This plan supplements the
[32-area master](TODO.md), never replaces its unchecked requirements. See the
[readiness audit, protocols and scope](../RESEARCH_READINESS.md).

### P0 — Establish the actual framework boundary

- [x] **R001** Audit the seven proposed compact-intelligence directions against
  actual SDK interfaces; document local support and distributed/profile gaps.
- [x] **R002** Define capacity versus speed, parameter count versus compute, dense
  versus MoE and native implementation versus optional integration distinctions.
- [x] **R003** Define experimental score/resource reporting and staged scale gates;
  do not describe 10–20B-to-1T capability equivalence as an implemented feature.
- [x] **R004** Run and record the small offline shared-model/distillation readiness
  recipe with seeds 7/11/19, real updates, reload and exact resume/gradient tests.
  [Recorded smoke evidence](../benchmarks/2026-11-24-compact-readiness.json): 10 tests
  passed; distillation did not improve on the ordinary shared student.
- [ ] **R005** Publish a first1M-versus 10M experiment specification with selected
  tasks, pinned data, baselines (including relevant published compact-recursive
  work), margins, seeds and a real resource budget.
- [ ] **R006** Complete research model/data/objective/config/error contracts and
  reusable type hints; preserve existing classical/neural/RL interfaces.
- [ ] **R007** Define portable architecture manifests including block sharing,
  recurrence depth, halting config, tokenizer/processors and schema migrations.
- [ ] **R008** Validate altered objective/teacher/data/architecture rejection before
  model, optimizer, RNG, cache or dataset state mutation on resume.

Exit: local experiments are repeatable and report their limits. Large-model or
multi-host readiness is not inferred from this gate.

### P1 — Reproducible measurement before speed or intelligence claims

- [ ] **R010** Add a versioned research run schema for model/data/code/environment,
  config, raw metrics, random seeds and immutable artifact lineage.
- [ ] **R011** Count unique/activated parameters, shared storage, buffers, packed
  quantized state and all neural components used in the inference system.
- [ ] **R012** Measure training steps/tokens, useful examples, FLOPs with documented
  method, wall time and optimizer work; expose missing measurements explicitly.
- [ ] **R013** Measure process-tree RAM, device allocated/reserved/peak memory,
  I/O and communication; hardware-specific limits require actual devices.
- [ ] **R014** Measure cold/warm inference throughput and median/tail latency with
  fixed context, output, recursion and tool-call budgets.
- [ ] **R015** Integrate energy measurement only on supported instruments/devices;
  track any estimate separately from observed energy and hardware provenance.
- [ ] **R016** Add per-task capability floors, uncertainty/calibration and failure
  reports; define aggregation before testing and retain per-task raw scores.
- [ ] **R017** Add parameter-matched and compute-matched comparisons, seed variation,
  data contamination controls and held-out length/distribution generalization.
- [ ] **R018** Report complete teacher/retrieval/tool/API/index/network costs and
  publish negative results; do not optimize only the score/parameter ratio.
- [ ] **R019** Build a release/research dashboard separating implemented, validated,
  failed, experimental, unmeasured and target-blocked combinations.

Exit: a smaller/slower system cannot be presented as a training-speed win, and a
small denominator alone cannot pass a capability threshold.

### P2 — Recursive computation and adaptive thinking

- [ ] **R020** Implement a versioned recursive attention architecture/recipe with
  explicit state injection, positional/depth encoding and bounded work controls.
- [ ] **R021** Compare shared versus untied blocks at fixed data and declared
  parameter/compute budgets; count all embedding/head parameters.
- [ ] **R022** Validate gradients, initialization, normalization, numerical stability,
  masks and memory at increasing recurrence depths and sequence lengths.
- [ ] **R023** Add learned halting with halt probabilities, residual mass, pondering
  regularization, forced termination and train/eval semantics.
- [ ] **R024** Add per-example/token work accounting and deterministic inference
  ceilings; test empty/completed sequences and batch-dependent halting behavior.
- [ ] **R025** Validate recurrent/halting state checkpoints, exact supported resume,
  cancellation and changed-config refusal before mutation.
- [ ] **R026** Evaluate fixed-depth, recursive and adaptive baselines on held-out
  algorithmic, language and reasoning tasks with at least 3 prespecified seeds.
- [ ] **R027** Publish E1 results, including failures and compute overhead; proceed
  to E2 only if evidence and available budget justify it.

Exit: the small readiness example alone does not establish a new architecture or
adaptive-halting implementation.

### P3 — Distillation, external knowledge and executable reasoning

- [ ] **R030** Generalize the offline-logit recipe into an explicit distillation
  contract: teacher identity, tokenizer alignment, masks and temperature.
- [ ] **R031** Add token/sequence/representation objectives, correct denominators,
  frozen teacher behavior and validated accumulation/precision combinations.
- [ ] **R032** Add bounded versioned teacher caches with provenance, checksums,
  resumable generation, stale-cache rejection and no evaluation leakage.
- [ ] **R033** Compare identical students with/without teacher supervision; count
  teacher training/generation/API cost and report quality retention per task.
- [ ] **R034** Complete retrieval/RAG ingestion, chunking, embedding/index/reranking
  and provenance contracts using existing memory components where suitable.
- [ ] **R035** Validate retrieval freshness, updates/deletes, missing/conflicting
  knowledge, access boundaries, citations and index restart/migration.
- [ ] **R036** Add grounded-answer/retrieval evaluation with fixed corpora and
  compact-model-alone versus retrieval-assisted comparisons.
- [ ] **R037** Complete agent/planning tool schemas, argument/result validation,
  permissions, budgets, deadlines, cancellation and restart/replay contracts.
- [ ] **R038** Add selected calculator/code/logic/search/solver adapters with typed
  errors and independently verified outcomes; test real execution boundaries.
- [ ] **R039** Compare tool-assisted versus tool-free models at explicit latency,
  call and resource budgets; track every external model and store.

Exit: document where capability comes from, including external components;
retrieval or tool access is not a claim of capability stored in student weights.

### P4 — Low-bit execution and alternative architectures

- [ ] **R040** Define ternary/low-bit forward/backward, scaling, rounding and
  optimizer/master-state semantics before training support is advertised.
- [ ] **R041** Implement reference low-bit operators and independently check
  gradients/surrogates, saturation and numerical error against FP baselines.
- [ ] **R042** Define packed storage, serialization/migration and metadata accounting;
  theoretical 1.58-bit entropy must not be reported as actual training RAM.
- [ ] **R043** Add real selected CPU/GPU low-bit kernels with correctness, shape,
  device and measured latency acceptance; no simulated integer speed claims.
- [ ] **R044** Compare from-scratch and adapted low-bit models under declared data,
  compute and fidelity gates; preserve failed quantization configurations.
- [ ] **R045** Add independently scoped recurrent/state-space/hierarchical/sparse
  architecture recipes without making all backends mandatory.
- [ ] **R046** Validate architecture-specific state, masks, gradients, checkpoint
  identity and streaming behavior before comparing capability.
- [ ] **R047** Compare selected alternatives against a strong Transformer baseline
  at equal declared data/compute and report task-specific limitations.

Exit: successful packing or a reference forward is not a useful training kernel
or proof of increased intelligence density.

### P5 — Cross-computer execution by address

An OpenSSH subsystem dispatches independent approved JSON jobs with pinned
host keys, durable IDs, admission limits and local deadline ownership.
Enrollment and revocation use operator-managed SSH keys. Large artifact
transfer, central scheduling, distributed FSDP and two-machine acceptance
remain open. See [SSH worker setup](../DEPLOYMENT.md#ssh-workers-for-independent-experiments).

- [ ] **R050** Define a supported initial topology/backend/OS set and a lightweight
  opt-in worker with explicit pairing/credentials, permissions and revocation.
- [ ] **R051** Add address-based discovery/enrollment plus version/hardware/network/
  storage preflight; no process/network listener starts on normal SDK import.
- [ ] **R052** Add owned remote job lifecycle, bounded logs, dependency manifests,
  authenticated artifact/data transfer and cleanup on cancel/disconnect.
- [ ] **R053** Distribute independent experiments/search/evaluation first, including
  leases, retries, idempotency, resource limits and committed result ownership.
- [ ] **R054** Add real multi-host training launch/rendezvous, rank/device mapping,
  data sharding, deterministic seeds and compatible backend selection.
- [ ] **R055** Support shared/tied parameters and chosen recursive architectures in
  selected distributed strategies; current scoped FSDP rejection remains a gate.
  Add integer token IDs and structured batch support rather than converting all
  input features to float; test repeated blocks separately from aliased names.
- [ ] **R056** Implement shard/checkpoint ownership, coordinated failure handling,
  interruption/rejoin and tested continuation at explicitly defined boundaries.
- [ ] **R057** Measure compute/communication balance and recommend local/distributed
  placement; an extra slow worker must not imply an automatic speedup.
- [ ] **R058** Validate on at least two actual machines; keep same-host multi-process
  tests separate from real network, firewall and host-failure acceptance.
- [ ] **R059** Scope heterogeneous hardware/internet operation as separate later
  targets; measure stragglers, bottlenecks and data consistency before release.

Exit: entering IP addresses is a usable interface backed by actual lifecycle and
security contracts, not a claim that IP addresses alone establish a cluster.

### P6 — Configurable GPU/RAM/SSD budgets and offload

- [ ] **R060** Profile model state, activations, optimizer, data and transfer buffers;
  define independent physical-memory and storage budgets with safety headroom.
- [ ] **R061** Define explicit memory tiers and bounded CPU/NVMe offload adapters;
  never silently enable whole-system swap or describe disk as new physical RAM.
- [ ] **R062** Add asynchronous bounded transfer/prefetch, pinned-memory accounting,
  synchronization and allocator ownership with numerical correctness tests.
- [ ] **R063** Add offload-file locking, integrity, durable checkpoints, disk-full/
  corrupt/read-failure behavior, cancellation and owned scratch cleanup.
- [ ] **R064** Compare in-memory, checkpointed and offloaded training for identical
  results, model capacity, wall time, transfer volume and peak live resources.
- [ ] **R065** Measure actual storage device throughput/endurance implications and
  contention; reject unsafe budgets rather than promise arbitrary capacity.
- [ ] **R066** Accept selected offload configurations on actual target hardware;
  distinguish larger-model feasibility from lower time-to-quality or cost.
- [ ] **R067** Combine distributed/offload only after each contract passes, then
  test aggregate device/host/storage limits and worker-loss recovery.

Exit: no universal speed claim, no “SSD becomes RAM” claim and no configuration-
only acceptance for hardware we do not have.

### P7 — Complete the previously requested missing workflow areas

These remain authorized scope. They support future experiments but do not all
block P0–P2. Keep detailed algorithm requirements in their master-area checklists.

- [ ] **R070** Complete area14 retrieval/RAG workflows and acceptance (R034–R036).
- [ ] **R071** Complete area20 agents/planning execution and acceptance (R037–R039).
- [ ] **R072** Complete area22 probabilistic/causal workflows: selected inference,
  identification assumptions, diagnostics and statistical reference validation.
- [ ] **R073** Complete area23 self/semi-supervised, active, few-shot and continual
  recipes, including held-out data efficiency/forgetting and state recovery.
- [ ] **R074** Complete area16 speech/audio waveform/processors, selected tasks,
  streaming boundaries, metrics, artifacts and real-data acceptance.
- [ ] **R075** Complete area17 video/multimodal sampling/alignment/processors,
  selected tasks, absent/corrupt modalities, artifacts and real-data acceptance.
- [ ] **R076** Complete area21 graph storage/sampling/batching, selected message-
  passing/node/edge/graph tasks, leakage-safe splits and real-data acceptance.

Exit: adding a custom-model example or backend alias does not complete a modality.

### P8 — Scale, packaging and customer value

- [ ] **R080** Run E2–E4 only after lower gates, data access and compute budgets are
  accepted; publish all task/seed and negative results.
- [ ] **R081** Provision real GPU/multi-host/older-PC targets and selected larger
  checkpoints; current host constraints remain unchanged until supplied.
- [ ] **R082** Run E5/E6 with named baseline revisions, total/active parameter counts,
  per-task equivalence margins and full-system compute/resource accounting.
- [ ] **R083** Independently replicate meaningful improvements; publish configs,
  code/data provenance, checkpoints where distributable and reproduction commands.
- [ ] **R084** Verify NIL-only base wheels, lazy imports, offline help/examples,
  source/wheel parity, supported Python/backend matrix and artifact migrations.
- [ ] **R085** Add bounded research modules and help only when reusable interfaces
  are justified; avoid seven separate overlapping engines or mandatory extras.
- [ ] **R086** Validate customer workflows through interviews and paid pilots;
  measure engineering time, task quality, reliability and total operating cost.
- [ ] **R087** Define paid orchestration/support or supplied-compute plans only
  against demonstrated value, service ownership, metering and failure policy.
- [ ] **R088** Keep a dated public scope/results report: no unsupported “1T-level,”
  universal acceleration or zero-overhead promises based on small smoke tests.

### Immediate execution order

R004 → R005–R008 → P1 measurement → P2 recursive/adaptive study. Run independent
job orchestration (P5) and offload design (P6) when their target machines exist.
P3/P4 and the seven missing workflow areas progress through explicit scoped gates;
P8 scale requires prior evidence and resources. This ordering can be revised from
actual experiments and customer feedback, with the revision recorded explicitly.

---

## Detailed engineering phase acceptance ledger

### NIL remaining development phases

The [NIL/Stacc engineering program](TODO.md#nilstacc-engineering-program)
tracks the current Phases 0–13. The sections below retain the earlier
execution and deployment acceptance tracks.

This is the ordered follow-on to TODO.md. A checked implementation task means its
stated software tests passed. Hardware, OS and deployment acceptance are separate
checkboxes: writing a runner or encountering a skip does not pass them. Preserve
NIL-only installation, passive imports, shallow public modules and per-module
help. Existing optional integrations remain available while native work expands.

The expanded [32-area master TODO](TODO.md) now defines the broader framework
backlog and Waves A–E. The numbered phases below retain their concrete existing
implementation and target-acceptance gates; they are not an exhaustive list of
the expanded scope. Start new software work with the master coverage/API audit,
and preserve open hardware/deployment gates while progressing independent tasks.

### Phase 1 — Execution containment and resource budgets (active)

- [x] Add optional Linux process-group RSS monitoring with typed resource-limit
  failure, durable peak/limit evidence and owned descendant cleanup.
- [x] Add explicit cgroup-v2 request configuration and fail-closed preflight;
  invalid-root and actual missing-delegation refusal checks pass. Worker
  attachment and kernel containment passed the delegated-unit acceptance below.
- [x] Test normal completion, limit breach, cancellation, descendant cleanup,
  missing permissions and supervisor survival after client exit.
- [x] Publish a dependency-free platform acceptance runner with required-capability
  preflight; unsupported targets must fail acceptance rather than silently skip.
- [x] Validate worker attachment, kernel memory/swap/group-OOM limits and
  escaped-session descendant cleanup in an owned delegated transient user unit.
  All eight real kernel tests pass; recorded peak reaches the 128 MiB job cap.
- [x] Implement Windows Job Object process-tree ownership, creation-time assignment,
  handle cleanup and portable launch/failure contracts.
- [x] Run actual Windows kernel acceptance on Python 3.10, 3.11 and 3.12;
  installed-wheel acceptance and native Job Object tests passed in hosted CI.
- [x] Run actual macOS timeout/cancel/process-tree acceptance on Python 3.10–3.12.
- [ ] Specify and validate device-specific aggregate GPU memory containment;
  allocator preferences alone must not be advertised as hard GPU quotas.

Exit: publish software and real-platform evidence separately. Full cross-platform
and hard aggregate-memory acceptance remains open until the target checks pass.

### Phase 2 — Performance and older-computer acceptance (local software validated)

- [x] Define small/medium workload sizes and explicit small-profile import,
  latency and peak-RSS budgets; preserve raw samples, host details and backend versions.
- [x] Extend the fresh-process benchmark runner with bounded time, per-sample
  failures, distribution summaries and machine-readable budget decisions.
- [x] Run core/native, classical and neural profiles on the current host.
- [x] Run all three small installed-wheel profiles under real CPUQuota100%,
  MemoryMax1GiB, zero-swap and TasksMax64 limits. Accuracy/learning, latency/RSS
  budgets and zero OOM kills pass in three fresh transient user units.
- [ ] Run the same workload/budgets on an identified ten-year-old PC; publish raw
  samples and compare NIL wrapper overhead against the corresponding backend.

Exit: current-host evidence can pass independently; old-PC certification cannot.

### Phase 3 — Actual CUDA mixed-precision training (runner built; GPU gate open)

- [x] Build a required-device acceptance runner and GPU tests; missing hardware
  refusal is tested on this CPU-only host.
- [ ] Accept actual GPU/driver/Torch reports and positive CUDA test results.
- [ ] Exercise FP16/BF16 learning, overflow/GradScaler adaptation, clipping after
  unscale, accumulation and exact supported checkpoint continuation on GPU.
- [ ] Publish measured memory/latency and unsupported dtype/device combinations.

### Phase 4 — GPU distributed training (target tests built; GPU gate open)

- [x] Add explicit two-GPU DDP/FSDP acceptance cases and per-worker memory
  diagnostics. CPU rank fault/deadline cleanup tests pass; GPU cases remain unrun.
- [ ] Run at least two real NCCL ranks with serial/global-batch parity, uneven
  batches, rank-zero callbacks and exact supported epoch resume.
- [ ] Test failed/hung ranks, timeout, group cleanup and last-valid checkpoint.
- [ ] Publish single-host/device restrictions; expand multi-host only with tests.

### Phase 5 — Large-model sharding

- [x] Implement explicit optional FSDP construction with bounded model/data policy.
  Real two-rank CPU FULL_SHARD, local partition counts and serial parity pass.
- [x] Implement sharded model/optimizer checkpoint publication and recovery.
  CPU exact resume, rank error, publication exception, tamper and data/world
  rejection pass; native partition metadata requires explicit trusted resume.
- [x] Test CPU FP32 distributed save/load and same-world/version contracts.
- [ ] Accept GPU sharded save/load, supported precision and rank failure recovery.
- [ ] Measure actual GPU peak memory with/without sharding and checkpointing.

### Phase 6 — Production service acceptance

- [x] Define a managed single-tenant Linux/CPU target and warm inference budgets
  (four clients, zero failures, observed p95 <=250 ms for the declared affine model).
- [x] Add explicit service lifecycle/systemd examples, TLS/mTLS gateway, protected
  credentials and bounded HTTPS client retries. No additional base dependency.
- [x] Test the managed reference: stalled TLS/body deadlines, framing, native
  worker crash/restart, signal shutdown and 30-second load under real 1 GiB,
  zero-swap, one-CPU and 128-task kernel limits. 3,141 requests, zero failures,
  observed p95 about 91 ms. Public Internet ingress and arbitrary-model SLOs remain open.
- [x] Validate managed-reference observability, secret handling and declared Linux
  CPU deployment matrix. Authenticated counters, periodic/final snapshots,
  descriptor-validated credentials and sanitized CLI failures pass. Public ingress
  and other service targets remain separate acceptance.
- [ ] Accept an actual public-facing or multi-tenant deployment, revocation/
  authorization policy and model-specific reliability targets on its chosen host.

### Phase 7 — Release compatibility matrix

- [x] Define isolated Python 3.10–3.12 base-wheel CI checks on Linux/macOS/Windows.
  Fresh base-wheel installation and execution passed in all nine remote cells.
- [x] Run and publish all nine platform/Python matrix cells.
- [x] Add tested minimum/current classical and Torch CPU profiles and installed
  examples on Linux/Python3.12. All four hosted cells pass; other extras remain open.
- [x] Define manual-only GPU acceptance on explicitly provisioned trusted runners.
  GPU job execution remains pending; no workflow was dispatched by this session.
- [x] Publish verification wheel/bundle artifacts and evidence for all nine passing
  cells; indexed SHA-256 digests and CI retention are recorded. Stable release/tag
  publication is separate; failed first-run evidence is retained.

### Phase 8 — Expand the independent numerical engine

- [x] Define benchmarked stages beyond the existing CPU float64 reference engine:
  N-dimensional shape/stride semantics, dtype policy and parameter/state contracts.
- [x] Implement nonempty rank0–8 tensors, owned shape transforms/slicing,
  axis reductions, batched/vector matmul and scalar/vector/ND SGD/Adam state.
- [x] Add selected dense operators and optimizers with independent numerical
  gradients, persistence and reference-backend parity before expanding further.
- [x] Add bounded COO/CSR, duplicate coalescing, sparse×dense gradients, explicit
  densification and JSON persistence; sparse×sparse/other ranks remain unsupported.
- [x] Add an explicit NIL-owned Linux C matrix/VJP kernel, ABI/hash guards and
  actual workload measurements. Default import/install never compiles or loads it.
- [ ] Add device/kernel management and GPU operators only with real-device tests.
- [x] Map which workflows can run using NIL alone; do not present adapters as
  independent engines or force optional dependencies into base installation.

Phase8 CPU scope is implemented and tested in [the engine contract](../NATIVE_ENGINE.md).
Compiled acceleration currently covers matmul/VJPs, not every operator. The engine
remains bounded float64 CPU; zero-sized tensors and GPU/device execution are open.

### Phase 9 — Broader RL and model compatibility

- [x] Implement/test masked parallel multi-agent collection including terminal
  masks, heterogeneous spaces and recurrent state lifecycle.
- [x] Add a separately scoped centralized-critic multi-agent learning algorithm
  with real environments and multi-seed baseline comparisons.
- [x] Extend exact simulator-state continuation beyond the existing CPU DQN
  contract only for explicitly supported env/wrapper/algorithm combinations.
- [x] Add offline CQL/IQL-style algorithms if required by the declared coverage
  target, with dataset/OOD-action contracts and real held-out learning evidence.
- [x] Broaden RL learning benchmarks beyond the tiny bandit to discrete,
  continuous, recurrent/masked and multi-agent tasks with seed-level intervals.
- [x] Add real bundled-digit classification with INT8/ONNX parity and local
  held-out-document causal training/LoRA/merged reload checks on the CPU host.
- [x] Accept a pinned external134.5M SmolLM2/Llama checkpoint for CPU inference,
  LoRA/adapter-only reload and INT8 weight storage under actual2GiB/no-swap/
  one-CPU limits. Dynamic activation INT8 fails this target's unchanged fidelity
  threshold; weight-only storage passes and is distinguished from INT8 compute.
- [ ] Broaden downloaded pretrained architectures and large-model/quantization
  coverage on declared hardware; local tiny models do not close this target gate.

Phase9 completed contracts are scoped: offline centralized-value AWR with fixed
aligned agents/explicit team returns; discrete CQL (not continuous CQL or IQL);
CPU PPO/A2C ordinary-rollout continuation with flat Box/discrete protocol envs;
five three-seed learning tasks. These do not imply MAPPO, arbitrary simulator
snapshots, partially observed memory learning or general benchmark superiority.

Every phase must update TODO.md with exact commands, outcomes, versions and known
limits before its acceptance checkbox can be closed. Do not infer a percentage
of global library coverage from a constructor count or these phase checkboxes.


### Local batch evidence — 2026-11-22

Phase 1 Linux software and Phase 2 portable software are implemented. Actual
nondelegated-kernel, other-OS, GPU and older-target acceptance remains open.
Initial resource/runners/help acceptance: 24 passed/three explicit skips (two
real-kernel tests without delegation, one unrelated missing Torch test). Later
full-suite and installed-wheel validation is recorded in TODO.md. Raw local
execution and small/medium classical/neural reports plus commands are in
[docs/benchmarks/2026-11-22-phases-1-2.md](../benchmarks/2026-11-22-phases-1-2.md).

Phase 3 is the next ordered development target. This host cannot run its actual
CUDA acceptance; the existing verifier must reject --cuda here. No phase is
closed merely because its runner exists.


Final current batch acceptance: full classical **1045 passed/17 skips**; full
neural/RL **979 passed/15 skips**. Installed execution/resource/runner checks
outside the source tree: **20 passed/three explicit skips**. Installed stdlib
acceptance runner passes actual completion/deadline/cancel/child/RSS checks.
The clean offline base resolver adds only nil-sdk and runs the new RSS path.
195 Python sources match the tested wheel; all 103 help guides and this phase
list ship in the bundle. Other-target acceptance remains unchanged.


### Sharding and target-gate implementation — 2026-11-22

Focused CPU sharding/DDP/runner acceptance: **12 passed**. Includes actual two-rank
FSDP serial parity/exact resume, rank and publication faults, hash/data/world
preflight, DDP hung-worker deadline and caller immutability. New GPU cases are
executable target tests, not GPU passes. The current-host GPU report must fail
with exit 2. CI definitions are unexecuted configurations, not matrix acceptance.
Limits and commands: [docs/benchmarks/2026-11-22-sharding-gates.md](../benchmarks/2026-11-22-sharding-gates.md).


Full classical source acceptance: **1046 passed, 19 optional/target skips**.
Full neural/RL source acceptance: **985 passed, 20 optional/target skips**.
Final bounded-input/help/runner checks validate complex-input rejection and
the public FSDP documentation after the full-suite runs.


Installed initial acceptance outside the source tree: **12 passed**, and the
installed --fsdp example passes actual two-rank training and checkpoint export.
Final recovery handling also permits exporting an already-completed shard epoch
without another optimizer update; the resumable manifest stays at its original
location and the full export is written to the requested new output directory.
The rebuilt distribution is revalidated for that final path below.


Final rebuilt-wheel recovery acceptance outside the source tree: **3 passed**,
including zero-update export of a completed epoch with a valid resumable manifest
reference. Initial installed sharding/DDP/runner suite passed 12 tests; the FSDP
example also passed. Both development environments use the final regular wheel
without adding dependencies. Clean offline installation adds only nil-sdk;
196 Python sources match and 103 help guides remain bundled. Installed offline
help does not load Torch/NumPy/sklearn. CI YAML parses, but no remote jobs were
executed. Hardware/OS/large-model acceptance remains open as listed above.


### Windows containment implementation — 2026-11-22

The Windows backend is implemented using ctypes and CPython _winapi only; no
third-party package is added. Suspended launch/assignment and inherited-handle
policy are documented in docs/WINDOWS_EXECUTION.md. Required Windows acceptance
now replaces the earlier unsupported-feature refusal check in CI. Windows kernel
tests are present, but this Linux host cannot run them. Keep that gate open.


Final creation-time launch contracts/help/runner checks: **20 passed**. Installed
Linux execution/resource/portable-Windows contracts outside the source tree:
**26 passed, three explicit skips**. Installed stdlib execution acceptance passes
including successful/timeout child cleanup and the RSS guard. Fresh offline
installation adds only nil-sdk. Both development environments use the rebuilt
regular wheel; 197 Python sources match and 103 help guides are bundled.
Native Windows acceptance is still unrun; ten real-kernel cases and three Windows
CI cells require a target host. The Linux --require-windows report fails with
exit 2, so portable test success is not mistaken for Windows certification.


### Approved CI and workspace cleanup — 2026-11-23

Published verification branch codex/verify-nil-platforms-20261122 with user approval.
Initial Linux base cells and Torch2.6 CPU development workflow passed. Windows
legacy-code-page CLI output, outdated preinstalled build tooling and macOS
zombie-group signalling exposed failures; targeted fixes are under a second CI run.
No Windows/macOS acceptance is checked before its required tests actually pass.

Workspace validation logs/scratch exports now live under ../artifacts from the
workspace root; audit reports are under docs/audits and planning/checklists under
docs/project. The project root retains README, source/packaging entry points and
standard community files. Old generated outputs were moved with a recovery map,
not deleted. README examples execute successfully in their declared backend envs.

### Hosted platform acceptance — 2026-11-23

[Platform run 45113943448](https://github.com/nelostrix/NIL/actions/runs/45113943448)
passed all nine Linux/macOS/Windows × Python 3.10–3.12 cells at commit c663114.
Each cell builds a fresh NIL-only wheel and runs actual owned-worker acceptance;
Windows also runs native Job Object and launcher tests against the installed wheel.
[CPU SDK run 45113943452](https://github.com/nelostrix/NIL/actions/runs/45113943452)
also passed. These results cover the base SDK and declared CPU workflows, not GPU
acceptance or every optional backend/platform combination.

### Native engine and installed backend acceptance — 2026-11-23

[Backend run45116372373](https://github.com/nelostrix/NIL/actions/runs/45116372373)
passed all four minimum/current profiles at 7fc1943. Each Torch CPU cell passed
70 tests, zero skips, and three architecture examples; classical cells passed
67/69 tests, zero skips, and two examples each. This includes the native Adam and
multiclass additions. [Base run45116372289](https://github.com/nelostrix/NIL/actions/runs/45116372289)
also passed all nine target cells with dependency-free multiclass training in the
fresh-wheel verifier. Local full neural/RL source regression: 1026 passed/30
explicit skips. Local final regular-wheel checks: 70 Torch and 67 minimum-classical
tests plus installed examples, all with zero skips. No base dependency was added.

### Final phase8–9 verification — 2026-11-23

At commit761ca07, [all nine base cells](https://github.com/nelostrix/NIL/actions/runs/45145136514),
[all ten backend cells](https://github.com/nelostrix/NIL/actions/runs/45145136494)
and [full SDK CI](https://github.com/nelostrix/NIL/actions/runs/45145136525) pass.
The final ordinary wheel matches203 Python sources, includes the optional kernel's
C source, contains no compiled binary and installs only nil-sdk in a fresh offline
environment. Explicit existing dev environments use the rebuilt regular wheel.
The ND engine's core/native workload also passed again under actual CPUQuota100%,
MemoryMax1GiB, no-swap and TasksMax64 limits; unit peak32.6MiB, zero swap/OOM kills.
Actual GPU/device quotas, a physical old PC, external large pretrained targets and
public/multi-tenant deployment acceptance remain open as listed above.

### Pinned pretrained CPU follow-on — 2026-11-23

The external134.5M SmolLM2/Llama gate passes installed-wheel FP32 inference,
LoRA/frozen-base/adapter-only reload and explicit INT8 weight storage under actual
2GiB/no-swap/one-CPU limits. [Exact source, fidelity limits and failed dynamic
configuration](../PRETRAINED_CPU.md) remain separate from tiny local models and
from GPU/billion-scale targets. Model/tokenizer pinning now shares revision/cache/
auth options; optional weight-only conversion reduces storage with FP32 compute.

At commit93d8937, [all nine base cells](https://github.com/nelostrix/NIL/actions/runs/45151221151),
[all ten backend cells](https://github.com/nelostrix/NIL/actions/runs/45151221178)
and [full SDK CI](https://github.com/nelostrix/NIL/actions/runs/45151221134) pass.
Installed Torch/native/service/preparation checks pass131 tests with zero skips.
The final pure wheel matches204 Python sources, includes no model/native binary
payload and installs only nil-sdk through a fresh offline resolver. Actual GPU,
physical older-PC, broader large architectures and public deployment remain open.


### 2026-11-24 expanded roadmap: foundations, then images

Implemented the first framework boundary: versioned passive workflow inventory,
CLI/package discovery, structural protocols and schema-1 result metadata. Fixed
neural TrainingResult dispatch in shared prediction/evaluation. Defined the alpha
release/stability boundary and separate independent-engine milestones in
[SDK_CONTRACTS.md](../SDK_CONTRACTS.md); declarations are bounded by
[WORKFLOWS.md](../WORKFLOWS.md).

Then implemented local image classification: lazy bounded preprocessing, shared
labels, training/evaluation, manifest and exact checkpoint inference. Real held-out
digit acceptance reached 89.33% (300 images), 29.93 seconds and 333,979,648-byte
peak child RSS on the current CPU host. See [VISION.md](../VISION.md).

These are checked subitems in the 32-area master, not completion of all SDK or
vision requirements. Callback/cancellation convergence, broader data/evaluation
and artifact contracts, detection/segmentation/OCR/tracking/retrieval, pretrained
visual backbones and export/serving acceptance remain open. Existing actual GPU,
older-PC and public deployment gates remain unchanged.


### Research-readiness priority — 2026-11-24

The compact-intelligence and efficient-learning objectives now have a separate
[capability audit](../RESEARCH_READINESS.md) and [ordered research TODO](TODO.md#efficient-learning-and-compact-intelligence-roadmap).
The order is local framework proof, experiment protocol, measurement, recursive/
adaptive research, then justified retrieval/tools/distillation/low-bit extensions
and actual multi-host/offload acceptance. Previously requested audio/video/graph,
probabilistic/causal and other learning-regime workflows remain tracked.

A CPU recipe tests repeated shared attention, frozen-logit distillation, real
training and checkpoint reload; dedicated tests verify shared gradient accounting,
loss normalization, exact resume and depth-mismatch rejection. This is a tiny
synthetic compatibility check, not the proposed 1M/10M experiment or evidence of
1T-level intelligence. Current strict distributed FSDP does not support this
shared-parameter architecture, and training FLOP/energy measurement and SSD
training offload still need implementation and target acceptance.
