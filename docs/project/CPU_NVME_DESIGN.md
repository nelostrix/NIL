# NIL CPU and NVMe training design

The [implementation backlog](TODO.md#native-cpu-and-nvme-training-workstream) owns tasks and acceptance gates. This document records proposed contracts to review before implementing them. Use the [runbook](CPU_NVME_RUNBOOK.md) to reproduce the baseline and evaluate changes.

## Execution and storage

```mermaid
flowchart LR
    D["Immutable token shards on SSD"] -->|bounded batches| R["CPU RAM and native buffers"]
    R --> F["CPU forward and backward kernels"]
    F -->|gradients| U["Chunked CPU optimizer"]
    U -->|updated weights| R
    U <-->|moment tiles| S["Mutable NVMe optimizer scratch"]
    R --> C["Committed checkpoints"]
    S --> C
    C --> E["Inference weight export"]
```

The first release has one trainer process, one CPU host, and one local filesystem. Keep parameters, gradients, active activations, and working buffers in RAM. Dataset shards and checkpoints have independent lifetimes. Optionally put the two FP32 Adam moment arrays on NVMe. This extends the training-state capacity while maintaining a bounded RAM working set.

At each update, prepare an acknowledged input batch, run forward and backward, and complete any global gradient checks or reductions. Read moment tiles in a stable parameter order, apply the same optimizer math as in RAM, and write the tiles back. Wait for all writes to complete before marking a logical step complete. Commit a durable checkpoint at a specified completed step. Logical step completion and durable recovery position are separate counters.

## Native CPU execution contract

- **Storage.** Use engine-owned contiguous FP32 buffers for the declared fast path. Make dtype, shape, strides, byte length, ownership, and mutation version explicit. Retain and test the existing FP64 eager API. Start with checked sizes and explicit conversions. Preserve existing copy semantics until an alias contract has its own tests.
- **Kernels.** Reuse the current C extension and native operator contracts. Validate shape, dtype, alignment, capacities, and overlapping input/output at the boundary. Pass typed buffers into compiled kernels and return buffers without per-element Python objects. Keep scalar and reference implementations to check vector implementations. Report the kernel selected for every declared training path.
- **Numerics.** Use FP32 parameters, gradients, and optimizer moments initially. Specify accumulation precision, reduction order, fused multiply-add behavior, and denormal and nonfinite handling. Keep a deterministic mode on a named build and thread count. Test initialization, layer outputs, gradients, multiple updates, and evaluation. Add reduced precision only with a separate accuracy and resume policy.
- **Scheduling.** Bound all input, temporary, and optimizer buffers. Derive a safe step plan from tensor shapes before the first allocation. Reuse workspaces after their last consumer and count recomputation in the speed report. Keep documented reference behavior when a supported recipe deliberately uses it. Fail explicitly if the user selects a fast path with unsupported shapes or operators.
- **Portability.** The independent CPU path has no numerical Python framework dependency. Platform libraries or optimized kernel libraries can be evaluated as implementation choices with benchmark results and licensing recorded. TPU support uses an explicitly provisioned device compiler and runtime. Accept one exact graph and platform combination at a time. [StableHLO operation set](https://openxla.org/stablehlo) · [PJRT device API](https://openxla.org/xla/pjrt)

## Budget before allocation

Use bytes throughout. Compute and report three independent budgets.

| Budget | Include |
| --- | --- |
| Process and cgroup RAM | Weights, gradients, activations, temporary kernels, resident optimizer state, queued input, I/O staging, checkpoint buffers, runtime/native allocations, and file-cache headroom |
| NVMe space | Mutable moment files, inflight allocations, all retained checkpoint generations, the next staged generation, logs, and free-space headroom. Include dataset and export files if they share the volume. |
| Storage traffic | Logical reads and writes by category, actual device reads and writes when measurable, flush latency, time stalled on I/O, and projected sustained writes per run |

A billion parameters require **8 GB** for two FP32 moment arrays. Reading and writing both in every update moves **16 GB** at the application layer before accounting for other data. At a hypothetical aggregate sustained **7 GB/s**, that traffic alone takes about **2.3 s** if every byte reaches the device. Measure aggregate mixed read/write bandwidth under the real access pattern. A buffered write can complete in the application before its data reaches storage, so report sustained operation and checkpoint flushes as well. [ZeRO-Infinity offload design](https://arxiv.org/abs/2104.07857) · [Roofline performance model](https://amcr.lbl.gov/departments/computational-science-department/ppan/roofline-performance-model/)

A capacity test must show that the RAM-only footprint exceeds the configured cap while the NVMe plan fits after including observed cache, staging and runtime overhead. A speed test compares equivalent quality and budget on named systems. A useful capacity result can have lower tokens per second.

## Scratch and checkpoint lifecycle

1. **Acquire and preflight.** Use a private, run-owned directory and one live writer. Check directory permissions, available space, scratch and checkpoint budgets, and supported filesystem behavior. Create scratch only after the budget check. Reserve file space where supported and handle allocation and write errors even after preflight.
2. **Process bounded files.** Use an explicit layout with dtype, byte order, byte counts, and aligned offsets. Check overflow and bounds before every I/O request. Handle interrupted syscalls, short reads and writes, and truncated files. The simple starting point is synchronous positioned I/O with reusable buffers. Introduce bounded overlap after timing the synchronous implementation. Benchmark cache effects before selecting direct I/O or memory mapping.
3. **Stop on a damaged working state.** A failure can occur after part of a logical optimizer update. Keep the committed step and cursor unchanged, stop the current trainer, and discard or quarantine its mutable scratch. Resume by reconstructing scratch from the last durable checkpoint. The first version can lose work since that checkpoint as documented by its checkpoint interval.
4. **Publish a full generation.** Drain outstanding optimizer writes. Write immutable model and optimizer shards plus a manifest in a private staging directory on the destination filesystem. Validate the shard sizes and contents, sync the files and relevant directories, and publish the generation atomically. Advance a latest pointer only after durability of the published generation. Keep the prior verified generation until the new pointer and required parent directories are synced. Stage immutable copies or verified copy-on-write snapshots. A hard link to a mutable scratch file shares its inode. [Linux file and directory sync semantics](https://man7.org/linux/man-pages/man2/fsync.2.html)
5. **Recover before mutating.** Validate version, sizes and digests, parameter names and order, model and optimizer config, data manifest, cursor, RNG, precision, kernel/ABI and deterministic settings. Select a complete committed generation and validate it before touching the active trainer. Refuse incompatible data and config with an actionable error. Keep previous artifacts available for explicit rollback.
6. **Retain and clean up.** Define the number of retained generations and a peak space budget including staging. Delete only known files under a verified run-owned path once no reader or writer needs them. Export a separate inference artifact with its own manifest. That artifact can travel between supported execution paths according to its declared dtype and version contract.

## Data, evaluation, and comparison contract

- Pin source data license and revision, tokenizer and vocabulary identity, token packing and padding, seed and split. Record training and held-out manifests. Use buffered reads within a budget independent of total dataset size.
- Save the next committed sample or batch position, shuffle/RNG state where relevant, completed optimizer step, accumulation and schedule state, and the samples/tokens used for validation. Verify after restart that the next input and update match an uninterrupted run.
- Report held-out loss and time to the predeclared loss target. For throughput, count useful training tokens consistently and keep padded tokens separate. Include startup and compilation time, steady-state step percentiles, checkpoint cost, and the number of completed updates.
- For NVMe measurements, observe the complete process cgroup and distinguish anonymous memory, file-backed memory, and actual device traffic. Treat byte counts and process RSS alone as incomplete evidence for an out-of-core claim. [Linux cgroup v2 memory and I/O counters](https://docs.kernel.org/admin-guide/cgroup-v2.html)

## Work beyond optimizer offload

**Model working set above RAM.** A later release may stream weights or gradients by decoder block or tile. That requires a backward reuse schedule, saved activation or recomputation strategy, bounded residency, and a global update boundary that prevents new weights from entering the current step. Prototype a single streamed block and calculate throughput before promising a model size.

**Framework and TPU execution.** Define a stable buffer and executable boundary before graph import. First run one fixed-shape training step with explicit weights, activations, loss, and optimizer inputs and outputs. Let the vendor runtime place hot tensors on TPU HBM. Add host and SSD scheduling only where the accepted device path can overlap transfers and the quality and time-to-quality gates still pass. [Cloud TPU architecture](https://docs.cloud.google.com/tpu/docs/system-architecture-tpu-vm)
