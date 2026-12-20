# NIL CPU and NVMe training acceptance runbook

Use this with the [implementation backlog](TODO.md#native-cpu-and-nvme-training-workstream) and [runtime design](CPU_NVME_DESIGN.md). The native baseline below runs today. The subsequent NVMe, cross-framework, and TPU gates define checks to implement or run as the corresponding tasks land.

## Run the current native baseline

Start at the repository root with Python 3.10–3.12 and wheel build tools available to pip. The wheel build may resolve build-time tooling. The clean install and training runs use only the locally built wheel and the Python standard library. A C compiler and matching Python headers are needed for the optional kernel probe.

```sh
nil_repo="$PWD"
nil_baseline_dir="$(mktemp -d "${TMPDIR:-/tmp}/nil-cpu-baseline.XXXXXX")"
python3.12 -m venv "$nil_baseline_dir/venv"
nil_python="$nil_baseline_dir/venv/bin/python"
"$nil_python" -m pip wheel --no-deps --wheel-dir "$nil_baseline_dir/wheels" "$nil_repo"
"$nil_python" -m pip install --no-index --find-links "$nil_baseline_dir/wheels" nil-sdk

cd "$nil_baseline_dir"
"$nil_python" -I "$nil_repo/nil-sdk/examples/native_sequence_resume.py" \
  --steps 5 --variable-length --bucket-by-length --attention-tile-rows 2 \
  --checkpoint step-5.json
"$nil_python" -I "$nil_repo/nil-sdk/examples/native_sequence_resume.py" \
  --steps 7 --variable-length --resume step-5.json --checkpoint resumed.json
"$nil_python" -I "$nil_repo/nil-sdk/examples/native_sequence_resume.py" \
  --steps 12 --variable-length --bucket-by-length --attention-tile-rows 2 \
  --checkpoint uninterrupted.json
cmp resumed.json uninterrupted.json
nil_kernel=$("$nil_python" -I -c 'import sys; from nil.native import build_cpu_kernel; print(build_cpu_kernel(sys.argv[1]))' \
  "$nil_baseline_dir/kernel")
cd "$nil_repo"

"$nil_python" -I scripts/benchmark_native_sequence.py \
  --recipe benchmarks/budgets/native-decoder-smoke.json --output "$nil_baseline_dir/decoder-eager.json"
"$nil_python" -I scripts/benchmark_native_sequence.py \
  --recipe benchmarks/budgets/native-decoder-smoke.json --kernel "$nil_kernel" \
  --output "$nil_baseline_dir/decoder-compiled.json"
```

A successful comparison means 5 + 7 steps produced the same snapshot as 12 uninterrupted steps on the same host and build. For numerical regression, run the following from the repository root in a development Python with pytest installed. The native performance benchmark uses NumPy as its independent test oracle. Use a separate benchmark environment and follow the [existing reference benchmark commands](../../BENCHMARKS.md#reproduce).

```sh
PYTHONPATH=nil-sdk python3.12 -m pytest -q \
  nil-sdk/tests/test_native_sequence.py \
  nil-sdk/tests/test_native_cpu.py \
  nil-sdk/tests/test_native_artifact.py \
  nil-sdk/tests/test_native_multiclass.py
```

The [recorded FP64 baseline](../benchmarks/native-decoder-fp64-baseline.json) used an Apple M5, macOS 27.2.1, Python 3.12.16, and the `0.2.1` wheel from source commit `b9f740a`. The pinned 1,252-parameter synthetic decoder reduced held-out loss from 2.280 to 0.098. Both modes passed exact resume. Median step time was 6.73 ms in Python and 4.23 ms with compiled FP64 matmul in this run. Stage samples exclude checkpoint publication. The held-out rows use a new sequence length for the same token rule, so this is a reproducible smoke benchmark. Linux NVMe and large-model tests remain separate acceptance gates.

## Run compiled FP32 forward and backward

Use the fresh-wheel Python and kernel from the preceding commands. This verifies a rank-2 projection and its input and weight gradients using the independent CPU engine.

```sh
"$nil_python" -I - "$nil_kernel" <<'PY'
import sys
from nil import native

kernel = native.load_cpu_kernel(sys.argv[1])
x = native.Tensor([[1, 2], [3, 4]], dtype='float32', requires_grad=True)
w = native.Tensor([[2], [1]], dtype='float32', requires_grad=True)
y = x.matmul(w, kernel=kernel)
y.backward([[1], [1]])
assert y.tolist() == [[4.], [10.]]
assert x.grad == ((2., 1.), (2., 1.))
assert w.grad == ((4.,), (6.,))
PY
```

This rank-2 smoke case checks matrix output and both pullbacks. FP32 matmul also handles broadcast batches and vector operands with an explicit kernel.

Development verification passed on Apple M5. The candidate installed offline, read a checkpoint from the reference wheel during the upgrade check, and reproduced the FP64 decoder's final loss and exact-resume result. The installed-wheel FP32 smoke passed. The full SDK run passed 1,583 tests with 67 skips. The final native-only run, including the FP32 rounding check, passed all 305 tests.

## Verify the FP32 decoder against FP64

From the repository root, use the fresh-wheel Python and compiled kernel above.

```sh
"$nil_python" -I scripts/benchmark_native_sequence.py \
  --recipe benchmarks/budgets/native-decoder-smoke.json --kernel "$nil_kernel" \
  --fp32-parity --output "$nil_baseline_dir/decoder-fp32-parity.json"
```

This repeats the pinned FP64 train-and-resume baseline, rounds its final weights to FP32, then compares validation logits, cross-entropy, and all parameter gradients with eager FP64. Both dense and query-tiled grouped causal attention are gated at relative tolerance `1e-4` and absolute tolerance `3e-6`. Clear optimizer-era gradients before the parity pass. This measures forward and backward agreement at the same trained weights. CPU-09 adds FP32 Adam updates and optimizer continuation checks.

The [installed-wheel parity report](../benchmarks/native-decoder-fp32-parity.json) records an Apple M5 run. Both attention modes reached FP32 validation loss 0.097537622 against 0.097537619 in FP64. Across both modes the largest absolute errors were `9.94e-7` for logits and `3.20e-8` for parameter gradients. These are numerical parity results for the pinned decoder.

| FP32 decoder operators | Shape and workspace |
| --- | --- |
| Token gather, slicing, reshape, and permutation | Rectangular token rows and bounded tensor shapes. Gather and permutation hold index maps. Backward scatters into gradients of input size, summing repeated tokens. |
| Linear projections and residuals | Broadcast batch dimensions for matmul and standard broadcasting for bias/residual operations. C kernels operate on contiguous FP32 matrices. The batched path stages per-matrix views or copies and accumulates broadcast gradients. |
| Affine layer norm and `tanh` | Normalize trailing axes, retain row statistics and values for the pullback, and round output and leaf contributions to FP32. |
| Dense or tiled causal attention | Dense mode materializes sequence-square score and probability buffers per head. With tile size `R` and sequence length `L`, tiled mode holds at most `R × L` score entries per head/tile and recomputes them in backward, plus input/output and Q/K/V gradients. |
| Masked softmax and cross-entropy | Softmax normalizes over retained entries. Cross-entropy uses one integer label per real row and keeps row metadata proportional to the number of logits. Drop right-padding rows before computing a mixed-length loss. |

Graph values and stored gradients use four bytes per FP32 element. Index maps, accurate scalar reductions and other Python working memory are additional. Measured peak and allocator budgets are CPU-08.

### CPU-08: preflight a native training step

`CausalLM.estimate_training_bytes(batch_size, optimizer='adam', dataset_tokens=...)` returns a conservative tensor-storage estimate before training. `SequenceTrainer(..., memory_budget_bytes=limit)` checks that estimate before copying the input dataset or running a forward pass; `trainer.estimated_training_bytes` exposes the estimate. The estimate includes parameter storage, gradients, Adam moments when selected, per-layer activations, attention workspace, and 16 bytes per queued token/target pair. `backward(retain_graph=False)` releases the completed graph. Tiling bounds the modeled attention workspace.

The estimate bounds modeled native training storage. It does not represent total process or host memory: Python objects, allocator fragmentation, imports, and temporary copies add overhead. The [CPU-08 memory report](../benchmarks/cpu-08-memory-preflight.json) records outside-process peak RSS for four fresh smoke workloads; a 1,252-parameter decoder had a 54,912-byte logical estimate and a 32,276,480-byte process peak. Treat the two measurements separately; the logical estimate is not a machine capacity guarantee. Example: `n.SequenceTrainer(model, optimizer, tokens, targets, batch_size=8, memory_budget_bytes=512 * 1024 * 1024)`.

The native optimizer validates all staged parameter and state values before committing an update. This keeps update failure atomic and means its staging values cannot reuse the old moments in place. `backward(retain_graph=False)` drops saved graph edges after the gradient pass; use query tiling to bound attention score storage. CPU-08 does not claim whole-process RSS enforcement.

### CPU-09: native FP32 Adam

`nil.native.Adam` accepts a parameter list with one dtype, FP64 or FP32. `max_grad_norm` computes the global L2 norm across all gradients before any update staging; `chunk_size` bounds elementwise update loops. Adam applies coupled weight decay, one global update counter and standard bias correction. It validates all staged parameter and moment values before commit. The configured chunk size and clipping threshold are saved with optimizer state. Sequence learning-rate decay remains in `SequenceTrainer` and is applied once at the same global update boundary.

The focused test runs four clipped updates with chunk sizes one and two and resumes the FP32 optimizer after step three. Native FP32 parameters and both moments match the FP64 baseline within `rel=2e-6, abs=2e-7`; an independent Torch FP32 Adam plus global clipping reference uses the same tolerance. These are tolerance comparisons, not bitwise equality. The FP32 decoder training path requires a freshly compiled CPU kernel. NVMe-backed Adam state and durable partial-tile recovery remain CPU-13/14.

### CPU-10: stream a versioned local token shard

Write a shard directory with `nil.data.write_token_shards(path, samples, tokenizer_id=..., split='train', vocab_size=..., max_sequence_length=..., shard_size=...)`. Each sample is a pair of equal-length integer sequences, `([token IDs], [target IDs])`. The immutable `manifest.json` pins tokenizer identity, split, vocabulary, counts, layout and each JSONL shard's SHA-256. Open it with `nil.data.TokenShardDataset(manifest_path, expected_split='train', vocab_size=..., max_sequence_length=..., shuffle_buffer=256)`.

Pass that dataset to `SequenceTrainer(model, optimizer, dataset, None, ...)`. It validates the manifest and every shard row, then decodes only a bounded shuffle window and current batch. The shuffle order is a deterministic function of seed and epoch. Checkpoints pin the manifest digest and reconstruct the cursor from completed updates; if an optimizer commit fails, retry uses the same cached batch. The new tests verify content hashes and metadata, deterministic bounded iteration, exact interrupted/resumed FP32 training, failed-update cursor stability, and import without Torch. Shard sizes remain fixed on disk; row lengths may vary up to the manifest maximum.

The complete native test selection (`nil-sdk/tests/test_native*.py`) passes **323 tests** on the Apple M5 development host. A fresh wheel was installed into a separate target and passed a `python -S` run through shard training, FP32 file-backed Adam and offloaded checkpoint recovery without optional packages. Two optional reference warnings come from Torch test utilities. Linux storage behavior remains a separate CPU-03 gate.

### CPU-11: streamed FP32 training and export

Run `python3.12 -I scripts/benchmark_native_shards.py --recipe benchmarks/budgets/native-decoder-smoke.json --output docs/benchmarks/native-decoder-shard-fp32.json`. It compiles the C CPU kernel, trains FP64 and FP32 controls from hashed local token shards, evaluates held-out rows, and exports/reloads both models. The measured FP32 loss was 0.0642879084 versus 0.0642879321 for FP64 (absolute difference `2.38e-8`). FP32 median step was 3.87 ms versus the recorded compiled FP64 reference of 4.23 ms, a 1.09× speedup in this run. The report includes raw step timings, recipe/kernel hashes and an empty silent-fallback list. Length bucketing is disabled because this streamed recipe uses bounded shuffle-buffer ordering; that override is recorded in the report. This is a small synthetic smoke result, not a large-corpus performance claim.

### CPU-12 through CPU-14: capacity preflight and synchronous file-backed Adam

`nil.native.FileBackedAdam(parameters, scratch_path, ...)` requires `training_ram_bytes`, `ram_budget_bytes`, and `disk_budget_bytes`. Use `nil.native.plan_capacity(..., parameter_sizes=[p.numel() for p in parameters])` first to inspect per-parameter chunk padding and the exact plan. It includes aligned two-file FP32 moment scratch, five chunk arrays, training RAM, two copies of checkpoint staging RAM, retained checkpoint generations plus the next staged generation, and explicit headroom. A too-small RAM or disk budget is rejected before the scratch directory is created. `optimizer.capacity_plan` exposes the plan, and `optimizer.store.high_water_marks` reports logical and allocated moment-file sizes plus chunk-buffer bytes.

Moment files are private and 4 KiB aligned. File-backed Adam uses complete positioned reads/writes and flushes both moment files before advancing its update count. It uses `posix_fallocate` on hosts that expose it; otherwise it records `ftruncate`, which sizes files but does not reserve physical blocks. It computes global gradient clipping before touching parameter tiles. A storage failure can leave part of the mutable scratch/model update changed, so the optimizer and trainer become unusable; discard that scratch and restore the prior checkpoint. File-backed optimizer checkpoints serialize moment state into the normal immutable JSON artifact. `SequenceTrainer.load(..., offload_options={...})` reconstructs the optimizer into a new scratch directory from that committed state.

Local tests compare file-backed and resident FP32 Adam over three updates with a one-element final tile, compare serialized moments, reject capacity before file creation, and inject a mid-tile storage failure. Recovery from the previous committed SequenceTrainer checkpoint matches an uninterrupted update exactly. These tests exercise local filesystem behavior on macOS. Linux NVMe bandwidth, cgroup capacity reduction, device I/O, and an actual out-of-core win remain CPU-16 acceptance work.

Run regression tests outside the checkout after installing pytest into the wheel environment. Install optional test backends only for the profiles under test.

```sh
(
  cd "$nil_baseline_dir"
  "$nil_python" -I -m pytest -c "$nil_repo/pyproject.toml" -q "$nil_repo/nil-sdk/tests"
)
```

The CPU-07 wheel passed offline install, upgrade from the CPU-06 wheel, and source parity checks. From a separate directory with the installed wheel, the native suite passed all 311 tests and the full SDK suite passed 1,590 with 67 skips. The base environment ran the parity benchmark without a numerical framework installed.

## Run the hybrid Transformer comparison

The [hybrid benchmark](../../scripts/benchmark_hybrid_transformer.py) is an executable Torch/CUDA reference for the [hybrid backlog](TODO.md#hybrid-training-comparison). It starts each placement from identical seeded weights and trains the same FP32 causal Transformer on the same ordered token batches. Evaluation runs at the same cadence, and each mode stops at the first sampled held-out loss at or below the configured target.

| Mode | Forward and backward | Optimizer update and moment placement |
| --- | --- | --- |
| `gpu` | CUDA | Fused Torch Adam on the GPU with moments in VRAM |
| `ram` | CUDA | Synchronous tiled CPU Adam with moments in RAM |
| `ssd` | CUDA | Same CPU Adam with bounded staging buffers and two FP32 moment arrays in one private NVMe scratch file |

All three keep CUDA model weights and gradients on the GPU. In the default synchronous host modes, the benchmark copies each parameter tile and its gradient to the CPU, applies the update, and copies the weights back before the next step. File-backed mode syncs scratch at each evaluation boundary. The scratch file is temporary optimizer storage. Durable resume remains HYB-06 work. [CUDA transfer guidance](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#asynchronous-and-overlapping-transfers-with-computation) · [ZeRO-Offload](https://arxiv.org/abs/2101.06840) · [ZeRO-Infinity](https://arxiv.org/abs/2104.07857)

Verify the control flow with PyTorch installed and a private scratch directory. This exercises all three placements on CPU, including actual file reads and writes.

```sh
nil_hybrid_dir="$(mktemp -d "${TMPDIR:-/tmp}/nil-hybrid.XXXXXX")"
python3.12 -I scripts/benchmark_hybrid_transformer.py \
  --recipe benchmarks/budgets/hybrid-transformer-smoke.json \
  --scratch-dir "$nil_hybrid_dir" --scratch-bytes 1048576 --chunk-elements 77 \
  --cpu-smoke --repeats 3 --output "$nil_hybrid_dir/smoke.json"
```

The [Apple Silicon smoke report](../benchmarks/hybrid-transformer-cpu-smoke.json) records nine successful runs. Each placement reached the 0.25 threshold at step 8 with validation loss 0.1069399. Each file-backed run performed 514,752 logical bytes of reads and 588,288 bytes of writes. CUDA preflight returned `target_blocked` on the same machine.

For hardware measurements, use CUDA-enabled PyTorch on Linux and an existing scratch directory on a directly identifiable NVMe volume. The runner verifies the Linux backing device and requires a CUDA device. Start with the committed smoke recipe, then use a versioned copy with a larger model and tokenized corpus for meaningful timing. Input rows contain token IDs, with the last token serving as the final next-token target. Each dataset split must be rectangular within itself.

```sh
python3.12 -I scripts/benchmark_hybrid_transformer.py \
  --recipe benchmarks/budgets/hybrid-transformer-smoke.json \
  --scratch-dir /mnt/nvme/nil-scratch --scratch-bytes 1073741824 \
  --threads 4 --repeats 3 --output hybrid-cuda.json
```

The report includes every validation sample, CUDA event stage timings, step wall time, time and tokens to the quality target, peak allocated VRAM, and logical scratch reads and writes. Linux process I/O counters show whether accesses reached storage. A warm page cache can satisfy scratch reads, so collect physical device counters, host RAM/page-cache peaks, and a GPU timeline before drawing conclusions about an SSD speedup. The maximum logical scratch write volume per repetition is eight bytes per parameter per training step. Size the recipe and its step limit for the storage budget before running.

The runner rotates placement order across repetitions. It reports a speedup ratio only for CUDA runs in which every placement reaches the same target. A missed target, missing device, or exhausted capacity remains visible in the report. The bundled recipe is a correctness smoke. Use a realistic larger workload and tuned CUDA and offload baselines for a performance claim.

## Compare pipelined and synchronous optimizer updates

Pass `--compare-pipeline` to run paired RAM and SSD schedules alongside GPU-resident Adam. A post-accumulation hook records a readiness event for each leaf gradient. A CPU worker schedules its device-to-host copy on a separate CUDA stream and waits for the copy event before consuming the pinned buffer. SSD mode reads the next moment tile on a dedicated I/O worker while the current tile is processed. A tile slot can be reused after its prior transfer and file write complete. [PyTorch gradient hooks](https://docs.pytorch.org/docs/2.16/generated/torch.Tensor.register_post_accumulate_grad_hook.html) · [PyTorch CUDA stream semantics](https://docs.pytorch.org/docs/2.16/notes/cuda.html#stream-semantics-of-backward-passes)

CPU Adam writes to a pageable host weight shadow during backward. Its FP32 shadow uses four bytes per parameter. The two CUDA staging slots together use at most 32 pinned bytes per configured chunk element. The GPU's model weights stay unchanged until the backward stream barrier and the complete host update. Host-to-device copies finish before the next forward. If scratch I/O fails, the benchmark aborts the run and discards scratch rather than advancing the optimizer step.

```sh
nil_hybrid_dir="$(mktemp -d "${TMPDIR:-/tmp}/nil-hyb04.XXXXXX")"
python3.12 -I scripts/benchmark_hybrid_transformer.py \
  --recipe benchmarks/budgets/hybrid-transformer-smoke.json \
  --scratch-dir "$nil_hybrid_dir" --scratch-bytes 1048576 --chunk-elements 77 \
  --cpu-smoke --compare-pipeline --repeats 3 --output "$nil_hybrid_dir/pipeline-smoke.json"
```

On the provisioned CUDA/NVMe host, add `--compare-pipeline` to the CUDA command above. Compare paired validation samples for the same replica and optimizer placement. The runner requires the same sampled steps, including the step that first meets the threshold, and loss agreement at absolute tolerance `2e-6` and relative tolerance `1e-5`. A mismatch produces `parity_failed` and suppresses speedup ratios. Passing CUDA runs report median time-to-target speedup for each pipeline against its synchronous control.

The [Apple Silicon pipeline report](../benchmarks/hybrid-transformer-pipeline-smoke.json) records six paired comparisons across RAM and SSD. Every pair had identical sampled validation loss and reached loss 0.1069399 at step 8. CPU tests also checked exact parameter and moment equality, early update and prefetch ordering, and failure before weight publication after a short scratch read.

For hardware acceptance, capture a GPU timeline under a realistic workload. Check that device-to-host copies and CPU updates occur before GPU backward completes, and that the later weight copies complete before the next forward. Compare moment reads, host memory, GPU utilization and total time to the shared loss target. A local CPU smoke proves numerical parity and software ordering. GPU concurrency and physical NVMe overlap require the hardware run.

### Latest NVIDIA and NVMe preflight

The full three-repeat invocation with `--compare-pipeline` exited with code 2 and `target_blocked`. The Apple M5 host has zero CUDA devices, and its PyTorch build reports no CUDA runtime. Preflight stopped before checking the NVMe target or running any trial. GitHub reported zero repository-level self-hosted runners and denied the organization-level listing with HTTP 403. The [preflight report](../benchmarks/hybrid-transformer-nvidia-nvme-preflight.json) preserves the recipe identity and the exact outcome. The validation-loss comparison and pipeline speedups are unmeasured.

On an authorized Linux host with CUDA-enabled PyTorch and a directly identifiable NVMe volume, run from the same checkout used to generate the preflight report. Use the smoke recipe first, then pin the realistic workload before drawing conclusions about training speed.

```sh
python3.12 -I scripts/benchmark_hybrid_transformer.py \
  --recipe benchmarks/budgets/hybrid-transformer-smoke.json \
  --scratch-dir /mnt/nvme/nil-scratch --scratch-bytes 1073741824 \
  --threads 4 --repeats 3 --compare-pipeline --output hybrid-cuda-pipeline.json
```

For a passing CUDA report, compare `median_seconds_to_target` across GPU-resident, CPU/RAM and CPU/SSD placements. Use `pipeline_speedup_vs_sync` for the direct RAM and SSD pipeline comparisons and review `pipeline_parity` before citing either ratio. Retain the raw report and the device timeline with the exact recipe, host, and scratch-device metadata.

## Pin one real training recipe

Commit the recipe and its resource envelope before collecting acceptance results. The first real recipe uses a small decoder, local token shards, FP32 training, and Adam. Choose a license-compatible corpus and tokenizer that can be pinned and prepared offline from local inputs. Choose the model size and RAM cap after measuring resident buffers and sustained disk traffic. A synthetic correctness run and a real quality run serve different purposes.

| Record | Required fields |
| --- | --- |
| Source and environment | Commit, wheel and kernel identities, Python/compiler/runtime versions, CPU model and enabled ISA, threads and affinity, RAM, OS/kernel, filesystem and mount options, NVMe model/interface, and GPU/TPU model and runtime for those baselines |
| Inputs | Data source/license/revision, tokenizer ID, train/validation manifest hashes, token packing and padding, sequence lengths, batch and accumulation, seeds, model and parameter count |
| Math and quality | Precision by tensor class, optimizer settings, scheduled updates, clipping, log/eval cadence, fixed evaluation split, validation loss target, tolerance, and maximum step/time budget |
| Resource limits | Cgroup RAM cap, swap cap, thread count, application buffer/queue bounds, scratch and checkpoint volume/location, disk cap, retention, expected bytes/step and sustained writes |
| Measurement | Warmup and measured steps, repetitions, cold/warm cache policy, end-to-end wall time, tokens/sec, p50/p95 step and I/O stall time, time to quality, peak anonymous/file/device memory, read/write bytes, checkpoint and restart time |

Use at least three independent runs for each performance comparison. Preserve raw measurements and failure/timeout records. If the GPU and CPU cannot run the same precision, report the difference and treat it as a separate comparison. Report energy or cost only when the collection method and scope are stated.

## Establish the SSD and host envelope

The [optimizer storage probe](../../scripts/benchmark_optimizer_storage.py) uses disposable scratch files and records sequential reads, sequential writes, and mixed read/write passes. The default is a 32 MiB fixture, 64 KiB and 1 MiB chunks, three repetitions, one second of cooldown before each first pass, and an immediate second pass. Write throughput includes file sync. On Linux the first pass requests a per-file cache discard where supported. Record that as a hint. The immediate pass can benefit from the page cache. [Linux cache advice semantics](https://man7.org/linux/man-pages/man2/posix_fadvise.2.html)

Use an existing directory. Add `--require-nvme` to make the command stop with a blocked result unless it identifies a direct Linux NVMe volume.

```sh
python3.12 -I scripts/benchmark_optimizer_storage.py \
  --scratch-dir /path/to/existing/scratch --output optimizer-storage.json
```

For the matched training reference, run the same pinned decoder on CPU and CUDA, using fresh processes for each repetition. This mode keeps the model and optimizer resident on the selected compute device. It requires Torch and uses no model downloads.

```sh
for nil_device in cpu cuda; do
  for nil_replica in 1 2 3; do
    python3.12 -I scripts/benchmark_hybrid_transformer.py \
      --recipe benchmarks/budgets/hybrid-transformer-smoke.json \
      --reference "$nil_device" --threads 1 --repeats 1 \
      --output "reference-$nil_device-$nil_replica.json"
  done
done
```

The [CPU-03 local report](../benchmarks/cpu-03-local-storage-and-references.json) has 36 APFS passes and three independent Torch CPU runs. Each CPU run reached validation loss 0.1069399 at step 8. Apple APFS first-pass cache state was uncontrolled. Direct Linux NVMe and CUDA baselines remain blocked on this host.

1. On the provisioned Linux target, record the actual backing device and mount for both scratch and checkpoints. Check free space and expected write volume before running. Use a dedicated disposable file under a new private benchmark directory, with a fixed size and time limit.
2. Measure sequential reads, writes, and a mixed read/write pattern using the offsets, chunk sizes, and queue depths planned for training. Compare depth 1 with candidate prefetch depths, and record throughput, p95/p99 latency and flush time. Include sustained sampling after drive caches and thermal behavior stabilize within the agreed write budget. Use measurements from the actual filesystem and device. [fio job documentation](https://fio.readthedocs.io/en/latest/fio_doc.html)
3. Run the capacity proof in an actual Linux cgroup v2 with `memory.max` set and `memory.swap.max=0`. Verify the effective policy and record `memory.peak`, `memory.stat` (including anon/file), `memory.events`, swap and `io.stat` before and after. Use distinct cgroups per run. Follow the existing [Linux resource setup](../HARDWARE_ACCEPTANCE.md#reproduce-on-an-explicitly-provisioned-linux-machine) and extend the workload runner in CPU-04. [Linux kernel controller documentation](https://docs.kernel.org/admin-guide/cgroup-v2.html)
4. Record whether the dataset and optimizer scratch were already cached. Use fresh scratch runs and a sustained workload large enough to expose real storage traffic. Compare cgroup I/O and available device counters to application bytes. State the limits if the device is shared or counters are unavailable.

## Gate the decoder benchmark

The [local smoke budget](../../benchmarks/budgets/hybrid-transformer-local-gate.json) pins the input recipe SHA-256 and defines a floor of 100 training tokens per second, a 10-second time-to-target limit, a 1 GiB process peak RSS limit, and a 1 MiB logical scratch-write limit per trial. The recipe supplies the 0.25 validation threshold. These are local smoke acceptance bounds. Freeze a separate recipe and budget before tuning a larger hardware workload.

```sh
nil_gate_dir="$(mktemp -d "${TMPDIR:-/tmp}/nil-hybrid-gate.XXXXXX")"
python3.12 -I scripts/benchmark_hybrid_transformer.py \
  --recipe benchmarks/budgets/hybrid-transformer-smoke.json \
  --budgets benchmarks/budgets/hybrid-transformer-local-gate.json \
  --scratch-dir "$nil_gate_dir" --scratch-bytes 1048576 --chunk-elements 77 \
  --cpu-smoke --compare-pipeline --repeats 3 --output "$nil_gate_dir/contract.json"
```

Schema 2 retains raw validation samples and per-step forward/backward, optimizer, and wall timings. Each step reports logical scratch reads and writes, checked against optimizer placement and the full totals. Tokens per second use timed training steps. Time to target includes setup and evaluation. Process RSS is a process-lifetime high-water mark. Linux cgroup v2 snapshots include memory usage, limits, events, CPU time and block I/O by device. They cover the whole group, so use a fresh, dedicated group for an isolated target run. Unavailable counters are null. A GPU or cgroup budget that requires an unavailable measurement fails acceptance. [Linux cgroup counter definitions](https://docs.kernel.org/admin-guide/cgroup-v2.html)

An invalid report, a missed quality target, or a budget violation produces a nonzero exit and suppresses speedup claims. Preserve the JSON from failed trials along with passing ones.

The [local contract evidence](../benchmarks/cpu-04-decoder-contract.json) contains 15 placement trials and three resident CPU reference trials. Every trial passed the pinned budgets and reached validation loss 0.1069399 at step 8. The separate collector test ran in a Linux arm64 container capped at 128 MiB with swap disabled. It recovered the actual cap, a roughly 15.3 MiB cgroup peak, CPU counters, and zero OOM kills. This was a collector-only probe on a virtualized host. The decoder trials were on macOS, where Linux cgroup counters were unavailable.

## End-to-end release gate

Use the same input order, seed, effective batch, optimizer update budget, and evaluation recipe for the comparable rows.

| Run | Pass condition |
| --- | --- |
| Native RAM-only, fits | Trains from installed wheel, reaches target loss, checkpoint resumes, model export reloads |
| Native NVMe, both modes fit | Matches RAM mode within the declared deterministic or numerical contract, reports throughput and extra I/O |
| Native RAM-only, tight RAM cap | Returns a resource estimate and actionable refusal before large allocations |
| Native NVMe, same tight cap | Reaches loss target within the RAM/disk/time budgets, NVMe traffic observed, no swap use or OOM kill |
| Optimized external CPU and named CUDA, where provisioned | Identical recipe where feasible, complete quality and timing report. Use this row to judge parity or cost at matched quality. |
| Optional TPU | Real-device forward, backward, update, evaluation, and resume on a pinned graph and runtime. Report HBM, host RAM and storage traffic independently. |

The user-facing workflow must walk a new user through environment setup, data preparation, budget preflight, training and evaluation, interruption, resume, inference export, and reload. Run through the documented steps outside the source checkout using the release wheel and intended CPU target. Include the minimal fixture and the steps for a larger local corpus. Run the same workflow with NVMe selected in a separate process and report actual usage and failure messages.

### Fault and recovery gate

- Interrupt while reading or writing a moment tile, after the last write but before publishing a checkpoint, while writing checkpoint shards, and around manifest and latest-pointer publication. Compare resumed output with uninterrupted training on the same inputs and determinism settings.
- Inject a short transfer, disk-full, bad shard length, wrong contents, concurrent writer, changed data and changed model config. Verify bounded exit, an actionable message, preservation of the previous committed generation, and cleanup only inside the run-owned directory.
- Verify a fresh process can restore the checkpoint without access to the original scratch directory. Add at least one soak with repeated checkpoints, failure and resume, rotating retention, and steady-state write measurement. Log observed recovery scope on the actual filesystem and kernel.

## Evidence and handoff

- Put the workload and resource budgets under [`benchmarks/budgets`](../../benchmarks/budgets) and reviewed short evidence under [`docs/benchmarks`](../benchmarks). Keep large traces and generated checkpoints as CI artifacts or in an explicitly selected run directory.
- Use the [release candidate procedure](../RELEASING.md) for the exact wheel. Record which OS, CPU architecture, optional device and filesystem combinations were actually exercised.
- Each report includes task IDs, reproducible invocation, environment and artifact IDs, expected thresholds, raw samples and status. Publish blocked and failed cases alongside successful ones. Use the status categories from the existing [workflow inventory](../WORKFLOWS.md) when promoting the recipe to a documented public surface.
