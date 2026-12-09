# distributed

Explicit supervised DDP training with local workers or a caller-managed launch.

## Usage

```python
# Run as a Python file, protected for multiprocessing spawn.
import nil
import torch
if __name__ == '__main__':
    model = torch.nn.Linear(2, 1)
    result = nil.distributed.train(model, torch.randn(11, 2), torch.randn(11, 1),
        epochs=3, batch_size=4, world_size=2, output_dir='./ddp-run')
    print(result.history, result.checkpoint)
```

## Parameters

`train(model, features, targets, epochs, batch_size, world_size, lr, momentum,
seed, task, output_dir, resume, callback, timeout, device)` uses global batches
split without duplication. Tasks: regression, classification, binary_classification.
`resume` is a trusted NIL epoch checkpoint; `epochs` is the final epoch budget.
Callbacks are spawn-pickleable top-level rank-zero observers, not model mutators.

## Output

`DistributedResult(model, history, checkpoint, world_size)`. Successful completion
copies final weights to the supplied model; failures leave it unchanged.

## Requirements

Optional torch/NumPy backend, OS process support. CPU Gloo tested with two ranks.

## Limitations

FP32 SGD only, finite in-memory tensors, maximum eight ranks. No dropout,
BatchNorm or mutable forward buffers. Last committed epoch is the recovery unit;
failing ranks abort the group and require an explicit resume. CPU uneven-batch
serial parity, rank-zero callbacks and fault recovery are tested. CUDA/NCCL
implementation needs actual GPU acceptance. DDP is the default strategy.

## External CPU DDP ranks

`train(..., launcher="torchrun", device="cpu")` uses the rank and rendezvous
settings supplied by `torchrun`. Launch each host explicitly on a trusted,
restricted network. Every rank receives the same finite training data and
model definition. NIL checks SDK, Torch and Python versions, model structure,
data digest, options and resume artifact digest across ranks before training.
Rank zero writes the epoch checkpoint. Other ranks return their trained model
and history with `checkpoint=None`. To resume, give each rank a locally staged
copy of the same committed checkpoint and its JSON manifest. The launcher
owns process supervision. The `timeout` argument bounds rendezvous and
collectives for this mode.

The TCP path, resume, configuration mismatch and rank-exit behavior have a
two-launcher loopback test. Physical multi-machine acceptance is still open.
See [the training guide](docs/NEURAL_RL.md) for the launch commands.

## Fixed-world FSDP sharding

`train(..., strategy='fsdp', world_size=2)` explicitly wraps the model with native
FSDP1 FULL_SHARD and an optimizer constructed after wrapping. Actual CPU Gloo
training, local parameter sharding, global-batch parity, epoch resume and
publication-fault recovery are tested. `max_parameters` (default 100 million)
and `max_dataset_bytes` (default 256 MiB normalized data) reject oversized inputs
before worker launch. FP32, fully trainable untied parameters only; existing
no-buffer/no-dropout restrictions apply. GPU/NCCL acceptance remains open.

`result.checkpoint` names `shards/latest.json`: an atomic manifest published only
after all rank-local model/optimizer/RNG files are durable. Retains two committed
epoch directories; interrupted pending data is ignored/cleaned after failed
workers stop. Resume requires identical model/data/options/world size and exact
Python/Torch versions. Native ShardedTensor metadata contains executable pickle:
`resume=..., trusted_resume=True` is mandatory for artifacts you trust. Hashes
validate integrity; they do not establish authorship. Rank files are not universal
exports and cannot be resharded to a different world size by this API.

`result.export_checkpoint` contains a full restricted state-dict checkpoint after
successful completion, and the caller model receives those weights. Failures
leave the caller unchanged and retain the last committed shard manifest.
Rank-zero callbacks are observers invoked with temporarily gathered parameters.
One writer per output directory. Final export temporarily gathers full parameters;
this reference path still constructs a complete model per rank before wrapping.
It is not meta-device loading of models larger than host RAM.

`result.diagnostics` reports per-rank local parameter element counts and, for CUDA,
worker peak allocated/reserved bytes through epoch collection. Those figures are
measurements, not aggregate device-memory quotas. `scripts/accept_gpu.py` requires
real CUDA/NCCL hardware and refuses skipped/failed required tests. The FSDP1 local
state-dict API emits upstream deprecation warnings; exact-version resumes are
intentional. GPU large-model memory/speed and mixed-precision FSDP remain unaccepted.

Resume with `epochs` equal to the committed epoch exports the existing state
without an extra optimizer step. In that case `checkpoint` keeps pointing to
the original shard manifest and `export_checkpoint` names the new full export.

## Compilation

DDP can compile the inner model per rank with `compile_backend="inductor"` or
`"aot_eager"`. Optionally select repeated submodules with `compile_regions`.
Inductor uses one compile worker per rank unless `compile_threads` is supplied.
Choose the per-rank count so all ranks together fit your host CPU budget. These
options are part of the resume contract. Compiled DDP has two-rank CPU parity coverage. Compiled FSDP,
cross-host compilation and CUDA performance require separate support or validation.
