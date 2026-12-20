# native

A dependency-free CPU reference engine for small dense FP64 models. Importing
and reference training need only Python, including `python -S`.
`CausalLM(..., dtype='float32')` accepts a newly built CPU kernel for its
forward pass. `cross_entropy(logits, labels).backward()` accumulates FP32
parameter gradients. The native optimizer and cached decoder still use FP64.

## Usage

```python
import nil
model = nil.native.Linear(1, 1, seed=0)
result = nil.native.fit(model, [[0.], [1.], [2.]], [[1.], [3.], [5.]], epochs=300, lr=.1)
print(model(nil.native.Tensor([[3.]])).tolist())
# nil.native.save(model, 'model.json')  # New path; plain JSON, no pickle.
```

## Parameters

`Tensor(data, requires_grad=False, dtype='float64', device='cpu')` accepts scalar,
vector (one row), or rectangular built-in arrays; explicit ND shapes are described below. `Linear(inputs, outputs)`;
`Sequential(Linear(...), Tanh(), Linear(...))`; `fit(..., loss='mse')` or
`loss='bce_logits'`. Direct loss/backward and SGD support momentum and
weight decay. `zero_grad()` before each independent update.

For multiclass learning, `Tensor.softmax()` and `Tensor.log_softmax()` operate
across each row. `cross_entropy(logits, [class_index, ...])` computes mean loss
from integer class labels, with stable log-sum-exp for extreme logits. Labels
are constant; weights, ignored labels and label smoothing are not supported.
The native binary and categorical logit losses preserve representable
correct-class tails in both the loss and the first-order pullback.

```python
model = nil.native.Linear(2, 3, seed=7)
result = nil.native.fit(model, [[1, 0], [0, 1], [-1, -1]], [0, 1, 2],
                        epochs=100, lr=.05, loss='cross_entropy', optimizer='adam')
probabilities = model(nil.native.Tensor([[1, 0]])).softmax().tolist()
```

`Adam(parameters, lr=.001, betas=(.9,.999), eps=1e-8, weight_decay=0,
max_grad_norm=None, chunk_size=4096)` accepts uniform FP64 or FP32 leaves.
It uses bias correction and coupled L2 decay, matching standard Adam (not AdamW).
Global gradient clipping runs before chunked updates. FP32 weights and moments
are rounded to FP32 on every update.
All parameters must have finite gradients. Steps validate all updates before
mutating parameters or moments. `state_dict()` returns independent buffers;
`load_state_dict()` rejects mismatched configuration/shapes transactionally.
`save(model, path, optimizer=optimizer)` preserves exact supported continuation
for both SGD and Adam. Optimizer parameters must match the model in order.

`FileBackedAdam(parameters, path, ..., training_ram_bytes=...,
ram_budget_bytes=..., disk_budget_bytes=...)` stores FP32 moments in two
aligned private files. Use `plan_capacity(...)` to inspect the RAM/disk plan
before construction. Failed scratch updates require restoring a checkpoint.

## Output

Tensor values/gradients, fit result dictionary, or immutable JSON model/optimizer
archive. `load(path)` returns `(model, optimizer)`; the optimizer is None when not saved.
Native model, tensor and sparse saves stage and sync JSON before
publishing it to a new path. A save leaves any existing destination intact.

## Requirements

Python standard library only. Optional Torch is used solely for independent
parity tests, never engine execution.

## Limitations

Reference subset, bounded at 100,000 elements per Tensor, 16 layers and 10,000
fit epochs. `fit` remains CPU float64; `CausalLM` supports native FP32 with
an explicit compiled CPU kernel and FP32 Adam. Implicit sparse conversion,
unsupported dtypes/devices and ragged/nonfinite
values are rejected. Explicit COO/CSR is supported below. Supports row/column/scalar broadcasting, matmul, arithmetic,
ReLU/tanh/sigmoid/exp/log, reductions, MSE, stable BCE/categorical losses and Adam.
No convolution, GPU, mixed precision or unbounded large tensor engine.
Pure Python prioritizes inspectability and zero backend dependencies; numerical
backends are faster for large arrays. Stale graphs reject mutation before backward.

## Native decoder

`CausalLM(vocab_size, width, heads, max_length=..., layers=...)`
accepts batches of integer token rows. It supports tied embeddings,
causal attention and JSON checkpoint continuation with Adam or SGD.
For inference, use `logits, cache = model.decode(tokens)` and
pass that cache with only new tokens on the next call.
Use `model(tokens, attention_tile_rows=8)` in a custom training loop
to trade attention recomputation for lower workspace.
Use `SequenceTrainer` for shuffled minibatches and step decay.
Mixed-length rows are supported when each token row matches its
target row. The loss averages over real target tokens.
Use `bucket_by_length=True` to group similar lengths and reduce padding.
Set `attention_tile_rows=8` to train with bounded attention
workspace. The training checkpoint records the tile size.
`SequenceTrainer.load(path, tokens, targets)` restores the
model, optimizer, minibatch cursor and learning-rate schedule.
For bounded input memory, pass a `TokenShardDataset` and `targets=None`.
Use `write_token_shards` to create immutable versioned JSONL shards with a
tokenizer ID, split, vocabulary, row counts and SHA-256 digests. Shard training
uses a deterministic bounded shuffle buffer and restores its stream position
from the saved update count and seed.
Set `kv_heads` to a divisor of `heads` to share key/value projections.
`Module.named_parameters()` lists unique parameters with dotted names.

## 2D convolution

`conv2d(inputs, weight, bias=None, stride=1, padding=0, dilation=1, groups=1)`
accepts CHW or NCHW native tensors and OIHW filters.
`Conv2d(in_channels, out_channels, kernel_size, ...)` owns trainable
parameters and supports native Sequential checkpoints.
Patch tiles are rebuilt during backward. Inputs, filters and output
each fit the native tensor cap. Forward work is capped at 64 million
multiply-accumulates.

## GRU and LSTM

`GRUCell(input_size, hidden_size)` advances a hidden tensor.
`LSTMCell(input_size, hidden_size)` advances a `(hidden, cell)` pair.
Use `cell.scan(values, state=None)` for batch-first or unbatched
sequences up to 256 steps. It returns the hidden sequence and the
final state. Pass state explicitly to continue a sequence.

## Layer normalization

`layer_norm(values, normalized_shape, weight=None, bias=None, eps=1e-5)`
normalizes the matching trailing axes. `LayerNorm(normalized_shape)`
provides trainable scale and bias, and supports Sequential and native
JSON checkpoints. Use `elementwise_affine=False` to omit the parameters.

## Multidimensional and sparse CPU tensors

The dense engine supports nonempty rank0–8 tensors. Preserve legacy scalar/vector
normalization by default; pass shape=() or shape=(N,) for explicit scalar/vector
semantics. `Tensor(flat_data, shape=(B,T,F))`, strides, reshape(*shape),
permute(*axes), transpose(a,b), integer/slice/ellipsis indexing, sum/mean(axis=...,
keepdims=...), last-axis softmax/log_softmax and broadcast batched/vector matmul
are available. Reshape/permutation/slices own their storage and retain gradients.
Use `backward(gradient=seed)` for an explicit same-shape constant VJP seed.
`custom_vjp(*inputs, forward=..., pullback=...)` accepts pure Python
callbacks over immutable values and seeded first-order gradients.
`Tensor.detach()` returns a constant copy without gradient history.
Use `Tensor.release_graph()` to drop a result's backward edges, or
pass `retain_graph=False` to backward to release them after a
successful gradient commit.
`jvp(function, primals, tangents)` returns the value and first-order
forward directional derivative. Supply exact-shape directions and use
`None` for constant inputs. Custom operators accept a
`pushforward(directions, inputs, output)` callback for forward mode.
`vjp(function, primals, cotangent)` returns the value and gradients for
the explicit inputs without accumulating into leaf gradients.
`jacobian(function, primals, mode="reverse")` returns one block per
input. Use `mode="forward"` for column sweeps or `flatten=True` for
row-major matrix blocks.
`einsum("...ij,...jk->...ik", left, right)` performs bounded FP64 contractions
with first-order gradients, broadcasting, diagonal labels and ellipses.
It accepts up to eight operands on the Python reference path.
Use `take(indices, axis=...)` for repeated-index gather with accumulated
gradients. `softmax(mask=...)` accepts a flat row-major boolean mask. False
elements have probability zero. The dtype and device fields are read-only.
Softmax weights tiny active probabilities before discarding FP64 range,
preserving representable derivatives from large tangents or seeds.
Log-softmax preserves small log-probability tails and scales large
directions before its derivative reductions.
The native `scaled_dot_product_attention(q, k, v, causal=True)` operation
accepts batch/head axes and equal query/key sequence lengths in causal mode.
`grouped_query_attention(q, k, v, causal=False)` shares each key/value
head across a contiguous group of query heads.
Empty dimensions, fancy indexing, mutable views and arbitrary strides are refused.
Scalar/vector/ND SGD and Adam state continuation is supported. save_tensor and
load_tensor preserve tensor values/shape and requires_grad, not its graph/gradients.

`SparseCOO([(row,col),...], values, (rows,cols))` and
`SparseCSR(indptr, columns, values, shape)` provide explicit rank2 sparse storage.
Values can be a differentiable vector Tensor. Duplicates are summed by coalesce;
to_csr/to_coo, explicit to_dense, sparse@dense, save_sparse/load_sparse are supported.
No implicit densification. Dense results and stored arrays are bounded at100,000
entries; huge logical sparse shapes do not allocate their product. Empty sparse
matrices are valid; their values property is None. Sparse×sparse is unsupported.

## Explicit CPU compilation

`build_cpu_kernel(new_directory)` builds NIL's own float64 matrix kernel using an
existing Linux or macOS C compiler and matching Python headers. It downloads nothing and
never runs during import/install. `load_cpu_kernel(path)` checks its ABI/hash and
loads explicit trusted code. `a.matmul(b, kernel=kernel)` uses it for forward and
matrix gradients. Python remains the default; other operators remain Python.
Rebuild per ABI/target; compiled and reference reductions need numerical tolerance.
See docs/NATIVE_ENGINE.md for supported shapes, examples and measured limits.
