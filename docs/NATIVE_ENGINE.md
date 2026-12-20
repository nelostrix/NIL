# Independent numerical engine stages

The dependency-free CPU engine supports general nonempty FP64 reference tensors,
explicit sparse matrices, and optional NIL-owned compiled matmul kernels. The
[FP32 decoder path](#native-fp32-decoder) uses owned FP32 buffers for the full
decoder forward pass, categorical loss, and first-order gradients. No optional
package, compiler invocation or native library load occurs on import.

| Stage | Implemented contract | Validation |
| --- | --- | --- |
| Dense CPU | Rank0–8, explicit shapes, C-order strides, slicing, owned reshape/permute/transpose, trailing broadcasting, axis reductions, batched/vector matmul | Finite differences, Torch float64 forward/backward, old API compatibility |
| Losses/optimizers | Last-axis softmax/log-softmax/cross entropy, shape-matched BCE/MSE, SGD/Adam over scalar/vector/ND leaves | Real learning, transactional updates, exact same-config optimizer continuation |
| Sparse CPU | Explicit rank2 COO/CSR, duplicates/coalescing, sparse×dense, values/dense gradients, bounded JSON persistence | Dense/Torch parity, finite differences, empty matrices, bounds and huge logical shapes without allocation |
| Native attention primitives | Integer gather, masked softmax and scaled dot-product attention with leading-dimension broadcasting | Repeated-index gradient accumulation, causal and unmasked Torch FP64 parity, and a dependency-free learning example |
| Compiled CPU | Explicit local Linux/macOS C kernel for matmul and its VJP, including broadcast batches | Actual compilation on Apple Silicon, concurrent calls, float64 parity, dimensions/nonfinite/overflow guards and prior Linux evidence |
| GPU | Not accepted on available hardware | Actual devices, kernels, quotas and measured target tests remain open |

## Shapes and compatibility

`Tensor(2)` still has shape(1,1); `Tensor([1,2])` still has shape(1,2).
Use `Tensor(2, shape=())` for a rank0 scalar or `Tensor([1,2], shape=(2,))`
for a vector. Nested rank3+ arrays infer their actual shape; explicit shapes can
also reshape flat built-in input. Every dimension must be positive. Empty
selections, zero-sized dimensions, ragged data, unsupported dtypes/devices and
more than100,000 elements per tensor are rejected before result allocation.

```python
from nil import native as n
x = n.Tensor(list(range(24)), shape=(2, 3, 4), requires_grad=True)
y = x.permute(2, 0, 1)[:, 1, ::-1].reshape(3, 4)
loss = (y ** 2).mean()
loss.backward()
print(x.shape, x.strides, x.grad)
```

Shapes/strides describe owned contiguous row-major storage. Reshape, permutation
and slicing produce copies connected by autograd; there are no mutable views or
user-supplied strides. Integer/slice/ellipsis indexing is supported; fancy indexing
and inserted axes are not. Reductions accept an integer or tuple of axes and
keepdims. Default full reduction on rank2 retains legacy(1,1); explicit axis
reductions and full reductions on other ranks follow ordinary rank semantics.
A one-element differentiable tensor can call backward(). Negative axes are valid.

Use `output.backward(gradient=seed)` for a first-order vector-Jacobian
product. The numeric seed must match the output shape. A scalar seed is
also accepted for one-element outputs. Leaf gradients accumulate and a
failed backward leaves previous gradients intact. Seeds are constant.
`dtype` and `device` describe the actual CPU storage and are read-only.
Python integers used as tensor data are converted to the requested dtype.
FP16, BF16, integer, boolean and complex storage and mixed-dtype promotion remain open.

### Compiled FP32 matmul

Build and explicitly load the CPU kernel with `build_cpu_kernel` and
`load_cpu_kernel`. Then pass two FP32 tensors and the kernel to
`left.matmul(right, kernel=kernel)`. It supports vector, matrix, and broadcast
batch shapes. Inputs can be rectangular Python
sequences or flat contiguous native `array('f')` / `memoryview` buffers with a
declared shape. Construction copies input and narrows values to FP32.

Forward, both matrix pullbacks, and gradient accumulation operate on contiguous
four-byte buffers. Backward accepts a matching constant FP32 seed or nested
values and uses the usual graph version checks and transactional leaf commit.
Reading `data`, `tolist()`, or `grad` materializes Python values. Individual
tensors are bounded to 100,000 elements and use the existing JSON tensor
archive format. Existing FP64 kernels and archives remain readable.

FP32 matmul uses a single-threaded kernel.

### Native FP32 decoder

`CausalLM(..., dtype='float32')` runs rectangular token batches with an explicit
CPU kernel. Pass `attention_tile_rows` to use tiled causal attention. Use
`cross_entropy(logits, targets).backward()` to accumulate gradients in the
FP32 parameters. Tied or untied output projections, grouped-query attention,
token gather and layout, residual addition, `tanh`, and affine layer
normalization preserve FP32 tensor storage. Some scalar calculations and
reductions use wider Python intermediates for stability and round once at the
tensor or gradient boundary.

Save and load FP32 model weights with the existing dtype-tagged native model
format. Invoke the reloaded model with the CPU kernel. The cached `decode`
entry point and the native optimizers still require FP64. The
[CPU runbook](project/CPU_NVME_RUNBOOK.md#verify-the-fp32-decoder-against-fp64)
compares held-out logits, loss, and every gradient with the trained FP64 baseline.

Mean reductions keep representable results when their intermediate sum
exceeds float64. The denominator VJP scales exponents without squaring
the denominator at its original magnitude. The log, exp, tanh and sigmoid
pullbacks preserve representable derivatives with subnormal inputs or scaled
upstream seeds even when the forward result saturates.

Binary cross-entropy accepts constant targets in [0, 1] with the same shape
as the logits. Categorical cross-entropy accepts integer class indices with
the shape of the logits' leading axes and averages over rows. Both take logits
directly. The loss and seeded pullback preserve small correct-class tails
without first rounding a class probability to one. Categorical loss also
preserves a finite batch mean when a single row's logit gap exceeds FP64.

Matmul implements vector dot, matrix-vector/vector-matrix and broadcast matrix
batches. Linear supports arbitrary leading batch axes. Tensor gradients preserve
the original shape. Stale leaf mutation is rejected before backward changes any
gradient; assigning into differentiable intermediates is rejected immediately.
Explicit compiled matmul evaluates only the pullbacks needed by its
differentiable operands.

SGD accepts unique differentiable FP64 leaves; Adam accepts uniform FP64 or FP32
leaves. Adam supports a bounded chunk size and computes the global gradient norm
before clipping or staging any parameter update. It validates staged weights and
moments before commit. State loaders reject mismatched configuration, count,
shape or nonfinite moments without mutation. Adam has bias correction and coupled
L2 decay; AdamW/AMSGrad are not implemented. FP32 Adam rounds parameters and
moments to FP32 each step. JSON tensor
archives preserve shape/dtype/device/requires_grad, not graphs or accumulated
gradients: `save_tensor(tensor,path)` and `load_tensor(path)`.
Existing model/optimizer archives and model save/load remain supported.

`FileBackedAdam` is FP32-only. It requires explicit RAM and disk budgets plus
the caller's training-RAM estimate. `plan_capacity(..., parameter_sizes=[p.numel()
for p in parameters])` counts two aligned
moment files, chunk staging, checkpoint generations and headroom before the
scratch directory is created. The store uses a new private, exclusively owned
directory and synchronous positioned I/O. Its checkpoint state can be saved in
the standard native JSON checkpoint and restored into resident Adam; create a
new file store by passing `offload_options={...}` to `SequenceTrainer.load()`
to resume offloaded execution. A partial
storage failure poisons the optimizer and requires restoring a previous
checkpoint.

## Custom operators and gradient history

`nil.native.custom_vjp(*inputs, forward=..., pullback=...)` adds an
experimental first-order operator to the native graph. The forward
callback receives immutable nested tuples or scalar floats. It returns
a finite scalar or rectangular list or tuple. Its exact output rank is
inferred from the return value. The pullback receives the output seed,
the tuple of saved input values and the saved output. It returns one
finite, exact-shape contribution per input. Use `None` to omit a
contribution. Repeated inputs accumulate contributions normally.

```python
from nil import native as n

x = n.Tensor(3., shape=(), requires_grad=True)
score = n.custom_vjp(
    x,
    forward=lambda value: value ** 3,
    pullback=lambda seed, saved, output: (seed * 3 * saved[0] ** 2,),
)
score.backward(.5)
assert x.grad == 13.5
```

Callbacks must be side-effect-free. The engine checks saved versions
before backward and checks again before committing gradients if an
assignment occurred during the pass. Callback validation and VJP
exceptions leave previously accumulated engine gradients intact.
Callbacks run on CPU and nested backward calls raise an error.

`Tensor.detach()` returns an independent constant tensor with the
original shape and values. Retaining only the detached copy allows the
source graph to be collected. Ordinary backward retains its existing
graph reuse behavior. Synchronize writes externally when sharing
tensors across threads. Higher-order differentiation remains open.

`Tensor.backward(..., retain_graph=False)` releases this result's
saved edges after a successful gradient commit. `Tensor.release_graph()`
releases the same edges without computing gradients. This keeps the
result's value available for inspection and `detach()`. A later
backward through the released result raises. Release acts on the
selected result. A different root referencing the same intermediate
remains usable. Releasing that intermediate itself
invalidates any later backward through it. Release is idempotent
and has no effect on leaves. The default is `retain_graph=True`.

During backward and functional reverse mode, the engine releases an
intermediate cotangent after its pullback runs. Ordinary slices and
permutations add their gradients directly to the selected input
indices, including when several branches select overlapping regions.
These changes preserve the saved forward graph and public dense
gradient shapes.

Flat built-in numeric arrays are copied and validated in one
pass, including flat results produced by native operations and
staged leaf gradients. Nested inputs still use shape inference and
rectangularity checks. All leaf gradients are validated before any
are committed.

## Forward-mode differentiation

`nil.native.jvp(function, primals, tangents)` runs a function of native
FP64 CPU tensors once and returns its output and directional derivative
as independent constant tensors. Pass one tangent per input with exactly
the same shape. Use `None` for an input held constant. The function
returns one Tensor. Existing leaf gradients are preserved, including
parameters captured by the function.

```python
from nil import native as n

x = n.Tensor([1., 2.], shape=(2,))
value, tangent = n.jvp(lambda a: (a * a).sum(), (x,), ([3., 4.],))
assert value.item() == 5. and tangent.item() == 22.
```

Forward rules cover the bounded dense operators, COO/CSR coalescing,
densification and sparse–dense matmul, contractions, masked attention and
native losses. Explicit C matmul dispatch is available inside the
differentiated function. Native models built from these primitives work
through the same entry point.

Keep the differentiated function free of tensor mutations. Use Tensor
operations inside it. Reading active values with `data`, `item()` or
`tolist()` raises an error. Use `detach()` explicitly to stop tracking a
value. Nested differentiation and higher-order gradients remain open.

Standalone softmax and log-softmax preserve representable seeded
derivatives when a probability rounds to zero. Softmax also handles
masked rows. Log-softmax and categorical cross-entropy share a
shifted normalization that retains small log-probability corrections.
Log-softmax scales extreme directions before its reductions and uses
local high precision for severe cancellation. Outputs outside FP64
range still raise an error.

To compose a custom operator with `jvp`, supply
`pushforward(directions, inputs, output)` to `custom_vjp`. It receives
immutable input tangents in input order, with `None` for inactive inputs,
plus the saved inputs and output. It returns a finite tangent with the
output's exact shape. An active custom operator requires that rule.

## Functional pullbacks and Jacobians

`nil.native.vjp(function, primals, cotangent)` returns the output and a
tuple of first-order gradients in input order. It tracks copies of the
explicit inputs. Captured tensors participate as fixed values, and
disconnected inputs receive zero gradients. Existing leaf gradients
stay intact. Provide a constant output-shaped cotangent, or use a
scalar or `None` for a one-element output.

`nil.native.jacobian(function, primals, mode="reverse")` returns the
output and one block per input. A block has shape
`output.shape + input.shape`. Set `flatten=True` to return a matrix
with row-major output elements as rows and input elements as columns.
Use this layout when the combined rank would exceed eight. The full
Jacobian is limited to 100,000 elements across all blocks.

```python
from nil import native as n

x = n.Tensor([2., 3.], shape=(2,))
y, (block,) = n.jacobian(lambda values: values ** 2, (x,))
assert y.data == (4., 9.)
assert block.data == ((4., 0.), (0., 6.))
y, (gradient,) = n.vjp(lambda values: values ** 2, (x,), [1., 2.])
assert gradient.data == (4., 12.)
```

Reverse mode records the function once and runs one pullback per
output element. Use `mode="forward"` to propagate one basis direction
per input element. Forward mode reevaluates the function and requires
the same primal result on each pass. It uses the forward rules of the
operators involved, including explicit pushforwards for custom operators.
Both modes take a pure native function with one Tensor output. They
return owned constant tensors and release the internal graph when the
transform finishes. Higher-order transforms remain open.

## Einstein summation

`nil.native.einsum(equation, *operands)` contracts bounded FP64 CPU tensors.
Use ASCII letter labels, repeated labels for diagonals, an ellipsis for
right-aligned batch dimensions, and optional `->` output labels. When the
output is implicit, ellipsis dimensions come first, followed by labels
that occur once in sorted order. Omitting the ellipsis from an explicit
output reduces its dimensions. Shared labels broadcast across operands.

```python
from nil import native as n
x = n.Tensor([[1., 2.], [3., 4.]], requires_grad=True)
diagonal = n.einsum("ii->i", x)
diagonal.backward([3., -1.])
assert x.grad == ((3., 0.), (0., -1.))
```

The reference path accepts up to eight operands subject to the ordinary rank
and output limits and its own bound of 20 million estimated work units. It
enumerates contractions directly and differentiates through the original
operands, including repeated and broadcast positions. It supports rank-zero
scalars. Empty axes, optimized contraction planning and compiled execution
remain open. Products and sums still require representable FP64 terms and
accumulations. Use `Tensor.matmul(kernel=...)` for explicitly compiled matrix
products.

## Native layer normalization

`nil.native.layer_norm(values, normalized_shape, weight=None, bias=None, eps=1e-5)`
normalizes the matching trailing axes independently for each leading
position. The population variance and positive epsilon determine the
denominator. An integer names the last dimension and a tuple can name
multiple trailing dimensions. Optional affine tensors must match the
normalized shape exactly.

`nil.native.LayerNorm(normalized_shape, eps=1e-5, elementwise_affine=True)`
initializes trainable scale to ones and bias to zeros. It works inside
`nil.native.Sequential`, participates in SGD and Adam, and round-trips
through the native JSON checkpoint. Loading checks the shape, epsilon
and affine configuration. Use `elementwise_affine=False` for fixed
normalization.

```python
from nil import native as n

model = n.Sequential(n.Linear(3, 3), n.LayerNorm(3), n.Tanh(), n.Linear(3, 2))
result = model(n.Tensor([[1., 2., -1.]]))
assert result.shape == (1, 2)
```

The FP64 CPU operator scales the variance calculation and applies its
first-order derivative directly. Close large values use exact offset
subtraction. The implementation uses exact centering or local high
precision in cancellation-sensitive rows. Optional affine operations
use the ordinary native tensor rules.

## Native 2D convolution

`nil.native.conv2d(inputs, weight, bias=None, stride=1, padding=0,
dilation=1, groups=1, kernel=None)` performs cross-correlation on
FP64 CPU input in `(channels, height, width)` or
`(batch, channels, height, width)` layout. Filters have shape
`(out_channels, in_channels // groups, kernel_height, kernel_width)`.
Each group reads only its own input channels. Set `groups=in_channels`
for depthwise convolution. Stride, symmetric zero padding and
dilation each accept an integer or a height/width pair.

`nil.native.Conv2d` owns its parameters and works in native `Sequential`
models with Adam or SGD. Its checkpoints preserve the convolution
configuration. Pass a loaded `kernel` to the functional API or layer
call for explicit C matmul in forward and backward. Convolution
packs one group and a tile of output positions at a time. It rebuilds
patches during backward and accumulates their contributions into
the input and filter gradients. Patch tiles contain at most
16,384 entries, except when a single patch is wider. The input,
filter and output each remain within the 100,000-element tensor cap.
Forward work is limited to 64 million multiply-accumulates per call.
Filter gradients combine the tile reductions with compensation.
Rounding may differ across tile boundaries and CPU paths.

```sh
PYTHONPATH=nil-sdk python -S nil-sdk/examples/native_cnn.py
```

The example trains two convolutional layers and reports accuracy on
a separate synthetic stripe batch. It uses no third-party numerical
runtime.

## Native GRU and LSTM

`nil.native.GRUCell(input_size, hidden_size)` and
`nil.native.LSTMCell(input_size, hidden_size)` provide a step call and
a batch-first `scan(inputs, state=None, kernel=None)` method.
A step accepts `(input_size,)` or `(batch, input_size)`. A scan accepts
`(steps, input_size)` or `(batch, steps, input_size)` and returns the
hidden sequence plus the final state. GRU state is a hidden tensor.
LSTM state is a `(hidden, cell)` pair. Omitted state starts at zero.

```python
from nil import native as n

cell = n.GRUCell(2, 4, seed=7)
inputs = n.Tensor([[[1., 0.], [0., 1.], [-1., 0.]]])
sequence, state = cell.scan(inputs[:, :2])
tail, state = cell.scan(inputs[:, 2:], state)
tail.sum().backward()
```

Carrying state connects gradients across chunks. To truncate that
history, detach the GRU state or both LSTM state tensors before
the next call. The cell stores weights and optional biases in the
PyTorch layout, with GRU gate order reset, update, new and LSTM gate
order input, forget, candidate, output. GRU applies the reset gate
after the hidden candidate projection. It evaluates complementary
update weights independently to retain small FP64 gate tails.

Scan projects all input steps once and then advances the recurrent
state with eager native operations. Explicit `kernel` dispatches the
matrix products to the loaded CPU extension. Recurrent training
supports first-order derivatives and is bounded by 256 steps per scan,
100,000 elements per tensor, and 64 million forward multiply-accumulates
per call. Eager backward retains the unrolled forward history. It
adds timestep slice gradients directly into their regions of the
packed input projection and reclaims intermediate cotangents after
their pullbacks run. Stacked and
bidirectional built-ins, variable-length batches and fused recurrent
execution remain open.

Save a cell with `nil.native.save` and optionally supply the matching
Adam or SGD state. The serialized model owns parameters. To persist
live recurrent state, save its tensors separately with `save_tensor`.

```sh
PYTHONPATH=nil-sdk python -S nil-sdk/examples/native_recurrent.py --cell lstm
```

## Native attention primitives

`Tensor.take(indices, axis=0)` gathers along one axis. Indices are a
nonempty list or tuple of built-in integers. Negative indices are
supported and repeated indices sum their gradients. The result has owned
contiguous storage.

`Tensor.softmax(mask=...)` takes an optional row-major list or tuple of
booleans with one entry per element. A true entry participates in the
distribution. Masked probabilities and gradients are zero. Each
distribution must have at least one unmasked element. Softmax weights
extreme directions before narrowing their products to FP64. A local
high-precision calculation covers rows that mix nearly maximal and
subnormal directions or lose a derivative through severe cancellation.

`nil.native.scaled_dot_product_attention(query, key, value, causal=True)`
uses standard scaled dot-product attention over the last two axes, with
leading batch/head broadcasting. Causal mode requires equal query and
key lengths. The routine accepts the explicit C kernel for the matrix
products. It materializes attention scores inside the tensor element
budget. Run the toy two-head causal model with Python alone.

```sh
PYTHONPATH=nil-sdk python -S nil-sdk/examples/native_attention.py
```

The synthetic example verifies learning and nonzero query gradients.
`nil.native.grouped_query_attention(q, k, v, causal=False, kernel=None)`
expects `(..., heads, sequence, features)` tensors. The number of
key/value heads must divide the query head count. Each contiguous
query head group shares one key/value head through broadcast matmul.
Leading batch axes broadcast, and noncausal attention permits different
query and key lengths. First-order JVPs and VJPs follow the native
operations. Attention scores are still materialized.
At maximum input rank, batch axes are collapsed to fit the head group
axis. The collapse can allocate broadcasted batch copies within the
ordinary tensor cap.

## Native causal decoder and checkpoints

`nil.native.CausalLM(vocab_size, width, heads, max_length=..., layers=...)`
takes a rectangular batch of integer token rows and returns
`(batch, length, vocab_size)` logits. The decoder uses learned token
and position embeddings, masked self-attention, pre-normalization and
residual feed-forward blocks. Use `tie_weights=True` to share the token
embedding with the output projection. Set `kv_heads` to a divisor of
`heads` to reduce the width of the key/value projections. It defaults
to `heads`. Pass an explicitly loaded
`kernel` to use native C matmul for projections and attention. Parameter
and activation sizes are checked against the FP64 tensor budgets.

```sh
PYTHONPATH=nil-sdk python -S nil-sdk/examples/native_attention.py \
  --steps 20 --checkpoint /tmp/nil-decoder-20.json
PYTHONPATH=nil-sdk python -S nil-sdk/examples/native_attention.py \
  --steps 20 --resume /tmp/nil-decoder-20.json --checkpoint /tmp/nil-decoder-40.json
```

The built-in model format `nil-native-causal-lm-v1` stores the decoder
configuration and named parameters for equal query and key/value head
counts. Grouped configurations use `nil-native-causal-lm-v2` and also
store `kv_heads`. Both formats load through `nil.native.load`.
`nil.native.save(..., optimizer=...)`
also stores matching Adam or SGD state. The caller supplies the next
batch in the same order for exact continuation. Data-loader and
random-generator state are outside this checkpoint. The synthetic
example's training accuracy measures its training batch.

`nil.native.Module` provides explicit `register_parameter` and
`register_module` calls. `named_parameters()` returns unique leaf
tensors in registration order using stable dotted names. A tied
parameter is owned once under its first name. A custom subclass
supplies its own computation and can transfer weights with
`parameter_state_dict()` and `load_parameter_state_dict()` on an
already constructed instance. `nil.native.load()` reconstructs the
built-in formats.

## Query-tiled training attention

Use `grouped_query_attention(..., tile_rows=8)` for independent
query tiles. It supports grouped or equal head counts, leading batch
broadcasting, and causal or noncausal attention. In causal mode,
each tile stops at the last query's key position and masks the
remaining future keys within that prefix. Entirely future key
columns are skipped. Each tile shares the dense path's FP64
softmax. Backward recomputes probabilities without retaining an
inner autograd graph or replaying the forward output projection.
First-order JVPs and VJPs use the selected matmul kernel.

For a native decoder training loop, call
`model(tokens, attention_tile_rows=8)`. This permits batches whose
dense score matrix exceeds the native tensor limit. Tiles shrink
further when needed to fit the 100,000-element score workspace.
Input, output and model budgets still apply, as does a 64-million
multiply-accumulate forward limit per attention call.

Tiling trades recomputation for lower memory. Shared key and
value gradients can round differently when combined across tiles.
Model checkpoint schemas stay the same. Select the tile size at
each model call when resuming a custom loop. `SequenceTrainer`
accepts `attention_tile_rows` and restores that choice from its
training checkpoint.

## Cached native decoder inference

`CausalLM.decode(tokens, cache=None, kernel=None)` returns logits for
the supplied token chunk and a new key/value cache. Start with a
prompt, then pass the returned cache and only the new tokens.
Chunks can contain more than one token. The causal mask and position
embeddings use the chunk's absolute position. The cache stores
key/value heads once per group.

```python
from nil import native as n

model = n.CausalLM(8, 8, 4, kv_heads=2, max_length=16, seed=7)
prompt_logits, cache = model.decode([[1, 3, 2]])
next_token = max(range(8), key=prompt_logits.data[0][-1].__getitem__)
next_logits, cache = model.decode([[next_token]], cache)
```

Cache snapshots support separate continuations from the same
prefix. Use the same decoder instance, unchanged parameters,
batch size, and execution kernel. The output has no autograd
history. The cache stays in memory and exposes its `length`,
`batch_size`, and number of stored FP64 `elements`. Synchronize
parameter changes externally when serving concurrent requests.

The score workspace scales with chunk length times context length.
Completed 16-token key/value pages are immutable and shared across
continuations. Extending a partial page copies that page. Keys
are stored transposed and scored by page. The value multiplication
temporarily packs one key/value stream at a time.
Each snapshot has a 100,000-element logical cache limit in addition
to the native tensor and configured model length limits. Dense
training uses dense attention by default. Cache serialization
remains open.

## Resumable native minibatch training

`SequenceTrainer` runs shuffled minibatches for `CausalLM` with
native Adam or SGD. In-memory inputs are copied and frozen. Alternatively,
pass a `TokenShardDataset` with `targets=None` for bounded-memory streaming
from validated local shards. It keeps the last short batch
of each epoch. Each epoch shuffles with a local RNG seeded from
the configured seed and epoch. `step()` returns the minibatch
loss and advances the cursor only after a successful update.

Mixed-length minibatches pad on the right to the longest row in
that batch. The decoder's causal mask keeps future padding outside
real-token attention. The loss averages over real target tokens,
giving padded positions zero gradient. Token ID zero remains valid
in the data. The decoder itself accepts rectangular inputs.

Set `bucket_by_length=True` to group similar lengths before
training. Each epoch shuffles examples, sorts stably by length,
forms batches of the requested size and shuffles the full batches.
A short remainder stays last. Each row is visited once per epoch.
The activation budget is checked against each length group. The
default uses the existing global shuffle.

The learning rate for update index `i`, starting at zero, is
`base_lr * decay_factor ** (i // decay_every)`. By default the rate
is constant. The checkpoint stores the model, optimizer, completed
updates, batching and schedule configuration, and a fingerprint of
the original token and target rows. Supply those rows in their
original order when loading. If training uses an explicitly loaded
C kernel, supply the same kernel binary at resume. Exact numerical
continuation was tested on the same Python runtime and CPU.

### Versioned native token shards

`nil.data.write_token_shards(path, samples, tokenizer_id=..., split=...,
vocab_size=..., max_sequence_length=...)` writes immutable JSONL shards plus
a versioned manifest. Each row stores `tokens` and `targets`; the manifest pins
tokenizer identity, split, vocabulary size, maximum sequence length, counts and
SHA-256 for each shard. `TokenShardDataset(manifest_path, expected_split=...,
vocab_size=..., max_sequence_length=..., shuffle_buffer=256)` checks the complete
manifest and shard contents before training. It decodes one row at a time and
uses a deterministic bounded shuffle buffer. A checkpoint stores the manifest
digest, seed and completed update count; resume reconstructs the epoch stream
and skips to the saved minibatch. If an optimizer update fails, the current
shard batch remains cached and the training cursor does not move.

```sh
PYTHONPATH=nil-sdk python -S nil-sdk/examples/native_sequence_resume.py \
  --steps 5 --checkpoint /tmp/nil-sequence-5.json
PYTHONPATH=nil-sdk python -S nil-sdk/examples/native_sequence_resume.py \
  --steps 7 --resume /tmp/nil-sequence-5.json --checkpoint /tmp/nil-sequence-12.json
```

The trainer accepts in-memory token and target arrays with up to
100,000 tokens each. Every row must be nonempty. The padded batch
must fit the decoder's activation budget. Streaming loaders,
token-budget batching and other schedulers remain open.
Pass `--variable-length` to both example commands to try mixed-length
minibatches. Add `--bucket-by-length` to the initial command to
enable bucketing. Resume restores the batching mode from the checkpoint.
Add `--attention-tile-rows 8` to the initial command to use
query-tiled attention. Resume restores the saved tile size.
Batch checks use the chosen attention mode, including when
length bucketing sets different padded lengths per batch.

## Native artifact publication

`save`, `save_tensor` and `save_sparse` serialize their JSON into
a private staging directory beside the destination and sync the file
before it becomes visible under the requested name. An existing
destination is kept, including a symlink. A concurrent writer gets
`FileExistsError` after another writer publishes.

POSIX publication uses a hard link and syncs the parent directory.
Use a local filesystem that supports hard links and directory sync.
Windows uses exclusive rename and syncs the file. The interruption
and concurrency tests ran on macOS. Filesystem-specific power-loss
behavior and the Windows path remain unverified.

An interruption before publication can leave a private
`.nil-native-*` staging directory. If a directory sync fails
after publication, the complete destination can already be visible
when the save raises. Load or inspect it before retrying.

## Sparse matrices

```python
from nil import native as n
values = n.Tensor([2., 3., 4.], shape=(3,), requires_grad=True)
sparse = n.SparseCOO([(0, 1), (0, 1), (1, 0)], values, (2, 3))
csr = sparse.to_csr()  # canonical order, duplicate coordinates summed
result = csr @ n.Tensor([[1.], [2.], [3.]])
result.sum().backward()  # gradients also reach the original duplicate values
print(result.tolist(), values.grad)
```

COO stores coordinate pairs; CSR stores indptr and column indices. At most100,000
stored entries, and at most100,000 CSR pointer entries. Logical dimensions may be
large, up to2**31-1, without allocating their product. Explicit to_dense() and
matmul outputs remain subject to the dense100,000-element budget. Duplicates
are retained until coalescing and their gradients sum correctly; zero-valued
coalesced entries stay present. Empty sparse matrices use values=None and support
zero output/gradient matmul. Sparse×sparse, sparse optimizers, other ranks and
implicit densification are unsupported. `save_sparse`/`load_sparse` store bounded,
versioned plain JSON and reload constant values; no executable deserialization.

## Optional compiled CPU kernel

```python
from nil import native as n
path = n.build_cpu_kernel('/absolute/new-build-directory')
kernel = n.load_cpu_kernel(path)  # explicit trusted native code
result = n.Tensor([[1., 2.]]).matmul(n.Tensor([[3.], [4.]]), kernel=kernel)
print(result.item())  # 11.0
```

Builds require an existing C compiler and matching CPython development
headers. Linux uses a shared extension; macOS uses a bundle with dynamic
symbol lookup for the host Python architecture. Nothing is downloaded or
compiled at install time.
The ordinary wheel contains only Python/help/C source, with no bundled binary or
external numerical runtime. Output files live only in the requested directory;
existing binaries are not overwritten. A build manifest records source/binary
hashes, ABI, platform, architecture and compiler command. Loading verifies
the build platform, active ABI and binary hash. Existing Linux manifests
without the architecture field remain readable on the same platform and ABI.
Rebuild per Python ABI and target platform. The builder supplies no -march=native;
operator-supplied CC flags remain explicit build configuration.

The kernel keeps a tile of four rows and eight columns in local
accumulators when the shared dimension is at least 16. Remainder
rows and columns use the ordinary row loop. Every output element
accumulates products in the original order, with contraction
disabled by the default build. The Python boundary snapshots
sequence operands before converting entries and has a fast path
for ordinary Python floats.

Python remains the default. Pass kernel= explicitly for matmul; forward and both
matrix VJPs use it. Arithmetic, activations, sparse operations and reductions
remain Python. C/Python reductions may differ at float64 rounding level; acceptance
uses declared tolerances, not cross-backend bitwise equality. Exact optimizer
continuation requires the same supported execution configuration.

## Measured current stage

See the [matched Apple M5 benchmark](../BENCHMARKS.md) for native Python,
the compiled CPU kernel and FP64 CPU references from PyTorch, TensorFlow,
JAX and MLX.

The tiled CPU comparison measures the C boundary and tensor forward
plus backward separately on Apple Silicon. Timing depends on matrix
shape, conversion and graph overhead.
[Tiled CPU comparison](../BENCHMARKS.md#native-fp64-cpu-matmul-tiling)

The earlier C-kernel report records five fresh processes per backend
with the pre-tiling kernel, a 96×64 by 64×48 forward-plus-backward
workload, RSS, and compiler metadata.
[Earlier C-kernel report](benchmarks/2026-11-23-native-cpu-kernels.json)

The earlier [multiclass report](benchmarks/2026-11-23-native-multiclass.json)
records the preceding rank2 engine; its timings are historical. The new ND engine
also converges on that90x2 reference workload without numerical backends.

Native-only scope includes bounded dense regression/classification/MLPs,
first-order ND autograd, attention primitives, SGD/Adam, sparse×dense algebra
and scoped JSON persistence. Broader classical estimators,
large/deep models, ONNX, environment RL and GPU workflows still use explicit
optional backends. See module help for usage and the live phase checklist for
remaining device, large-model and coverage gates.
