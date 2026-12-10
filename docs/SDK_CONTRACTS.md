# SDK contracts and release boundary

NIL 0.2.1 remains alpha. The versioned [workflow inventory](WORKFLOWS.md) defines
bounded supported paths, independent of the broader 32-area roadmap. A stable
release requires compatibility tests against the declared Python/backend profiles,
packaged offline help, deterministic examples, explicit failure behavior and
migration notes for each changed persisted schema. This document specifies the
current boundary; it does not declare a stable 1.0 release.

| Family | Input | Result | Prediction | Persistence |
|---|---|---|---|---|
| Classical | estimator, features, optional targets/weights | ClassicalResult | nil.predict(result, features) | nil.save/load; trusted artifacts only |
| Neural | torch module, dataset/loader, task/config | TrainingResult | nil.predict(result, inputs, device_name=...) | nil.training.checkpoint |
| Online RL | native algorithm, environment | RLTrainingResult | nil.predict(result, observations) | nil.rl.save/load |
| Offline RL | declared transition dataset | OfflineResult | policy's native interface | offline workflow checkpoint |
| Centralized RL | per-agent transitions/policies | CentralizedResult | explicit policy mapping | centralized workflow checkpoint |
| Native | bounded native model/tensors | model/history/steps mapping | model call | native JSON save/load APIs |

`nil.contracts.result_info(result).to_dict()` gives a schema-1 metadata view of all
six families. Numerical payloads stay in their original outcomes. Paths are
references and may no longer exist. `MapDataset`, `Predictor`, and
`SingleModelResult` are structural typing protocols, not backend or shape checks.

Neural prediction/evaluation accept either a module or its TrainingResult and
restore its train/eval mode even after forward failure. They may move the model
to the selected device. Classical transforms use nil.transform and require an
estimator exposing transform. No callback, file or registration runs on import.

TrainingConfig validates precision, worker budgets and optimizer parameters.
Neural callbacks receive `(trainer, run, row)`; backend RL callbacks retain their
native contract. Neural cancellation is cooperative between batches, with an
explicit cancelled result; process execution limits provide separate containment.
Native fit and classical estimator fitting do not promise universal mid-fit
cancellation. Progress and lifecycle details remain family-specific.

Public helpers use ValueError for invalid declared options/data, TypeError for
unsupported object kinds, MissingDependencyError (an ImportError) for missing optional backends (with install
instructions), and native filesystem/backend exceptions where documented. Backend
exceptions are not erased or made falsely interchangeable. No global configuration
or environment mutation is required to use the structural interfaces.

Extensions use the existing process-local `nil.register_model(name, factory,
group=..., help_path=...)`. Factories load lazily, names cannot replace built-ins,
and a help.md accompanies each shipped module. Registration does not install
packages, load plugins from the network or introduce a second registry.

## Compatibility policy for the first stable release

Existing native tensor constructors, optimizer JSON schemas and implicit
one-element `backward()` calls keep their compatibility behavior.
`Tensor.backward(gradient=...)` adds first-order VJPs without changing the
persisted tensor format. The native dtype/device fields report actual storage.
`backward(..., retain_graph=False)` and `Tensor.release_graph()` opt
into dropping a result's saved backward edges. The default retains
history for repeat backward. [Graph lifetime contract](NATIVE_ENGINE.md#custom-operators-and-gradient-history)
The experimental `nil.native.einsum` API uses the same FP64 CPU tensors and
first-order gradient contract. Its equation and work limits are tracked in
[the native engine guide](NATIVE_ENGINE.md#einstein-summation).
Experimental `nil.native.custom_vjp` callbacks receive immutable values and
return gradients in input order. `Tensor.detach()` creates an independent
constant copy. [Custom operator contract](NATIVE_ENGINE.md#custom-operators-and-gradient-history)
Experimental `nil.native.jvp` returns a constant primal and tangent pair
for a single native Tensor output. Its execution leaves existing leaf
gradients intact. [Forward-mode contract](NATIVE_ENGINE.md#forward-mode-differentiation)
Experimental `nil.native.vjp` and `nil.native.jacobian` return detached
first-order results in explicit input order. Reverse-mode transforms
treat captured tensors as constants and preserve existing leaf gradients.
[Functional derivative contract](NATIVE_ENGINE.md#functional-pullbacks-and-jacobians)
Experimental native `LayerNorm` uses the `nil-native-layernorm-v1`
JSON state with an explicit normalized shape, epsilon and affine
configuration. Existing native Sequential archives remain readable.
[Normalization contract](NATIVE_ENGINE.md#native-layer-normalization)
Experimental `CausalLM` checkpoints use `nil-native-causal-lm-v1`
for equal head counts and `nil-native-causal-lm-v2` with a `kv_heads`
configuration for grouped attention. Both use the existing native
JSON envelope. Stable dotted names and
registration order restore optimizer slots in the same parameter order.
[Decoder checkpoint contract](NATIVE_ENGINE.md#native-causal-decoder-and-checkpoints)
Experimental `CausalLM.decode` returns inference logits and an
in-memory cache bound to one model instance and parameter version.
Completed pages are shared across cache snapshots while their
logical element counts include the whole context.
The native model checkpoint stores the model parameters.
[Cached decoder contract](NATIVE_ENGINE.md#cached-native-decoder-inference)
Experimental training tile sizes are set per call. They change
attention workspace and gradient accumulation order. Model
checkpoints store the model parameters independently of tile size.
[Query-tiled training attention](NATIVE_ENGINE.md#query-tiled-training-attention)
Native model, tensor, and sparse saves exclusively publish a
complete, synced JSON file. An existing destination raises
`FileExistsError`. A failure after publication can leave the
complete destination visible.
[Native artifact publication](NATIVE_ENGINE.md#native-artifact-publication)
Experimental `SequenceTrainer.save` and `SequenceTrainer.load`
use `nil-native-sequence-training-v1` for globally shuffled batches.
Length-bucketed dense runs use `nil-native-sequence-training-v2`.
Runs with tiled attention use `nil-native-sequence-training-v3`
and store the tile size and batching policy. All three versions
are readable by the current trainer. Each archive records the
minibatch cursor, step-decay configuration, data fingerprint and
execution kernel identity with the model and optimizer.
[Native sequence trainer contract](NATIVE_ENGINE.md#resumable-native-minibatch-training)
Experimental `Conv2d` uses `nil-native-conv2d-v1` for filter and bias
state with explicit groups and spatial settings. It can appear in
the existing native Sequential envelope. Tiling is internal to
execution and adds no checkpoint field. Changing reduction order
can change floating-point rounding for a tiled filter gradient.
[Convolution contract](NATIVE_ENGINE.md#native-2d-convolution)
Experimental recurrent cell artifacts use `nil-native-grucell-v1`
and `nil-native-lstmcell-v1` within the native JSON envelope.
The envelope stores model weights and optional optimizer state.
Live recurrent state is passed explicitly across scans.
[Recurrent contract](NATIVE_ENGINE.md#native-gru-and-lstm)
Future changes to storage ownership, alias semantics or promotion require
review and a compatibility plan before migration.

The CPU release scope covers the base install and CLI, offline help and model
registration, native reference tensor and sparse operations, dataset snapshots,
owned CPU workers and the workflows exercised by the installed classical,
Torch and RL profiles. Each backend profile applies only to its named targets.
Specialist adapters, larger pretrained workflows and the seven preview areas
retain their published evidence and limits while wider release acceptance is
open. Managed TLS serving has a single-tenant scope.

- The base wheel targets CPython 3.10–3.12 on Linux, macOS and Windows. For
  numerical workflows, the [backend matrix](BACKEND_COMPATIBILITY.md) specifies
  the operating systems, backend versions and device combinations with evidence.
  A dependency constraint describes what an installer can resolve. The workflow
  inventory records what NIL has exercised on each target.
- Public entry points are the documented APIs and CLI commands attached to
  validated workflows. Experimental rows can change during alpha releases.
  After a workflow enters stable support, compatible fixes use patch releases,
  additive changes use minor releases, and breaking removals use major releases.
  Give users at least one minor release of warning and a migration path for a
  planned removal. Document urgent security changes in the applicable release notes.
- Validate input shape and option values at the workflow boundary. Keep backend
  failures and supported exception types visible to callers. Classical workflows
  use explicit feature and target arguments. Neural training uses datasets or
  loaders that yield input/target batches, or a documented custom scalar loss.
  RL control takes a native algorithm and keeps environment ownership explicit.
- Neural callbacks receive completed epoch metrics and can request an early
  finish or cancellation. The cancelled result points to the last committed
  checkpoint when one exists. RL callbacks keep the backend step contract and
  record requested and actual timesteps. Native and classical jobs that need
  external deadlines can use owned execution where the operating system supports it.
- Treat artifact schemas as separate from the SDK version. Keep supported
  readers for the previous stable artifact schema or ship an explicit checked
  migration before changing a writer. Reject unrecognized schemas with the
  original artifact intact. Classical joblib and trusted RL artifacts require
  a trusted source and the documented backend version. Neural checkpoint resume
  checks model structure, data and the recorded backend environment. Native JSON
  artifacts retain their existing reader and are exercised in the wheel upgrade check.

Before promotion, build the exact candidate on the declared CI matrix and
attach installed-wheel, offline help, example, upgrade and uninstall evidence
to that version. Record skipped or blocked targets alongside the passing jobs.
See the [installation checks](INSTALLATION.md#release-verification).

Independent-engine milestones remain separate: native dtype/device expansion,
custom/higher-order differentiation, broader CPU kernels, then actual accelerator
operators with numerical and resource acceptance. Integrated Torch/sklearn
coverage does not complete these milestones. GPU and actual older-PC acceptance
remain open in the [roadmap](project/TODO.md).

Recorded [2026-11-24 framework acceptance](benchmarks/2026-11-24-framework.json):
regular-wheel 153 Torch, 36 RL, 70 current-classical and 68 minimum-classical tests,
all with zero skips and all installed examples passing. Hosted full SDK regression
passed 1,253 tests with 46 explicitly skipped optional-target cases. Passive discovery
loaded no numerical backends; five fresh-process samples measured median NIL import
0.22ms (excluding interpreter startup), explicit inventory/package-metadata query
42.48ms, and at most 20,258,816-byte total interpreter peak RSS on this host.
These timings are observations, not performance guarantees or older-PC acceptance.
