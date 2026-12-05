<!-- docusaurus
title: Models, builders, state and inspection
-->

# Models, builders, state and inspection

Prerequisites: [tensor expressions](../frontend/index.md), [state](../../appendix/glossary.md#state), and the [NN catalogue](index.md). `Model` represents an immutable symbolic composition with an exact ordered input/output signature. It is neither a runtime nor a mutable module registry.

## Declaration, initialization, execution

`Model.builder()` returns a mutable, caller-coordinated `ModelBuilder`. Declare the primary input before appending steps. `input(DataType,long...)` accepts positive static extents and rank at least one; `input(TensorDescriptor)` also permits symbolic dimensions where the selected recipe can prove its geometry. Accepted input types are F64/F32/F16/BF16 and INT32/INT64. Integers default to F32 parameters and stay integer at the boundary. FLOAT64 input is never implicitly narrowed by a builder policy.

`input(String,TensorDescriptor)` declares named auxiliary runtime inputs. The final ordered boundary is primary input, the shared scan-length vector if present, named auxiliaries in declaration order, then additional recurrent initial states in step order. Names select auxiliary inputs while assembling a model; `forward(List)` still takes an ordered list, not a name map.

<ApiExample file="NeuralExamples.java" region="modelLifecycle" />

Each `build()` snapshots recipes and final configuration and declares fresh automatic state leaves. It requires at least one step. It invokes symbolic inference to establish descriptors, but does not sample parameter values or allocate tensor element storage. Repeated builds do not share automatically declared state identities. Reusing explicitly supplied input leaves or a previously built child model does share those identities.

`precision`, `seed`, global `weights` and `biases` apply at build time, even if called after a step. `named(path)` names exactly the next appended step and must be consumed before building. Without it, names are `layers/<step>`; transforms count as steps. Named `weights(layerName,...)` and `biases(layerName,...)` override the corresponding built-in layer configuration and must match a used parameterized step. Stable names decouple a step's seed from its sequential position: named seeds use a deterministic name hash, unnamed seeds use the step index; separate parameter lanes differentiate input/hidden weights and biases. Exact random sequences are implementation-dependent across host/device generators, not a portable interchange format.

`initialState()` materializes fresh detached native-order host bytes from cold recipes. `initialState(Map<String,byte[]>)` overrides selected entries and supplies missing custom values; names and byte lengths must match the schema. `builder.initialState(snapshot)` supplies all or a subset of eventual entries with exact declaration matches. `withInitialization(name,initializer,seed)` replaces one recipe without changing symbolic identities. A `Tensor.input` is only a declaration: it cannot be mined for initial values.

```mermaid
sequenceDiagram
  participant Caller
  participant Builder
  participant Model
  participant Executor
  Caller->>Builder: append recipes, choose seed/policy
  Builder->>Model: build immutable symbolic boundary
  Caller->>Model: initialState()
  Model-->>Caller: detached snapshot bytes
  Caller->>Model: forward(inputs, TRAINING)
  Model-->>Caller: output and named update expressions
  Caller->>Executor: expressions + input feeds + state values
  Executor-->>Caller: output buffers and accepted next state
```

## Canonical named state

`schema()` records names, roles and descriptors. `stateInputs()` maps each canonical name to one original input-leaf identity. A name cannot describe two different leaves and one leaf cannot have aliases under multiple names. `parameters()` includes every PARAMETER entry; `trainableParameters()` is only the default optimizer selection. `withTrainableParameters(selected)` returns a selection view, rejects unknown/duplicate names, and does not remove values from checkpoints, inference or the full schema.

The `define` overloads accept: (1) explicit schema/bindings and no automatic values; (2) an exact-schema snapshot; or (3) named `Model.Initialization` recipes. `Definition.apply(inputs,state,mode)` must be pure and thread-safe. Every graph input reachable from outputs or updates must be a declared runtime input or state leaf; undeclared captured leaves are rejected. Constants and ordinary operations are allowed. Prototype inference is not a cache for arbitrary side effects.

<ApiExample file="NeuralExamples.java" region="customLayer" />

## Forward overloads and modes

- `forward(Tensor)` requires exactly one input and one output and captures inference.
- `forward(List<Tensor>)` captures inference and returns the full ordered output list.
- `forward(Tensor,mode)` requires one input and returns `ForwardResult`, allowing multiple outputs.
- `forward(List<Tensor>,mode)` uses canonical declared state.
- `forward(List<Tensor>,Map<String,Tensor>,mode)` applies exact named state expressions, useful when a preceding use of a shared block has produced updates.

All actual input descriptors must equal the declared dtype and shape, not merely be broadcast-compatible. Alternate state maps must have exactly the schema's names and descriptors. Output count and descriptors must remain identical between modes and calls. `ForwardResult` defensively snapshots its nonempty output list and update map; `output()` rejects a tuple. `ForwardResult.of(Tensor/List)` constructs a result with no updates.

`TRAINING` captures dropout draws and batch-normalization next-state expressions. `INFERENCE` must publish no updates. Neither mode mutates a model or a snapshot. Even repeated training graph construction does not advance stored RNG; execution must feed and commit returned next state. A custom training update may target any declared role if its descriptor matches; roles are not permission checks.

This standalone custom-model allowance does not extend to structured NN bodies:
`Layers.conditional/repeat/whileLoop/scan` reject PARAMETER updates. Their mutable state
carry is for buffers and RNG; see [structured composition restrictions](structured.md).

## Composition overloads

`then(UnaryOperator<Tensor>)` appends a pure stateless single-output transform; branches within the function are ordinary tensor expressions. `Model.then` likewise requires one existing output and preserves updates. Builder `then(schema,bindings[,snapshot],BiFunction)` declares explicit custom state for the callback and can reuse canonical identities. For multi-input/output/stateful custom layers prefer `Model.define`.

`then(name,child[,auxiliaryNames...])` imports a reusable child, passes the current activation as its first input, and prefixes child-local state paths unless an existing identity already has a canonical binding. `then(name,child,outputIndex,auxiliaryNames...)` explicitly selects a tuple output while preserving *all* child updates. Without an index, tuple outputs are rejected. Policy and first-input descriptor must match. `residual(name,child)` requires a single-input/output child with an identical descriptor and adds its result to the previous activation. The same child used twice shares state; updates from the first invocation feed the second.

Configured attention, transformer, feed-forward and positional builder overloads create the same public model-valued blocks. Configuration callbacks start from global policy, step seed and initializer defaults and must retain the final model precision. Mask-name arguments must match the resulting block's extra input order. Attention configured to return weights cannot be used as an implicit single stream; use the factory and explicit projection instead.

### Fluent operation families and forks

The [fluent family catalogue](fluent-families.md) exposes named activations, logical transforms, reductions, global pooling, selection and constant results. `cast` changes only the current activation, not the model's global precision or stored parameter dtype. Array-valued configuration is snapshotted at method call.

`fork(name)` opens a `BranchBuilder`. Each `branch(name, callback)` receives a fresh builder over the same current activation when the outer model is built, inheriting the final outer defaults; `branch(name, model)` imports an existing child with shared state identity. `concat(axis)`, `add()`, `multiply()` or `stack(axis)` close the fork and restore the sequential fluent stream. Branches have one public input/output in this convenience API; the standalone [Merging factories](branching.md) support complete common multi-input tuples.

An inherited branch activation is not another external input-preparation boundary: its exact dtype and shape, including scalar or BOOL intermediates, are preserved before its first step. Shared state updates feed subsequent branches in declaration order. Distinct callback-built models declare independent automatic parameters; the same supplied child shares them. An unresolved fork cannot be skipped by building/appending to the parent. See the [complete examples and initializer scoping](fluent-families.md#sequential-and-branched-construction).

## Inspection is not execution topology

<ApiExample file="NeuralExamples.java" region="inspection" />

`layers()` returns flat `LayerInfo` rows: name, kind, input/output descriptors and referenced canonical state names. `structure()` returns an explicit ordered `ModelStructure(layer,children,attributes)` hierarchy. `rebase(prefix,stateNames)` prefixes layer names verbatim and requires mappings for every state reference; include a slash in the prefix when needed. Attributes are descriptive strings, not executable wiring. Opaque custom definitions stay leaves.

`withInspection(flatLayers,structure)` changes metadata only; the root boundary and every state reference are validated. `summary()` / `ModelSummary.from(model)` never execute the definition. `rows()` attributes a shared state's count/bytes to the first row mentioning it. `parameterCount()` and `parameterBytes()` count all unique parameters, including frozen ones; `stateBytes()` includes buffers/RNG too. Totals include schema entries not assigned to a flat row. `toString()` prints this captured metadata, not measured device memory or compiler workspace.

## Shared supplied leaves and residual composition

<ApiExample file="NeuralExamples.java" region="suppliedParameters" />

## Three explicit definition routes

Without automatic recipes, supply the initial bytes explicitly:

<ApiExample file="NeuralExamples.java" region="callModelDefine0" />

An exact-schema snapshot can instead become the cold initialization source:

<ApiExample file="NeuralExamples.java" region="callModelDefine1" />

Or retain initializer/seed recipes without materializing host values at definition time:

<ApiExample file="NeuralExamples.java" region="callModelDefine2" />

## Related topics

[Layer catalogue](layers.md), [structured blocks](structured.md), [initialization](../../guides/initialization.md), [precision](../../guides/precision.md), [Java API](../api/index.md).
