<!-- docusaurus
title: Models, builders, state and inspection
-->

# Models, builders, state and inspection

Build a `Model` to declare an immutable graph with ordered input and output ports. Call `initialState()` for initial bytes, then capture `forward(...)` expressions and pass them to an executor. The model is neither a runtime nor a mutable module registry. See also [tensor expressions](../frontend/index.md), [state](../../appendix/glossary.md#state) and the [NN catalogue](index.md).

## Declaration, initialization, execution

**Declare the primary input before appending steps.** `Model.builder()` returns a mutable, caller-coordinated builder. `input(DataType,long...)` requires positive static extents and rank at least one; `input(TensorDescriptor)` also allows symbolic dimensions where the recipe can prove its geometry. Supported dtypes are F64/F32/F16/BF16 and INT32/INT64. Integer inputs stay integer at the boundary and default to F32 parameters. Builder policy never implicitly narrows F64 input.

Use `inputExact(TensorDescriptor)` to pass the runtime tensor directly to the first step. It accepts all tensor dtypes, scalar and empty shapes, and symbolic dimensions. Each step validates its input and applies the model's operation-level autocast rules. With `FLOAT16` policy and an exact `FLOAT32` input, ReLU produces `FLOAT32`.

**Feed inputs in order.** The public boundary is the primary input, the shared scan-length vector if present, auxiliaries declared with `input(String,TensorDescriptor)` in declaration order, then recurrent initial states in step order. Auxiliary names are for assembly; `forward(List)` takes a list, not a map.

<ApiExample file="NeuralExamples.java" region="modelLifecycle" />

**Build the graph before initializing it.** `build()` needs at least one step. It snapshots recipes and final configuration and infers descriptors without sampling parameters or allocating tensor element storage. Every build declares fresh automatic state leaves; explicitly supplied leaves and reused child models keep their identities.

**Distinguish global defaults from step settings.** `precision`, `seed`, global `weights` and `biases` apply at build time, even when called after a step. `named(path)` names exactly the next appended step and must be consumed before building. Otherwise the name is `layers/<step>` (transforms count). Named `weights(layerName,...)` and `biases(layerName,...)` override the corresponding built-in settings and must match a used parameterized step.

For `feedForward`, `selfAttention` and `crossAttention`, `build()` rejects `biases(layerName,...)` if the block's final options specify `bias(false)`. A global bias initializer applies only to layers that declare biases.

Named steps derive their seeds from a deterministic name hash, not their position; unnamed steps use the step index. Separate parameter lanes distinguish input/hidden weights and biases. Exact random sequences depend on host/device generators and are not an interchange format.

**Materialize or supply state explicitly.** `initialState()` returns fresh detached native-order host bytes. Use `initialState(Map<String,byte[]>)` to override entries or supply missing custom values; names and byte lengths must match the schema. `builder.initialState(snapshot)` accepts all or a subset of eventual entries with exact declaration matches. `withInitialization(name,initializer,seed)` replaces one recipe without changing leaf identities. A `Tensor.input` declaration contains no values to recover.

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

| Call | Use it to obtain |
| --- | --- |
| `forward(Tensor)` | One inference tensor from a model with exactly one input and output. |
| `forward(List<Tensor>)` | The full ordered inference output list. |
| `forward(Tensor,mode)` | A `ForwardResult` for a single input, with one or more outputs. |
| `forward(List<Tensor>,mode)` | A `ForwardResult` using the canonical declared state. |
| `forward(List<Tensor>,Map<String,Tensor>,mode)` | A `ForwardResult` using explicit named state expressions, e.g. after a preceding call updates shared state. |

All actual input descriptors must equal the declared dtype and shape, not merely be broadcast-compatible. Alternate state maps must have exactly the schema's names and descriptors. Output count and descriptors must remain identical between modes and calls. `ForwardResult` defensively snapshots its nonempty output list and update map; `output()` rejects a tuple. `ForwardResult.of(Tensor/List)` constructs a result with no updates.

**Choose the mode before capturing the graph.** `TRAINING` captures dropout draws and batch-normalization next-state expressions. `INFERENCE` must publish no updates. Neither mode mutates the model or snapshot; capturing training expressions repeatedly does not advance stored RNG. Feed the current state at execution and commit the returned next state. Custom training can update any declared role if the descriptor matches; roles are not permission checks.

This standalone custom-model allowance does not extend to structured NN bodies:
`ControlFlow.conditional/repeat/whileLoop/scan` reject PARAMETER updates. Their mutable state
carry is for buffers and RNG; see [structured composition restrictions](structured.md).

## Composition overloads

`then(UnaryOperator<Tensor>)` appends a pure stateless single-output transform; branches within the function are ordinary tensor expressions. `Model.then` likewise requires one existing output and preserves updates. Builder `then(schema,bindings[,snapshot],BiFunction)` declares explicit custom state for the callback and can reuse canonical identities. For multi-input/output/stateful custom layers prefer `Model.define`.

| To compose a child | Use |
| --- | --- |
| Import its single output | `then(name,child[,auxiliaryNames...])`. Tuple outputs are rejected without an index. |
| Keep one output from a tuple | `then(name,child,outputIndex,auxiliaryNames...)`. The selected port becomes the activation; **all** child updates are retained. |
| Add its result to the activation | `residual(name,child)`. Requires one input and one output, both with the activation descriptor. |

The child must match the policy and accept the current activation as its first input. Imported state paths are prefixed unless a leaf already has a canonical name. Reusing the same child shares state, and the second invocation receives updates from the first.

Configured attention, transformer, feed-forward and positional builder overloads create the same public model-valued blocks. Configuration callbacks start from global policy, step seed and initializer defaults and must retain the final model precision. Mask-name arguments must match the resulting block's extra input order. Attention configured to return weights cannot be used as an implicit single stream; use the factory and explicit projection instead.

### Fluent operation families and forks

The [fluent family catalogue](fluent-families.md) exposes named activations, logical transforms, reductions, global pooling, selection and constant results. `cast` changes only the current activation, not the model's global precision or stored parameter dtype. Array-valued configuration is snapshotted at method call.

`fork(name)` opens a `BranchBuilder`. Each `branch(name, callback)` receives a fresh builder over the same current activation when the outer model is built, inheriting the final outer defaults; `branch(name, model)` imports an existing child with shared state identity. `concat(axis)`, `add()`, `multiply()` or `stack(axis)` close the fork and restore the sequential fluent stream. Branches have one public input/output in this convenience API; the standalone [Merging factories](branching.md) support complete common multi-input tuples.

An inherited branch activation is not another external input-preparation boundary: its exact dtype and shape, including scalar or BOOL intermediates, are preserved before its first step. Shared state updates feed subsequent branches in declaration order. Distinct callback-built models declare independent automatic parameters; the same supplied child shares them. An unresolved fork cannot be skipped by building/appending to the parent. See the [complete examples and initializer scoping](fluent-families.md#sequential-and-branched-construction).

## Inspection is not execution topology

<ApiExample file="NeuralExamples.java" region="inspection" />

`layers()` returns flat `LayerInfo` rows: name, kind, input/output descriptors and referenced canonical state names. `structure()` returns the ordered `ModelStructure(layer,children,attributes)` hierarchy from the authored source when one is available. `rebase(prefix,stateNames)` prefixes layer names verbatim and requires mappings for every state reference; include a slash in the prefix when needed. Descriptive attributes do not define wiring.

For an opaque Java computation, the `Model.define` overload with a final `Function<LayerInfo, ModelStructure>` lets you name or describe the boundary when you define it. The function receives the inferred `Custom` layer exactly once; there is no extra forward or initialization call. Match the root's input and output descriptors and refer only to declared state names, including in child descriptions. The model still has one flat row for this opaque boundary. Describing internal parts does not claim graph anchors or make them editable.

`summary()` / `ModelSummary.from(model)` never execute the definition. `rows()` attributes a shared state's count/bytes to the first row mentioning it. `parameterCount()` and `parameterBytes()` count all unique parameters, including frozen ones; `stateBytes()` includes buffers/RNG too. Totals include schema entries not assigned to a flat row. `toString()` prints this captured metadata, not measured device memory or compiler workspace.

### Authored source

`Model.source()` exposes a portable builder graph when available. It keeps named data ports, ordered operands, and separate identities for authored uses, even for two identity branches that return the same underlying tensor. For fixed Dropout the source retains both modes; `forward(...)` binds the requested mode separately from any public Boolean input.

A portable custom step is stored as an opaque use: its computation and neighboring connections survive saving and reopening, but its internals have no editable layer properties. Portable callbacks describe tensor operations over declared inputs, state, and closed tensor constants. They must not depend on hidden Java state, object identity, or a declared operand's producer. Java-only callbacks can still run through `Model.forward(...)`. A callback that requires the caller's activation producer may run as a Java composition but reject capture with an unbound phase input. If inference is independent of that producer, it can still be saved without the unsupported training phase.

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
