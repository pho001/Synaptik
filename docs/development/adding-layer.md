<!-- docusaurus
title: Adding a symbolic neural layer
-->

# Adding a symbolic neural layer

Build a feature-gain layer from existing operations. It starts as the identity, owns one trainable scale vector and gets its derivative from ordinary multiplication. If the behavior needs a new mathematical primitive, follow [Adding an operation](adding-operation.md) rather than adding an eager execution path to the layer.

See the [Model contract](../reference/nn/models.md), [named state](../guides/tensors-and-state.md), [initialization](../guides/initialization.md) and [precision](../guides/precision.md) for the corresponding API decisions.

## 1. Specify the boundary and invariant

As a concrete example, a feature gain takes $X\in\mathbb{R}^{B\times C}$ and trainable $g\in\mathbb{R}^{C}$ and returns

$$
Y_{bc}=X_{bc}g_c.
$$

$B$ is batch size, $C$ feature width, $b,c$ element indices. Input/output share the same dtype/shape; scale is initialized to ones, so initial behavior is the identity. State has one canonical PARAMETER entry `gain/scale[C]`. There is no mode-dependent running buffer and no RNG. This small contract is more useful than inventing a base `Module` class or a second parameter registry.

## 2. Declare state, do not store arrays on tensors

<ApiExample file="NeuralExamples.java" region="customLayer" />

The example is a complete supported composition using `Model.define`, not pseudocode. `Tensor.input` declares the scale identity; `StateEntry` declares its canonical name/role/descriptor; `StateSchema` and the binding map must match exactly. `Model.Initialization(Initializers.ones(),0)` supplies a cold recipe. Only `initialState()` generates actual detached bytes. The definition receives exact ordered runtime inputs, named symbolic state and explicit mode; it must be pure and thread-safe and may be invoked for prototype inference during construction.

A raw gain class could expose schema/bindings similarly to `Linear`, but a public model-valued factory composes directly with `then(name,child)` and `residual(name,child)` without another ownership system. Do not capture an undeclared `Tensor.input` in a lambda: model validation walks both outputs and updates and rejects it.

For a stateless built-in family, follow `Activations`, `Transforms`, `Reductions`, `Pooling`, `Selection` and `Constants`: define the actual Tensor expression once, expose a Model with an empty schema, and attach accurate `LayerInfo`/`ModelStructure` attributes. The package-private `LayerModels` helper centralizes that boundary; it is not extension API. The fluent builder delegates to the same family factory, avoiding another mathematical implementation or a recursive factory-to-builder-to-factory path. Multi-input indexing models declare their index descriptor as a real runtime input. Multi-output operators retain all outputs unless the caller explicitly selects a port.

For fork-and-merge composition, reuse the public [Merging](../reference/nn/branching.md) model factories rather than Java concurrency. A scalar conditional is a different construct from evaluating several branches and combining their outputs. [Fluent forks](../reference/nn/fluent-families.md) inherit initialization defaults at build time and thread shared next-state in declaration order.

## 3. Compose and preserve canonical identity

Use builder `then(name,child)` for a single-output block; use its output-index overload for tuples, supplying auxiliary runtime names in the child's input order. The child's precision and first descriptor must match the activation exactly. If the same child is reused, it shares the same parameter identity and its first canonical name. If independent weights are desired, build a second child. Do not copy a shared leaf under two schema aliases. `ModelStructure` inspection is optional descriptive hierarchy, not an ownership mechanism or execution graph.

```mermaid
flowchart TD
  Contract[Shape, dtype, state and mode contract] --> Declare[Input leaves + StateSchema + canonical bindings]
  Declare --> Define[Pure Model.Definition]
  Define --> Compose[Public Tensor operations]
  Declare --> Init[Cold initializer recipes]
  Init --> Snapshot[Detached initial snapshot]
  Compose --> AD[Existing operation VJPs]
  Compose --> Capture[Capture / lower / execute]
  Snapshot --> Capture
  AD --> Training[Training graph and state acceptance]
  Capture --> Persist[Schema-qualified snapshot persistence]
  Training --> Persist
```

## 4. Make modes explicit

Stateless gain returns `ForwardResult.of(output)` in either mode. For a layer with buffers, declare BUFFER entries and return a `ForwardResult(outputs,updates)` only in TRAINING; inference must have an empty update map. Each update key must be declared and each update descriptor must equal that entry's descriptor. RNG is likewise explicit state, usually INT64 `[2]`; use graph random APIs and publish the next-state tensor instead of sampling with host `Random` during forward.

When composing children, pass the current named state into `child.forward(inputs,state,mode)` and merge its returned updates. A second invocation of a shared child must receive preceding updates, not stale leaves. The public builder already handles this for imported blocks. Do not mutate `StateSnapshot`, global counters, cached activations or a model-level training flag. Training and inference outputs must have the same descriptors even when their graphs differ.

## 5. Establish initialization and precision

Gain's ones initializer is exact; random affine kernels instead use `WeightInitializer.forFans` with actual orientation and group geometry. Explain all fan choices and expose explicit seed/configuration. If callers supply symbolic leaves without recipes, require explicit initial bytes rather than fabricating random or zero data. Use canonical state dtype from the selected policy. A model binds operation-level autocast itself; do not hand-write casts that undo sensitive-op widening or narrow F64 unexpectedly. This example chooses F32 deliberately rather than claiming a generic policy implementation it does not provide.

## 6. Prove derivatives and state behavior

For scalar loss $L=\sum_{bc}Y_{bc}$, the gain example has

$$
\frac{\partial L}{\partial X_{bc}}=g_c,\qquad
\frac{\partial L}{\partial g_c}=\sum_b X_{bc}.
$$

With two rows of threes and $g=[1,1,1]$, output remains two rows of threes, input gradient is all ones, and gain gradient is `[6,6,6]`. The shared region uses input twos, hence `[4,4,4]`. These exact small examples detect a wrong broadcast axis or missing gradient reduction. `Autograd.grad(loss,gain)` follows existing multiply/broadcast VJPs; adding a layer does not require a second VJP registration.

Check the guarantees a caller can observe:

- **Construction:** exact shapes and dtypes before and after, detached initial bytes, repeatability, canonical sharing and independent fresh instances.
- **Modes and persistence:** matching mode signatures, correct named updates, inactive masked or padded values where applicable, and round-trip state preservation.
- **Gradients:** compare analytic values and finite differences on an available real backend. `NeuralExamples.verify()` already covers initialized gain values, its gradient descriptor, pretrained bytes and training/inference update roots. Those symbolic checks do not prove numerical execution.

## 7. Persist and resume the actual state

Persistence consumes the schema-qualified values, not the definition lambda or a Java object graph. Keep canonical names/roles/descriptors stable, including BUFFER/RNG entries. Save accepted next state from execution/training, not a newly regenerated `initialState()`. On load, validate the exact schema and reconstruct the same symbolic model, then bind restored bytes through the state/execution boundary. A frozen parameter is still persisted. Runtime hidden inputs for recurrent layers are not model state unless your application explicitly stores them separately. See [tensors and state](../guides/tensors-and-state.md) for the repository's persistence APIs.

For the gain layer, save its current model-state snapshot with `Checkpoint.save(path, snapshot)`
and reload with `Checkpoint.load(path, model.schema())`; this preserves `gain/scale` as exact
logical values after wire decoding, without serializing the `Definition` callback.
Rebuild the model recipe and pass the loaded snapshot into the execution boundary. For full
optimizer continuation use the complete training schema rather than projecting only the gain.
The following shared fragment shows the real bounded checkpoint round-trip, including required
declarations and byte checks; the [persistence guide](../guides/persistence.md) distinguishes
model state from full training/artifact/run continuation.

<ApiExample file="DataPersistenceExamples.java" region="stateRoundTrip" />


## Public API documentation and acceptance

Every new constructor/record component/builder overload must explain units, shape, dtype, defaults, valid ranges, seed effects and mode behavior. Link the same initialized short snippet region from Markdown and Javadoc. Add the family to the NN catalogue and provide accurate composition/shape diagrams. Do not promise backend support merely because a graph can be constructed. Source examples: public `Linear`, `FeedForward`, `TransformerEncoder`, `TransformerDecoder` and `Positions`; package-private state-composition helpers are implementation references, not supported external extension APIs.

## Related topics

[NN catalogue](../reference/nn/index.md), [structured models](../reference/nn/structured.md), [initialization](../guides/initialization.md), [precision](../guides/precision.md), [Java API](../reference/api/index.md).
