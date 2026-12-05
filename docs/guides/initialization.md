<!-- docusaurus
title: Initialization without hidden tensor storage
-->

# Initialization without hidden tensor storage

Prerequisites: [models and state](../reference/nn/models.md), [tensor/state guide](tensors-and-state.md). [Initialization](../appendix/glossary.md#initialization) chooses the starting numerical values of declared state. Declaring a parameter and choosing its initial values are deliberately separate operations.

## Three interfaces, two evaluation routes

`TensorInitializer.initialize(shape,dataType,seed)` returns an ordinary lazy tensor expression. `StateInitializer.initialize(StateEntry,seed)` returns detached, native-order logical host bytes for a named state entry. `nn.initialization.Initializer` implements both interfaces; it does not cause a symbolic tensor to own those bytes. `WeightInitializer.forFans(fanIn,fanOut)` selects an `Initializer` from the applying layer's actual layout geometry.

```mermaid
flowchart LR
  R[Initializer recipe + explicit seed] --> S[Symbolic initialize shape/type]
  S --> G[Lazy fill/random/cast graph]
  R --> H[Host initialize StateEntry]
  H --> B[Detached native-order bytes]
  B --> Snapshot[StateSnapshot]
  G --> Execution[Explicit execution, if requested]
```

<ApiExample file="NeuralExamples.java" region="initializationRecipes" />

`Model.initialState()` uses the host route. It creates fresh detached values each call and never uploads them. `initialState(overrides)` uses supplied bytes first, then recipes, failing by name if a declaration has neither. `Model.define` can instead bind an exact-schema snapshot or `Model.Initialization(initializer,seed)` map. Supplied `Tensor` leaves have no automatic values: a symbolic weight input is not a hidden initialized array.

## Complete built-in recipe catalogue

| Recipe | Numerical contract |
|---|---|
| `zeros()` | Exact zero in every dtype, including false |
| `ones()` | Exact one in every dtype, including canonical true |
| `constant(value)` | Finite double rounded to requested floating format |
| `normal(mean,standardDeviation)` | Normal draws with finite mean and finite nonnegative standard deviation; zero deviation is constant fill |
| `uniform(lower,upper)` | Finite ordered bounds; equal bounds are constant fill |
| `glorotUniform(fanIn,fanOut)` | Uniform symmetric range with half-width $\sqrt{6/(f_{in}+f_{out})}$ |
| `glorotNormal(fanIn,fanOut)` | Zero-mean normal with standard deviation $\sqrt{2/(f_{in}+f_{out})}$ |
| `kaimingReluNormal(fanIn)` | Zero-mean normal with standard deviation $\sqrt{2/f_{in}}$ |
| `kaimingReluUniform(fanIn)` | Uniform symmetric range with half-width $\sqrt{6/f_{in}}$ |
| `rng()` | Exact INT64 `[2]` key/counter initialized to `(seed,0)` |

The zero-argument Glorot/Kaiming methods return **fan-aware policies**, not tensors; the explicit-fan overloads return concrete recipes. Every supplied fan must be positive. General random/constant recipes require floating dtype; only zeros/ones support all logical dtypes, while `rng` specifically requires INT64 `[2]`. Low floating values may overflow/underflow after rounding despite finite recipe inputs; choosing a finite distribution does not guarantee every low-format result is representable.

## Why fans matter

For independent centered inputs and weights, a linear unit's variance approximately satisfies

$$\operatorname{Var}(y)\approx f_{in}\operatorname{Var}(w)\operatorname{Var}(x).$$

$f_{in}$ counts contributions to an output and $f_{out}$ counts outgoing contributions. Glorot balances forward/backward scales; Kaiming's ReLU gain compensates for the approximate half of activations gated off. These are modeling assumptions, not stability proofs for arbitrary architectures.

The library supplies actual layout-aware fans: affine weight `[O,I]` uses `(I,O)`; embedding `[V,E]` uses `(E,V)`; grouped spatial kernel `[O,I/g,K...]` uses `((I/g)*volume,(O/g)*volume)`; recurrent packed weights use gate-expanded output width. No initializer guesses orientation by sorting tensor dimensions. Normalization scales remain canonical ones and are not randomized by the global weight policy.

## Builder and factory selection

`weights(policy)` / `biases(recipe)` set global defaults applied at build time. Named variants target the exact `named` step. Default weights are Glorot uniform; biases are zero. `Layers.Options(seed,weights,biases)` supplies the same configuration to factories, while `defaults(seed)` chooses those defaults. Attention and block options accept `initialization(Layers.Options)`.

Use `withInitialization(name,StateInitializer,seed)` for a precise state-entry replacement, e.g. a loaded table. `builder.initialState(snapshot)` and `initialState(overrides)` can override automatic recipes. Overrides must match the complete canonical descriptor/byte count. Freezing a parameter does not remove its initialization or checkpoint data.

## Reproducibility boundaries

The host path uses seeded `L64X128MixRandom`; the symbolic route uses graph RNG and an explicit key/counter. Each is deterministic independently, **not bitwise equivalent to the other**. Named step seeds include a deterministic name hash; unnamed steps include their index. Same seed/configuration yields repeatable cold host snapshots within that implementation, but a checkpoint is the appropriate way to preserve exact trained values across refactors. Model forwards do not resample parameters. Host snapshot sizes are bounded by Java array capacity, with oversized entries rejected.

## Symbolic recipes and explicit RNG bytes

<ApiExample file="NeuralExamples.java" region="initializerFamilies" />

## Focused recipe calls

### Exact fills and general distributions

<ApiExample file="NeuralExamples.java" region="callInitializersZeros0" />

<ApiExample file="NeuralExamples.java" region="callInitializersOnes0" />

<ApiExample file="NeuralExamples.java" region="callInitializersConstant1" />

<ApiExample file="NeuralExamples.java" region="callInitializersNormal2" />

<ApiExample file="NeuralExamples.java" region="callInitializersUniform2" />

### Fan-aware policies and explicit-fan overloads

The zero-argument methods defer fan selection to the applying layer; explicit-fan
overloads fix that geometry immediately. These fragments call both routes rather
than implying that a constant initializer demonstrates random initialization.

<ApiExample file="NeuralExamples.java" region="callInitializersGlorotUniform0" />

<ApiExample file="NeuralExamples.java" region="callInitializersGlorotUniform2" />

<ApiExample file="NeuralExamples.java" region="callInitializersGlorotNormal0" />

<ApiExample file="NeuralExamples.java" region="callInitializersGlorotNormal2" />

<ApiExample file="NeuralExamples.java" region="callInitializersKaimingReluNormal0" />

<ApiExample file="NeuralExamples.java" region="callInitializersKaimingReluNormal1" />

<ApiExample file="NeuralExamples.java" region="callInitializersKaimingReluUniform0" />

<ApiExample file="NeuralExamples.java" region="callInitializersKaimingReluUniform1" />

<ApiExample file="NeuralExamples.java" region="callInitializersRng0" />

## Related topics

[Precision](precision.md), [persistence/state](tensors-and-state.md), [NN catalogue](../reference/nn/index.md), [adding a layer](../development/adding-layer.md), [Java API](../reference/api/index.md). Implementation: `nn.initialization.Initializers`, `Model.initialState` and `ModelBuilder.Context`.
