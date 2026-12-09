<!-- docusaurus
title: Neural-network API
sidebar_position: 1
-->

# Neural-network API

Use `ModelBuilder` to assemble a model step by step, or start with a reusable `Layers` factory from the catalogue below. Both produce immutable symbolic [layers](../../appendix/glossary.md#layer), not allocated device tensors. For a walkthrough, see [a first model](../../start/first-model.md); for the declaration, state and forward contracts, see [models and composition](models.md).

```mermaid
flowchart LR
  D[Descriptors and configuration] --> B[ModelBuilder or Layers factory]
  B --> M[Immutable symbolic Model]
  M --> F[Forward expressions]
  M --> I[Explicit initialState]
  I --> S[Detached StateSnapshot bytes]
  F --> E[Execution or training client]
  S --> E
  E --> N[Outputs and committed next state]
```

## Catalogue

| Family | Public entry points | Logical layout and state |
|---|---|---|
| [Affine and spatial](layers.md) | `Linear`, `Layers.linear`, builder `linear`, `conv1d/2d/3d`, `maxPool1d/2d/3d`, `averagePool1d/2d/3d`, `flatten` | Feature-last affine; channel-first spatial |
| [Activations, transforms and constants](activation-transforms.md) | `Activations`, `Transforms`, `Constants` | Stateless named models over frontend operations; explicit dtype conversions |
| [Reductions, pooling and selection](reduction-selection.md) | `Reductions`, `Pooling`, `Selection` | Explicit reduction axes, channel-first global pooling and real runtime index inputs |
| [Forks and merges](branching.md) | `Merging`, `Merging.Branch`, builder `fork/branch/concat/add/multiply/stack` | Common inputs, canonical shared state and declaration-order updates |
| [Embedding and normalization](normalization-embedding.md) | `Layers.embedding`, `EmbeddingBuilder`, `EmbeddingWeights`, builder `embedding`, `layerNorm`, `rmsNorm`, `batchNorm`, `dropout` | Explicit parameters, running buffers and RNG |
| [Attention](attention.md) | `Attention.self/cross`, `Layers.multiHeadSelfAttention/multiHeadCrossAttention`, builder `selfAttention/crossAttention` | `[batch,time,features]`; Boolean allowed-edge masks |
| [Transformer blocks](transformers.md) | `FeedForward.create`, `TransformerEncoder.create`, `TransformerDecoder.create`, matching `Layers` and builder methods | Pre-norm residual composition; GELU or SwiGLU |
| [Positions](positions.md) | `Positions.learned/rotary/rotaryModel`, `Layers.learnedPositions/rotaryPositions`, builder positional steps | Absolute BTC table; adjacent-pair BHTD rotation |
| [Recurrent](recurrent.md) | RNN/GRU/LSTM, length-aware scans, cells, bidirectional factories | `[time,batch,features]`; explicit initial/final hidden states |
| [Structured composition](structured.md) | `conditional`, `repeat`, `whileLoop`, `scan`, `then`, `residual` | Exact tuple signatures; state threaded through control flow |
| [Model and inspection](models.md) | `Model`, `ModelBuilder`, `ForwardResult`, `LayerInfo`, `ModelStructure`, `ModelSummary` | Canonical state identities and immutable inspection |

All public Java types and overloads are linked from the [Java API reference](../api/index.md). Factories with a `long seed` select default Glorot-uniform weights and zero biases. Their `Layers.Options` overloads allow explicit initializer policies. These are cold recipes: only `initialState()` produces host bytes. A raw `Linear` deliberately has no automatic initializer.

The [fluent family catalogue](fluent-families.md) shows every new builder overload with initialized arguments. A layer need not own parameters: an activation, cast, reduction or shape change is still a named inspectable block. The ordinary `.then(...)` and `Model.define` routes remain available for custom tensor expressions; neither introduces a second differentiation engine.

## Shared example

<ApiExample file="NeuralExamples.java" region="modelLifecycle" />

The region is maintained in [NeuralExamples.java](../../../examples/src/documentation/java/io/github/pho001/synaptik/examples/docs/NeuralExamples.java), together with a backend-independent `verify()` that checks real state bytes, selection and mode contracts. Symbolic output-value comments are mathematical expectations, not claims of execution.

## Related topics

- [Initialization](../../guides/initialization.md) and [precision](../../guides/precision.md)
- [Adding a layer](../../development/adding-layer.md)
- [Frontend operations](../frontend/index.md), [architecture](../../architecture/index.md)
