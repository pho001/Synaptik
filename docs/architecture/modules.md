<!-- docusaurus
title: Modules and source dependencies
sidebar_position: 2
-->

# Modules and source dependencies

Start with [the architecture overview](index.md). This page maps responsibilities to production modules; a dependency arrow means **the source module on the left depends on the module on the right**. Test dependencies may additionally exercise a concrete provider without making it a production dependency.

```mermaid
flowchart BT
  state --> tensor
  graph --> tensor
  graph --> state
  graph --> trace
  checkpoint --> state
  nn --> tensor
  nn --> state
  training --> graph
  training --> state
  training --> trace
  runtime --> graph
  runtime --> state
  runtime --> trace
  stablehlo --> graph
  stablehlo --> runtime
  artifact --> graph
  artifact --> training
  artifact --> checkpoint
  artifact --> nn
  execution --> runtime
  execution --> training
  execution --> nn
  execution --> artifact
  execution --> data
  XLA[backends:xla] --> runtime
  XLA --> stablehlo
  IREE[backends:iree] --> runtime
  IREE --> stablehlo
  Studio[extensions:studio] --> execution
  Studio --> Onnx[extensions:onnx]
  Onnx --> artifact
  Studio --> artifact
  Studio --> nn
  Studio --> graph
  Studio --> state
  Studio --> tensor
  Studio --> runtime
  Studio --> training
  Studio --> trace
  examples --> execution
```

Transitive edges are omitted: for example `training` can use logical Tensor declarations through `graph`, and `execution` reaches state/checkpoint through its API dependencies. Neither `tensor` nor `trace` has production module dependencies. `data` uses JDK facilities rather than a numerical runtime.

## Logical frontend: `tensor`

`io.github.pho001.synaptik.tensor` contains Tensor, TensorDescriptor, TensorProducer, provenance, immutable Gradients, and structured body declarations. A producer is one operation occurrence; its outputs are canonical identity-bearing values. The producer is not a native kernel invocation.

| Package | Responsibility and boundary |
|---|---|
| `tensor.ops` | Responsibility-based public expression factories: creation, binary/unary, reductions, transforms, indexing, linear/spatial/neural, random and control-flow construction. Select factories apply the lexical autocast policy before inference. |
| `tensor.operation` | Sealed typed operation records; immutable semantic/geometry parameters; pure family descriptor inference. No storage or native capability probing. |
| `tensor.shape` | Logical shape algebra: static, named and expression dimensions, axis normalization, broadcasting, reshape and reduction geometry. A Shape does not contain strides or device layout. |
| `tensor.dtype` | Categories, promotion, exact typed scalar values and host conversion rules. Runtime casts need not preserve every host conversion implementation detail. |
| `tensor.autograd` | Reverse traversal, VJP dispatch and rules expressed using the same frontend factories; scoped replay/closure helpers. Public entrypoints are Autograd and the request-local primal bridge VjpContext, not private family-rule classes. |
| `tensor.precision` | Explicit lexical autocast policies. AD suspends ambient autocast so it follows the actual typed primal rather than applying a new forward policy. |
| `tensor.initialization` | Symbolic initializer recipes; constructing one is not materializing persistent model state. |

## Immutable program representation: `graph`

`graph.capture` prepares requested AD, resolves identity-based shared primals and traverses selected roots. `CaptureTraversal` is implementation machinery; users select publications through CaptureRequest and consume CapturedGraph. `StateCapture` adds named state/input/update mappings, but does not allocate state.

`graph.ir` owns Graph, GraphNode, GraphValue, GraphRegion and GraphOperation. The captured representation contains no frontend Tensor/Gradients objects. Its operations may reuse immutable logical dtype/shape/semantic values from `tensor`. NodeId and ValueId are dense local indices, not globally stable model identifiers.

`graph.specialization` resolves symbolic geometry and revalidates concrete descriptors, preserving graph-local identities. It is shared by providers, so a provider cannot silently reinterpret a named dimension differently. None of these packages owns native buffers, optimization profiles, kernel selection or executable state.

## State, persistence, models and training

`state` owns canonical named schemas, roles, descriptors and detached raw-value snapshots. `checkpoint` serializes those values with integrity/schema validation; it does not know graph capture or a compiler. `artifact` persists the allowlisted logical graph/program boundary together with its model/training metadata, rather than serializing Java frontend object graphs or native handles. Follow the [persistence guide](../guides/persistence.md) and [format reference](../reference/persistence/formats.md) for file formats and lifetime rules.

`nn` depends only on symbolic tensors and named state. It declares model composition and initialization, leaving buffers to execution. `training` constructs gradient/update expressions and stateful transitions using ordinary capture and AD. Optimizer policy belongs there, not in backend kernels or checkpoint loading. Their public workflows are described in the [NN reference](../reference/nn/index.md) and [guides](../guides/index.md).

## Runtime contracts and native separation

`runtime` is the representation-neutral resource API: devices, buffers, program/code leases, checked results and state versions. Its SPI separates provider selection and compilation from callers. ServiceLoader discovers RuntimeProvider implementations; this is not a generic registry into which an arbitrary typed frontend operation can be installed.

`stablehlo` is the shared lowering implementation and ABI metadata boundary. XLA and IREE use it but retain different native compiler/runtime integrations. XLA/PJRT and IREE HAL/VM resources, compiler subprocess policy, native loading and target qualification belong in `backends:xla` and `backends:iree`. Python preparation scripts used by builds do not make Python the execution engine. See [backends](../backends/index.md).

`execution` combines explicit host values, compiled sessions, run ownership, source adapters and logical programs. It borrows a caller-owned runtime; it does not add storage to Tensor. Applications and Studio use these services alongside canonical public domain types from the modules owning them. Public API does not require a common package prefix or copied metadata views. Native provider implementations remain outside Studio's compile-time dependencies. The [public surface policy](../development/public-api.md) classifies application, provider and backend contracts.

`extensions:onnx` converts detached inference graphs and saved values using the public artifact, graph and tensor APIs. Studio uses the same converter as Java applications. See [ONNX import and export](../extensions/studio.md#onnx-import-and-export).

## Rules when changing source

1. Put semantic facts in typed records/inference, not a generic string/attribute map or a second runtime signature registry.
2. Keep descriptor inference pure. A dtype or shape check must not open a runtime, read an array or inspect hardware.
3. Keep capture structural. Automatic gradient preparation is explicit in the request facade; traversal does not rediscover mathematical derivatives.
4. Do not import `graph`, `runtime`, StableHLO or backend classes into `tensor`; that would reverse the lifecycle boundary.
5. Do not import a concrete backend into shared state/model/training/execution policy. Provider-specific behavior belongs behind runtime interfaces and explicit configuration.
6. Keep `.internal` implementation packages out of public examples and extension dependencies. Link public contracts, even when a source guide explains where an internal integration point lives.
7. Extend all real consumers of a new sealed operation: AD, specialization, lowering and allowlisted persistence, with qualification tests. A compiling switch is not an end-to-end feature.

## Related topics

- [Lifecycle](lifecycle.md), [typed operations](typed-operations.md), [adding an operation](../development/adding-operation.md)
- [Adding a backend](../backends/adding-backend.md) and [public extensions](../extensions/public-api.md)
- [Verification strategy](../development/verifying-changes.md)
