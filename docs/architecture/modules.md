<!-- docusaurus
title: Modules and source dependencies
sidebar_position: 2
-->

# Modules and source dependencies

Use this map to find the module that owns a change:

- **Meaning, shapes or derivatives:** start in `tensor` (and `nn` for model composition).
- **Captured programs or saved values:** start in `graph`, `state` or `artifact`.
- **Execution or native resources:** start in `execution` or `runtime`; check the concrete provider for code and buffers.

The diagram shows **source dependencies**, not the [order of execution](lifecycle.md). Each arrow points from the dependent module to its dependency.

```mermaid
flowchart BT
  state --> tensor
  graph --> tensor
  graph --> state
  graph --> trace
  nn --> tensor
  nn --> state
  signal --> tensor
  image --> tensor
  ml --> tensor
  ml --> artifact
  training --> graph
  training --> state
  training --> trace
  runtime --> state
  runtime --> trace
  runtime --> stablehlo[compilers:stablehlo]
  stablehlo --> graph
  artifact --> graph
  artifact --> training
  artifact --> state
  artifact --> nn
  artifact --> image
  execution --> runtime
  execution --> graph
  execution --> stablehlo
  execution --> training
  execution --> nn
  execution --> artifact
  execution --> data
  execution --> image
  XLA[backends:xla] --> runtime
  XLA --> stablehlo
  IREE[backends:iree] --> runtime
  IREE --> stablehlo
  Studio[Studio application] -. SDK .-> execution
  Studio -. SDK .-> Onnx[extensions:onnx]
  Onnx --> artifact
  Onnx --> signal
  Onnx --> image
  Onnx --> ml
  Onnx --> training
  Workbench[Workbench application] -. SDK .-> artifact
  Workbench -. SDK .-> execution
  Workbench -. SDK .-> Onnx
  Workbench -. Maven .-> Catalog[Editor palette]
  Studio -. Maven .-> Catalog
  Catalog -. SDK .-> nn
  Studio -. SDK .-> artifact
  Studio -. SDK .-> nn
  Studio -. SDK .-> data
  Studio -. SDK .-> graph
  Studio -. SDK .-> state
  Studio -. SDK .-> tensor
  Studio -. SDK .-> runtime
  Studio -. SDK .-> training
  Studio -. SDK .-> trace
  examples --> execution
```

This diagram shows selected production source dependencies. Platform-specific runtime-only bundling is listed in the [application installation guide](../start/install-apps.md). Neither `tensor` nor `trace` has production module dependencies. `data` uses JDK facilities rather than a numerical runtime.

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

- **`state`:** canonical names, roles, descriptors and detached raw values.
- **`artifact`:** allowlisted logical programs and model/training metadata, not frontend objects or native handles. Its `artifact.checkpoint` package serializes detached values against a state schema.

See [persistence](../guides/persistence.md) to choose a file and [wire formats](../reference/persistence/formats.md) for its layout.

`nn` depends only on symbolic tensors and named state. It declares model composition and initialization, leaving buffers to execution. `training` constructs gradient/update expressions and stateful transitions using ordinary capture and AD. Optimizer policy belongs there, not in backend kernels or checkpoint loading. Their public workflows are described in the [NN reference](../reference/nn/index.md) and [guides](../guides/index.md).

`signal` and `image` supply public DSP and spatial operations built on `tensor`; `ml` supplies preprocessing and inference for fitted classical models. See the [API reference](../reference/index.md#browse-by-responsibility) for the native entry points.

## Runtime contracts and native separation

`runtime` is the provider-independent resource API: devices, buffers, code leases, checked results and state versions. Its SPI separates provider selection and native compilation from callers. `DeviceRuntime.compile` consumes detached `StableHloModule` or `StatefulProgram` values, not captured graphs. `ServiceLoader` discovers `runtime.spi.RuntimeProvider` implementations; this is not a registry for frontend operations or alternate IRs.

`compilers:stablehlo` lowers ordinary and stateful graphs and owns their physical signature, target and publication metadata. It depends on `graph`, not on `runtime` or a provider. XLA/PJRT and IREE HAL/VM resources, compiler subprocess policy, native loading and target qualification belong in `backends:xla` and `backends:iree`. Python preparation scripts used by builds do not make Python the execution engine. See [backends](../backends/index.md).

`execution` combines explicit host values, compiled sessions, run ownership, source adapters and logical programs. It lowers captured graphs through `StableHloLowering` and passes the detached result to its caller-owned runtime for native compilation. It does not add storage to Tensor. Applications and Studio use these services alongside canonical public domain types from the modules owning them. Public API does not require a common package prefix or copied metadata views. Native provider implementations remain outside Studio's compile-time dependencies. The [public surface policy](../development/public-api.md) classifies application, provider and backend contracts.

`extensions:onnx` translates between ONNX and Synaptik's logical model artifacts. It uses public native operations, including `signal`, `image` and `ml`, plus artifact and training APIs for portable state and phases. Studio and Java applications use the same converter; Synaptik owns execution. See [ONNX import and export](../extensions/onnx.md).

Studio and Workbench are independent Gradle builds. Dotted arrows show dependencies on published artifacts. The framework builds and tests without either application or their shared palette. Studio owns terminal UI, CLI options and experiment directory policies. Workbench owns notebook execution, diagram layout and save dialogs. Its offline help comes from SDK source JARs.

The separate `extensions/model-catalog` build supplies native editor block presets and typed auxiliary-port choices to Studio and Workbench. Each editor owns its labels, groups and placement behavior. The presets use public NN factories; the resulting model source owns the connections and result ports. The catalog is bundled with both applications, not published as part of the Java SDK. Changes to insertion defaults do not alter existing saved models.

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
