<!-- docusaurus
title: Program lifecycle
sidebar_position: 3
-->

# From expression to checked result

This page follows one real program through the layers introduced in [the module map](modules.md). The distinctions matter when debugging: a successful symbolic construction proves a logical descriptor contract, not that a particular compiler/device supports every dtype or exceptional-value case.

## 1. Declare values, then construct expressions

`Tensor.input(dtype, shape)` declares a leaf with no provenance. It does not discover data from a Java variable of the same name. `Tensor.full(shape, scalar)` describes a fill with exact scalar bits; it does not allocate one host object per element.

A fluent operation delegates to its factory, which constructs one TensorProducer after shared inference. Producer outputs retain their producer and output index. Reusing one Tensor reuses its identity; constructing the same-looking arithmetic twice creates two occurrences. No general structural common-subexpression elimination occurs at this stage.

## 2. Prepare requested derivatives

A floating scalar loss can produce immutable symbolic Gradients. Reverse mode starts with a one seed and accumulates ordinary expressions. Preparing gradients neither uploads input values nor compiles a backward executable. A capture request may ask the facade to prepare derivatives, or publish already prepared Gradients; [AD architecture](autograd.md) explains the distinction.

<ApiExample file="GraphExamples.java" region="capture" />

The example requests one scalar forward publication and one vector derivative. At `x=[2,-3]`, the mathematical results are `13` and `[4,-6]`, but the displayed fragment has not evaluated them. Its explicit input declaration fixes a one-port ABI even if a future selected output does not use that leaf.

## 3. Capture a Tensor-free logical graph

GraphCapture validates scopes, prepares requested automatic derivatives, binds shared primal recipes and captures all selected roots in one structural traversal. Canonical siblings of multi-output producers remain distinct ports of one occurrence. Temporary Tensor-to-ValueId correspondence is discarded.

CapturedGraph separates the physical Graph from its forward and gradient publication roles. Forward requests must be distinct; repeating a forward Tensor is rejected rather than deduplicated. Targets must be distinct within each individual gradient request. Cross-role aliases remain valid: different gradient requests can select the same target, and a physical value can serve forward and gradient roles. A disconnected gradient does not force its target into graph inputs merely to label the publication: its target descriptor remains metadata and its primal ValueId is optional.

```mermaid
sequenceDiagram
  participant C as Consumer
  participant F as Tensor factories
  participant A as Autograd
  participant G as GraphCapture
  participant S as Shape specialization
  participant R as DeviceRuntime/provider
  C->>F: Build typed expressions
  F-->>C: Canonical symbolic outputs
  C->>G: CaptureRequest + explicit inputs/publications
  opt Automatic gradient requests
    G->>A: Differentiate exact loss identity
    A-->>G: Ordinary derivative expressions + primal recipes
  end
  G-->>C: Immutable Tensor-free CapturedGraph
  C->>R: lower(graph, bindings, trace)
  R->>S: Resolve concrete geometry
  S-->>R: Concrete graph with preserved IDs
  R-->>C: Representation-neutral Program
  C->>R: compile(program)
  R-->>C: Compiled code lease
  C->>R: Invoke with explicit buffers/state
  R-->>C: Checked publications / next state
```

## 4. Specialize shapes and lower

Named dimensions describe identity, not mutable extents. ShapeBindings supplies concrete nonnegative sizes; inference from actual descriptors can solve supported unambiguous input equations. GraphSpecializer resolves all nested regions and semantic target shapes, derives resolvable result unknowns using inference, and rejects inconsistent concrete descriptors. It does not rebuild a frontend DAG or change local graph IDs.

Lowering then produces a runtime Program. The shared StableHLO path maps logical operations, regions and checked status to compiler IR/ABI metadata. The [backend](../appendix/glossary.md#backend) owns native optimizations and compilation; a Program interface is not a universal promise that all providers must consume the same text representation.

## 5. Compile, bind and execute

Native compilation produces a resource-owning executable/code lease. Actual values enter through explicit buffers or host bindings. A compiled ABI determines input order, dtype and concrete shape; equal element counts alone do not make two descriptors interchangeable.

Execution validates its inputs and publishes checked results. A mathematical output expression does not override a failed checked operation such as invalid dynamic indexing. State updates are accepted as a transition rather than mutating the old state during expression construction. Device buffer leases and detached host readback have different ownership; close native resources using their public contracts.

High-level Execution performs this orchestration for one-shot host computations. Reusable functions keep compiled code/device resources available across calls. Polymorphic functions retain a bounded set of concrete specializations inferred from actual input descriptors rather than making native code arbitrarily shape-polymorphic.

## What can be saved or reused?

| Representation | Reuse/persistence meaning |
|---|---|
| Tensor DAG / Gradients | In-process symbolic expressions and identity bindings; not a durable model format. |
| CapturedGraph / StatefulGraph | Immutable logical program and explicit boundary metadata; no frontend objects or device storage. |
| Logical artifact | Versioned allowlisted program/model persistence; must pass validation before execution. |
| State snapshot/checkpoint | Named typed values; no graph identity or native executable. |
| Program / compiled function | Provider lowering and code resources; backend-specific lifetime/cache rules apply. |
| TraceEvent | Diagnostic observation only, not a replayable program or training checkpoint. |

## Related topics

- [Capture, specialization and named state](capture-specialization-state.md)
- [Diagnostics versus capture](diagnostics.md)
- [Execution and persistence guides](../guides/index.md)
- [Backend qualification](../backends/index.md) and [API reference](../reference/api/index.md)
