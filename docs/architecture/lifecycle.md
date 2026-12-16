<!-- docusaurus
title: Program lifecycle
sidebar_position: 3
-->

# From expression to checked result

Follow a symbolic calculation through capture, specialization and execution. If construction succeeds but execution fails, look at the first failing stage: a valid logical descriptor does not establish support on a particular compiler and device. The [module map](modules.md) locates the implementation for each stage.

## 1. Declare values, then construct expressions

`Tensor.input(dtype, shape)` declares a leaf with no provenance. It does not discover data from a Java variable of the same name. `Tensor.full(shape, scalar)` describes a fill with exact scalar bits; it does not allocate one host object per element.

A fluent operation delegates to its factory, which constructs one TensorProducer after shared inference. Producer outputs retain their producer and output index. Reusing one Tensor reuses its identity; constructing the same-looking arithmetic twice creates two occurrences. No general structural common-subexpression elimination occurs at this stage.

## 2. Prepare requested derivatives

A floating scalar loss can produce immutable symbolic Gradients. Reverse mode starts with a one seed and accumulates ordinary expressions. Preparing gradients neither uploads input values nor compiles a backward executable. A capture request may ask the facade to prepare derivatives, or publish already prepared Gradients; [AD architecture](autograd.md) explains the distinction.

<ApiExample file="GraphExamples.java" region="capture" />

The example requests one scalar forward publication and one vector derivative. At `x=[2,-3]`, the mathematical results are `13` and `[4,-6]`, but the displayed fragment has not evaluated them. Its explicit input declaration fixes a one-port ABI even if a future selected output does not use that leaf.

## 3. Capture a Tensor-free logical graph

GraphCapture validates scopes, prepares requested automatic derivatives, binds shared primal recipes and captures all selected roots in one structural traversal. Canonical siblings of multi-output producers remain distinct ports of one occurrence. Temporary Tensor-to-ValueId correspondence is discarded.

`CapturedGraph` separates the physical graph from the roles callers asked it to publish:

- **Logical roles keep their order.** Repeating a forward tensor creates another publication of the same physical value. Targets must be distinct within each gradient request.
- **Aliases across roles.** The same target can appear in different requests. A physical value can serve both forward and gradient roles.
- **Disconnected targets.** The target descriptor still labels its gradient. Its primal `ValueId` is optional, so this metadata does not add a graph input.

```mermaid
sequenceDiagram
  participant C as Consumer
  participant F as Tensor factories
  participant A as Autograd
  participant G as GraphCapture
  participant L as StableHloLowering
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
  C->>L: lower(graph, bindings, target, trace)
  L->>S: Resolve concrete geometry
  S-->>L: Concrete graph with preserved IDs
  L-->>C: StableHloModule
  C->>R: compile(module)
  R-->>C: Compiled code lease
  C->>R: Invoke with explicit buffers/state
  R-->>C: Checked publications / next state
```

## 4. Specialize shapes and lower

Named dimensions describe identity, not mutable extents. ShapeBindings supplies concrete nonnegative sizes; inference from actual descriptors can solve supported unambiguous input equations. GraphSpecializer resolves all nested regions and semantic target shapes, derives resolvable result unknowns using inference, and rejects inconsistent concrete descriptors. It does not rebuild a frontend DAG or change local graph IDs.

`StableHloLowering` maps logical operations, regions and checked status to textual StableHLO and physical ABI metadata. For a stateful graph it also maps named state to physical inputs and updates. Lowering can run without opening a device, using either the portable target or a declared provider/device/profile. For device-specific compilation on an opened runtime, pass the destination `Device.target()` to `StableHloLowering.lower`, then hand the result to `DeviceRuntime.compile` for that same device. The [execution facade](../guides/execution.md) coordinates these stages for you.

## 5. Compile, bind and execute

`DeviceRuntime.compile` rejects a module whose recorded target is neither portable nor the selected device's target. It does not change devices or lower the graph again. The [backend](../appendix/glossary.md#backend) compiles the admitted module into a resource-owning code lease. Actual values enter through explicit buffers or host bindings. The physical signature determines input order, dtype and concrete shape; equal element counts alone do not make two descriptors interchangeable.

Execution checks its inputs before publishing outputs. A failed operation such as invalid dynamic indexing prevents publication regardless of the mathematical expression. State updates produce an accepted next version, not an in-place mutation during graph construction.

**Ownership:** close native leases as their public contracts require. A detached host readback has a separate lifetime.

High-level Execution performs this orchestration for one-shot host computations. Reusable functions keep compiled code/device resources available across calls. Polymorphic functions retain a bounded set of concrete specializations, selected using input descriptors and, when needed, operands computed by a runtime shape prelude. This is not a single arbitrarily shape-polymorphic native executable.

## What can be saved or reused?

| Representation | Reuse/persistence meaning |
|---|---|
| Tensor DAG / Gradients | In-process symbolic expressions and identity bindings; not a durable model format. |
| CapturedGraph / StatefulGraph | Immutable logical program and explicit boundary metadata; no frontend objects or device storage. |
| Logical artifact | Versioned allowlisted program/model persistence; must pass validation before execution. |
| State snapshot/checkpoint | Named typed values; no graph identity or native executable. |
| StableHloModule / StatefulProgram | Detached lowering result: text, physical signature, publication maps, target and, for stateful graphs, state bindings. |
| Compiled function | Device-specific code lease; closing it does not invalidate previously published buffers. |
| TraceEvent | Diagnostic observation only, not a replayable program or training checkpoint. |

## Related topics

- [Capture, specialization and named state](capture-specialization-state.md)
- [Diagnostics versus capture](diagnostics.md)
- [Execution and persistence guides](../guides/index.md)
- [Backend qualification](../backends/index.md) and [API reference](../reference/api/index.md)
