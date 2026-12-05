<!-- docusaurus
title: Architecture
sidebar_position: 1
-->

# Architecture: expressions first, execution later

Synaptik separates a mathematical program from the resources that execute it. A [tensor](../appendix/glossary.md#tensor) is an immutable typed symbolic value, not an array with a hidden device pointer. Building `x.mul(x)` describes a computation. Differentiating it describes another computation. Capturing it produces an immutable, Tensor-free graph. Only the runtime/compiler boundary introduces native code and device storage.

This section assumes the [first computation](../start/first-computation.md) and [first gradient](../start/first-gradient.md). Read [modules and dependencies](modules.md) to locate an implementation, then follow [the program lifecycle](lifecycle.md) to understand why its responsibility lives there.

```mermaid
flowchart TB
  A[Tensor expressions and typed producers] --> B[Symbolic AD: ordinary Tensor expressions]
  A --> C[Graph capture]
  B --> C
  C --> D[Tensor-free logical IR]
  D --> E[Concrete shape specialization]
  E --> F[Provider lowering / shared StableHLO]
  F --> G[Native compiler and executable]
  H[Explicit host values / device state] --> I[Checked execution]
  G --> I
  I --> J[Publications and next state]
```

The arrows are transformations or explicit inputs, not a promise that every call runs every stage. A reusable compiled function amortizes capture and compilation. A logical artifact resumes at the captured-program boundary. A detached state checkpoint restores values, not a frontend DAG or native executable.

## Architectural invariants

**One semantic construction path.** Fluent Tensor methods delegate to responsibility-based factories in `tensor.ops`; `TensorProducer` invokes the shared pure `OperationInference` rules and creates canonical sibling outputs. Descriptor-only clients use the same inference instead of constructing throwaway tensors. See [typed operations](typed-operations.md).

**One differentiation engine.** Reverse mode operates on the lazy producer DAG and creates ordinary operations. Backends compile the resulting forward/derivative program; they do not own duplicate gradient rules. See [symbolic AD](autograd.md).

**Lexical, explicit control flow.** If/While/Scan templates are closed over declared formals. Capture translates them to independently scoped regions, not a global flat DAG containing foreign Tensor references. See [control flow](control-flow.md).

**No accidental state.** Names, state roles, input ports and update ports are explicit metadata around a pure transition. Tensor identity does not name a persistent parameter, and a parameter role does not itself request a gradient. See [capture, specialization and state](capture-specialization-state.md).

**Diagnostics observe; they do not drive execution.** A trace event contains timing/status/value-only metadata, not a captured program or buffer lease. See [diagnostics](diagnostics.md).

## Navigate by question

| Question | Read |
|---|---|
| Which module/package should own this feature? | [Modules and dependencies](modules.md) |
| What happens from a Tensor call to a numerical result? | [Program lifecycle](lifecycle.md) |
| Where are axes, dtypes and output shapes checked? | [Typed operations and inference](typed-operations.md) |
| Why is a gradient another Tensor? | [Symbolic automatic differentiation](autograd.md) |
| How are loops, branches and recurrence represented? | [Scoped control flow](control-flow.md) |
| How do symbolic shapes become a concrete ABI? | [Capture, specialization and state](capture-specialization-state.md) |
| Why is graph capture different from tracing? | [Diagnostics](diagnostics.md) |
| How do I add an operation correctly? | [Adding an operation](../development/adding-operation.md) |

## Related topics

- [Backend architecture and qualification](../backends/index.md)
- [Public API reference and generated Javadocs](../reference/api/index.md)
- [Persistence and data guides](../guides/index.md)
- [Terminology](../appendix/glossary.md) and [notation](../appendix/notation.md)
