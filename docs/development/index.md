<!-- docusaurus
title: Development
sidebar_position: 1
-->

# Develop against the real boundaries

A Synaptik change should preserve the separation between logical mathematics, immutable programs and resource-owning execution. Start with [modules and source dependencies](../architecture/modules.md), then choose the guide for the boundary you need to extend. The source and focused consumer regressions are authoritative when an older design archive differs from current behavior.

## Choose the smallest complete change

An application helper often needs only composition of public operations. A reusable NN layer additionally needs explicit parameter/state declarations and model integration. A new mathematical primitive reaches more consumers: descriptor inference, VJP, graph capture/specialization, allowlisted persistence and shared lowering. A backend implements runtime/provider contracts without putting native decisions into Tensor. An extension consumes public APIs without importing `.internal` packages.

```mermaid
flowchart TD
  N[Desired user behavior] --> C{Which boundary changes?}
  C -->|Existing math composition| O[Operation / composition guide]
  C -->|Model declaration| L[Layer guide]
  C -->|Compiler or device| B[Backend guide]
  C -->|Client / Studio integration| E[Extension guide]
  O --> V[Focused real-consumer verification]
  L --> V
  B --> V
  E --> V
  V --> D[Public docs + initialized executable examples]
```

| Contribution | Guide |
|---|---|
| Typed frontend operation or composed helper | [Adding an operation](adding-operation.md) |
| Layer/model behavior | [Adding an NN layer](adding-layer.md) |
| Native compiler/device provider | [Adding a backend](../backends/adding-backend.md) |
| Consumer/public extension | [Public API boundaries](../extensions/public-api.md), [adding an extension](../extensions/adding-extension.md) |
| Supported packages, signatures and compatibility | [Public surface and compatibility](public-api.md) |
| Explanations, snippets and Javadocs | [Documentation workflow](documentation.md) |
| Check selection and regressions | [Verifying changes](verifying-changes.md) |

## Trace a real feature before introducing another convention

For multiplication, follow Tensor.mul → BinaryOps.mul → TensorProducer → OperationInference. Its derivative routes through VjpDispatcher to BinaryVjpRules; graph capture retains its typed semantics, specialization validates concrete descriptors and shared StableHLO lowering compiles its result. This small trail exposes the same boundaries as much larger spatial/recurrent operations without requiring a new registry or abstraction.

For stateful features, trace named schema/input/update roles rather than looking for mutable Tensor storage. For native features, trace runtime SPI/provider selection and explicit code/buffer leases rather than making `tensor` discover a device. See [the full lifecycle](../architecture/lifecycle.md).

## Completion means consumer behavior

Tests should exercise the public route a user will take and inspect actual values, gradients, shape/state or failure behavior. Internal graph-shape assertions are useful additional evidence but are not substitutes for a real consuming program. Document backend-qualified limits explicitly; do not make a frontend feature appear complete by silently skipping unsupported cases or returning a fake result.

## Related topics

- [Architecture](../architecture/index.md)
- [API/Javadocs](../reference/api/index.md)
