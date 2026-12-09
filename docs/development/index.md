<!-- docusaurus
title: Development
sidebar_position: 1
-->

# Develop against the real boundaries

Start with the outcome you want below: build the checkout, add a feature or prepare a release. To locate its implementation, consult [modules and source dependencies](../architecture/modules.md). Where a historical design differs, use the current code and focused consumer regressions.

## Choose the smallest complete change

Reuse a public composition when it already expresses the feature. Add a layer when you need explicit model state or composition. Add a primitive when you need new tensor semantics, and a backend only for a new compiler or device integration. An extension consumes the public API without importing `.internal` packages.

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
| Build a checkout or package local apps | [Build from source](build-from-source.md) |
| Stage, sign and publish a release | [Release runbook](releases.md) |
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
