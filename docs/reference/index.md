<!-- docusaurus
title: API reference
sidebar_position: 1
-->

# API reference: meaning, parameters and examples

A reference entry answers a precise question about a supported API without assuming that you have already read the entire manual. It explains what the call means, all of its parameters, the required values and shapes, what it returns or changes, and how to recognize invalid usage. Mathematical definitions are accompanied by named symbols and examples; they do not replace the actual dtype, shape and ownership rules.

## Browse by responsibility

| Reference | What it covers |
| --- | --- |
| [Tensor and frontend operations](./frontend/index.md) | Creation, dtypes and shapes, scalar and elementwise functions, reduction, movement/indexing, linear algebra, spatial/neural operations, randomness and structured control flow. |
| [Neural-network layers](./nn/index.md) | Layer theory, actual operation composition, parameters/state, forward modes, initialization, Model composition and precision. |
| [Training and optimizers](./training/index.md) | Loss/update assembly, optimizer parameters, groups, schedules, loss scaling and accumulation. |
| [Execution and run control](./execution/index.md) | Host values, compiled functions and sessions, evaluation, runners, monitoring, control and inspection. |
| [Data readers and pipelines](./data/index.md) | Decoding, transformations, batching, sequence preparation, deterministic cursors and ownership. |
| [State and persistence](./persistence/index.md) | Named schemas/snapshots, checkpoint and model formats, validation, atomic storage and the difference between model and run state. |
| [Generated Java API](./api/index.md) | Exact public types, signatures, overloads, parameter descriptions, snippets and Java-symbol crosslinks. |

## Reading an operation or layer entry

Start with the purpose and inputs, then inspect the example. Its comments show concrete values or the mathematical values represented by a symbolic expression. The shape and dtype sections explain admission independently of the example's particular numbers. Gradient and implementation sections explain how the operation participates in a larger program.

A **mathematical identity** describes an ideal calculation. An **API condition** defines which calls are admissible. A **backend qualification** records what a concrete native path supports or how it behaves numerically. These are connected but not interchangeable. The [precision guide](../guides/precision.md) and [backend documentation](../backends/index.md) explain why a result dtype alone does not specify every private arithmetic step.

## Related topics

- [First computation](../start/first-computation.md)
- [Architecture](../architecture/index.md)
- [Adding an operation](../development/adding-operation.md)
- [Terminology](../appendix/glossary.md)
