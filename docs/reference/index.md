<!-- docusaurus
title: API reference
sidebar_position: 1
-->

# API reference: meaning, parameters and examples

**Know a Java class or method name?** Search the [generated Java API](./api/index.md) for packages, types, members and exact overloads.

**Looking for the right operation or trying to understand a call?** Browse the manual below by task. Its entries explain purpose, inputs and outputs, shapes and dtypes, ownership, examples, and invalid usage.

## Browse by responsibility

| Reference | What it covers |
| --- | --- |
| [Tensor and frontend operations](./frontend/index.md) | Creation, dtypes and shapes, scalar and elementwise functions, reduction, movement/indexing, linear algebra, spatial/neural operations, randomness and structured control flow. |
| [Neural-network layers](./nn/index.md) | Layer theory, actual operation composition, parameters/state, forward modes, initialization, Model composition and precision. |
| [Signal processing](./signal/index.md) | DFT modes and packing, STFT, windows and mel filters. |
| [Image processing](./image/index.md) | Resize and sampling geometry, channel rearrangement, ROI methods and detection postprocessing. |
| [Classical ML](./ml/index.md) | Preprocessing, fitted classifiers, regressors, text features and mapped scores. |
| [Training and optimizers](./training/index.md) | Loss/update assembly, optimizer parameters, groups, schedules, loss scaling and accumulation. |
| [Execution and run control](./execution/index.md) | Host values, compiled functions and sessions, evaluation, runners, monitoring, control and inspection. |
| [Data readers and pipelines](./data/index.md) | Decoding, transformations, batching, sequence preparation, deterministic cursors and ownership. |
| [State and persistence](./persistence/index.md) | Named schemas/snapshots, checkpoint and model formats, validation, atomic storage and the difference between model and run state. |
| [Generated Java API](./api/index.md) | Public signatures and overloads, with authored descriptions, snippets and symbol links where available. |

## Reading an operation or layer entry

Start with the purpose and inputs, then inspect the example. Its comments show concrete values or the mathematical values represented by a symbolic expression. The shape and dtype sections explain admission independently of the example's particular numbers. Gradient and implementation sections explain how the operation participates in a larger program.

A **mathematical identity** describes an ideal calculation. An **API condition** defines which calls are admissible. A **backend qualification** records what a concrete native path supports or how it behaves numerically. These are connected but not interchangeable. The [precision guide](../guides/precision.md) and [backend documentation](../backends/index.md) explain why a result dtype alone does not specify every private arithmetic step.

## Related topics

- [First computation](../start/first-computation.md)
- [Architecture](../architecture/index.md)
- [Adding an operation](../development/adding-operation.md)
- [Terminology](../appendix/glossary.md)
