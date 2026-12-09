<!-- docusaurus
title: Using Synaptik
sidebar_position: 1
-->

# Using Synaptik

Start with the task you want to complete. If you have not run an example yet, [start here](../start/index.md). Use the [API reference](../reference/index.md) to look up an argument or overload.

## A practical learning sequence

1. [Choose how to initialize model state](./initialization.md) and [pick a precision policy](./precision.md).
2. [Prepare data and batches](./data.md): decode, transform and collate CPU samples into typed host values.
3. [Choose how to execute](./execution.md#choose-the-execution-level): run once, reuse compiled code or open a session. Check [who owns each value](./tensors-and-state.md#four-different-objects) before adding transfers or readback.
4. [Check one optimizer update](./training-first-update.md), then [train and validate a run](./training-run.md) or [configure optimization](./training-optimization.md).
5. [Choose what to save and how to resume](./training-resume.md). See [persistence](./persistence.md) for exact schema, file formats and ownership.

To diagnose execution, use [tracing](./trace.md). For application workflows in a terminal, see [Studio](../extensions/studio.md).

## Follow the task rather than memorizing package names

Preparing a batch and preparing a model parameter both involve typed values, but they have different ownership and persistence roles. Likewise, saving a model for inference is not equivalent to saving an optimizer and source cursor for exact resume. Each guide introduces its own prerequisites and links to the corresponding definitions in the [glossary](../appendix/glossary.md).

## Related topics

- [Neural-network layer reference](../reference/nn/index.md)
- [Compilers and backends](../backends/index.md)
- [Extension development](../extensions/adding-extension.md)
