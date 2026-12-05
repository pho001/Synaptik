<!-- docusaurus
title: Using Synaptik
sidebar_position: 1
-->

# Using Synaptik

These guides connect the small first examples to real application tasks. They explain not only which methods to call, but which values and resources exist at each point, what changes during a successful step, and what must be retained to reproduce or resume a run.

If you are new to the framework, begin with [Start here](../start/index.md). The [API reference](../reference/index.md) is available whenever you need the exact meaning of an argument or overload.

## A practical learning sequence

1. [Tensors and state](./tensors-and-state.md): distinguish symbolic expressions, host values, resident buffers and named snapshots.
2. [Initialization](./initialization.md): understand parameter declarations, seeds, fan geometry and when values are actually created.
3. [Precision and autocast](./precision.md): understand parameter, compute and optimizer types without assuming backend-independent private arithmetic.
4. [Data preparation](./data.md): load and transform data, assemble batches, handle variable sequences and preserve source identity.
5. [Execution](./execution.md): compile and reuse functions/sessions, bind values and manage device resources.
6. [Training](./training.md): assemble loss and updates, validate, monitor progress and control the run.
7. [Persistence and resume](./persistence.md): choose what to save and restore the correct level of state.
8. [Trace and inspection](./trace.md): inspect a run without confusing diagnostics with the program or changing training state.
9. [Studio](../extensions/studio.md): perform application workflows through the terminal client and understand its public-API boundary.

## Follow the task rather than memorizing package names

Preparing a batch and preparing a model parameter both involve typed values, but they have different ownership and persistence roles. Likewise, saving a model for inference is not equivalent to saving an optimizer and source cursor for exact resume. Each guide introduces its own prerequisites and links to the corresponding definitions in the [glossary](../appendix/glossary.md).

## Related topics

- [Neural-network layer reference](../reference/nn/index.md)
- [Compilers and backends](../backends/index.md)
- [Extension development](../extensions/adding-extension.md)
