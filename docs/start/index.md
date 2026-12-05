<!-- docusaurus
title: Start here
sidebar_position: 1
-->

# Start here: from a description to a real calculation

This sequence introduces Synaptik without assuming that you already know its package names or compiler terminology. You will first describe a small mathematical calculation, then execute it, construct a gradient and assemble a neural-network model. Each step explains what exists before and after the call and links to the full API and implementation account.

## The sequence

1. [Install the required tools](./installation.md). Learn which tools are needed to build the framework and which are needed only to build the documentation.
2. [Describe and execute a calculation](./first-computation.md). Separate symbolic Tensor values from host data and resident device buffers.
3. [Construct your first gradient](./first-gradient.md). Follow a scalar loss back to its input and read actual derivative values.
4. [Build your first model](./first-model.md). Understand how layers declare parameters without silently allocating or initializing them.
5. Continue with [initialization](../guides/initialization.md), [data](../guides/data.md), [execution](../guides/execution.md) and [training](../guides/training.md).

## What you should know before the first example

A [shape](../appendix/glossary.md#shape) is an ordered list of axis sizes. A FLOAT32 value uses a particular floating-point storage format; the [dtype](../appendix/glossary.md#dtype) is part of the Tensor's logical description. A [Tensor](../appendix/glossary.md#tensor) can represent a value before the framework has numerical storage for that value. A [buffer](../appendix/glossary.md#buffer) is a runtime resource containing an actual device value.

Those are not four names for one thing. The examples deliberately show when a symbolic description becomes a compiled calculation and when host bytes are uploaded or read back.

## How to follow the examples

The Java blocks are relevant fragments, not separate applications. Imports are described with the example, and every fragment declares the local values needed to understand it. Comments show mathematical or actual values, dtype and shape. When a fragment is symbolic, its comments say so; a claim that execution completed appears only after an execution call.

The shared source is [GettingStartedExamples.java](../../examples/src/documentation/java/io/github/pho001/synaptik/examples/docs/GettingStartedExamples.java). The [documentation workflow](../development/documentation.md) explains how this source is compiled, used in the website and Javadocs, and exercised through a combined smoke run.

## Related topics

- [API reference](../reference/index.md)
- [Architecture](../architecture/index.md)
- [Terminological glossary](../appendix/glossary.md)
