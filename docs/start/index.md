<!-- docusaurus
title: Start here
sidebar_position: 1
-->

# Start here: from a description to a real calculation

Want to run an application rather than write Java? [Install Studio or Workbench](./install-apps.md). For Java development, follow the sequence below. If you need to build a checkout or stage a release, see [installation options](./installation.md).

## The sequence

1. [Install the Java SDK](./install-sdk.md) and a native backend.
2. [Run your first calculation](./first-computation.md) and read back `29.0`.
3. [Compute your first gradient](./first-gradient.md) and read back `[4, -6, 8]`.
4. [Build your first model](./first-model.md) and see what it declares before anything runs.

From there, [choose a guide by task](../guides/index.md): initialize state, prepare data, execute repeatedly, train, or resume.

## What you should know before the first example

A [shape](../appendix/glossary.md#shape) is an ordered list of axis sizes. A FLOAT32 value uses a particular floating-point storage format; the [dtype](../appendix/glossary.md#dtype) is part of the Tensor's logical description. A [Tensor](../appendix/glossary.md#tensor) can represent a value before the framework has numerical storage for that value. A [buffer](../appendix/glossary.md#buffer) is a runtime resource containing an actual device value.

Those are not four names for one thing. The examples deliberately show when a symbolic description becomes a compiled calculation and when host bytes are uploaded or read back.

## How to follow the examples

**Runnable program** means a complete Java class once the stated SDK and runtime are installed. **Excerpt** means code shown in its surrounding example source rather than a standalone class. A **symbolic example** describes shapes, types and expressions; its expected values describe the math, not a device result that has already been read back.

The shared source is [GettingStartedExamples.java](../../examples/src/documentation/java/io/github/pho001/synaptik/examples/docs/GettingStartedExamples.java). The [documentation workflow](../development/documentation.md) explains how this source is compiled, used in the website and Javadocs, and exercised through a combined smoke run.

## Related topics

- [API reference](../reference/index.md)
- [Architecture](../architecture/index.md)
- [Terminological glossary](../appendix/glossary.md)
