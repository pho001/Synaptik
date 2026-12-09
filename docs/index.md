<!-- docusaurus
title: Synaptik documentation
slug: /
sidebar_position: 1
description: A connected manual for learning, using, understanding and extending Synaptik.
-->

# Learn, use, understand and extend Synaptik

Synaptik is a Java framework for composing tensor calculations, building models, differentiating expressions and running the resulting programs on XLA or IREE. Start with a task below; you do not need to understand compiler IR or device memory to run the first calculation.

## Choose your path

| Your starting point | Where to go and what you will learn |
| --- | --- |
| You are new to the Java SDK | [Start here](./start/index.md): install the SDK, run a calculation and build a model. |
| You already know the basics and need a task recipe | [Using Synaptik](./guides/index.md): data, precision, initialization, execution, training, persistence and inspection. |
| You want to train or resume a model | [Training guides](./guides/training.md): first update, validation, optimization and resuming a saved run. |
| You want to use an application | [Studio](./extensions/studio.md) for the terminal, [Workbench](./extensions/workbench.md) for Java notebooks. |
| You have an ONNX file or need to exchange a model | [Import, run and export ONNX](./extensions/onnx.md). |
| You know an operation or layer name | [API reference](./reference/index.md): parameter meanings, shapes, mathematics, examples, gradient behavior and implementation links. |
| You need to understand package responsibilities | [How the framework works](./architecture/index.md): where each transformation and ownership boundary belongs. |
| You are selecting a native toolchain | [Compilers and backends](./backends/index.md): XLA, IREE, target/profile selection and qualified limitations. |
| You are building an application above the framework | [Public extension API](./extensions/public-api.md): supported interfaces and resource ownership. |
| You are changing the framework itself | [Extending Synaptik](./development/index.md): complete implementation paths, not isolated record edits. |
| A term is unfamiliar | [Terminological glossary](./appendix/glossary.md) and [mathematical notation](./appendix/notation.md). |

## How to read the examples

- **Runnable program.** [Your first computation](./start/first-computation.md) is a complete Java file and prints `29.0`. Follow the linked setup before running it.
- **Java fragment.** A fragment shows one call in context. Use the linked source for imports and surrounding setup.
- **Symbolic result.** A comment can describe what a `Tensor` represents before it runs. Look for an execution and readback call before treating those values as measured output.

The website and Javadocs use the same canonical Java regions. The [documentation workflow](./development/documentation.md) explains how they are maintained and checked.

## How the navigation is organized

Use the sidebar to move between tasks and the on-page contents to find a specific section. The Markdown files can also be read on GitHub without running a local server; follow the linked Java sources if a snippet is rendered only on the website.

Related concepts are linked where they first matter. For example, a layer page links to the operations it composes, the state it declares and the precision rules it uses. The glossary is a route into those explanations, not an acronym-only dead end.

## What the manual does not assume

- **Examples:** introductory inputs are small or temporary. Real-data guides describe their own inputs; they do not depend on historical diagnostics or another checkout.
- **Backend support:** check the target and observed behavior, not just the provider name. One qualified configuration does not imply support for all dtypes, devices or operations.

For the current exact signatures and overloads, use [Java API documentation](./reference/api/index.md).
