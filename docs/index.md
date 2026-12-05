<!-- docusaurus
title: Synaptik documentation
slug: /
sidebar_position: 1
description: A connected manual for learning, using, understanding and extending Synaptik.
-->

# Learn, use, understand and extend Synaptik

Synaptik is a Java framework for describing tensor computations and neural networks, constructing their gradients, and executing the resulting programs through native compiler backends. This documentation explains both **what you can do with the framework** and **what actually happens inside it**.

You do not need to understand compiler IR or device memory before creating your first expression. You do need to distinguish an expression from its execution: a [Tensor](./appendix/glossary.md#tensor) usually describes a value before any numerical work is launched. The first guides establish that distinction with small concrete examples, and later chapters follow it through models, training and native execution.

## Choose your path

```mermaid
flowchart TD
    Reader[What do you need to do?]
    Reader --> Learn[Learn by following a complete path]
    Reader --> Find[Find the meaning of an API call]
    Reader --> Understand[Understand the implementation]
    Reader --> Extend[Add a capability]
    Learn --> Start[Start here and practical guides]
    Find --> Reference[Operation and layer catalogues plus Javadoc]
    Understand --> Architecture[Modules, graphs, AD and runtime]
    Extend --> Development[Operations, layers, backends and extensions]
```

| Your starting point | Where to go and what you will learn |
| --- | --- |
| You are new to the project | [Start here](./start/index.md): installation, symbolic values, real execution, a first gradient and a model. |
| You already know the basics and need a task recipe | [Using Synaptik](./guides/index.md): data, precision, initialization, execution, training, persistence and inspection. |
| You know an operation or layer name | [API reference](./reference/index.md): parameter meanings, shapes, mathematics, examples, gradient behavior and implementation links. |
| You need to understand package responsibilities | [How the framework works](./architecture/index.md): where each transformation and ownership boundary belongs. |
| You are selecting a native toolchain | [Compilers and backends](./backends/index.md): XLA, IREE, target/profile selection and qualified limitations. |
| You are building an application above the framework | [Extensions](./extensions/index.md): public APIs, Studio and safe worker/resource ownership. |
| You are changing the framework itself | [Extending Synaptik](./development/index.md): complete implementation paths, not isolated record edits. |
| A term is unfamiliar | [Terminological glossary](./appendix/glossary.md) and [mathematical notation](./appendix/notation.md). |

## How to read the examples

Examples are short Java fragments, not a separate application for every method. Each fragment includes the required local initialization and comments explaining the variables before and after the operation. A comment about a symbolic Tensor's values means **the values represented by that expression**, not an implicit device readback. Execution examples explicitly show compilation, data upload, execution and reading the result.

The same canonical Java regions feed the website and Javadocs. Their surrounding source files provide imports and a shared verification entrypoint. See [documentation development](./development/documentation.md) for how examples and links are checked.

## How the navigation is organized

The top navigation switches between learning, API reference, architecture, extension development and the glossary. The sidebar shows the current area's ordered hierarchy. Breadcrumbs identify your place, and the on-page contents links to parameters, mathematics, examples and implementation sections inside longer chapters. The bottom Previous/Next navigation follows the teaching sequence rather than an alphabetical file listing.

Related concepts are linked where they first matter. For example, a layer page links to the operations it composes, the state it declares and the precision rules it uses. The glossary is a route into those explanations, not an acronym-only dead end.

## What the manual does not assume

You do not need an old Synaptik checkout, archived diagnostics or a particular developer's data directory. Small examples use explicit values or temporary files. Real-data examples explain their input preparation. Compiler support is documented by target and qualified behavior; a backend label is not a promise that all dtypes and operations work on every device.

For the current exact signatures and overloads, use [Java API documentation](./reference/api/index.md).
