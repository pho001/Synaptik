<!-- docusaurus
title: Applications and extensions
sidebar_position: 1
-->

# Applications and extensions

An [extension](../appendix/glossary.md#extension) is an application or module built **on** Synaptik's supported [public API](../appendix/glossary.md#api). It is not a script injected into an execution session and is not automatically discovered as a UI plugin. **Studio** is the optional terminal application; **Workbench** is the optional desktop application for Java notebooks. Neither is required when you use the framework as a library.

Read [first computation](../start/first-computation.md) before numerical integration. For Studio use, start with [installation](../start/installation.md), then follow the [Studio user guide](studio.md). Extension authors should read the [public boundary and ownership guide](public-api.md) before [building a separate application](adding-extension.md).

```mermaid
flowchart TD
    Client[Your application / service] --> API[Supported public API]
    Studio[Optional Studio application] --> API
    API --> Logic[Tensor · graph · NN · training]
    API --> Execution[Execution · run orchestration]
    API --> Portable[Data · artifacts · checkpoints]
    Execution --> Contract[Runtime contracts]
    Contract --> SPI[RuntimeProvider SPI]
    SPI --> XLA[XLA provider]
    SPI --> IREE[IREE provider]
```

The distinction matters when deciding where a feature belongs. A new report, workflow, data browser or deployment service usually consumes existing APIs. A new primitive tensor operation needs frontend/graph/lowering work, not an extension registration. A new native compiler provider implements the runtime [SPI](../appendix/glossary.md#spi), not an application menu callback. `ServiceLoader` discovers backend providers; there is no second generic extension registry, hot-reload directory, sandbox or supported mechanism for installing Studio screens into the running application.

## Choose the right route

| Goal | Guide | Boundary |
| --- | --- | --- |
| Operate the current terminal application | [Studio](studio.md) | Use real Model, Data, Training and Predict workflows |
| Open, run and save Java notebooks | [Workbench ZIP](../start/installation.md#download-studio-or-workbench) | Use the desktop notebook editor with its bundled XLA backend |
| Call the framework from another program | [Public API](public-api.md) | Borrow runtimes; own sessions and resources explicitly |
| Build an independent application/module | [Adding an extension](adding-extension.md) | Depend on public framework modules, not Studio internals |
| Migrate the removed extension wrappers | [Migration map](public-api-migration.md) | Use canonical public types and the original execution services |
| Add a native compiler/runtime | [Adding a backend](../backends/adding-backend.md) | Implement `RuntimeProvider` and the runtime contract |
| Add tensor semantics | [Adding an operation](../development/adding-operation.md) | Keep capture, AD and lowering consistent |
| Add a reusable NN component | [Adding a layer](../development/adding-layer.md) | Use the model/state composition boundary |

## A cold integration first

A useful application can discover installed compilers, inspect artifacts, show state metadata, validate saved progress or preview a source **without opening a native device**. “Cold” does not mean “no I/O”: loaders still read files, validate checksums and allocate detached host data. It means no runtime/device allocation or numerical execution is required.

<ApiExample file="ExtensionExamples.java" region="compilerCatalog" />

The [shared executable examples](../../examples/src/documentation/java/io/github/pho001/synaptik/examples/docs/ExtensionExamples.java) include a consumer verification that performs actual artifact persistence and typed state inspection. They do not simulate a UI or provide a mock backend.

## Related topics

- [Public API and ownership](public-api.md)
- [Studio user guide](studio.md)
- [Extension implementation guide](adding-extension.md)
- [Architecture](../architecture/index.md), [backend manual](../backends/index.md) and [generated API reference](../reference/api/index.md)
- [Glossary](../appendix/glossary.md) and [mathematical notation](../appendix/notation.md)
