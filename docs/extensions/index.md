<!-- docusaurus
title: Applications and extensions
sidebar_position: 1
-->

# Applications and extensions

Use [Studio](studio.md) for terminal model and training workflows, [Workbench](workbench.md) for Java notebooks, or the [ONNX adapter](onnx.md) for model exchange. Studio and Workbench are optional: neither is needed to use Synaptik as a library. See [application installation](../start/install-apps.md) for the standalone distributions.

An [extension](../appendix/glossary.md#extension) is a separate application or module built on Synaptik's [public API](../appendix/glossary.md#api), not a script injected into an execution session or an automatically discovered UI plugin. If you are building one, start with [public API and ownership](public-api.md), then follow the [implementation walkthrough](adding-extension.md).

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

**Where a feature belongs:** A report, workflow, data browser or deployment service usually consumes existing APIs. A primitive tensor operation needs frontend, graph and lowering work. A native compiler provider implements the runtime [SPI](../appendix/glossary.md#spi), not an application menu callback. `ServiceLoader` discovers backend providers; there is no second generic extension registry, hot-reload directory, sandbox or supported way to install Studio screens into the running application.

## Choose the right route

| Goal | Guide | Boundary |
| --- | --- | --- |
| Inspect, train, resume or predict in a terminal | [Studio](studio.md) | Model, Data, Training and Predict workflows |
| Open, run and save Java notebooks | [Workbench](workbench.md) | Desktop notebook editor with XLA and IREE on supported hosts |
| Import or export a portable model | [ONNX](onnx.md) | Studio and Java SDK use the same adapter; execution stays in Synaptik |
| Call the framework from another program | [Public API](public-api.md) | Borrow runtimes; own sessions and resources explicitly |
| Build an independent application/module | [Adding an extension](adding-extension.md) | Depend on public framework modules, not Studio internals |
| Migrate the removed extension wrappers | [Migration map](public-api-migration.md) | Use canonical public types and the original execution services |
| Add a native compiler/runtime | [Adding a backend](../backends/adding-backend.md) | Implement `RuntimeProvider` and the runtime contract |
| Add tensor semantics | [Adding an operation](../development/adding-operation.md) | Keep capture, AD and lowering consistent |
| Add a reusable NN component | [Adding a layer](../development/adding-layer.md) | Use the model/state composition boundary |

## A cold integration first

Start without opening a native device: discover installed compilers, inspect an artifact or its state metadata, validate saved progress, or preview a source. This is a **cold** workflow, not an I/O-free one: loaders still read files, validate checksums and allocate detached host data.

<ApiExample file="ExtensionExamples.java" region="compilerCatalog" />

The [shared executable examples](../../examples/src/documentation/java/io/github/pho001/synaptik/examples/docs/ExtensionExamples.java) include a consumer verification that performs actual artifact persistence and typed state inspection. They do not simulate a UI or provide a mock backend.

## Related topics

- [Public API and ownership](public-api.md)
- [Studio user guide](studio.md)
- [Extension implementation guide](adding-extension.md)
- [Architecture](../architecture/index.md), [backend manual](../backends/index.md) and [generated API reference](../reference/api/index.md)
- [Glossary](../appendix/glossary.md) and [mathematical notation](../appendix/notation.md)
