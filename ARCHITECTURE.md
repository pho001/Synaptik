# Synaptik architecture

The architecture is documented as a navigable manual rather than a single file mixing design principles, API examples and historical measurements.

Start with [How the framework works](docs/architecture/index.md). It explains the full journey from a symbolic Tensor expression to captured graphs, specialization, backend compilation, execution and checked state transitions, with links to the module/package responsibilities and source.

## Choose a question

| Question | Documentation |
| --- | --- |
| Which module owns each responsibility? | [Architecture and module map](docs/architecture/index.md) |
| How are expressions constructed, typed and differentiated? | [Frontend reference](docs/reference/frontend/index.md) and [adding an operation](docs/development/adding-operation.md) |
| How do NN layers compose operations and declare state? | [NN reference](docs/reference/nn/index.md) and [adding a layer](docs/development/adding-layer.md) |
| How do symbolic values differ from stored values? | [Tensors and state](docs/guides/tensors-and-state.md) |
| What belongs to a compiler backend? | [Backend architecture](docs/backends/index.md) and [backend integration guide](docs/backends/adding-backend.md) |
| How do numerical resources and sessions live? | [Execution](docs/guides/execution.md) |
| What exactly is persisted and restored? | [Persistence and resume](docs/guides/persistence.md) |
| How can an application extend the framework without depending on internals? | [Public extension API](docs/extensions/public-api.md) |
| How are implementation changes qualified? | [Verification guidance](docs/development/verifying-changes.md) |

## Reading source alongside the manual

The manual distinguishes mathematical meaning, admissible API inputs, implementation strategy and observed backend qualification. A statement about one of these is not automatically a stronger promise about the others. In particular, a logical graph is not a native executable, a Tensor is not a device buffer, and a captured training graph is not a saved run cursor.

Use the [glossary](docs/appendix/glossary.md) for precise terminology and the [Java API reference](docs/reference/api/index.md) for signatures and resource ownership. Compiler adapters implement the public SPI; applications such as Studio use the public execution/run APIs rather than private native handles.
