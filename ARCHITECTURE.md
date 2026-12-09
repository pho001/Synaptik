# Synaptik architecture

Start with [How the framework works](docs/architecture/index.md) for the path from a `Tensor` expression to a checked result. Use the questions below to jump to a specific ownership or implementation boundary.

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

Keep three boundaries in mind when reading the code:

- **Expression versus value:** a `Tensor` describes a value; a device buffer stores one for execution.
- **Program versus executable:** a captured graph is reusable logical data; native code belongs to a compiled backend target.
- **Model versus run:** a captured training graph describes updates; a saved run also records the source cursor.

Mathematics, API admission, implementation and observed backend support are separate claims.

Use the [glossary](docs/appendix/glossary.md) for precise terminology and the [Java API reference](docs/reference/api/index.md) for signatures and resource ownership. Compiler adapters implement the public SPI; applications such as Studio use the public execution/run APIs rather than private native handles.
