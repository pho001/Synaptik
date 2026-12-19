<!-- docusaurus
title: Public surface and compatibility
sidebar_position: 8
-->

# Public surface and compatibility

To check whether an API is supported, start with `api/public-surface.properties`: it defines the package and role overrides. Apply Java visibility and read the actual contract in the [Java reference](../reference/api/index.md). `api/public-api.txt` is the reviewed signature baseline, not a second API implementation.

## Audited ownership

| Package family | Supported responsibilities and representative entry points |
| --- | --- |
| `tensor` and its listed subpackages | Symbolic expressions, shapes, dtype/scalar semantics, AD, precision and initialization: `Tensor`, `TensorDescriptor`, `Shape`, `ScalarValue`, operation records |
| `graph.capture`, `graph.ir`, `graph.specialization` | Capture requests/publications, lexical graphs and shape specialization: `GraphCapture`, `StateCapture`, `Graph`, `GraphRegion`, `GraphSpecializer` |
| `nn` and listed subpackages | Fluent model/layer composition, configuration, initialization and hierarchy: `Model.builder/define`, `EmbeddingBuilder`, `ModelStructure` |
| `signal`, `image`, `ml` | Fourier and spectral features, image geometry and sampling, and fitted feature transformations and predictors. They accept native tensors and typed values; no ONNX dependency. |
| `state`, `artifact`, `artifact.checkpoint` | Canonical named state and detached persistent programs/values: `StateSnapshot`, `Artifacts`, `ModelArtifact`, `Checkpoint` |
| `training`, `training.optimizer`, `training.schedule` | Captured training steps, optimizer configurations, schedules and generated training state; no UI loop |
| `data` and listed subpackages | JDK-only datasets, sampling, readers, vocabulary and embedding sources |
| `runtime` | Device selection, compiled/device leases and checked execution: `Runtimes`, `DeviceRuntime`, `DeviceBuffer` |
| `execution` and listed subpackages | Host values, compilation builders/sessions, safe-boundary runs, source adapters, checkpoint continuation and measured selection: `HostValue`, `Execution`, `TrainingSession`, `TrainingRunner`, `RunFiles`, `RuntimeOptimization`, `RuntimeTransition` |
| `trace` | Synchronous diagnostic contexts, events and payloads |
| `runtime.spi`, `stablehlo` | Provider SPI (including `RuntimeProvider`) and shared lowering. The provider constructor of `DeviceRuntime` also has the `SPI` role |
| `xla`, `xla.execution`, `iree` | Supported backend-specific APIs for consumers deliberately selecting a provider implementation; role `BACKEND` |

This audit retains existing canonical public signatures. Package-private helpers such as capture traversals, layer construction helpers, device initialization, state readers and specialization caches remain implementation details. Public classes under `.internal` remain unsupported even when cross-package framework implementation needs Java `public` visibility. No framework numerical implementation or canonical signature was changed to remove the wrappers.

## Exact member contract

The inventory covers externally accessible public and protected types and members in supported packages:

- **Declarations:** constructors, fields and constants, generic bounds, superclass and interfaces, sealed permits, checked exceptions, varargs and annotation defaults.
- **Records and enums:** record components, implicit canonical constructors and accessors, enum constants and utilities. Component positions and enum ordinals preserve declaration order, even for adjacent equal types.
- **Exclusions:** a member of a non-public enclosing type is not exported. Record components are not public fields.

Roles are `APPLICATION`, `SPI` and `BACKEND`. An exact type or `qualified.Type#member` entry can refine a package role, including `#<init>` for constructors. A newly introduced public package must be deliberately classified. Public signatures must not expose internal, inaccessible or unclassified Synaptik types, including inside generic arguments, wildcards and arrays.

The inventory checks the Java declaration contract; it does not prove semantic compatibility, all JVM linking cases or numerical correctness. Ownership, thread/commit semantics, exceptions and file compatibility remain documented and covered by consumer/regression tests. No supported canonical methods were hidden merely to make Studio compile.

## Build checks and intentional updates

```sh
./gradlew checkPublicApi testPublicApi checkExtensionBoundaries
```

`generatePublicApi` reads Java declarations via a JDK doclet and writes `build/api/public-api.txt`; it does not render HTML or load a native device. `checkPublicApi` compares that output against the reviewed `api/public-api.txt`, reports additions, removals or changed signatures, and never rewrites the baseline.

To accept an intentional change, inspect the complete diff before replacing the baseline:

```sh
./gradlew generatePublicApi
diff -u api/public-api.txt build/api/public-api.txt
cp build/api/public-api.txt api/public-api.txt
./gradlew checkPublicApi testPublicApi
```

`testPublicApi` uses real Java fixtures to exercise generated record/enum members, nested/protected visibility, role overrides, generics, varargs, changed signatures, internal type leaks and unclassified packages. These are build-tool tests, separate from framework execution tests.

`checkExtensionBoundaries` permits canonical domain APIs in Studio, rejects `.internal` references in extensions, rejects provider/SPI implementation references in Studio and prevents framework dependencies on extensions/UI libraries. Specialized provider implementations use their SPI; this Studio restriction is not a blanket ban on SPI for every extension. Java access checks also enforce ordinary visibility.

Both root `check` and Studio `check` include the public-contract comparison. Documentation coverage remains a separate check of authored explanations/examples and is not a substitute for signature compatibility. See [documentation verification](./documentation.md) and [extension development](../extensions/adding-extension.md).
