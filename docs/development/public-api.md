<!-- docusaurus
title: Public surface and compatibility
sidebar_position: 8
-->

# Public surface and compatibility

The public surface is defined by the exact packages and role overrides in `api/public-surface.properties`, Java visibility and the contracts in Javadocs. The generated [Java reference](../reference/api/index.md) supplies signatures and ownership/error semantics. `api/public-api.txt` is the reviewed signature baseline, not another implementation or a second set of domain types.

## Audited ownership

| Package family | Supported responsibilities and representative entry points |
| --- | --- |
| `tensor` and its listed subpackages | Symbolic expressions, shapes, dtype/scalar semantics, AD, precision and initialization: `Tensor`, `TensorDescriptor`, `Shape`, `ScalarValue`, operation records |
| `graph.capture`, `graph.ir`, `graph.specialization` | Capture requests/publications, lexical graphs and shape specialization: `GraphCapture`, `StateCapture`, `Graph`, `GraphRegion`, `GraphSpecializer` |
| `nn` and listed subpackages | Fluent model/layer composition, configuration, initialization and hierarchy: `Model.builder/define`, `Layers`, `ModelStructure` |
| `signal`, `image`, `ml` | Fourier and spectral features, image geometry and sampling, and fitted feature transformations and predictors. They accept native tensors and typed values; no ONNX dependency. |
| `state`, `checkpoint`, `artifact` | Canonical named state and detached persistent programs/values: `StateSnapshot`, `Artifacts.load/save`, `ModelArtifact` |
| `training`, `training.schedule` | Optimizer equations, metrics, policies and generated training state; no UI loop |
| `data` and listed subpackages | JDK-only datasets, sampling, readers, vocabulary and embedding sources |
| `runtime` | Device selection, compiled/device leases and checked execution: `Runtimes`, `DeviceRuntime`, `DeviceBuffer` |
| `execution` and listed subpackages | Host values, compilation builders/sessions, safe-boundary runs, source adapters, checkpoint continuation and measured selection: `HostValue`, `Execution`, `TrainingSession`, `TrainingRunner`, `RunCheckpoints`, `RuntimeOptimization`, `RuntimeTransition` |
| `trace` | Synchronous diagnostic contexts, events and payloads |
| `runtime.spi`, `stablehlo` | Provider SPI and shared lowering. The root-package `RuntimeProvider` and `DeviceRuntime` provider constructor also have the `SPI` role |
| `xla`, `xla.execution`, `iree` | Supported backend-specific APIs for consumers deliberately selecting a provider implementation; role `BACKEND` |

This audit retains existing canonical public signatures. Package-private helpers such as capture traversals, layer construction helpers, device initialization, state readers and specialization caches remain implementation details. Public classes under `.internal` remain unsupported even when cross-package framework implementation needs Java `public` visibility. No framework numerical implementation or canonical signature was changed to remove the wrappers.

## Exact member contract

Every externally accessible public/protected type and member in an explicitly supported package is inventoried. This includes constructors, fields/constants, generic bounds, superclass/interfaces, sealed permits, checked exceptions, varargs and annotation defaults. Record components, implicit canonical constructors/accessors and enum constants/utilities are included. Component positions and enum ordinals retain declaration order, even for adjacent components of the same type. A member of a non-public enclosing type is not exported. Record components are not treated as public fields.

Roles are `APPLICATION`, `SPI` and `BACKEND`. An exact type or `qualified.Type#member` entry can refine a package role, including `#<init>` for constructors. A newly introduced public package must be deliberately classified. Public signatures must not expose internal, inaccessible or unclassified Synaptik types, including inside generic arguments, wildcards and arrays.

The inventory checks the Java declaration contract; it does not prove semantic compatibility, all JVM linking cases or numerical correctness. Ownership, thread/commit semantics, exceptions and file compatibility remain documented and covered by consumer/regression tests. No supported canonical methods were hidden merely to make Studio compile.

## Build checks and intentional updates

```sh
./gradlew checkPublicApi testPublicApi checkExtensionBoundaries
```

`generatePublicApi` runs a small doclet through the existing JDK/documentation infrastructure and writes `build/api/public-api.txt`. It does not render HTML or load native devices. `checkPublicApi` compares this output with `api/public-api.txt`; additions, removals and changed signatures fail with a compact diff. It never rewrites the baseline. Inspect the complete diff and update the checked-in baseline explicitly when accepting a contract change:

```sh
./gradlew generatePublicApi
diff -u api/public-api.txt build/api/public-api.txt
cp build/api/public-api.txt api/public-api.txt
./gradlew checkPublicApi testPublicApi
```

`testPublicApi` uses real Java fixtures to exercise generated record/enum members, nested/protected visibility, role overrides, generics, varargs, changed signatures, internal type leaks and unclassified packages. These are build-tool tests, separate from framework execution tests.

`checkExtensionBoundaries` permits canonical domain APIs in Studio, rejects `.internal` references in extensions, rejects provider/SPI implementation references in Studio and prevents framework dependencies on extensions/UI libraries. Specialized provider implementations use their SPI; this Studio restriction is not a blanket ban on SPI for every extension. Java access checks also enforce ordinary visibility.

Both root `check` and Studio `check` include the public-contract comparison. Documentation coverage remains a separate check of authored explanations/examples and is not a substitute for signature compatibility. See [documentation verification](./documentation.md) and [extension development](../extensions/adding-extension.md).
