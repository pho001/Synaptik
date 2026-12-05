<!-- docusaurus
title: Adding a compiler backend
sidebar_position: 5
-->

# Adding a compiler backend

This is a guide to the actual production boundary, not an example plugin that returns fake native handles. Prerequisites: [compiler/runtime overview](index.md), [StableHLO and checked publications](stablehlo.md), [adding operations](../development/adding-operation.md), Java resource ownership and the target compiler's native API. Read [XLA](xla.md) and [IREE](iree.md) first: they are two complete existing integrations with different compilation/execution mechanisms.

A backend integrates a **compiler and native runtime**. It does not introduce another frontend Tensor hierarchy, another automatic-differentiation engine, another optimizer implementation, or a second session/state ownership system. Extensions that merely consume public APIs are a different concern; see [adding an extension](../extensions/adding-extension.md).

## Establish the contract before writing the bridge

Choose the supported host packages, device families, dtypes and operation semantics explicitly. Identify where compilation occurs, where native code and buffers live, which API synchronizes completion, and which party frees every error string/handle. An implementation is incomplete if it only emits an IR file but cannot upload, execute, read back and close real values.

The public integration contracts are:

| Contract | Implementor responsibility | Existing production reference |
| --- | --- | --- |
| `RuntimeProvider` | Cold id/catalogue, strict selection admission, real opening. | `XlaBackend`, `IreeBackend` |
| `ProgramCompiler` | Logical graph specialization/lowering into a static physical ABI. | `StableHloCompiler` |
| `Program` | Immutable physical signature, aliased publication mapping, checked status; code representation is free. | `StableHloModule` |
| `BackendClient` | Actual devices, native compilation, exact uploads/copies/invocation/download, optional real inspection, cleanup. | `PjrtClient.Client`, `IreeClient` |
| `BackendClient.Executable` | Owned code with exact physical signatures and target ordinal. | XLA `Executable`, IREE `Code` |
| `BackendClient.Buffer` | Owned immutable device value with exact descriptor/bytes and target ordinal. | XLA `Buffer`, IREE `Value` |
| `DeviceRuntime` | Reuse the existing code-sharing, lease, checked-publication and state machinery. | Shared runtime implementation |

```mermaid
flowchart TD
    F[Tensor frontend and symbolic autograd] --> G[Captured logical graph]
    G --> PC[ProgramCompiler]
    PC --> P[Program: neutral ABI plus chosen representation]
    P --> BC[BackendClient compile]
    BC --> N[Real native compiler/runtime]
    RP[Cold RuntimeProvider] --> D[RuntimeDescriptor: targets and ordered profiles]
    RP --> O[Explicit open and native admission]
    O --> DR[DeviceRuntime owns BackendClient]
    DR --> PC
    DR --> BC
    DR --> L[Shared leases, checked status and immutable state versions]
```

The source links below intentionally include `.internal` implementations as architectural reading, not as supported APIs for ordinary applications to import. Your new implementation should expose the same small supported provider surface and keep its native machinery private/internal.

### Run the actual SPI boundary

The following backend-author fragment deliberately calls the bundled **internal production factory**
to obtain a real `BackendClient`; that factory is not a supported application API. It compiles an
F32[2] square operation, uploads `[2,3]`, verifies `[4,9]`, copies the input to another CPU device,
downloads into owned host memory and inspects actual optimized native code. Every physical output
must be closed individually at this boundary; the higher-level result/lease machinery normally
does that for consumers.

<ApiExample file="BackendExamples.java" region="nativeSpi" />

Cold catalogue records and actual opened devices are separate contracts:

<ApiExample file="BackendExamples.java" region="providerContracts" />

Physical publication records can also be constructed and inspected without opening native code.
The estimates in this fragment are explicitly authored metadata, not measurements or invented
native inspection results; use `BackendClient.inspect` for the actual compiled executable.

<ApiExample file="BackendExamples.java" region="physicalMetadata" />


## Route A: share StableHLO lowering

Use this route if the target compiler genuinely accepts the StableHLO dialect/semantics the emitter produces. It is the route implemented by both bundled providers.

1. Depend on `:runtime` as the provider's public API and on `:stablehlo` as an implementation dependency. The existing backend Gradle files show this exact dependency direction. No execution/Studio dependency is required in production backend code.
2. Reuse `StableHloCompiler` as the `ProgramCompiler`. It specializes the captured graph, preserves prepared gradients, emits checks and returns `StableHloModule`/`StatefulProgram`.
3. In the native client's `compile`, require the actual supported representation. IREE checks `program instanceof StableHloModule`, validates physical input/output byte layouts, writes `module.text()`, compiles it and loads the resulting VMFB. XLA passes text through its PJRT compile route. Neither treats `Program.toString()` as executable code.
4. Pass the successfully opened client, shared compiler, selected ordinal and trace to `new DeviceRuntime(client, compiler, ordinal, trace)`. From that point the shared runtime owns the client. If the default device cannot be selected, its constructor closes the client; resources acquired before handing off still need exception-safe cleanup in the provider/client opener.
5. Exercise the same detached program on the real implementation and compare forward, gradient and state behavior. Acceptance by a parser is not numerical qualification.

Do not copy the shared emitter into the backend to “make a small fix”. If a missing semantic operation is shared, implement it at the owning graph/lowering layer with its normal tests. If the target cannot implement a construct or dtype, reject it explicitly rather than inserting an undocumented cast or routing it through another provider.

## Route B: lower to a different IR

`Program` is deliberately representation-neutral. A compiler targeting a different IR can implement its own immutable program class and its own `ProgramCompiler`. It must still consume the same `CapturedGraph` and `StatefulGraph`, use concrete shape specialization, and preserve the logical semantics and physical publication contract.

The starting source is [`ProgramCompiler`](../../runtime/src/main/java/io/github/pho001/synaptik/runtime/spi/ProgramCompiler.java). Both `lower` overloads accept a captured graph, `ShapeBindings` and `TraceContext`; the stateful overload returns `StatefulProgram`. Use the common [`GraphSpecializer`](../../graph/src/main/java/io/github/pho001/synaptik/graph/specialization/GraphSpecializer.java) to resolve shapes and validate constraints rather than implementing unrelated shape rules in the native bridge.

For the alternative representation:

* Record exact static physical argument/result descriptors. Preserve explicit capture input ordering, including declared inputs that happen to be unused.
* Record forward and gradient maps by physical slot, allowing aliases. A request index and target index identify a publication; neither is a native result position by itself.
* Preserve all checked preconditions, first-error semantics and active-row masking through structured control flow. A target-specific exception must not become an arbitrary zero tensor or an unchecked partially committed state.
* Emit an optional **final** scalar INT32 status with the same zero/positive-message convention. `DeviceRuntime` currently removes the final physical result when checking status; placing it elsewhere violates the ABI even if metadata names a different index.
* Map named-state bindings through actual physical input/update slots. `StatefulProgram` requires schema order, unique valid state input slots, exact descriptors and a correct user-forward prefix.
* Make equality/hash semantics distinguish all code-generation-relevant program content. The live-code cache keys by `(Program, Device)`: equality that ignores code, constants or precision settings can execute the wrong program. Runtime-level compiler policy is fixed by the native client scope.

The shared frontend already constructed derivative graphs. Lower them as ordinary graph operations; do not differentiate a second time inside the provider. Higher derivatives, saved residuals and structured adjoints depend on the original graph semantics, not a second handwritten provider-specific reverse pass.

## Walk through the real IREE implementation

IREE is a useful full example because the compilation process and device invocation boundary are clearly separate.

### 1. Cold discovery and exact admission

[`IreeBackend`](../../backends/iree/src/main/java/io/github/pho001/synaptik/iree/IreeBackend.java) declares `iree`, compiler-policy/native fingerprints and ordered O2/O1/O3 profiles for CPU and Metal. No native runtime opens during `descriptor()`. Its `open` rejects another provider id, unknown options, unsupported device types and nonzero ordinals. Only then does it construct a real `IreeClient` with the selected driver and optimization level.

A new provider's catalogue must similarly distinguish declared capability from host availability. Advertise only option maps your opener actually accepts. The first profile is the default. `supportsAutotuning()` is derived from profile count; do not advertise multiple labels that invoke identical settings just to satisfy a UI toggle. Make the descriptor version change when compiler policy or native inputs change, so saved measured profiles are not reused across incompatible implementations. `RuntimeDescriptor.resourceVersion` fingerprints small packaged manifests without native loading.

### 2. Native installation and context ownership

[`NativeResources`](../../backends/iree/src/main/java/io/github/pho001/synaptik/iree/internal/NativeResources.java) selects a supported host resource prefix, validates pinned identity/fingerprint/driver metadata, extracts private files, verifies their bytes and sets restrictive permissions. [`IreeApi`](../../backends/iree/src/main/java/io/github/pho001/synaptik/iree/internal/IreeApi.java) loads the bridge and defines the actual FFM calls. `IreeClient` creates the HAL/VM context and cleans up both partially opened native context and extracted resources if construction fails.

The important lesson is the ownership chain, not these particular filenames: failure at each acquisition point must release everything already acquired while retaining the primary diagnostic. A raw pointer is not ownership, and a Java `MemorySegment` containing its address does not automatically destroy the pointed-to object.

### 3. Compilation is real native work

`IreeClient.compile` accepts a `StableHloModule`, admits the physical dtype/shape layout, writes actual MLIR text, invokes the verified compiler and loads actual VMFB. It returns a `Code` object only after a real executable handle exists. `Code` owns VM code, invocation scratch and its private code directory. Its close does not release already published result buffers.

Study [`CompilerProcess`](../../backends/iree/src/main/java/io/github/pho001/synaptik/iree/internal/CompilerProcess.java) for process interruption and cleanup rather than using an unbounded `waitFor` with unread pipes. Study the explicit sibling linker and environment sanitization in `compileModule`. Do not write a tutorial implementation whose `compile` merely returns a record around the source string while claiming native compilation succeeded.

XLA's alternative is equally real but in-process: [`PjrtClient`](../../backends/xla/src/main/java/io/github/pho001/synaptik/xla/internal/PjrtClient.java) invokes the selected PJRT C API, receives an executable, tracks it and releases it when the last public code lease closes.

### 4. Upload and output validation

IREE's `upload` validates exact byte length, marshals concrete dimensions and dtype, stages heap memory when necessary and calls `syn_iree_buffer_upload`. Its `own` helper validates native byte length, dtype, rank and each dimension before registering a returned `Value`. The C declarations in [`synaptik_iree.h`](../../backends/iree/native/synaptik_iree.h) specify real owned error strings and retained HAL buffer views.

For a dense tensor with dimensions $d_0,\ldots,d_{r-1}$ and element width $w$ bytes, the exact transfer size is

$$
N=w\prod_{i=0}^{r-1}d_i.
$$

Here $r$ is rank, $d_i$ is the extent of axis $i$, $w$ is the physical element byte width and $N$ is total bytes. The rank-zero empty product is one, so a scalar still occupies $w$ bytes. BOOL uses one byte in the current public host layout. Perform overflow-safe arithmetic; a byte-array path also has Java's array-size ceiling. Do not infer dtype from `byte[]` or silently accept truncated data.

### 5. Invocation, checked publication and cleanup

`IreeClient.execute` validates the executable's ownership and each input descriptor, fills reusable native argument slots, invokes the C bridge synchronously, checks native errors and wraps every physical output. If wrapping fails midway, it releases both already wrapped and still-raw output handles. This exceptional path is part of the implementation, not an optional cleanup task.

The shared [`DeviceRuntime.execute`](../../runtime/src/main/java/io/github/pho001/synaptik/runtime/DeviceRuntime.java) then checks the final private status before constructing a public `ExecutionResult`. It automatically downloads only four status bytes where required. Numerical readback remains explicit. Stateful execution retains update or carry-through buffers into a new immutable state only after checked success.

```mermaid
stateDiagram-v2
    [*] --> OpenClient
    OpenClient --> Compiled: Native compilation succeeds
    Compiled --> Invoking: Borrow inputs; do not donate
    Invoking --> Rejected: Native error or checked status failure
    Rejected --> Compiled: Release unpublishable outputs; keep prior state
    Invoking --> Published: Status success and exact output metadata
    Published --> Retained: Caller retains buffer / takes state
    Published --> Compiled: Result closes
    Retained --> Compiled: Independent lease closes
    Compiled --> OpenClient: Last code lease closes
    OpenClient --> Closed: Runtime close releases remaining children
    Closed --> [*]
```

`BackendClient.close` must release all live native children and then the resources **owned by that client**, tolerating children already closed independently. Library and extracted-installation lifetimes must be explicit rather than assumed identical to client lifetime. IREE owns a private library/installation per client and closes/removes them after its children/context. XLA deliberately caches PJRT libraries at process scope using `Arena.global()` and static provider caches; its extracted CPU/Metal/plugin installations use `deleteOnExit()`, not client-close deletion. XLA client close releases that client's buffers, executables and PJRT client, but does not unload shared native code. A new backend must choose and document its actual ownership scope, never unload a library while another client can call it. Shared public lease refcounts are already implemented by `DeviceRuntime`; do not add another unrelated public lease system. A native runtime may still need its own internal retained-handle count, as IREE does for immutable HAL view sharing.

## Registration and dependency direction

A concrete provider class implements `RuntimeProvider` and exposes a public no-argument constructor (implicit or explicit). Its JAR contains the service file:

```text
META-INF/services/io.github.pho001.synaptik.runtime.RuntimeProvider
```

The existing IREE file contains exactly:

```text
io.github.pho001.synaptik.iree.IreeBackend
```

The XLA service file analogously names `io.github.pho001.synaptik.xla.XlaBackend`. A new provider registers its own real class, not a generic factory name invented by a tutorial. Ensure packaging/relocation merges service files rather than keeping only one provider. `Runtimes.catalog()` detects duplicate ids. Provider discovery must still work without opening a native library.

The backend grouping project is source-free. A provider module can publicly depend on `:runtime` and privately on its compiler implementation. Framework runtime/graph/tensor modules must not depend on backend implementations or application-only Studio/JLine code. Applications add optional provider dependencies. Studio is an external client of these contracts, not a mandatory generic hot-plugin host; ServiceLoader discovery is classpath provider discovery, not untrusted plugin isolation.

## Native packaging, provenance and licences

A working development machine is not a reproducible distribution. Before calling the provider complete:

1. Pin exact upstream source revisions, compiler versions, API headers/ABI versions, binary URLs and SHA-256 values. Distinguish build-time archives from runtime-loaded binaries. Record local bridge source/build inputs too.
2. Build/download only during resource preparation, with verified caches. Runtime opening should use the selected packaged resources, not network installation, a developer's Python environment or an accidental PATH tool. If an explicit external-library route exists, make it explicit, verify identity and document that native code is trusted.
3. Preserve shared-library sibling layout, dependency search paths, executable permissions and supported OS/architecture mapping. Document whether a package is host-specific and whether compilation targets `host` rather than a portable baseline.
4. Generate a manifest with native digests, ABI and driver/platform metadata and a stable policy fingerprint. Verify the bytes actually extracted/loaded, not a different earlier copy. Metadata checks do not replace safe ownership or trusted distribution.
5. Package exact upstream licences and dependency notices, source provenance and an inventory of notice file paths/sizes/hashes. Include compiler/linker dependencies as well as the runtime bridge. Check redistribution conditions for every bundled component; “our Java code is open source” is not a licence analysis.
6. Exercise a packaged consumer outside the checkout, with a fresh HOME, no developer Python/toolchain PATH and deliberate unrelated host-tool overrides. Confirm it compiles/executes using only packaged dependencies, and closes temporary resources on success and failure.

Use [XLA locks and verified notice inventories](xla.md#pinned-native-inputs) and [IREE preparation/manifest generation](iree.md#pinned-native-inputs) as concrete models. Do not copy a lock and then leave the Java loader's expected version/digest or descriptor fingerprint stale. Platform-native code is not sandboxed merely because Java calls it through FFM.

## Numerical, gradient, state and error qualification

Qualification must run real native code. A mock can test Java argument plumbing, but it cannot establish compiler correctness, device dtype support, synchronization or resource lifetime. Keep small independent mathematical oracles as well as comparisons to a qualified reference implementation.

### Forward and dtype behavior

Cover exact descriptor/byte layout for scalar, vector, higher-rank, zero-size where supported, and large transfers. Test Boolean/integer edge cases, signedness, conversion boundaries, NaN/infinity/signed zero and lower-precision representations relevant to the public frontend. Check broadcasting, reductions, indexing, dot/convolution and structured control flow. Unsupported types/operations must reject explicitly, without hidden casts, CPU execution or another provider.

For expected result $y$ and computed result $\hat y$, an elementwise acceptance rule can be

$$
|\hat y_i-y_i|\le a+b|y_i|,
$$

where $i$ indexes elements, $a$ is the justified absolute tolerance and $b$ the justified relative tolerance. Select them for dtype and operation conditioning; do not use a giant global tolerance to conceal a bad compiler policy. Report nonfinite results separately. Near zero, absolute error is essential.

### Gradients and structured adjoints

Run captured forward-plus-gradient programs, not a second backend-specific AD implementation. Compare simple derivatives against analytic formulas and larger operations against independent references. For a smooth scalar loss $L$, coordinate $i$, input $x$ and small step $h$, central finite differences give

$$
\frac{\partial L}{\partial x_i}\approx
\frac{L(x+h e_i)-L(x-h e_i)}{2h},
$$

where $e_i$ is the unit vector in coordinate $i$. Choose $h$ to balance truncation and floating-point roundoff, and avoid treating nondifferentiable points or discrete decisions as a smooth oracle. Include higher derivatives, control-flow/scan VJPs, broadcast/reduction gradients, repeated indexing accumulation and analytically zero gradients.

### Stateful execution and publication aliases

Test unchanged carry-through entries, updated entries, multiple roles aliasing one physical result, state projections and replacement versions. Verify schema/name/role/descriptor equality, exact user-output prefix and correct optimizer/normalization/RNG/scheduler state behavior where those features are supported by the graph. Keep old state valid across success and failure. Test `nextState` borrowing, one-time `takeState` transfer and independent state/buffer leases after result and code closure. No numerical readback should be required merely to carry state to the next invocation.

### Failure, lifetime and packaged behavior

Reject wrong argument count, byte size, dtype/shape, foreign runtime/device, closed buffers/code/runtime and unsupported options/ordinals. Check native compiler errors and invalid/malformed output metadata. Trigger checked device preconditions in branches/loops and confirm first-error messages, cleanup and absence of new-state publication. Test partial output acquisition failures and constructor failures for leaks. Test repeated close and runtime-wide invalidation with retained child leases, while remembering that cleanup failures may legitimately be surfaced rather than swallowed.

For subprocess compilers test interruption and descendant termination, bounded diagnostics and temp-directory cleanup. For asynchronous native APIs, prove your synchronous adapter waits at upload, invocation and readback boundaries. Benchmark only after numerical qualification, with clearly described warmup, compilation costs, transfer inclusion, threading and device synchronization; one successful or fast workload is not universal support.

The shared [`BackendExamples`](../../examples/src/documentation/java/io/github/pho001/synaptik/examples/docs/BackendExamples.java) is a real minimum consumer smoke path: upload `[2,3]`, execute $\sum x_i^2$, check scalar `13`, check gradient `[4,6]`, retain a gradient past result/code close and verify invalidation after runtime close. It supplements rather than replaces the qualification matrix above.

## Related topics

[Runtime SPI and ABI](index.md) · [StableHLO](stablehlo.md) · [XLA](xla.md) · [IREE](iree.md) · [Adding an operation](../development/adding-operation.md) · [Adding public APIs](../extensions/public-api.md) · [Java reference](../reference/api/index.md)
