<!-- docusaurus
title: IREE compiler and HAL/VM runtime
sidebar_position: 4
-->

# IREE compiler and HAL/VM runtime

Prerequisites: [runtime ownership and ABI](index.md), [StableHLO lowering](stablehlo.md), JDK 27 and one of the supported native hosts below. [IREE](https://iree.dev/) is a compiler/runtime system that lowers ML computations to deployable executables. In Synaptik the provider id is **`iree`**. It uses the same symbolic frontend, autograd, graph capture and StableHLO emitter as XLA, but native compilation and invocation are independent production implementations.

IREE's **HAL** (hardware abstraction layer) owns device buffers and dispatches. Its **VM** (virtual machine) hosts the compiled module. A **VMFB** is the compiled VM flatbuffer module loaded at native executable creation. It is not a Synaptik model artifact, checkpoint or portable logical graph.

## Build and install

For a source-project consumer using neutral APIs:

```kotlin
dependencies {
    implementation(project(":runtime"))
    runtimeOnly(project(":backends:iree"))
}
```

Use `implementation(project(":backends:iree"))` instead if source directly imports `IreeBackend`. Direct imports of `StableHloLowering` require an explicit `:stablehlo` implementation dependency; providers keep that dependency internal to their implementation. No external release repository is assumed by these instructions.

Build-time prerequisites are **Python 3.12+**, **CMake 3.26+**, a C/C++ toolchain, a native build generator and access to the locked downloads. On macOS use Xcode Command Line Tools for the native C/C++/SDK toolchain. Preparation builds the runtime-only C bridge from pinned IREE source; it does not build LLVM or the whole compiler. The compiler, linker and compiler shared library are extracted unchanged from the pinned upstream compiler wheel.

The bridge builds offline after the locked sources are extracted. On Linux it does not build the optional `libbacktrace` stack symbolizer; IREE's status messages remain available.

```sh
./gradlew :backends:iree:prepareIreeNative
./gradlew :backends:iree:jar
```

`processResources` depends on `prepareIreeNative`. The generated resource tree packages the host's `iree-compile`, `iree-lld`, `libIREECompiler` and `libsynaptik_iree`, along with metadata/provenance/notices. The sources JAR contains the bridge sources and preparation inputs, not the generated binaries. Runtime launch needs neither Python, pip, CMake, a host compiler nor tools on PATH. Use `--enable-native-access=ALL-UNNAMED` for Java FFM when launching on the classpath; the backend's Gradle test and JavaExec tasks already set it.

| Native package | CPU driver | Metal driver | Packaging baseline/details |
| --- | --- | --- | --- |
| `macos-arm64` | `local-task` | `metal` | Compiler wheel macOS 13 universal2; bridge built arm64 with deployment target 13.0. |
| `linux-arm64` | `local-task` | Not packaged | Compiler wheel manylinux 2.27/2.28 aarch64. |
| `linux-x86_64` | `local-task` | Not packaged | Compiler wheel manylinux 2.27/2.28 x86-64. |

Windows and Intel macOS are not current preparation routes. The C header having a Windows export macro does not make a Windows package available. Build outputs are host-specific; moving one host's JAR to another host does not generate its native payload. Packaging baselines are not an exhaustive certification of every hardware/OS combination. In particular IREE Metal does not inherit Graft/XLA's macOS 26 gate; it must pass its own package/driver/hardware admission.

## Explicit opening and options

<ApiExample file="BackendExamples.java" region="providerSelection" />

`IreeBackend.open()` and `IreeBackend.open(trace)` select CPU `local-task`, ordinal zero, O2. Neutral opening accepts `RuntimeConfiguration.cpu("iree")` or `RuntimeConfiguration.metal("iree")`. The only provider-specific option is currently:

| Option | Default | Allowed values |
| --- | --- | --- |
| `optimization-level` | `2` | Integer string `1`, `2` or `3`; maps to IREE O1/O2/O3. |

Both CPU and Metal descriptors declare **O2, O1, O3**, in that order. The first is the default. Execution-layer [autotuning](index.md#profiles-and-current-autotuning) can explicitly compare the alternatives over a real workload. This is current behavior; older reports stating that IREE accepts no provider options are historical. Changing optimization level does not enable dtype demotion or remove checked-status publication.

Only ordinal **zero** is supported by this provider. Allocator names, BFC pool fractions and preallocation are XLA-specific and rejected by IREE. Unknown options, unsupported devices and nonzero ordinals are rejected before the native client is created. Metal is not a fallback route: it must be selected and be present in the host package; CPU is not attempted if Metal fails.

### Direct CPU factories

When deliberately using the IREE-specific entrypoint, the no-argument factory opens a real CPU runtime and transfers its ownership to the caller:

<ApiExample file="BackendExamples.java" region="directIreeDefault" />

The tracing overload takes an initialized observer. This example subscribes only to host-to-device transfers and collects a real FLOAT32 `[2]` upload event:

<ApiExample file="BackendExamples.java" region="directIreeTrace" />

The trace collector retains detached metadata, not device ownership. Neither overload performs profile search or silently substitutes another device. Both use CPU/local-task, ordinal zero and O2; neutral configuration is required to select Metal or a different optimization level.

## The real compiler/execution pipeline

```mermaid
flowchart TD
    S[Shared specialized StableHloModule] --> F[Private module.mlir]
    F --> C[Verified packaged iree-compile process]
    L[Verified sibling iree-lld for CPU] --> C
    C --> V[module.vmfb]
    V --> E[C bridge loads VM module and resolves main]
    E --> I[Synchronous FFM invocation]
    B[Retained HAL buffer views] --> I
    I --> R[Owned output HAL views]
    R --> Q[Neutral runtime checks final status]
    Q --> P[Public result / next-state leases]
```

Opening `IreeClient` extracts and verifies a private installation, loads the runtime bridge, creates the selected HAL/VM context and exposes its single actual device. Compilation writes the actual StableHLO text into a private code directory, invokes the bundled compiler, then loads the produced nonempty VMFB through the C bridge. Invocation does not spawn the compiler again. Code-close releases VM code and its private files, while independently retained HAL result views survive until their own leases or the runtime close.

Current fixed compiler policy in [`IreeClient.compileModule`](../../backends/iree/src/main/java/io/github/pho001/synaptik/iree/internal/IreeClient.java):

* input type is `stablehlo`;
* CPU targets `llvm-cpu`, uses target CPU `host`, and passes the explicit packaged `iree-lld` path;
* Metal targets `metal-spirv` for `macos` with compile-to-metallib disabled;
* the selected O1/O2/O3 optimization level is applied;
* aggressive dispatch fusion is explicitly disabled while normal compiler validation remains enabled;
* F64-to-F32 input demotion and truncation of unsupported VM floats are explicitly disabled.

These are implementation facts, not user-configurable arbitrary compiler flags. Do not suggest adding an unsupported flag through `RuntimeConfiguration.option`; the provider accepts only its documented option set. CPU `host` targeting also means a native VMFB is not a portable cross-machine deployment contract.

The compiler subprocess uses a private working/TMP directory and redirects diagnostics to a file rather than unbounded pipe buffering. Runtime launch removes host library injection/override variables relevant to the bundled toolchain (`LD_PRELOAD`, `LD_LIBRARY_PATH`, `DYLD_*`, `IREE_LLVM_EMBEDDED_LINKER_PATH`). A nonzero exit reports compiler diagnostics; an interrupted compilation terminates and waits for its process tree through `CompilerProcess`. Large diagnostics are bounded in the thrown message while the full failure log remains in the client-private directory until cleanup. None of this hides a compiler rejection or substitutes another backend.

## Buffer, state and error semantics

The neutral [device-resident execution example](index.md#resource-ownership-and-synchronization) also works with `RuntimeConfiguration.cpu("iree")`. The canonical `BackendExamples.verify()` executes the same F32 loss/gradient module on both installed CPU providers and checks actual numerical readback and retained-buffer lifetimes.

The C bridge retains HAL buffer views, including scalar values. `IreeClient.own` checks byte length, dtype, rank and dimensions against the physical ABI before exposing a buffer. FFM calls complete before returning. Inputs are immutable, borrowed during execution and never donated. Closing a compiled function does not invalidate output buffers. Closing the runtime releases all remaining native code/values, then context/library and private extracted resources.

A single-device IREE `copy` request retains an independent immutable handle on the same device; there is no second IREE ordinal to transfer to. Use `DeviceBuffer.retain()` when the desired operation is explicitly lease retention. Readback is always explicit except for the neutral runtime's private four-byte checked status. Host segments have exact byte counts and dense native-endian row-major layout; heap memory is staged into native memory when necessary for FFM.

State transitions are pure: the previous version remains valid after both success and rejection. On success the runtime retains updated or carried-through buffers into a new `DeviceState`; `StatefulResult.takeState()` transfers that ownership once. A checked failure releases unpublishable outputs and does not publish the next state. There is no numerical parameter download between device-resident training steps merely to preserve state.

`CompiledFunction.inspect()` is **unsupported** by IREE and throws `UnsupportedOperationException`. The provider does not manufacture an optimized-program summary from the pre-compilation StableHLO text.

## Dtype and numerical caveats

The bridge has exact mappings for FLOAT64, FLOAT32, BFLOAT16, FLOAT16, INT32, INT64 and BOOL. Both float8 types are rejected. BOOL occupies one byte in host transfer storage. The existence of an exact buffer mapping does not qualify every arithmetic operation for every target.

In particular, an F64 graph or F64 state such as a learning-rate scheduler can be rejected on Metal. This is intentional: the provider does not silently downcast it, move only that state to CPU or switch to XLA. Configure supported precision in the model/training graph explicitly, or select another qualified target. An optimization profile does not authorize a dtype change.

For comparisons, report forward, gradient and state differences separately. One useful relative error is

$$
e_{\mathrm{rel}}=\frac{\lVert y-y_{\mathrm{ref}}\rVert_2}{\lVert y_{\mathrm{ref}}\rVert_2},
$$

where $y$ is the candidate output vector, $y_{\mathrm{ref}}$ is a reference result and $\lVert\cdot\rVert_2$ is the Euclidean norm. When the reference norm is zero or tiny, use absolute error instead of interpreting a large relative ratio as a large numerical failure. Tolerances depend on dtype, conditioning, reduction lengths and the mathematical operation; they are not a universal backend constant.

Qualify composite forward and gradient computations on each selected device. A CPU result does not establish that the same graph legalizes or executes on Metal.

## Pinned native inputs

The authoritative [`toolchain.lock.json`](../../backends/iree/native/toolchain.lock.json) pins:

| Component | Identity |
| --- | --- |
| IREE release | **3.14.0** |
| IREE source commit | `5332c68297a68fafd596277d7686f91009ebf1cb` |
| Source archive SHA-256 | `bb84a7fc974345c23b9883cef4509b18641a02d87f2c030756b56df8676b7d50` |
| flatcc runtime submodule | `9362cd00f0007d8cbee7bff86e90fb4b6b227ff3` |
| Synaptik C bridge ABI | **1**, recorded in generated `native.properties` |

Compiler wheels and all relevant notice downloads are pinned by exact URL and SHA-256 in the same lock. The build's configured runtime source closure is IREE plus flatcc; it does not require building the whole compiler dependency tree. The generated metadata includes compiler/linker/runtime digests, source and bridge-input digests, available drivers and a canonical fingerprint. Runtime extraction checks pinned identity, metadata fingerprint, driver availability and the bytes it writes before loading them.

Redistribution must preserve generated provenance and licence material. Preparation copies IREE source notices, locked compiler/dependency notices, the exact lock and a per-file notice inventory into the packaged native tree. See [IREE licensing](https://github.com/iree-org/iree/blob/main/LICENSE), the locked LLVM/MLIR/StableHLO/SPIRV-Cross notices and the [adding-backend packaging checklist](adding-backend.md#native-packaging-provenance-and-licences). IREE's project licence does not erase the compiler binary's transitive notice obligations.

## Source walkthrough and troubleshooting

* [`IreeBackend`](../../backends/iree/src/main/java/io/github/pho001/synaptik/iree/IreeBackend.java) is the supported cold factory and strict option boundary.
* [`IreeClient`](../../backends/iree/src/main/java/io/github/pho001/synaptik/iree/internal/IreeClient.java) is the production native SPI implementation and compiler subprocess owner.
* [`NativeResources`](../../backends/iree/src/main/java/io/github/pho001/synaptik/iree/internal/NativeResources.java) verifies/extracts a private host package without network or PATH lookup.
* [`synaptik_iree.h`](../../backends/iree/native/synaptik_iree.h) and [`synaptik_iree.c`](../../backends/iree/native/synaptik_iree.c) define the real FFM-facing ownership/error ABI.
* [`prepare.py`](../../backends/iree/native/prepare.py) and [`CMakeLists.txt`](../../backends/iree/native/CMakeLists.txt) explain exactly which native runtime is built and redistributed.

For “provider not installed”, fix the classpath/service file. For “missing bundled resource”, prepare and package the provider for this host. For a driver mismatch, inspect the package's advertised drivers rather than installing an unrelated PATH tool. A non-executable temp filesystem can prevent launching the extracted compiler; the private extraction directory must permit execution. Preserve compiler errors for unsupported operations/dtypes instead of weakening precision or validation flags. Free disk space and ordinary filesystem permissions also matter because the provider intentionally extracts and compiles into private directories.

## Related topics

[Runtime ABI and lifetimes](index.md) · [StableHLO](stablehlo.md) · [XLA](xla.md) · [Adding a backend](adding-backend.md) · [Installation](../start/installation.md) · [Java API](../reference/api/index.md)
