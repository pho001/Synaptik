<!-- docusaurus
title: IREE compiler and HAL/VM runtime
sidebar_position: 4
-->

# IREE compiler and HAL/VM runtime

Use **`iree`** for the [IREE compiler/runtime](https://iree.dev/). [Open IREE explicitly](#explicit-opening-and-options) if the backend is already installed. Use the source steps below only to prepare a checkout.

IREE shares Synaptik's frontend, autograd, graph capture and [StableHLO emitter](stablehlo.md) with XLA. The [runtime contract](index.md) is shared, but native compilation and invocation are separate implementations.

- **HAL:** hardware abstraction layer; owns device buffers and dispatches.
- **VM:** virtual machine that hosts the compiled module.
- **VMFB:** compiled flatbuffer for the VM, not a portable Synaptik model or checkpoint.

## Build and install

For a source-project consumer using neutral APIs:

```kotlin
dependencies {
    implementation(project(":runtime"))
    runtimeOnly(project(":backends:iree"))
}
```

Use `implementation(project(":backends:iree"))` instead if source directly imports `IreeBackend`. The `:runtime` dependency exposes the public StableHLO types; code that only lowers graphs can depend on `:compilers:stablehlo` alone. No external release repository is assumed by these instructions.

Build-time prerequisites are **Python 3.12+**, **CMake 3.26+**, a C/C++ toolchain, a native build generator and access to the locked downloads. On macOS use Xcode Command Line Tools for the native C/C++/SDK toolchain. Preparation builds the runtime-only C bridge from pinned IREE source; it does not build LLVM or the whole compiler. The compiler, linker and compiler shared library are extracted unchanged from the pinned upstream compiler wheel.

The bridge builds offline after the locked sources are extracted. On Linux it does not build the optional `libbacktrace` stack symbolizer; IREE's status messages remain available.

```sh
./gradlew :backends:iree:prepareIreeNative
./gradlew :backends:iree:jar
```

- **Packaged runtime:** `processResources` runs `prepareIreeNative` to package `iree-compile`, `iree-lld`, `libIREECompiler`, `libsynaptik_iree`, metadata and notices. The sources JAR contains bridge sources and preparation inputs instead.
- **Application launch:** no Python, pip, CMake, host compiler or PATH tools are needed. Enable `--enable-native-access=ALL-UNNAMED` for classpath launches; the backend's Gradle test and JavaExec tasks already do this.

| Native package | CPU driver | Metal driver | Packaging baseline/details |
| --- | --- | --- | --- |
| `macos-arm64` | `local-task` | `metal` | Compiler wheel macOS 13 universal2; bridge built arm64 with deployment target 13.0. |
| `linux-arm64` | `local-task` | Not packaged | Compiler wheel manylinux 2.27/2.28 aarch64. |
| `linux-x86_64` | `local-task` | Not packaged | Compiler wheel manylinux 2.27/2.28 x86-64. |

Windows and Intel macOS are not current preparation routes. The C header having a Windows export macro does not make a Windows package available. Build outputs are host-specific; moving one host's JAR to another host does not generate its native payload. Packaging baselines are not an exhaustive certification of every hardware/OS combination. In particular IREE Metal does not inherit Graft/XLA's macOS 26 gate; it must pass its own package/driver/hardware admission.

## Explicit opening and options

<ApiExample file="BackendExamples.java" region="providerSelection" />

`IreeBackend.open()` and `IreeBackend.open(trace)` select CPU `local-task`, ordinal zero, O2 with automatic worker sizing. Neutral opening accepts `RuntimeConfiguration.cpu("iree")` or `RuntimeConfiguration.metal("iree")`.

| Option | Default | Allowed values |
| --- | --- | --- |
| `optimization-level` | `2` | Integer string `1`, `2` or `3`; maps to IREE O1/O2/O3. |
| `workers` | `0` | `0` uses automatic sizing. `1` through `256` create that many native task workers on CPU. |
| `aggressive-fusion` | `false` | `true` or `false`, Metal only. Controls IREE aggressive dispatch fusion. |

Pass `RuntimeConfiguration.cpu("iree").option("workers", "2")` to `Runtimes.open` to request two workers for that runtime's task executor. See [runtime configuration](index.md#default-and-explicit-runtime-configuration).

CPU declares **O2, O1, O3**. Metal declares **O2, O2 + aggressive fusion, O1, O3**. Both default to O2 without aggressive fusion. Execution-layer [autotuning](index.md#profiles-and-current-autotuning) with `ON` measures these alternatives on the workload. Aggressive fusion can be selected explicitly with `RuntimeConfiguration.metal("iree").option("aggressive-fusion", "true")`; it does not enable dtype demotion or remove checked-status publication.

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

Studio and Workbench distributions place the compiler, linker and compiler library in `lib/iree-toolchain`. The first IREE client verifies those files against the JAR metadata and runs the compiler directly from the installation. With a standalone SDK JAR, the first client extracts and verifies its bundled toolchain in a private directory. Clients in the same JVM share that copy until normal shutdown.

Each `IreeClient` verifies and loads its own runtime bridge and creates its own HAL/VM context. Compilation writes the StableHLO text into a client-private code directory, invokes the compiler, then loads the produced nonempty VMFB through the C bridge. Invocation does not spawn the compiler again. Code-close releases VM code and its private files, while independently retained HAL result views survive until their own leases or the runtime close.

Current fixed compiler policy in [`IreeClient.compileModule`](../../backends/iree/src/main/java/io/github/pho001/synaptik/iree/internal/IreeClient.java):

* input type is `stablehlo`;
* CPU targets `llvm-cpu`, uses target CPU `host`, and passes the explicit packaged `iree-lld` path;
* Metal targets `metal-spirv` for `macos` with compile-to-metallib disabled;
* the selected O1/O2/O3 optimization level is applied;
* aggressive dispatch fusion is explicitly disabled while normal compiler validation remains enabled;
* F64-to-F32 input demotion and truncation of unsupported VM floats are explicitly disabled.

These are implementation facts, not user-configurable arbitrary compiler flags. Do not suggest adding an unsupported flag through `RuntimeConfiguration.option`; the provider accepts only its documented option set. CPU `host` targeting also means a native VMFB is not a portable cross-machine deployment contract.

The `iree-compile` subprocess uses a private working/TMP directory and redirects diagnostics to a file rather than an unbounded pipe. Its child environment omits host library injection/override variables relevant to the bundled toolchain (`LD_PRELOAD`, `LD_LIBRARY_PATH`, `DYLD_*`, `IREE_LLVM_EMBEDDED_LINKER_PATH`). This does not change the JVM environment used to open the native bridge. A nonzero exit reports compiler diagnostics; interruption terminates and waits for the compiler process tree. Large diagnostics are bounded in the exception while the full failure log remains in the client-private directory until cleanup.

## Buffer, state and error semantics

The neutral [device-resident execution example](index.md#resource-ownership-and-synchronization) also works with `RuntimeConfiguration.cpu("iree")`. The canonical `BackendExamples.verify()` executes the same F32 loss/gradient module on both installed CPU providers and checks actual numerical readback and retained-buffer lifetimes.

The C bridge retains HAL buffer views, including scalar values. `IreeClient.own` checks byte length, dtype, rank and dimensions against the physical ABI before exposing a buffer. FFM calls complete before returning. Inputs are immutable, borrowed during execution and never donated. Closing a compiled function does not invalidate output buffers. Closing the runtime releases all remaining native code/values, then context/library and private extracted resources.

The single-device IREE runtime retains an independent lease for a `copy` request to the source device, without a backend transfer. Use `DeviceBuffer.retain()` when the desired operation is explicitly lease retention. Readback is always explicit except for the neutral runtime's private four-byte checked status. Host segments have exact byte counts and dense native-endian row-major layout; heap memory is staged into native memory when necessary for FFM.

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

| Symptom | First check |
| --- | --- |
| Provider not installed | Put the backend and its service file on the runtime classpath. |
| Missing bundled resource | Prepare and package the backend for this host. |
| Driver mismatch | Inspect the drivers declared by the package; a tool on `PATH` does not add a driver. |
| Extracted compiler will not start | The temp filesystem must permit execution. Check permissions and free space for private extraction and compilation. |
| Compiler rejects an operation or dtype | Preserve its diagnostic. Choose a qualified target or model precision instead of weakening validation or silently changing types. |

## Related topics

[Runtime ABI and lifetimes](index.md) · [StableHLO](stablehlo.md) · [XLA](xla.md) · [Adding a backend](adding-backend.md) · [Installation](../start/installation.md) · [Java API](../reference/api/index.md)
