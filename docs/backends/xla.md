<!-- docusaurus
title: XLA and PJRT
sidebar_position: 3
-->

# XLA and PJRT

Prerequisites: [the compiler/runtime boundary](index.md), [StableHLO](stablehlo.md), JDK 27 and a supported native host. [XLA](https://openxla.org/xla) is OpenXLA's optimizing compiler for numerical computations. [PJRT](https://openxla.org/xla/pjrt) is the device/runtime interface through which Synaptik creates clients, compiles programs and manages buffers. Synaptik calls the pinned C API using Java [FFM](../appendix/glossary.md#ffm); it does not execute through Python or JAX.

The provider id is **`xla`**. The default is the checksum-pinned packaged CPU implementation, one addressable device, ordinal zero, LLVM O3. Metal is an explicit experimental route, never an automatic substitute for CPU and never a promise of general GPU support.

## Build and install the actual provider

In a source checkout, add the provider to the consuming Gradle application's runtime classpath:

```kotlin
dependencies {
    implementation(project(":runtime"))
    runtimeOnly(project(":backends:xla"))
}
```

Code directly importing `XlaBackend` or `XlaRuntimeOptions` instead needs `implementation(project(":backends:xla"))`. Examples importing the public lowering classes additionally need `implementation(project(":stablehlo"))`; that is an implementation dependency of the provider, not its public API export. These are source-project coordinates; the documentation does not assume an external release repository that the build does not configure.

Prepare or package from the checkout:

```sh
./gradlew :backends:xla:preparePjrtCpu
./gradlew :backends:xla:jar
```

`processResources` depends on the preparation and native-notice verification tasks. The build requires **Python 3.12+ on PATH** to prepare the locked upstream wheel; Python is only a build tool. CPU preparation extracts the original upstream shared library, verifies its SHA-256 and packages generated resources in the backend JAR. It does not rebuild XLA from source. Generated resources are host-specific; a JAR built for one supported host is not automatically a universal multi-platform native distribution. The sources JAR contains the lock and preparation scripts, not the generated binaries.

Current CPU package routes are:

| Host | Locked wheel family | Native library |
| --- | --- | --- |
| macOS arm64 | `macosx_11_0_arm64` | `libpjrt_cpu.dylib` |
| Linux arm64/aarch64 | `manylinux_2_27_aarch64` | `libpjrt_cpu.so` |
| Linux x86-64 | `manylinux_2_27_x86_64` | `libpjrt_cpu.so` |
| Windows amd64 | `win_amd64` | `pjrt_cpu.dll` |

Wheel tags describe the selected native artifacts, not an independent test certification of every OS release, CPU or operation. Hosts outside the Gradle mapping are rejected. Run the application with `--enable-native-access=ALL-UNNAMED` when using the classpath; the backend's Gradle test/JavaExec tasks already do this. A packaged application must retain the provider service file and native resources rather than shading them away. At execution time Python, `pip`, a host `jax` install and a PATH compiler are not required.

## Open CPU or configure it explicitly

Neutral selection is `Runtimes.open(RuntimeConfiguration.cpu("xla"))`. Direct selection is `XlaBackend.open()` or one of its overloads with `XlaRuntimeOptions` and/or `TraceContext`. Both return a caller-owned `DeviceRuntime`. Trace sinks are observers, not a place to synchronously invoke the same runtime again.

<ApiExample file="BackendExamples.java" region="xlaOptions" />

`cpu(2)` requests two addressable CPU devices from PJRT. It does **not** mean two CPU threads, two physical processors, or model parallelism inserted automatically. `device(1)` chooses the second position in the runtime's addressable-device list; it is not a native device id. Function arguments must belong to the same runtime and the function's device. A device from another otherwise identical runtime is still foreign.

Provider-neutral CPU options:

| Option | Default | Meaning and admission |
| --- | --- | --- |
| `cpu-device-count` | `1` | Positive integer count of addressable CPU devices requested at client creation. |
| `optimization-level` | `3` | Exactly `2` or `3`, controlling CPU LLVM optimization. Does not change numerical/precision flags. |

For example `RuntimeConfiguration.cpu("xla").option("cpu-device-count", "2").option("optimization-level", "2").device(1)` corresponds to the direct options example. Unknown option names are rejected. Options remain immutable: each `device`, `option` or XLA option method returns a new value.

The cold descriptor declares **LLVM O3** followed by **LLVM O2** for CPU. Current [execution-layer autotuning](index.md#profiles-and-current-autotuning) can compare them when explicitly enabled. Plain `runtime.compile(module)` uses the runtime's fixed policy; it does not search profiles on every compile or invocation.

## Experimental Graft Metal

The packaged Metal route is **Graft Metal 0.0.5**, supported by the loader only on **Apple Silicon and macOS 26+**. Build preparation is enabled for `macos-arm64`; the supported runtime OS is checked again when opening. The package is selected explicitly:

```java
var configuration = RuntimeConfiguration.metal("xla");
try (var runtime = Runtimes.open(configuration)) {
    // Actual Metal admission has succeeded; this is not a cold capability declaration.
}
```

The fragment needs imports for `RuntimeConfiguration` and `Runtimes` from `io.github.pho001.synaptik.runtime`. For direct Metal allocator configuration use the cold `XlaRuntimeOptions.metal()` chain in the canonical example. Metal supports only ordinal zero. The cold descriptor offers one **Default** profile, so this constrained target does not support alternative-profile autotuning.

| Metal option | Default | Meaning |
| --- | --- | --- |
| `allocator` | `platform` | `platform` or `bfc` (enum parsing is case-insensitive). |
| `memory-fraction` | `1.0` | Finite value in $(0,1]$, also positive when represented as a PJRT float. Nontrivial values require BFC. |
| `preallocate` | `false` | Exact string `true` or `false`; true requires BFC. |

BFC is a pooled allocation policy. Set BFC **before** changing its fraction or enabling preallocation. Returning to PLATFORM requires fraction `1.0` and preallocation `false`. The fraction is a BFC pool setting, not a universal cap on all physical RAM used by Metal: the vendor's memory governor and other allocations remain separate. If $M$ denotes the vendor-defined pool budget and $\alpha$ the requested fraction, $\alpha M$ describes the requested pool scale, not the whole process's memory footprint.

To prepare optional resources on the supported build host, use `./gradlew :backends:xla:prepareGraftMetal`; normal JAR packaging also depends on it where enabled. Missing resources, wrong hashes, unsupported host/OS and native admission failures are explicit errors. No branch replaces Metal with CPU. Do not infer that IREE Metal has the same macOS requirement: it is a different implementation and package.

## Explicit external PJRT plugin

`XlaRuntimeOptions.plugin(Path library, String sha256)` selects one exact shared library. The digest must be 64 hexadecimal digits; the path is normalized to an absolute path. Opening checks the binary bytes and native ABI rather than trusting a filename or searching PATH. For neutral selection use `new RuntimeConfiguration("xla", "plugin", ordinal, Map.of("library", absolutePath, "sha256", digest))` with real path/digest strings supplied by the application. This is the full constructor shape, not a runnable example with an invented library.

The caller is responsible for selecting a plugin whose platform, ABI and operation support match the intended workload. A digest establishes identity against an expected binary; it does not sandbox native code or establish that the expected binary is trustworthy. Do not pass arbitrary downloaded native libraries from untrusted users. Plugins are not automatically enumerated as catalogue targets, and the absence of a cold profile is not permission to fabricate autotuning support.

## Execution and inspection route

```mermaid
flowchart TB
    P[StableHloModule] --> C[PjrtClient compile]
    C --> A[PJRT C API: selected plugin]
    A --> X[XLA optimization and native compilation]
    X --> E[Owned native executable]
    I[Immutable device buffers] --> R[PJRT invocation]
    E --> R
    R --> W[Wait for native completion]
    W --> S[Runtime checks private status]
    S --> O[Publish device-resident result leases]
    E --> H[Actual optimized-HLO inspection]
```

The public [upload/execute/gradient/readback example](index.md#resource-ownership-and-synchronization) applies unchanged. Synaptik waits for transfer/execution completion and never donates arguments. Numerical outputs stay on device unless explicitly downloaded. Device-to-device copies stay within a client and require a different target ordinal. Closing code does not close its previously returned output buffers; runtime closure invalidates all of them.

`CompiledFunction.inspect()` decodes actual optimized native HLO structure and compiler memory estimates into a detached `ExecutableInspection`. Instruction names/opcodes and fusion computations can differ from original StableHLO. Native unknown estimates, including `-1`, are retained. These are not measured RSS, allocation peaks or guaranteed memory reservations. IREE does not implement the same inspection facility.

The PJRT **library installation** has a different lifetime from a client or compiled program. `PjrtApi` caches CPU/Metal/plugin API tables and loads their libraries with `Arena.global()`, deliberately retaining native code for the process. Extracted installations use `deleteOnExit()`. Runtime close releases its PJRT client, executables and buffers; it neither unloads the process-shared library nor immediately deletes its installation. This is not an idle executable cache and does not keep closed public buffers usable.

For an initialized actual inspection call, rather than just its description:

<ApiExample file="BackendExamples.java" region="inspectExecutable" />

## Dtypes, hardware and qualification

The PJRT buffer mapping includes BOOL, INT32, INT64, FLOAT16, BFLOAT16, FLOAT32, FLOAT64, FLOAT8_E4M3 and FLOAT8_E5M2. BOOL uses one host byte. Mapping a dtype is only one boundary: native arithmetic/legalization for the requested operations must also succeed on the selected target. In particular, do not assume general Metal FLOAT64 support or universal float8 kernel coverage. A lower-precision model must request its precision in the frontend; selecting a GPU or O2/O3 does not silently cast an existing graph.

Numerical comparisons must allow justified dtype/operation-dependent tolerances rather than require bitwise agreement between different compilers' reduction/fusion orders. Compare forward results, gradients and state updates separately; use absolute error around analytically zero gradients.

## Pinned native inputs

Authoritative locks are [`toolchain.properties`](../../backends/xla/src/main/resources/io/github/pho001/synaptik/xla/internal/native/toolchain.properties) and [`graft-metal.properties`](../../backends/xla/src/main/resources/io/github/pho001/synaptik/xla/internal/native/graft-metal.properties). They include exact URLs and SHA-256 values; use those rather than a moving “latest” release.

| Component | Pinned identity |
| --- | --- |
| CPU distribution | `cyxla-pjrt-cpu 0.12.0.1` |
| CPU publisher commit | `d9640778d20561cc5e9d88442fe07ccd1366d505` |
| JAX source tag / commit | `jax-v0.12.0.1` / `dc4af684446e65ee98eee8090e1ff6f8211473fb` |
| XLA commit | `d867969800d4a8fd045505eabc65e1e66f30794f` |
| StableHLO version / commit | `1.20.1` / `b9029ac2228a12e176ea20e56f7d3dcb6bf8a019` |
| CPU PJRT C API | major `0`, minor `116`, API structure size `1144` |
| Graft Metal version / publisher commit | `0.0.5` / `9d8a009d9ece207904784b176b3374111a767d20` |
| Graft PJRT C API | major `0`, minor `115`, API structure size `1144` |

These two ABI pins are intentionally distinct. A matching structure size alone does not establish plugin compatibility. The [official PJRT C header at the CPU pin](https://github.com/openxla/xla/blob/d867969800d4a8fd045505eabc65e1e66f30794f/xla/pjrt/c/pjrt_c_api.h) and checked metadata define the native boundary. The CPU publisher source is linked in its lock. Exact upstream licence and dependency notices are packaged under `META-INF/native-notices/synaptik-pjrt-cpu` and `META-INF/native-notices/graft-metal`; Gradle verifies the inventories and payload digests. Preserve these directories in distributions. A top-level Apache-2.0 label does not remove transitive notice obligations.

## Troubleshooting by boundary

* **Provider not installed:** ensure the backend JAR and its service file are on the runtime classpath; cold `Runtimes.providers()` should list `xla`.
* **Missing generated CPU/Metal resource:** build the provider's resources for this host; installing Python/JAX into the launch environment is not the runtime remedy.
* **Native-access warning/error:** supply the JVM FFM native-access flag for the deployment mode.
* **Host/ABI/hash failure:** keep the locked package intact; do not bypass verification or force a different plugin.
* **Compile failure for a dtype/operation:** preserve the diagnostic and inspect detached StableHLO. Choose a supported model precision explicitly or a separately selected qualified target, not silent demotion.

## Related topics

[Runtime ABI and lifetimes](index.md) · [StableHLO](stablehlo.md) · [IREE](iree.md) · [Adding a backend](adding-backend.md) · [Installation](../start/installation.md) · [Java API](../reference/api/index.md)
