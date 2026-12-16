<!-- docusaurus
title: Compilers, backends and runtimes
sidebar_position: 1
-->

# Compilers, backends and runtimes

Use [XLA/PJRT](xla.md) or [IREE](iree.md) to compile captured Synaptik graphs and run them on a device. Both use the same frontend, autograd and [StableHLO lowering](stablehlo.md); the provider owns native compilation and execution.

## Choose a provider and a device

1. **Install for the deployment host.** Use the [SDK artifact table](../start/install-sdk.md#choose-a-native-backend) and JDK 27. Classpath applications need `--enable-native-access=ALL-UNNAMED`; the backend Gradle test and JavaExec tasks already supply it. Source builds have separate provider prerequisites.
2. **Start on CPU.** Open your installed provider with `Runtimes.open(RuntimeConfiguration.cpu("xla"))` or the same call with `"iree"`. The caller closes the runtime. [First computation](../start/first-computation.md) is a complete example.
3. **Choose Metal only when needed.** Check [XLA's experimental Graft route](xla.md#experimental-graft-metal) or [IREE's package and driver requirements](iree.md#build-and-install). The two providers have different admission rules; a catalogue entry is not proof that the device opens or that a model runs.

**If something fails:** check the [installed providers](#provider-discovery-is-cold) first. If the device opens but compilation fails, [inspect the lowered program](#the-stages-are-different-operations) and keep the provider diagnostic instead of silently changing targets.

## The stages are different operations

```mermaid
flowchart TB
    T[Symbolic Tensor expressions] --> C[Capture requested forward and gradient publications]
    C --> G[Tensor-free logical graph]
    G --> S[Specialize dimensions and validate constraints]
    S --> L[Semantic lowering]
    L --> P[StableHloModule: text, physical ABI and target]
    P --> A[Runtime checks compatibility with selected device]
    A --> N[Provider native compiler]
    N --> E[Device-specific executable]
    H[Host bytes] --> U[Explicit upload]
    U --> B[Owned device buffers]
    E --> X[Synchronous checked execution]
    B --> X
    X --> R[Device-resident publications]
    R --> D[Optional explicit readback]
```

**Inspect before compiling.** Capture names the requested outputs and prepares derivatives. Lowering specializes shapes and produces textual StableHLO with a physical signature, publication maps and a target. Native compilation consumes that module for the chosen device. None of these stages executes the graph on input values.

A newcomer can inspect the IR without even installing or opening a native provider:

<ApiExample file="BackendExamples.java" region="lowerWithoutRuntime" />

The [canonical source example](../../examples/src/documentation/java/io/github/pho001/synaptik/examples/docs/BackendExamples.java) uses `Tensor.input`, `CaptureRequest.withGradients`, explicit input ordering and `StableHloLowering.lower`. The comments distinguish symbolic shapes/values from actual numerical readback. This Java-only route is valuable when diagnosing whether a failure arose before native compilation.

## Provider discovery is cold

A `RuntimeProvider` is a backend factory. Its construction, `id()` and `descriptor()` must stay cold. A provider can be installed with a `META-INF/services/io.github.pho001.synaptik.runtime.RuntimeProvider` entry in its JAR or registered directly with `Runtimes.registerBackend`.

| Call | What it establishes |
| --- | --- |
| `Runtimes.providers()` | Sorted discovered and registered provider IDs. |
| `Runtimes.catalog()` | Sorted detached descriptors with declared targets and profiles; rejects inconsistent or duplicate IDs. It does not open a device. |
| `RuntimeConfiguration` | Normalized provider/device tokens and a copied options map; rejects structurally invalid selections. |
| `Runtimes.open(configuration)` | Admits provider-specific options and opens only the selected runtime. A missing provider or binary, bad ABI, unsupported option or unavailable device is an error, not permission to change providers, use CPU or change dtype. |

Both providers can list Metal in a cold catalogue even when the host will reject Metal at open time.

<ApiExample file="BackendExamples.java" region="providerSelection" />

The static `XlaBackend.open(...)` and `IreeBackend.open(...)` factories are useful when writing backend-specific code. The neutral default starts at XLA CPU, ordinal zero. Use `Runtimes.open()` to open the current default.

### Scoped runtime controls

| Call | Effect |
| --- | --- |
| `Runtimes.setBackend(configuration)` | Prefers a backend and device on the current thread until the scope closes. |
| `Runtimes.skipBackend(provider)` | Excludes the provider from default selection on the current thread. Explicit selections can still use it. |
| `Runtimes.setGlobalBackend(configuration)` | Sets the process-wide default and returns the previous configuration. |
| `Runtimes.registerBackend(provider)` | Adds a provider with a unique ID to discovery. Closing the returned handle removes it for future selections. |
| `Runtimes.setWorkers(count)` | Requests a worker count for runtimes opened on the current thread inside the scope. Zero delegates sizing to the provider. |
| `Runtimes.getWorkers()` | Returns the current thread's requested default count. |

`RuntimeConfiguration.defaults()` resolves the innermost eligible backend scope, then the global default. If both are excluded, it selects the first eligible CPU provider by ID. Selection is cold. Opening admits that one provider and propagates its diagnostic if admission fails. Close thread-local scopes on the creating thread in reverse order.

```java
try (var backend = Runtimes.setBackend(RuntimeConfiguration.cpu("iree"));
     var workers = Runtimes.setWorkers(2);
     var runtime = Runtimes.open()) {
    // Use Execution.on(runtime) for FFTs and other tensor graphs.
}
```

An explicit configuration's `workers` option takes precedence over the thread default. [IREE CPU](iree.md#explicit-opening-and-options) supports 1–256 dedicated task workers per runtime. The bundled XLA/PJRT CPU backend sizes its pools internally and rejects a worker-count override. All six controls affect new selections or opens. An existing runtime keeps the resources it opened with.

## Profiles and current autotuning

A [profile](../appendix/glossary.md#profile) combines a named provider option map with a `StableHloTarget` for lowering. The first profile of a declared device family is its default. `Target.supportsAutotuning()` means there are additional declared candidates; it does not benchmark hardware or guarantee that any candidate compiles a particular model.

| Provider / target | Declared ordered profiles | Actual option |
| --- | --- | --- |
| XLA CPU | LLVM O3, LLVM O2 | `optimization-level=3` or `2` |
| XLA Metal | Graft (default), optional metaljax | [Explicit checksum-pinned metaljax library](xla.md#compare-graft-and-metaljax); Graft allocator options apply only to Graft |
| IREE CPU | O2, O1, O3 | `optimization-level=2`, `1`, `3` |
| IREE Metal | O2, O2 + aggressive fusion, O1, O3 | `optimization-level=2`, `1`, `3`; the extra O2 profile sets `aggressive-fusion=true` |

The execution layer's current [`RuntimeOptimization`](../../execution/src/main/java/io/github/pho001/synaptik/execution/RuntimeOptimization.java) implements measured selection over a detached model and representative batches with private session state. It is not part of `DeviceRuntime.compile` and is not a process-global executable cache. Important distinctions:

* **Auto** compares default profiles for an automatic provider/device request. A concrete explicit target normally retains its compilation path without a benchmark unless refresh or tuning is requested.
* **On** additionally considers the provider's alternative profiles. If the constrained target offers no alternatives, selection rejects the unsupported autotuning request rather than pretending to tune.
* **Off** does not add alternative profiles. Automatic target selection can still benchmark defaults; Off does not mean that an automatic request has magically become a concrete target.
* **Refresh/retune** bypasses saved and cached profiles, which any mode can otherwise reuse if compatible. Refresh does not add alternative profiles unless the mode is **On**. The budget is 1–3600 seconds (default 30). It gates additional candidates, not default candidates or a native compilation already in progress.

For a default candidate, explicitly requested compiler options override the default profile values. For an alternative candidate, its profile overrides the options it defines, such as a different optimization level.

- **Measurement:** each candidate opens its own runtime and private inference/training session. It warms up twice over representative batches and takes five samples; selection uses the median per-batch time. The measurement includes the host convenience path, not just GPU kernels.
- **State:** training advances only the candidate's private state, using the requested accumulation mode. Validation workloads are admitted when supplied. The live session does not train during the benchmark.
- **XLA Metal validation:** when `On` compares the Graft and metaljax clients, both must match the pinned XLA CPU reference over the representative batches before their timings can win. The CPU reference is not an execution candidate for an XLA Metal request.
- **Failure:** a failed candidate is recorded as unavailable. Automatic search compares targets on request; `Runtimes.open` does not silently search for a fallback.

Saved profile compatibility fingerprints the model program, requested target/options, mode and budget, training/accumulation settings, representative input descriptors, source identity, provider versions/profiles and host identity. Providers fingerprint packaged manifests that include native digests. This is distinct from storing executable binaries. Resume restores a compatible saved target; it does not silently retune or replace an unavailable saved selection. See [execution and training](../guides/index.md) for session-level selection.

## The StableHLO physical ABI

[`StableHloModule`](../../compilers/stablehlo/src/main/java/io/github/pho001/synaptik/stablehlo/StableHloModule.java) carries textual StableHLO and its [ABI](../appendix/glossary.md#abi): physical argument/result descriptors and the relationship between logical publications and physical result slots. `DeviceRuntime.compile` admits modules with the selected device's target or the portable target. A mismatch reports both targets before native compilation; the runtime does not re-lower the graph or choose a fallback.

For physical outputs $r_0,\ldots,r_{m-1}$, a forward publication map $f$ publishes $r_{f(j)}$ as user output $j$. A gradient publication additionally records a gradient-request index and a target index. Here $m$ is the physical result count, $j$ is a logical forward-output position, and $f(j)$ is a zero-based physical result slot. Two logical roles can refer to the same physical slot. Such aliases are intentional: asking for the same mathematical value through a forward and a gradient role must not introduce a second allocation or double-free.

Checked operations may append one **private final scalar INT32 status**. Zero means success; a positive code $c$ selects `runtimeChecks().get(c - 1)`. First-error semantics preserve the earliest failure rather than overwriting it with a later one. The runtime synchronously reads only this four-byte status automatically. Before a result or next state becomes visible, it rejects nonzero status, closes unpublishable numerical outputs and reports the corresponding error. An out-of-range status is an invalid native result, not an ordinary model error.

```mermaid
flowchart TD
    N[Native invocation returns physical buffers] --> Q{Private status present?}
    Q -- No --> P[Publish checked ExecutionResult]
    Q -- Yes --> S[Read four-byte status and release its buffer]
    S --> Z{Status zero?}
    Z -- Yes --> P
    Z -- No --> F[Release numerical outputs and throw]
    P --> M[Resolve forward and gradient aliases]
    P --> V[For transitions: retain independent next-state leases]
    F --> O[Previous state remains unchanged]
```

Dtypes and static shapes in this signature are exact. Buffer upload is not a conversion operation. Provider selection does not silently rewrite FLOAT64 to FLOAT32, enable autocast or move a computation to CPU. A compiler accepting a type mapping is also not proof that every operation on every target supports that type.

## Resource ownership and synchronization

`DeviceRuntime` owns the native client and ultimately bounds every child lifetime. Operations are synchronous and serialized on that runtime, even if different Java threads call them. An input list or host segment must remain accessible and unchanged until the call returns. Trace callbacks must be nonblocking and must not reenter runtime resource mutation. A callback during capture, specialization, lowering, or compilation of a live operation cannot close that runtime, including when a client supplies its own trace context. `DeviceRuntime.withOperation` provides the same lifetime protection when a client combines several synchronous calls.

The runtime scope bounds **client-owned** resources, not necessarily the shared library installation. XLA caches PJRT libraries for process lifetime through `Arena.global()` and schedules extracted installation files for `deleteOnExit()`; closing one runtime releases its client/code/buffers but does not unload that shared native library. IREE instead owns its private library and extracted installation per client and closes/removes them with that client. A process-scoped library cache is not an executable-program cache, and does not extend public buffer lifetimes.

| Resource | Owner and close contract |
| --- | --- |
| `Device` | Immutable runtime-scoped identity and lowering target; ordinal is its list position, not its native id. No separate close. |
| `CompiledFunction` / `StatefulFunction` | A code lease. Equal modules on the same device share native code while leases remain live. Closing the last lease removes it; there is no unbounded idle/disk cache. |
| `DeviceBuffer` | Independent lease of an immutable device value. `retain()` adds ownership without a device copy; runtime closure still invalidates it. |
| `ExecutionResult` | Owns one invocation's non-status physical outputs. Its accessors borrow buffers. Retain a buffer to outlive the result. |
| `DeviceState` | Owns one immutable version of named values. `withValue` and `project` retain independent leases; they do not mutate the old version or download values. |
| `StatefulResult` | Owns user publications and the unclaimed next state. `nextState()` borrows; `takeState()` transfers exactly once. |
| Host bytes / `StateSnapshot` | Detached Java-side values. Explicit readback is independent of future device/runtime closure. |

<ApiExample file="BackendExamples.java" region="executeGradient" />

For $L(x)=\sum_i x_i^2$, the gradient is $\partial L/\partial x_i=2x_i$. In this example $x=[2,3]$ is FLOAT32 with shape `[2]`, so the scalar output is $13$ and the gradient is `[4,6]`. `toHost()` copies native-endian dense row-major bytes and waits. `copyTo(MemorySegment)` uses an exact-size writable segment, including values too large for a Java byte array. Native host memory can avoid a Java staging copy; it does not eliminate the actual device transfer.

No invocation donates its inputs. Outputs can feed subsequent invocations directly while their leases remain open. Closing the executable does not invalidate previously returned buffers. Closing the runtime does. `CompiledFunction.run(List<byte[]>)` is a convenience that uploads, executes and downloads every non-status physical output; use `execute` for device-resident pipelines. `DeviceRuntime.copy` to the same device retains an independent lease without transferring bytes or emitting a transfer event. Distinct targets on the same runtime use a backend transfer. Use `retain()` when no change of device is intended.

### Host convenience and explicit transfer destinations

When a host-oriented caller wants detached arrays rather than device leases, `CompiledFunction.run` performs upload, checked execution and readback. Encode its input bytes explicitly in native byte order and resolve returned arrays through the module's physical publication maps:

<ApiExample file="BackendExamples.java" region="hostRun" />

The returned list is in **physical** output order, excluding private status. Logical forward/gradient roles can alias a physical slot; do not assume “the last array is the gradient”. Closing the function/runtime cannot invalidate the detached arrays. This convenience path allocates/transfers on each call and is different from a device-resident `execute` pipeline.

For a caller-owned host destination, allocate an exact-size writable segment and keep its arena open through synchronous `copyTo`:

<ApiExample file="BackendExamples.java" region="copyToHostSegment" />

The device value is not consumed. Destination bytes belong to the caller's arena, not the device lease; closing that arena invalidates the host segment, while closing a device result does not. For a real cross-device copy within XLA, use actual `Device` objects from the same runtime:

<ApiExample file="BackendExamples.java" region="copyBetweenDevices" />

This copies the same FLOAT32 `[2]` value without changing precision. It is not an inter-runtime transfer or an implicit host-staging API.

### Uploading and snapshotting named state

`uploadState` creates owned device state from exact named host values; it differs from `retainState`, which retains already-uploaded device values. Segment uploads validate the entire map before any transfer. Both `upload` and `uploadState` require exact native-order bytes: BOOL lanes are 0 or 1, narrow integer lanes stay within the logical range, and encoded lanes fit the declared code width. The explicit-device overload chooses a device from this same runtime:

<ApiExample file="BackendExamples.java" region="uploadNamedState" />

The snapshot overloads accept a detached immutable host snapshot. Calling `DeviceState.snapshot()` is an explicit cold readback, not a required action between training steps:

<ApiExample file="BackendExamples.java" region="snapshotNamedState" />

The snapshot owns its copied read-only host bytes and needs no close. It remains usable after both source state and runtime close; its heap entry-size limit differs from the segment transfer path.

### Independent state versions and borrowed transition results

Named state can also be assembled from existing device buffers without consuming their ownership:

<ApiExample file="BackendExamples.java" region="stateLeases" />

`withValue` creates a new immutable version and retains the other entries. `project` creates an exact declared subset with independent leases; names, roles and descriptors must all agree. Neither operation is a numerical transfer. Readback in this example is deliberate verification of the old and new values, not work required to preserve the state versions.

To execute a transition rather than assemble a version manually, bind symbolic state leaves during capture:

<ApiExample file="BackendExamples.java" region="stateTransition" />

The captured computation publishes the previous sum `5` while producing replacement weights `[3,4]`. State updates are appended as private transition publications, not exposed as extra user outputs. The next state is created only after checked success; `takeState()` transfers it from the result exactly once. The explicit readbacks demonstrate that the previous `[2,3]` version is still unchanged.

`nextState()` does not transfer the next state. If you only inspect it while a result is open, leave its ownership with the result. Retain a specific buffer to keep only that value, or call `takeState()` when the whole new version should outlive the result:

<ApiExample file="BackendExamples.java" region="borrowNextState" />

Here result close invalidates the borrowed `DeviceState`, while the retained FLOAT32 `[2]` buffer `[3,4]` remains valid inside the runtime. A borrowed state is not a second independently owned version.

### Inspecting actual native code

Native executable inspection is a separate cold diagnostic operation, not numerical execution:

<ApiExample file="BackendExamples.java" region="inspectExecutable" />

The returned structure owns no native resources. Its computations describe the optimized program rather than reprinted StableHLO, and its memory figures are compiler estimates with unknown sentinels retained. This example explicitly selects XLA; IREE rejects `inspect()` with `UnsupportedOperationException` instead of fabricating data.

## Source map and API reference

* [Runtime discovery and selection](../../runtime/src/main/java/io/github/pho001/synaptik/runtime/Runtimes.java), [cold catalogue](../../runtime/src/main/java/io/github/pho001/synaptik/runtime/RuntimeDescriptor.java), [configuration](../../runtime/src/main/java/io/github/pho001/synaptik/runtime/RuntimeConfiguration.java).
* [Runtime ownership, code sharing and checked publication](../../runtime/src/main/java/io/github/pho001/synaptik/runtime/DeviceRuntime.java).
* [Native SPI](../../runtime/src/main/java/io/github/pho001/synaptik/runtime/spi/BackendClient.java) and [shared graph-to-StableHLO lowering](../../compilers/stablehlo/src/main/java/io/github/pho001/synaptik/stablehlo/StableHloLowering.java).
* [Generated Java API](../reference/api/index.md) for every overload and parameter.

## Related topics

[StableHLO lowering](stablehlo.md) · [XLA](xla.md) · [IREE](iree.md) · [Adding a backend](adding-backend.md) · [Architecture](../architecture/index.md) · [Glossary](../appendix/glossary.md)
