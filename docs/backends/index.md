<!-- docusaurus
title: Compilers, backends and runtimes
sidebar_position: 1
-->

# Compilers, backends and runtimes

This chapter starts after [graph capture](../architecture/index.md): a symbolic computation has been described, but no numerical result exists yet. A [backend](../appendix/glossary.md#backend) connects that description to a native compiler and a real device. A [runtime](../appendix/glossary.md#runtime) owns the resulting code, buffers and synchronization. Synaptik currently supplies [XLA/PJRT](xla.md) and [IREE](iree.md). Both reuse the same [StableHLO](stablehlo.md) semantic lowering, rather than maintaining separate tensor APIs or separate automatic differentiation implementations.

Prerequisites: understand [tensor descriptors and shape](../reference/frontend/index.md), [gradients](../start/first-gradient.md), and Java try-with-resources. The Java toolchain is JDK 27. Native applications must enable FFM access with `--enable-native-access=ALL-UNNAMED` on the classpath; the backend Gradle JavaExec/test tasks already supply it. Preparing native resources at build time has additional requirements described on each provider page.

## The stages are different operations

```mermaid
flowchart TB
    T[Symbolic Tensor expressions] --> C[Capture requested forward and gradient publications]
    C --> G[Tensor-free logical graph]
    G --> S[Specialize dimensions and validate constraints]
    S --> L[Semantic lowering]
    L --> P[Program: physical ABI plus code representation]
    P --> N[Provider native compiler]
    N --> E[Device-specific executable]
    H[Host bytes] --> U[Explicit upload]
    U --> B[Owned device buffers]
    E --> X[Synchronous checked execution]
    B --> X
    X --> R[Device-resident publications]
    R --> D[Optional explicit readback]
```

**Capture** walks the symbolic expression and prepares requested derivatives using the existing symbolic autograd. **Specialization** resolves dimension symbols into concrete sizes and checks constraints. **Lowering** expresses the same semantics in a compiler representation. For the bundled providers that representation is textual StableHLO. **Native compilation** is a separate operation: XLA or IREE schedules, fuses and lowers the static program to executable code for a selected device. None of these stages alone is a numerical invocation.

A newcomer can inspect the IR without even installing or opening a native provider:

<ApiExample file="BackendExamples.java" region="lowerWithoutRuntime" />

The [canonical source example](../../examples/src/documentation/java/io/github/pho001/synaptik/examples/docs/BackendExamples.java) uses `Tensor.input`, `CaptureRequest.withGradients`, explicit input ordering and `StableHloLowering.lower`. The comments distinguish symbolic shapes/values from actual numerical readback. This Java-only route is valuable when diagnosing whether a failure arose before native compilation.

## Provider discovery is cold

A `RuntimeProvider` is a ServiceLoader factory. Its public no-argument construction, `id()` and `descriptor()` must not load a native library, enumerate a device or start a compiler process. Installing the provider means placing its JAR and dependencies on the application's runtime classpath, including the service file named `META-INF/services/io.github.pho001.synaptik.runtime.RuntimeProvider`.

`Runtimes.providers()` lists sorted installed ids. `Runtimes.catalog()` lists sorted detached `RuntimeDescriptor` values and rejects inconsistent or duplicate ids. A descriptor contains declared targets and ordered compilation profiles; **a target in the catalogue is not evidence that this host can execute it**. For example both providers can advertise Metal in a cold catalogue on a machine that will reject Metal at open time.

`RuntimeConfiguration` is also cold. It normalizes provider/device tokens, copies the options map and rejects structurally invalid selections, but provider-specific option admission occurs in `Runtimes.open(configuration)`. Only the selected provider opens native resources. A missing provider, unsupported option, missing binary, incompatible ABI or unavailable device is an error, not permission to substitute another provider, use CPU or change a dtype.

<ApiExample file="BackendExamples.java" region="providerSelection" />

The static `XlaBackend.open(...)` and `IreeBackend.open(...)` factories are useful when deliberately writing backend-specific code. Prefer the neutral factory for applications that let users select a provider. `RuntimeConfiguration.defaults()` means XLA/CPU/0; it does not select the fastest installed device.

## Profiles and current autotuning

A [profile](../appendix/glossary.md#profile) is a named provider option map, not a neural-network parameter set. The first profile of a declared target is its default. `Target.supportsAutotuning()` means there are additional declared candidates; it does not benchmark hardware or guarantee that any candidate compiles a particular model.

| Provider / target | Declared ordered profiles | Actual option |
| --- | --- | --- |
| XLA CPU | LLVM O3, LLVM O2 | `optimization-level=3` or `2` |
| XLA Metal | Default only | no alternative profile |
| IREE CPU | O2, O1, O3 | `optimization-level=2`, `1`, `3` |
| IREE Metal | O2, O1, O3 | same, subject to real Metal admission |

The execution layer's current [`RuntimeOptimization`](../../execution/src/main/java/io/github/pho001/synaptik/execution/RuntimeOptimization.java) implements measured selection over a detached model and representative batches with private session state. It is not part of `DeviceRuntime.compile` and is not a process-global executable cache. Important distinctions:

* **Auto** reuses a compatible saved profile when available. An automatic provider/device request otherwise compares compiler defaults. A concrete explicit target normally retains its compilation path without a benchmark unless refresh or tuning is requested.
* **On** additionally considers the provider's alternative profiles. If the constrained target offers no alternatives, selection rejects the unsupported autotuning request rather than pretending to tune.
* **Off** does not add alternative profiles. Automatic target selection can still benchmark defaults; Off does not mean that an automatic request has magically become a concrete target.
* **Refresh/retune** bypasses saved reuse. The budget is 1–3600 seconds (default 30); additional profile candidates are skipped once the budget is exhausted. This is not a hard deadline that interrupts a native compilation already in progress, and default candidates are not dropped merely because compilation consumed the budget.

Each measured candidate opens its own real runtime and private inference/training session, warms up twice over the representative batches, then takes five samples and selects their median per-batch time. These session `run` timings include the host convenience execution path; they are not isolated GPU-kernel timings. For training, the private state advances during measurement, including the requested accumulation mode; the user's live session is not trained by the benchmark. Validation workloads, where supplied, are admitted too. Failures are recorded as unavailable candidates. Automatic search is an explicit user request to compare targets, not silent fallback in `Runtimes.open`.

Saved profile compatibility fingerprints the model program, requested target/options, mode and budget, training/accumulation settings, representative input descriptors, source identity, provider versions/profiles and host identity. Providers fingerprint packaged manifests that include native digests. This is distinct from storing executable binaries. Resume restores a compatible saved target; it does not silently retune or replace an unavailable saved selection. See [execution and training](../guides/index.md) for session-level selection.

## The neutral physical ABI

[`Program`](../../runtime/src/main/java/io/github/pho001/synaptik/runtime/Program.java) is a representation-neutral [ABI](../appendix/glossary.md#abi): it defines physical argument/result descriptors and the relationship between logical publications and physical result slots. It does not require every future backend to consume StableHLO.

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

`DeviceRuntime` owns the native client and ultimately bounds every child lifetime. Operations are synchronous and serialized on that runtime, even if different Java threads call them. An input list or host segment must remain accessible and unchanged until the call returns. Trace callbacks must be nonblocking and must not reenter runtime resource mutation.

The runtime scope bounds **client-owned** resources, not necessarily the shared library installation. XLA caches PJRT libraries for process lifetime through `Arena.global()` and schedules extracted installation files for `deleteOnExit()`; closing one runtime releases its client/code/buffers but does not unload that shared native library. IREE instead owns its private library and extracted installation per client and closes/removes them with that client. A process-scoped library cache is not an executable-program cache, and does not extend public buffer lifetimes.

| Resource | Owner and close contract |
| --- | --- |
| `Device` | Immutable runtime-scoped identity; ordinal is its list position, not its native id. No separate close. |
| `CompiledFunction` / `StatefulFunction` | A code lease. Equal modules on the same device share native code while leases remain live. Closing the last lease removes it; there is no unbounded idle/disk cache. |
| `DeviceBuffer` | Independent lease of an immutable device value. `retain()` adds ownership without a device copy; runtime closure still invalidates it. |
| `ExecutionResult` | Owns one invocation's non-status physical outputs. Its accessors borrow buffers. Retain a buffer to outlive the result. |
| `DeviceState` | Owns one immutable version of named values. `withValue` and `project` retain independent leases; they do not mutate the old version or download values. |
| `StatefulResult` | Owns user publications and the unclaimed next state. `nextState()` borrows; `takeState()` transfers exactly once. |
| Host bytes / `StateSnapshot` | Detached Java-side values. Explicit readback is independent of future device/runtime closure. |

<ApiExample file="BackendExamples.java" region="executeGradient" />

For $L(x)=\sum_i x_i^2$, the gradient is $\partial L/\partial x_i=2x_i$. In this example $x=[2,3]$ is FLOAT32 with shape `[2]`, so the scalar output is $13$ and the gradient is `[4,6]`. `toHost()` copies native-endian dense row-major bytes and waits. `copyTo(MemorySegment)` uses an exact-size writable segment, including values too large for a Java byte array. Native host memory can avoid a Java staging copy; it does not eliminate the actual device transfer.

No invocation donates its inputs. Outputs can feed subsequent invocations directly while their leases remain open. Closing the executable does not invalidate previously returned buffers. Closing the runtime does. `CompiledFunction.run(List<byte[]>)` is a convenience that uploads, executes and downloads every non-status physical output; use `execute` for device-resident pipelines. Same-runtime copying is provider-specific: XLA copies between distinct devices and rejects a same-device request, while single-device IREE retains an independent immutable native handle. Use `retain()` when independent ownership, rather than a different device, is the intent.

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

`uploadState` creates owned device state from exact named host values; it differs from `retainState`, which retains already-uploaded device values. The segment overloads require exact schema names and native-endian byte counts. The explicit-device overload chooses a device from this same runtime:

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
* [Native SPI](../../runtime/src/main/java/io/github/pho001/synaptik/runtime/spi/BackendClient.java) and [logical-to-physical compiler SPI](../../runtime/src/main/java/io/github/pho001/synaptik/runtime/spi/ProgramCompiler.java).
* [Generated Java API](../reference/api/index.md) for every overload and parameter.

## Related topics

[StableHLO lowering](stablehlo.md) · [XLA](xla.md) · [IREE](iree.md) · [Adding a backend](adding-backend.md) · [Architecture](../architecture/index.md) · [Glossary](../appendix/glossary.md)
