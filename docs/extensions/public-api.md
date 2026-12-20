<!-- docusaurus
title: Public API and ownership
sidebar_position: 2
-->

# Public API and ownership

Open and inspect artifacts without a device first. When you need numerical execution, open the runtime on its owner thread and keep the UI on detached data or documented cross-thread controls. **The caller that opens a resource owns its lifetime unless the API explicitly transfers ownership.** See [lease in the glossary](../appendix/glossary.md#lease) for the difference between a Java reference, a resource lease and logical model state.

This guide assumes you know [symbolic tensor construction](../start/first-computation.md). For an application walkthrough rather than an API contract, see [Build a separate application](adding-extension.md).

## API, SPI and implementation are different promises

- **Application API:** Use the exported public framework types in the [API reference](../reference/api/index.md) to describe tensors and graphs, work with models, state and stored files, prepare data sources and run sessions.
- **Provider SPI:** Implement `runtime.spi.RuntimeProvider` only to supply a backend. An application selects a provider through `Runtimes`; `ServiceLoader` discovers providers, not menus, renderers, arbitrary extensions or user-supplied tensor opcodes. See [adding a backend](../backends/adding-backend.md).
- **Implementation:** Do not import `.internal` packages or depend on Studio's package-private implementation. Studio's `Workflow`, `RunSession`, `RunController`, `ArtifactInspection` and screen classes are architectural examples. Studio uses the same canonical tensor descriptors, state entries, model structure, graph regions and execution services as other consumers.

## Supported surface for applications

The exact supported packages and API/SPI roles are declared in `api/public-surface.properties`. Within those packages, public/protected members of externally accessible types form the supported contract, including constructors, nested types, record components/accessors and enum utilities. Private and package-private helpers and all `.internal` packages are implementation details. The provider-facing `DeviceRuntime` constructor is SPI, while runtime selection and ordinary device use are application API.

Applications open `.synmodel` through `artifact.Artifacts.load(path)` and can decode an optional continuation with `execution.run.RunFiles.decode(artifact)`. Inspection uses `tensor.TensorDescriptor`, `tensor.shape`, `state`, `nn.model` and `graph.ir` directly. Graph-local IDs, state bindings and lexical regions retain their original identity and meaning; labels and equal shapes do not prove data dependencies. Browsing metadata does not compile or evaluate a program.

`runtime.Runtimes` opens a selected `RuntimeConfiguration`. The caller owns the runtime. `Execution.on(runtime, trace).load(artifact)` prepares inference/training sessions, and `execution.run.TrainingRunner.create/resume(...)` owns the run/session lifecycle while borrowing the runtime and sources. Close sessions/runners before their runtime. `HostValue.descriptor()` and `BatchSource.inputSignatures()` return the canonical descriptor types; `StateSlice` reads bounded values. Public dtype codecs provide exact low-precision decoding.

Studio declares the public modules it imports and carries XLA/IREE providers as runtime dependencies. Studio's `checkSdkBoundary` rejects internal imports and direct use of provider implementations or SPI. The framework's `checkExtensionBoundaries` checks the SDK side of the dependency boundary independently. `checkPublicApi` compares generated signatures to the reviewed baseline and rejects unsupported types exposed through public signatures. See [the surface audit and compatibility procedure](../development/public-api.md) and [the wrapper migration map](./public-api-migration.md).

## Discover capabilities without opening devices

`Runtimes.catalog()` returns `RuntimeDescriptor` values sorted by provider ID: provider ID/version, declared targets and each target's default/additional compiler profiles. It rejects duplicate provider IDs. To list only the IDs, use `Runtimes.catalog().stream().map(RuntimeDescriptor::id).toList()`. A catalog entry describes packaged capabilities; it is **not** proof that a device, native library, operation or dtype will be admitted on this host.

<ApiExample file="ExtensionExamples.java" region="compilerCatalog" />

`RuntimeDescriptor.Target.deviceType()` is a concrete provider target such as `cpu` or `metal`; `deviceClass()` groups targets as `cpu` or `gpu`. `profiles()` is ordered: first is the default. `supportsAutotuning()` means that additional declared profiles exist, not that an arbitrary compiler parameter search is available. Provider `version()` is compatibility metadata used in profile identity; `resourceVersion(...)` hashes small packaged resources without opening a device.

### Explicit requests and measured selection

`RuntimeConfiguration(provider, deviceType, deviceOrdinal, options)` is a detached immutable request. `cpu(provider)` and `metal(provider)` use ordinal zero. `device(n)` and `option(name, value)` return new configurations; neither opens anything. Provider IDs/device types are normalized, ordinal must be nonnegative and option keys cannot be blank. Opening validates provider-specific meaning. Do not treat arbitrary accepted strings in a configuration object as evidence of supported execution.

<ApiExample file="ExtensionExamples.java" region="executionSettings" />

`Runtimes.open(configuration)` or `open(configuration, trace)` opens only the selected provider. An absent provider is an error, not an instruction to fall back. With no arguments, `Runtimes.open()` uses the fixed XLA CPU configuration at ordinal zero. Use a concrete selected target with `open`: application-level `auto`/`gpu` requests must first be resolved by `RuntimeOptimization`, as Studio does.

## The `Execution` facade borrows, it does not own

`Execution.on(runtime)` attaches to an already opened caller-owned `DeviceRuntime`. The overload `Execution.on(runtime, trace)` supplies tracing for capture/lowering; native stages use the runtime's own tracing context. `runtime()` and `trace()` expose these borrowed associations. Closing your runtime is still your responsibility; `Execution` is not an `AutoCloseable` owner.

The facade offers several deliberately different paths:

| Entry | Intended use | Important details |
| --- | --- | --- |
| `compute(output, bindings)` | One detached result from one expression | Keys are explicit Tensor leaves; values are concrete `HostValue`s |
| `compute(outputs, bindings)` | Ordered detached forward publications | List order is preserved; temporary code/input/output resources are closed |
| `backward(loss, targets, bindings)` | Scalar objective and requested gradients | Returns detached forward/gradient values; targets define gradient publication order |
| `function(outputs...)` / `function(List)` | Repeated execution of a captured expression | Builder configures explicit ABI inputs, gradients and shapes |
| `inference(model)` | Compile inference from a frontend model | Model construction/capture is distinct from execution |
| `training(model)` / `training(step)` | Compile model training or an already assembled training step | Training configuration belongs to this layer, not UI controls |
| `load(artifact)` | Compile an already detached logical artifact | Does not rerun model/optimizer construction or redifferentiate the loss |
| `load(path)` / `load(path, limits)` | Load and compile through an artifact builder | Limits bound cold admission; I/O can fail before native compilation |

`compute` requires all reachable leaf bindings. Extra explicit leaves become unused ABI inputs rather than silently discovered data. Tensor expressions are symbolic: the `Tensor` is not a host/device array, and scrolling an expression tree does not evaluate it. Explicit upload/compute/readback determines when bytes move.

### Repeated functions

`FunctionBuilder.inputs(varargs/List)` fixes input order, including intentionally unused leaves. `gradients(targets...)` selects derivatives of the sole scalar forward output; `gradients(loss, targets)` chooses a scalar objective while retaining the existing forward publications. `shapes(ShapeBindings)` supplies dimension constraints. `compile()` returns a closeable `CompiledFunction`; the builder is not the executable owner. `compilePolymorphic()` uses a default bound of eight concrete specializations; the integer overload requires a positive bound. This is explicit bounded specialization, not unlimited dynamic-shape execution.

For low-level repeated calls, own uploaded `DeviceBuffer`s and `ExecutionResult`s separately. Results can contain aliased publications: identical logical values are not necessarily independent allocations. Close owned leases, not assumed “one output equals one allocation” storage. Current runtime calls are synchronous and do not donate caller inputs. See [runtime architecture](../architecture/index.md) and [backends](../backends/index.md) for ABI/provider details.

### Stored artifacts and sessions

`ArtifactBuilder.shapes(...)` explicitly replaces saved dimension bindings; it does not alter the captured optimizer. `compileInference()` and `compileTraining()` return owner-confined sessions using stored logical graphs and state. They specialize automatically when concrete inputs are needed. `specializationLimit(maximum)` only changes cache capacity. Inference-only artifacts cannot manufacture missing training graphs.

A session owns its device-side model state, compiled code and internal readers. Host-facing session calls return detached values; device-facing result objects still require explicit closure. `snapshot()` is an explicit state download, not cheap telemetry. Session state advances only after a successful checked transition. Failed checks must not be presented as a committed update. A runtime is still borrowed by these sessions: close sessions/results/buffers before closing that runtime.

## Public cold artifact and inspection APIs

The following example captures a logical constant program and constructs a `ModelArtifact` without evaluating it. The artifact has no state and no frontend NN hierarchy. A consumer must not invent hierarchy from operation names when the optional stored metadata is absent.

<ApiExample file="ExtensionExamples.java" region="detachedArtifact" />

`ModelArtifact.program()` is a Tensor-free `ModelProgram`: inference graph, optional frozen training/evaluation programs, dimension bindings and optional authored source. `state()` is a detached exact `StateSnapshot`. Constructors validate compatibility; the artifact is not a persisted Java object graph. `inferenceOnly()` drops training, evaluation and run continuation while retaining inference and authored model state. `resetTrainingState()` starts a new training phase with exact model bits and freshly initialized captured optimizer/scaler/schedule state; it is not exact continuation.

**Identify, then validate.** `Artifacts.hasHeader(path)` checks magic, not version, payload, checksums, EOF or whether a model has a run section. Use `Artifacts.load(...)` for actual admission and `RunFiles.decode(...)` before using a run. Limit-bearing overloads bound admission. Only V24 model documents are supported.

<ApiExample file="ExtensionExamples.java" region="coldRoundTrip" />

`Artifacts.save(...)` persists a logical program plus exact raw state, not native executable code. `RunFiles.save(...)` also persists run plan, sampler cursors, metrics/controller progress and launch settings in the same V24 file. For safe in-place editing, use `Artifacts.open(...)` and pass its version to `Artifacts.replace(...)`; a save from a stale document must fail rather than overwrite newer state. Writers require atomic replacement. Checksums detect corruption, not authenticity, and optimizer slots alone do not make a model resumable.

### Metadata is not a tensor read

To browse saved state, use `artifact.state().schema().entries()`: names, `StateRole`s and `TensorDescriptor`s are detached metadata. The descriptor contains logical dtype and shape, not a native pointer or physical layout. To inspect actual bytes, explicitly request a bounded `StateSlice.from(snapshot, name, offset, count)`.

<ApiExample file="ExtensionExamples.java" region="boundedInspection" />

Offsets/counts refer to flattened dense **row-major lanes**, not bytes. Count is between zero and 256; the entire range must fit a static tensor. `descriptor()` describes the original tensor, whereas `values().descriptor()` is the same dtype and flattened shape `[count]`. Saved slices have an empty `stateVersion`; a live slice can carry the coherently read session version. Copying into detached bytes makes it safe to retain the result after the native owner closes.

Do not normalize integer/RNG/low-precision values through `double` just to render them. `HostValue` has exact bytes and dtype-specific accessors; use the relevant dtype codec for low-precision formats. A public `StateRole.BUFFER` is persistent logical state, not a `DeviceBuffer` handle.

## Cold preflight is not native qualification

`RunValidation.validateProgress(options, cursor, progress, batchesPerEpoch, examplesPerEpoch)` checks counter arithmetic, cursor bounds and coherent counts. `validateMetrics(...)` checks saved metric/stage/controller progress against the source metadata. Neither opens a runtime, consumes a source, nor restores its cursor. A source must separately validate its opaque `BatchSourceState` through `BatchSource.validateRestore(...)`. A fabricated source identity string is not a substitute for that source-owned validation.

<ApiExample file="ExtensionExamples.java" region="metadataPreflight" />

For a cursor at zero-based epoch $e$ and committed position $p$, with $B$ batches per epoch, committed batches satisfy $N=eB+p$. Here $N$ is the total already committed batch count, not the next batch number. Example: $e=1$, $B=5$, $p=2$ gives $N=7$. The public preflight catches inconsistent saved counters before compilation, while native operation/dtype/device admission remains the provider's responsibility.

Studio additionally validates input/output filesystem identity through `ArtifactPaths.sameTarget(first, second)`. It recognizes hard links, symlinks and prospective paths through existing ancestor aliases without creating probe files. String equality or `normalize()` alone cannot protect an input from being overwritten. Pass all configured input/protected paths to export admission; do not rely on a different spelling of the same file.

## Run orchestration and cross-thread access

**Transfer only the session.** `TrainingRunner.create(session, source, null, options)` takes session ownership on success. The runner borrows the runtime and sources. `TrainingRunner.create(execution, artifact, source, null, options)` compiles its own session. Replace `null` with an independent validation source to enable evaluation.

**Restore the matching sources.** `TrainingRunner.resume(execution, checkpoint, source, null)` restores a run without validation. If the checkpoint contains a validation cursor, pass its source in place of `null` so both cursors can be restored together.

**Keep one numerical owner.** `run()` blocks its caller; it does not start a background task. Studio keeps the runtime, sources, runner and cleanup on one platform worker. Other scheduling designs still need to respect runtime ownership and session thread-access rules.

```mermaid
sequenceDiagram
    participant UI as UI / request thread
    participant Owner as Numerical owner
    participant Runner as TrainingRunner
    participant Device as Runtime / device
    Owner->>Runner: run()
    loop Each coherent batch boundary
        Runner->>Device: execute checked transition
        Device-->>Runner: committed result or failure
        Runner->>Runner: commit source + publish detached snapshot
        UI->>Runner: snapshot() / requestPause() / readState(...)
        Runner->>Runner: process admitted controls at boundary
        Runner-->>UI: detached telemetry / completed future
    end
    UI->>Runner: requestStop()
    Owner->>Owner: finish loop, detach result, close runner/sources/runtime
```

### Safe controls and their results

| Public operation | What another thread may do | What not to assume |
| --- | --- | --- |
| `snapshot()` | Read the latest immutable `RunSnapshot` | It does not download parameters or represent a mid-kernel sample |
| `requestPause()` | Request suspension at a safe owner boundary | Request return does not mean the worker is already paused |
| `resume()` | Release a requested/in-effect pause | It does not load a checkpoint or create a new run |
| `requestStop()` | Request cooperative termination | It cannot preempt an in-flight synchronous native call |
| `readState(name, offset, count)` | Receive a future for a coherent bounded read | Do not block the owner waiting for a command only it can execute |
| `saveRun` / `saveModel` / `saveInference` | Receive a future for boundary export, optionally with protected paths | Enqueueing does not mean the file is saved |

The command queue is bounded (currently 32 admitted commands). Terminal runners, a full queue and reserved best-checkpoint targets can reject requests. Futures carry completion or failure; a pending or failed receipt must not be labelled `SAVED`. Opening an inspector, expanding a section or changing tabs should sample existing detached telemetry, not enqueue repeated state downloads.

`configuration(map)` attaches a detached reopen recipe before the owner loop starts; all full-run saves carry it. It is not a mutable live settings channel. `checkpoint()`, `modelArtifact()` and `inferenceArtifact()` are cold coherent exports requiring permitted owner access, not arbitrary live UI getters. After `run()` returns, detach the desired result while the runner still owns its session. `close()` rejects an active run: request stop, wait for the owner to finish, then close. The runner closes its session; the caller closes borrowed sources and runtime.

## Public measured optimization APIs

Import `RuntimeOptimization` and `RuntimeTransition` from `io.github.pho001.synaptik.execution.profiling`.

`RuntimeOptimization.Settings(autotuning, budgetSeconds, refresh)` separates policy from runtime configuration. `Autotuning.AUTO` reuses compatible profiles and compares default targets when selection is automatic; `ON` additionally searches provider-declared extra profiles; `OFF` disables those extra settings searches, but an automatic target request still needs measured target resolution. Budget is 1–3600 seconds and limits starting extra searches, not total time spent in already-running compilation or in baseline candidates. `refresh=true` bypasses profile reuse.

`Workload(model, batches, training, accumulationSteps, sourceIdentity[, validationBatches])` owns detached representative batches and a detached model. Supply 1–64 training/inference representative batches, at most 64 validation batches, a positive accumulation window and an identity reflecting the source. Validation batches are for training workloads only. Selection compiles/runs a **private** model state and must not advance your live source. Studio samples independently opened sources, leaving the admitted run's source untouched.

`select(requested, settings, workload, saved, cacheDirectory, cancelled, progress)` returns a concrete `Result` with `selected()`, detached configuration metadata for persistence, `cached()`, and a typed `profile()` for displaying timings and attempted candidates. `savedProfile(configuration)` reads the same typed information from saved metadata without benchmarking. A null cache directory disables filesystem caching. Cancellation/progress callbacks are application-supplied; cancellation is cooperative between expensive phases, not guaranteed process preemption. Cache-write failure can be reported through progress while retaining a selected result.

`restore(...)` is deliberately different: it restores a compatible saved Resume target without searching for a replacement. With no saved profile a concrete request returns an unmeasured target with `cached() == false`. If a saved profile is incomplete or incompatible, it asks for an explicit execution change instead of silently migrating the run. `savedSelection(map)` extracts the recorded target even when its profile fingerprint is no longer reusable.

`RuntimeTransition.verify(previous, selected, workload, cancelled, progress)` verifies an explicitly requested training-target transition using disposable sessions. It first checks exact restore bytes, then probes private updates, losses and final state with dtype-specific numerical tolerances. Target failures/mismatches abort. If the previous reference runtime cannot be opened/compiled, that fact is recorded explicitly rather than claiming a comparison. `RuntimeTransition.savedResult(...)` exposes the recorded status, maximum absolute error or reference failure for display. This bounded check is not a proof of equivalent behavior on all future batches, and a backend change is not a promise of bitwise-identical future trajectories.

## Related topics

- [Build a separate extension application](adding-extension.md)
- [Operate Studio and its execution settings](studio.md)
- [Training and execution guides](../guides/index.md)
- [Backend implementations and provider SPI](../backends/index.md)
- [Generated public API](../reference/api/index.md), [glossary](../appendix/glossary.md), [notation](../appendix/notation.md)
