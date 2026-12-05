<!-- docusaurus
title: Public API and ownership
sidebar_position: 2
-->

# Public API and ownership

This guide is for application authors who already know [symbolic tensor construction](../start/first-computation.md). Its central rule is simple: **the caller that opens a resource owns its lifetime, unless an API explicitly transfers that ownership**. A renderer must never become an accidental native-resource owner. See the [glossary](../appendix/glossary.md#lease) for the difference between a Java reference, a resource lease and the logical model state.

## API, SPI and implementation are different promises

The supported application surface is the exported public framework types in the [API reference](../reference/api/index.md): tensor descriptors and expressions, graph capture/IR metadata, models, state/checkpoint/artifact formats, data sources, execution builders/sessions and run orchestration. Public does not mean every Java class in the checkout is an application integration point. In particular, `.internal` packages and the package-private implementation of Studio are not a supported dependency.

An [SPI](../appendix/glossary.md#spi) is a provider-facing contract. `RuntimeProvider` supplies a backend to `Runtimes`; an application selects that provider instead of implementing it just to run a model. `ServiceLoader` is used for this provider discovery. It does **not** discover arbitrary “extensions”, renderers, menus or user-supplied tensor opcodes. For provider implementation, follow [adding a backend](../backends/adding-backend.md).

Studio's `Workflow`, `RunSession`, `RunController`, `ArtifactInspection` and screen classes are useful architectural examples, not framework APIs to import. Studio directly consumes the same supported domain types and execution services as other applications. There is one definition of a tensor descriptor, state entry, model structure and graph region.

## Supported surface for applications

The exact supported packages and API/SPI roles are declared in `api/public-surface.properties`. Within those packages, public/protected members of externally accessible types form the supported contract, including constructors, nested types, record components/accessors and enum utilities. Private and package-private helpers and all `.internal` packages are implementation details. Type/member role overrides handle mixed packages: `runtime.RuntimeProvider` and the provider-facing `DeviceRuntime` constructor are SPI, while runtime selection and ordinary device use are application API.

Applications open stored models through `artifact.Artifacts.load(path)` and full runs through `execution.run.RunCheckpoints.load(path)`. Inspection uses `tensor.TensorDescriptor`, `tensor.shape`, `state`, `nn.model` and `graph.ir` directly. Graph-local IDs, state bindings and lexical regions retain their original identity and meaning; labels and equal shapes do not prove data dependencies. Browsing metadata does not compile or evaluate a program.

`runtime.Runtimes` opens a selected `RuntimeConfiguration`. The caller owns the runtime. `Execution.on(runtime, trace).load(artifact)` prepares inference/training sessions, and `execution.run.TrainingRunner.create/resume(...)` owns the run/session lifecycle while borrowing the runtime and sources. Close sessions/runners before their runtime. `HostValue.descriptor()` and `BatchSource.inputSignatures()` return the canonical descriptor types; `StateSlice` reads bounded values. Public dtype codecs provide exact low-precision decoding.

Studio declares the public modules it imports and carries XLA/IREE providers as runtime dependencies. `checkExtensionBoundaries` rejects internal imports, direct Studio dependencies on provider implementation/SPI and framework dependencies on extensions. It permits supported domain APIs outside `execution`. `checkPublicApi` compares generated signatures to the reviewed baseline and rejects unsupported types exposed through public signatures. See [the surface audit and compatibility procedure](../development/public-api.md) and [the wrapper migration map](./public-api-migration.md).

## Discover capabilities without opening devices

`Runtimes.providers()` returns sorted installed provider IDs. `Runtimes.catalog()` returns `RuntimeDescriptor` values: provider ID/version, declared targets and each target's default/additional compiler profiles. Both reject duplicate provider IDs. A catalog entry describes packaged capabilities; it is **not** proof that a device, native library, operation or dtype will be admitted on this host.

<ApiExample file="ExtensionExamples.java" region="compilerCatalog" />

`RuntimeDescriptor.Target.deviceType()` is a concrete provider target such as `cpu` or `metal`; `deviceClass()` groups targets as `cpu` or `gpu`. `profiles()` is ordered: first is the default. `supportsAutotuning()` means that additional declared profiles exist, not that an arbitrary compiler parameter search is available. Provider `version()` is compatibility metadata used in profile identity; `resourceVersion(...)` hashes small packaged resources without opening a device.

### Explicit requests and measured selection

`RuntimeConfiguration(provider, deviceType, deviceOrdinal, options)` is a detached immutable request. `cpu(provider)` and `metal(provider)` use ordinal zero. `device(n)` and `option(name, value)` return new configurations; neither opens anything. Provider IDs/device types are normalized, ordinal must be nonnegative and option keys cannot be blank. Opening validates provider-specific meaning. Do not treat arbitrary accepted strings in a configuration object as evidence of supported execution.

<ApiExample file="ExtensionExamples.java" region="executionSettings" />

`Runtimes.open(configuration)` or `open(configuration, trace)` opens only the selected provider. An absent provider is an error, not an instruction to fall back. Use a concrete selected target with `open`: application-level `auto`/`gpu` requests must first be resolved by `RuntimeOptimization`, as Studio does.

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

`ArtifactBuilder.shapes(...)` explicitly replaces saved dimension specialization; it does not alter the captured optimizer. `polymorphic()` / `polymorphic(maxSpecializations)` enables bounded concrete variants. `compileInference()` and `compileTraining()` return owner-confined sessions using stored logical graphs and state. Inference-only artifacts cannot manufacture missing training graphs.

A session owns its device-side model state, compiled code and internal readers. Host-facing session calls return detached values; device-facing result objects still require explicit closure. `snapshot()` is an explicit state download, not cheap telemetry. Session state advances only after a successful checked transition. Failed checks must not be presented as a committed update. A runtime is still borrowed by these sessions: close sessions/results/buffers before closing that runtime.

## Public cold artifact and inspection APIs

The following example captures a logical constant program and constructs a `ModelArtifact` without evaluating it. The artifact has no state and no frontend NN hierarchy. A consumer must not invent hierarchy from operation names when the optional stored metadata is absent.

<ApiExample file="ExtensionExamples.java" region="detachedArtifact" />

`ModelArtifact.program()` is a Tensor-free `ModelProgram`: inference graph, optional frozen training/evaluation programs, dimension bindings and optional descriptive NN structure. `state()` is a detached exact `StateSnapshot`. Constructors validate compatibility; the artifact is not a persisted Java object graph. `inferenceOnly()` drops training/evaluation graphs and projects state to the exact inference schema. `resetTrainingState()` starts a new training phase with exact model bits and freshly initialized captured optimizer/scaler/schedule state; it is not exact continuation.

`StoredDocumentKind.detect(path)` distinguishes model, full run checkpoint and unknown by header independently of filename extension. It does **not** validate payloads, versions, checksums or EOF. Dispatch to `Artifacts.load(...)` or `RunCheckpoints.load(...)` and publish the document only after loading succeeds. Both have bounded loading contracts; use their limit-bearing overloads when accepting external files. Filesystem failures remain errors rather than `UNKNOWN` documents.

<ApiExample file="ExtensionExamples.java" region="coldRoundTrip" />

`Artifacts.save(...)` persists a logical program plus exact raw model/training state, not native executable code. `RunCheckpoints.save(...)` additionally persists run plan, sampler cursors, metrics/controller progress and the configuration map. The path-based writers use atomic replacement rather than a partial-file fallback; applications must handle unsupported filesystem/I/O failures. Checksums detect corruption, not authenticity against someone able to replace a file and recompute its digest. A model artifact is not a full run checkpoint merely because it contains optimizer slots.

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

`TrainingRunner` wraps a compiled training session and coordinates source commits, validation, policies and exports. `create(session, source, options)` (with optional validation source) takes session ownership **on success**, while runtime/sources remain borrowed. `create(runtime, artifact, source, options, trace)` compiles its own session; a validation-source overload includes evaluation. `resume(runtime, checkpoint, source, trace)` and its validation overload restore the full saved state and validate source compatibility. Match the presence of validation to the checkpoint; do not silently omit its cursor.

`run()` is synchronous on the owner thread. It is not a “start a background task” method. Studio places it on one platform worker, retaining runtime, sources, runner and cleanup on that worker. Your application may choose another scheduling architecture, but must preserve the owner/thread-access rules of its runtime and sessions.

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

`RuntimeOptimization.Settings(autotuning, budgetSeconds, refresh)` separates policy from runtime configuration. `Autotuning.AUTO` reuses compatible profiles and compares default targets when selection is automatic; `ON` additionally searches provider-declared extra profiles; `OFF` disables those extra settings searches, but an automatic target request still needs measured target resolution. Budget is 1–3600 seconds and limits starting extra searches, not total time spent in already-running compilation or in baseline candidates. `refresh=true` bypasses profile reuse.

`Workload(model, batches, training, accumulationSteps, sourceIdentity[, validationBatches])` owns detached representative batches and a detached model. Supply 1–64 training/inference representative batches, at most 64 validation batches, a positive accumulation window and an identity reflecting the source. Validation batches are for training workloads only. Selection compiles/runs a **private** model state and must not advance your live source. Studio samples independently opened sources, leaving the admitted run's source untouched.

`select(requested, settings, workload, saved, cacheDirectory, cancelled, progress)` returns a concrete `Result`: `selected()`, detached configuration metadata, `cached()` and human-readable `describe()`. A null cache directory disables filesystem caching. Cancellation/progress callbacks are application-supplied; cancellation is cooperative between expensive phases, not guaranteed process preemption. Cache-write failure can be reported through progress while retaining a selected result. `describe(configuration, status)` formats saved selection information; it does not benchmark.

`restore(...)` is deliberately different: it restores a compatible saved Resume target without searching for a replacement. If the saved profile is unavailable/incompatible, it asks for an explicit execution change instead of silently migrating the run. `savedSelection(map)` extracts the recorded target even when its profile fingerprint is no longer reusable.

`RuntimeTransition.verify(previous, selected, workload, cancelled, progress)` verifies an explicitly requested training-target transition using disposable sessions. It first checks exact restore bytes, then probes private updates, losses and final state with dtype-specific numerical tolerances. Target failures/mismatches abort. If the previous reference runtime cannot be opened/compiled, that fact is recorded explicitly rather than claiming a comparison. `RuntimeTransition.describe(...)` reports the transition record. This bounded check is not a proof of equivalent behavior on all future batches, and a backend change is not a promise of bitwise-identical future trajectories.

## Related topics

- [Build a separate extension application](adding-extension.md)
- [Operate Studio and its execution settings](studio.md)
- [Training and execution guides](../guides/index.md)
- [Backend implementations and provider SPI](../backends/index.md)
- [Generated public API](../reference/api/index.md), [glossary](../appendix/glossary.md), [notation](../appendix/notation.md)
