<!-- docusaurus
title: Build a separate application
sidebar_position: 4
-->

# Build a separate application

An extension is a normal Java consumer, not an entry in a runtime plugin menu. This walkthrough explains the actual supported mechanism using Studio as a production example. Prerequisites are the [module architecture](../architecture/index.md), [public API/ownership guide](public-api.md) and enough familiarity with [artifacts and training](../guides/index.md) to distinguish a model from a full saved run.

## 1. Choose the responsibility before the dependency

If your tool loads a file, displays tensors, launches training or publishes predictions, it is an application consumer. Use the public modules owning those responsibilities: `artifact`, `state`, `tensor`, `graph`, `nn`, `runtime` and `execution` as needed. Consult the [supported surface](public-api.md#supported-surface-for-applications). Do not subclass a native session to add a menu. Do not implement `RuntimeProvider` to wrap a service that simply wants to run an existing model.

A new tensor operation belongs in the [operation guide](../development/adding-operation.md); a new NN block belongs in the [layer guide](../development/adding-layer.md); a new native compiler belongs in [adding a backend](../backends/adding-backend.md). Those changes must preserve the relevant graph/AD/state/runtime semantics. A separate application cannot extend sealed graph operations by adding an arbitrary opcode string to an artifact.

Studio is the `:extensions:studio` Gradle application, with sources under `extensions/studio`, package `io.github.pho001.synaptik.extensions.studio`, and launcher `synaptik`. The parent `:extensions` project is a source-free grouping, not a generic plugin host. The framework does not require Studio to build or execute.

## 2. Keep compile-time contracts separate from installed providers

Studio declares its directly used public modules at compile time and carries XLA/IREE provider JARs as runtime dependencies. Application code uses `runtime.Runtimes`/`RuntimeConfiguration` for ordinary selection. This permits a client to inspect metadata without opening a native backend and permits provider installation to change independently of the client source.

In a sibling Gradle application, the important dependency pattern is:

```kotlin
plugins { application }

dependencies {
    implementation(project(":execution"))
    implementation(project(":artifact"))
    implementation(project(":tensor"))
    implementation(project(":state"))
    // Add graph/nn/runtime/training/trace when directly importing their public contracts.
    runtimeOnly(project(":backends:xla"))
    runtimeOnly(project(":backends:iree"))
}
```

This is an in-repository project-dependency example, not a claim that these names are published Maven coordinates. Configure your own application entry class/toolchain/distribution following the repository's [installation](../start/installation.md) and module conventions. The shared documentation fragments are intentionally methods, not one standalone `main` per operation.

`ServiceLoader` is the provider mechanism behind `Runtimes.providers()` and `catalog()`. Installing an extension JAR does not register a UI page, a new operation, a new artifact class or a remotely trusted service. Java code in your process is not sandboxed. There is no documented hot-reload or untrusted-plugin isolation contract.

## 3. Start with a cold document model

The first useful increment is often a read-only artifact browser. On an I/O worker:

1. Classify the file with `StoredDocumentKind.detect(path)`.
2. Load a model with `Artifacts.load(...)`, or a full saved run with `RunCheckpoints.load(...)`.
3. Extract immutable descriptive data from `ModelProgram`, state schema and saved run progress.
4. Publish a detached document to the UI only after successful validation.

Do not parse private magic bytes or reflectively instantiate arbitrary classes from file content. Header detection chooses a codec; it does not replace that codec. Do not infer a model's public input signature from its NN labels: explicit graph inputs minus bound state, and the declared user-output prefix, define that signature.

<ApiExample file="ExtensionExamples.java" region="coldRoundTrip" />

Studio's `ArtifactInspection` follows this public boundary. Its `ModelInspector` retains filters, folds, tab selection and viewport as presentation state; none of these changes requires a tensor read. Missing saved frontend structure is reported as missing. Logical layer diagrams can explain known built-in equations, but they are not a reconstruction of missing custom callbacks or an exact native execution plan.

For an explicit tensor-value view, use the bounded public inspection operation rather than exposing a `MemorySegment` tied to an arena or a live `DeviceBuffer` to the renderer:

<ApiExample file="ExtensionExamples.java" region="boundedInspection" />

The result is typed detached data. A frontend can keep it after native cleanup and can render it on another thread without borrowing the device owner.

## 4. Split draft configuration from admitted execution

A form is a draft, not the running program. Parse user input once into public typed configuration, validate paths/source identity/program compatibility, and freeze an admitted request for a worker. Editing a field must not alter a session halfway through an optimizer update.

Studio uses the same command-option admission for CLI and forms. `RunPreparation` assembles public metadata checks and independently owned sources, but it is Studio implementation, not a framework service to import. Your own preflight can reuse `RunValidation`, `BatchSource.validateRestore`, artifact/program metadata and `ArtifactPaths` without copying private CLI classes.

<ApiExample file="ExtensionExamples.java" region="metadataPreflight" />

Cold preflight should tell a user what is known: file integrity, dtype/shape/signature, frozen training metadata, saved cursor coherence, output collisions. It must not claim that the target compiler supports every op because no native compiler was opened. Studio deliberately asks for confirmation after cold preflight and before optimization/native compilation.

A useful admission state machine is:

```mermaid
stateDiagram-v2
    [*] --> Draft
    Draft --> Checking: explicit submit
    Checking --> Draft: fix invalid fields
    Checking --> Ready: cold checks passed
    Ready --> Draft: change unstarted plan
    Ready --> Selecting: explicit native-start confirmation
    Selecting --> Running: concrete target + compiled session
    Selecting --> Failed: no compatible target / cancellation
    Running --> Paused: requested at owner boundary
    Paused --> Running: continue same owner
    Running --> Finished: completion / cooperative stop
    Paused --> Finished: cooperative stop
    Running --> Failed: execution error
    Finished --> DetachedReport: capture result then cleanup
    Failed --> DetachedReport: publish diagnostic then cleanup
```

This is an application architecture, not an additional framework state machine you must instantiate. Studio keeps one managed training owner while navigating sections; a new draft cannot replace an active/paused numerical owner.

## 5. Measure selection without training the user's model

Show compiler/device selectors from `Runtimes.catalog()`. In Studio, **Compiler** maps to CLI `--runtime`, while **Device type** maps to `--backend`. Explain this naming to your users rather than conflating a compiler with CPU/GPU hardware.

If you support Auto selection, build a detached `RuntimeOptimization.Workload` from representative batches read independently of the active source. Supply the actual frozen model, source identity, accumulation window and validation signatures. Call `RuntimeOptimization.select(...)` on the owner/I/O side with a cancellation supplier and progress publisher. Keep the returned concrete target and metadata with the admitted run.

For Resume without explicit changes, use `restore(...)`; a missing compatible profile is an explicit migration decision, not license to run on a different compiler. If the user changes target, `RuntimeTransition.verify(...)` checks disposable sessions while preserving original model bytes and data cursors. Surface whether a previous-backend comparison was actually available. See the [public optimization contract](public-api.md#public-measured-optimization-apis) and [Studio controls](studio.md#compiler-device-and-autotuning).

## 6. Give numerical work one owner

Studio's `Workflow` starts a platform thread named `synaptik-owner`. That worker opens sources, performs preparation/optimization, opens a runtime, constructs a runner/session, executes, detaches final results, and closes native resources. The UI owns none of those native lifetimes.

Your application does not need that class or thread name, but does need the same separation:

```mermaid
flowchart LR
    Events[UI events / HTTP requests] --> Controls[Safe control requests]
    Controls --> Owner[One numerical owner]
    Owner --> Native[Runtime · sessions · buffers]
    Owner --> Sources[Training / validation sources]
    Owner --> Publish[Detached snapshots and future replies]
    Publish --> Render[UI renderer / response serializer]
    Render -. no native reads .-> Render
```

`TrainingRunner.run()` blocks its caller; running it directly on a terminal event loop or HTTP request thread prevents timely controls. `snapshot()` is the cheap cross-thread telemetry path. Queued exports and state reads return futures. Render pending/success/failure separately, and do not wait on an export future from the owner whose next safe boundary must execute it.

A pause request is not an interrupt: it takes effect after a coherent boundary. Stop is cooperative. On shutdown, request stop, wait for numerical cleanup and only then release enclosing runtime/source owners. `TrainingRunner.close()` does not forcibly close a currently running loop. Studio can keep rendering help, data previews and inspectors without pausing training because these views operate on detached data or independent sources.

## 7. Treat persistence as explicit publication

A UI should not turn “save requested” into “file exists”. Keep a receipt tied to the export future, including its destination and final status. Protect every input and other reserved output by filesystem identity. A best-checkpoint target is reserved for the monitor policy; a manual save cannot silently hijack it.

Distinguish these user intents:

- **Save a model**: logical program and current model/training state, without source progress.
- **Save inference**: inference-only program and exact projected state; training is intentionally unavailable.
- **Save full run**: model plus sampler/run/metric/controller state needed for continuation.
- **Adopt a result**: application-level choice of which detached result is active; saving alone does not imply adoption.
- **Fine-tune**: new data/phase and explicit auxiliary-state reset/preserve choice, not exact resume.

Studio's portable experiment directories add ordinary application metadata and immutable physical data versions around existing formats. They do not create a universal experiment database or change native artifact wire formats. Another application may use a database, but its database is not a new runtime or a substitute for preserving authoritative sampler state.

## 8. Enforce the boundary and exercise a real consumer

Keep your application from importing framework `.internal` packages. Studio's `checkExtensionBoundaries` protects that architectural separation. An independent extension should use an equivalent dependency/import check appropriate to its build, plus consumer-visible tests that exercise actual public behavior.

The shared `ExtensionExamples.verify()` is a small cold consumer scenario: it compares provider catalog IDs with discovery, validates coherent metadata and rejects an inconsistent cursor, reads exact F32 state lanes, and saves/reloads a real artifact while checking its graph descriptor and fingerprint. It needs no fake UI, mock backend or native runtime. Native execution tests belong in addition to this when the application promises numerical workflows; cold tests alone cannot establish provider compatibility.

Keep examples honest about work: a symbolic constant `[3,3]` is not numerical readback, a header is not a validated artifact, a declared GPU target is not an opened device, and a queued request is not a confirmed file. The [documentation conventions](../development/documentation.md) explain shared snippet regions and Javadocs.

## Related topics

- [Public API, ownership and controls](public-api.md)
- [Studio production walkthrough](studio.md)
- [Backend SPI implementation](../backends/adding-backend.md)
- [Architecture](../architecture/index.md) and [developer guides](../development/index.md)
- [Glossary: API](../appendix/glossary.md#api), [SPI](../appendix/glossary.md#spi), [lease](../appendix/glossary.md#lease), [resume](../appendix/glossary.md#resume)
