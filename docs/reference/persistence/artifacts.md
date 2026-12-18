<!-- docusaurus
title: Logical model programs and artifacts
sidebar_position: 3
-->

# Logical model programs and artifacts

Use a model artifact to keep the portable **logical** program and exact state together. It is not a native executable or a serialized live Model. For a smaller deployment artifact, use [`inferenceOnly()`](#modelartifact-and-transformations); to resume a data-driven run with its source cursor, use a [run checkpoint](runs.md). See the [state schema](state.md), [capture architecture](../../architecture/index.md), and [training semantics](../../guides/training.md) for the component contracts.

<ApiExample file="DataPersistenceExamples.java" region="artifactRoundTrip" />

This example initializes a genuine read-only identity-output graph, schema and values and verifies graph equality and raw state equality after save/load. High-level applications normally obtain captured metadata from the [execution facade](../../guides/execution.md) instead of writing graph ports by hand.

## ModelProgram: frozen phases and source

`ModelProgram` describes independently compiled phases, optionally with authored model source. Convenience constructors also support source-free programs.

| Parameter | Meaning / constraints |
|---|---|
| `inference` | Nonnull `StatefulGraph`; only `RNG` slots of type `INT64[2]` may have private update outputs |
| `training` | Nonnull `Optional<TrainingStep>`; inference schema must be an exact subset of full training schema |
| `dimensions` | Copied map of `Dimension` to nonnegative concrete extent; no null keys/values; retains explicit specialization policy |
| `evaluation` | Nonnull optional read-only evaluation graph; its state must be an exact subset of full program state |
| `source` and `phaseOrigins` | Optional authored `Model.Source` and its receipts for the present phases. `Model.fromSource(source, state)` reopens the source against an exact authored snapshot. |
| `portNames` | Nonnull optional names in public inference order. Each list must cover its ports exactly and contain unique, nonblank names without control characters. |

The existing shorter constructors use default port names. For example, `new ModelProgram(inference, Optional.empty(), Map.of())` creates a raw inference program with no overrides. Use a populated dimension map when a captured symbolic dimension needs explicit specialization.

Use `withPortNames(inputs, outputs)` to assign names. When adding an input or output in a revision, uniqueness is checked against the public names; a name that an alias replaced can be reused. `inputNames()` and `outputNames()` return the effective names, using zero-based `input_0` and `output_0` defaults when no names were stored. `inputTypes()` and `outputTypes()` return the corresponding declarations, including symbolic shapes and structured values, without opening a session or applying dimension bindings. Supply positional inference arguments in `inputNames()` order. Optional replacements for stored defaults are listed separately by name in `overrideInputTypes()`.

`schema()` contains the selected phase state plus any additional authored model slots. `inferenceOnly()` retains dimension bindings, port names and authored source. Its descriptors remain logical when dimensions are bound. A standalone historical hierarchy is not a `ModelProgram` field or constructor argument; it belongs to `ArtifactMigration.Archive`.

Convolution and window-pooling layers store their geometry in named structure attributes such as `kernelWidth`, `strideHeight`, `groups` and `ceilMode`. Transposed convolution numbers spatial axes from zero and records fields such as `axis.0.before`, `axis.0.after` and `axis.0.outputPadding`. Legacy declarations that store Java record text in a `configuration` attribute are handled during explicit migration, not when opening a revision.

Open a revision to edit authored source or select public outputs from a captured tensor graph. A captured view cannot be replaced with an NN hierarchy or used to prepare a new objective. `Built.prepareTraining(...)` captures fresh training from authored source with the selected output, target, loss and optimizer; it does not resume a saved run. To edit an admitted historical hierarchy, call `ArtifactMigration.promoteDefinition(...)` before opening the revision. Use `RunMigration` for a historical continuation.

Dedicated inference sessions commit RNG updates only after a successful call. Snapshots, restore and saved artifacts include the committed RNG state; other inference state remains read-only. Inference embedded in a training session remains read-only.

`ModelProgram` checks phase and schema declarations. `Model.Source` validates its authored graph and hierarchy. Constructing a `ModelArtifact` checks frozen operation semantics and exact state compatibility. The section reader and writer verify phase receipts against the authored source.

<ApiExample file="DataPersistenceExamples.java" region="frozenModelPrograms" />

## Prepare model phases without a runtime

`ModelPreparation.training` captures a scalar objective and ordered training metrics, with a separate optional evaluation target and total/count metrics. It retains the exact supplied model values and initializes only the auxiliary state of a fresh run. Validate the prepared program's training and evaluation inputs before selecting a device; a frozen checkpoint is for exact continuation, not fresh preparation.

<ApiExample file="DataPersistenceExamples.java" region="hostTrainingPreparation" />

## TrainingStep: frozen equations and metadata

The canonical constructor takes nine arguments:

| Parameter | Meaning |
|---|---|
| `graph` | Captured training `StatefulGraph`, including publications and complete generated state schema |
| `modelSchema` | Exact model-state subset, excluding generated optimizer/training slots |
| `optimizer` | Frozen optimizer configuration matching the captured equations, not a request to rebuild them |
| `parameters` | Copied nonempty ordered unique selected paths; each must be static floating PARAMETER state in model schema |
| `lossScaling` | Nonnull optional frozen scaling policy |
| `metrics` | Copied ordered unique nonblank metric names; each corresponds to total/count publications after scalar loss |
| `learningRate` | Nonnull optional captured schedule policy, with matching raw schedule slots/publications |
| `parameterGroups` | Copied group list; paths must be selected and groups may not overlap |
| `accumulationClear` | Nonnull optional frozen clear graph for matching accumulation state/ABI |

Pass a step returned by `TrainingStep.capture` directly to `ModelProgram`. Use the canonical constructor when reconstructing a step from nine already frozen fields; omit optional metadata only when the corresponding feature was not captured.

Record accessors expose each frozen component. Constructors require scalar floating loss, correct metric pairs and compatible selected/model state. When scheduling, groups or accumulation are present, generated slot/publication/clear-mode relationships are checked. Reserved training namespaces cannot be repurposed as model entries. Runtime learning-rate state and accumulation progress are validated against their authoritative raw values during artifact/run admission. A descriptive optimizer record is never interpreted as permission to regenerate different equations on load.

<ApiExample file="DataPersistenceExamples.java" region="frozenTrainingPrograms" />

## EvaluationProgram

`EvaluationProgram(graph,metrics)` requires a read-only graph, no gradient publications, no state-update bindings and a nonempty copied unique nonblank ordered metric-name list. Publications are exactly `(floating scalar total, INT64 scalar count)` for each name. `graph()` and `metrics()` expose those immutable fields. The count represents actual observations and supports weighted aggregation across unequal example/token counts; it is not an implicit batch count.

<ApiExample file="DataPersistenceExamples.java" region="frozenEvaluationProgram" />

## ModelArtifact and transformations

`ModelArtifact(program,state)` requires exact equality between `program.schema()` and `state.schema()`. It validates frozen operation semantics, state links and configured schedule/accumulation state before publication. Accessors expose immutable logical metadata and detached values without a frontend or runtime owner.

- `inferenceOnly()` removes training, evaluation and any run continuation. It retains state needed for inference and for editing the authored source. This is not a resumable training export.
- `resetTrainingState()` requires training metadata. It preserves all stored bytes outside the generated training namespaces, including inference/evaluation-only values, and initializes optimizer, accumulation, scale and schedule state from the captured policy. It starts a **new phase**, not trajectory-equivalent resume, and does not restore a previous best model automatically.

<ApiExample file="DataPersistenceExamples.java" region="artifactStateTransforms" />

## Artifacts: all I/O and identity calls

| Call | Parameters / ownership | Result |
|---|---|---|
| `save(path,artifact)` | Existing writable parent and immutable model artifact | Atomic V23 save and the exact published version token |
| `save(path,artifact,limits)` | Same plus explicit aggregate/program/state budgets | Same bounded save; no non-atomic fallback |
| `load(path)` | Opens/closes file; default limits | Validated detached V23 artifact after full EOF/checksum/admission |
| `load(path,limits)` | Explicit resource policy | Same with custom ceilings |
| `open(path[,limits])` | Reads artifact and token from the same file version | Validated V23 artifact and exact token for conditional save |
| `replace(path,expectedVersion,artifact[,limits])` | Coordinated compare and swap of the entire file; `null` expects absence and requires hard-link support | Exact new version token, or conflict without publication |
| `writeTo(destination,artifact,limits)` | Borrows/flushes destination, does not close | One complete framed V23 block |
| `readFrom(source,encodedBytes,limits)` | Borrows source, exact byte count including checksum; no probing past frame | One validated V23 block; enclosing EOF remains caller's responsibility |
| `hasHeader(path)` | Opens/closes file; reads only magic | Boolean format hint, false for truncated magic; not validation |
| `programFingerprint(program)` | Frozen program only, no values | SHA-256 hex over versioned program encoding with stable map ordering, including graph/ABI metadata |
| `ArtifactMigration.load(path)` | Explicit historical file reader with default limits; accepts V1–V22 only | An admitted `Archive`, without conversion |
| `ArtifactMigration.open(path,limits)` | Explicit admission of a V1–V22 document with resource limits | An `Archive` and exact token from the same open, including the original directory for an attached continuation |
| `ArtifactMigration.readFrom(source,encodedBytes,limits)` | Explicit historical stream reader; accepts V1–V22 only | One admitted `Archive` from a bounded block; enclosing EOF remains caller's responsibility |
| `ArtifactMigration.migrate(source,destination)` | Explicit V1–V22 model conversion to a new path; no attached continuation | Frozen phases and exact state in a V23 document. Promotes verified legacy NN hierarchies to editable source; rejects unverifiable declarations. |
| `ArtifactMigration.promoteDefinition(archive)` | Opt-in promotion of the legacy hierarchy in an admitted `Archive` | A verified authored definition with unchanged frozen phases, public ports and state. Refuses a hierarchy that cannot reproduce inference; a saved continuation must be handled by the runner. |

An archive's `model()` exposes the frozen program and exact values for inspection or execution; `hierarchy()` exposes the separate historical description, if present. The `Archive` constructor checks the description's root ports and state references. `promoteDefinition` verifies that the description reproduces the saved inference before making it editable. Saving only the extracted model does not carry over the description.

Program fingerprints exclude tensor state and port names. When converting old run files, the migration path checks a reusable V2 profile against both the historical and current program identities. Current loading does not support V1 profiles. Identical fingerprints do not prove equal weights or trusted provenance. Header probes likewise do not prove a supported version, valid graph or intact checksum. Always load through full admission before using data.

`ArtifactLimits` takes complete file byte ceiling, object count, aggregate collection-element count, per-string bytes, aggregate string bytes, nesting depth, rank and nested `CheckpointLimits`. Defaults are 1 GiB, 1,000,000 objects, 4,000,000 elements, 1 MiB/string, 16 MiB strings, depth 256, rank 64 and default state limits. Budgets are nonnegative; aggregate collection/string ceilings are **not** per-container allowances.

```mermaid
flowchart LR
  Bytes[Untrusted-format bytes] --> Limits[Version / framing / bounded metadata]
  Limits --> Codec[Allowlisted logical record decoding]
  Codec --> State[Exact schema and raw state integrity]
  State --> Semantics[Operation / state-link / structure admission]
  Semantics --> Artifact[Detached ModelArtifact]
  Artifact --> Compile[Target backend compilation]
```

The admission diagram is conceptual: nested checksums/validation are performed at their owning boundaries. No native compilation is performed by save/load. Runtime/provider support and numerical reproducibility remain separate questions, covered by [backend documentation](../../backends/index.md).

## Related topics

[Wire formats](formats.md) · [Run checkpoint](runs.md) · [State](state.md) · [Persistence guide](../../guides/persistence.md) · [NN](../nn/index.md) · [Java API](../api/index.md) · [Glossary](../../appendix/glossary.md)
