<!-- docusaurus
title: Save, load and resume
sidebar_position: 7
-->

# Save, load and resume

Saving model values, preserving optimizer history, exporting an inference program and resuming an interrupted data-driven run require different information. For a training task, start with [save, resume, or start a new training phase](training-resume.md). This guide explains the cold I/O boundary independently of any native backend; see [tensors and state](tensors-and-state.md) for the value model.

## Choose the correct persistence boundary

| Boundary | Contains | Does not establish |
|---|---|---|
| Model recipe / NN structure | Java construction logic or detached descriptive hierarchy | Current numerical device values |
| Model-only `StateSnapshot` | Named parameters plus model buffers/RNG declared in the selected schema | Optimizer history, graph/configuration or source cursor |
| Full training `StateSnapshot` | Exact full schema, including generated optimizer/scaler/schedule/accumulation state when present | Frozen optimizer policy, captured equations or dataset progress |
| `ModelArtifact` without a run | Frozen inference, optional training and evaluation, exact current state, optional editable NN source | Dataset implementation/callbacks, source position or an already compiled executable |
| `RunCheckpoint` | Model artifact plus coherent source cursor(s), run options/progress, metrics/controllers and stored launch configuration | Dataset payloads, callback code, queued prefetch data or native device allocations |

A [checkpoint](../appendix/glossary.md#checkpoint) of values cannot reconstruct an optimizer from its slots. Conversely, optimizer configuration cannot recover momentum values that were not saved. “Weights” should never be used as shorthand for all state when running statistics, graph RNG, loss scaling, scheduling or gradient accumulation affect continuation.

```mermaid
flowchart TD
  S[Current session] -->|snapshot| V[StateSnapshot: exact named bytes]
  S -->|export logical program + current values| M[ModelArtifact]
  R[Runner: safe acknowledged boundary] --> C[RunCheckpoint]
  S --> R
  D[Training/validation source states] --> R
  V --> F[SYNSTATE V1]
  M --> A[SYNMODEL containing SYNSTATE]
  C -->|adds optional continuation| A
  A --> L[Validate declared programs, state and checksums]
  L --> B[Recreate compatible sources and compile for selected backend]
```

## Save exact values

**Host-only excerpt.** Save named bytes and load them against an independently declared schema. No native backend is needed.

<ApiExample file="DataPersistenceExamples.java" region="stateRoundTrip" />

Import `Checkpoint` and `CheckpointLimits` from `io.github.pho001.synaptik.artifact.checkpoint` in `synaptik-artifact`. Existing `.synstate` files remain byte-compatible.

`Checkpoint.save(path,snapshot[,limits])` writes values and schema, not a graph. `Checkpoint.load(path,expectedSchema[,limits])` needs the receiver's exact schema. It does not align entries by approximate name, cast a dtype, reshape equal-size arrays or ignore extra keys. Metadata is validated before payload allocation. The resulting snapshot is detached native-order host data; saving uses fixed big-endian wire lanes without floating-point conversion, preserving NaN payloads and low-precision bits.

`CheckpointLimits(maxEntries,maxRank,maxNameBytes,maxValueBytes,maxFileBytes)` separately controls count, rank, UTF-8 name size, each value and the entire file. Defaults are 10,000 entries, rank 64, 4 KiB/name, 256 MiB/value and 1 GiB/file. Bounds are ceilings, not heap reservations.

Stream embedding is explicit: `writeTo(output,snapshot,limits)` flushes but never closes the destination; `readFrom(input,encodedBytes,expectedSchema,limits)` consumes exactly one known-size block and leaves enclosing framing/EOF and ownership to the caller. Unlike file save, stream write is not atomic publication and failure may leave partial bytes. See the [format reference](../reference/persistence/formats.md).

## Save a logical program and values

**Host-only excerpt.** Save and load a logical graph with one state input that is also its output. The example verifies persistence, not native execution.

<ApiExample file="DataPersistenceExamples.java" region="artifactRoundTrip" />

Normal applications capture/export through the [execution facade](execution.md) and [NN model](../reference/nn/index.md), rather than manually assembling IR ports.

`ModelProgram` contains compiled-phase declarations, explicit symbolic-dimension bindings and optionally editable `Model.Source`. Graph and state bindings define the I/O ABI. `schema()` includes all required phase state and any additional state owned by the authored source. A standalone historical `ModelStructure` belongs to `ArtifactMigration.Archive`, not to `ModelProgram` or the V23 format.

`TrainingStep` describes **already frozen equations**: training graph, model schema, selected floating parameters, optimizer metadata, optional loss scaling, ordered metrics, optional learning-rate policy, parameter groups and optional accumulation-clear graph. Loading does not rerun your Model callback, autograd or optimizer construction. The evaluation program is read-only, publishing one floating scalar total and one INT64 scalar count per named metric. This preserves weighted aggregation, not an average of batch means.

`new ModelArtifact(program,state)` checks exact schema, frozen operation semantics, graph/state bindings and required schedule/accumulation consistency before publication. `Model.Source` validates its authored hierarchy. A standalone historical hierarchy is checked against the model's ports and state by `ArtifactMigration.Archive`, and explicit promotion verifies that it reproduces the saved inference. `Artifacts.save/load` are backend-independent bounded I/O. `Artifacts.hasHeader(path)` is only a magic probe, **not** admission or integrity verification. `programFingerprint(program)` hashes versioned program/ABI metadata but excludes current numerical state; it is useful for compiler-profile identity, not for proving equal weights.

Ordinary `.synmodel` readers and writers use V23 only. To inspect a V1–V22 model explicitly, use `ArtifactMigration.load`, `open` or `readFrom`. The archive keeps the historical hierarchy separate from its frozen model. Use `archive.model()` for that payload, or promote the archive to recover a verified editable definition. To convert one without a continuation, use `ArtifactMigration.migrate(oldPath, newPath)` with a new destination. Conversion preserves the frozen phases and exact values. A legacy NN hierarchy becomes editable source only if verified against the saved inference; conversion rejects unverifiable declarations. Already-captured programs and known placeholders without NN declarations stay captured. For a model with a saved continuation, use `RunMigration.migrateModel`; V22 conversion supports exact resume. Ordinary loading does not convert either kind. See the [wire format](../reference/persistence/formats.md#synmodel-versions-and-historical-admission).

`artifact.inferenceOnly()` drops training, evaluation and run continuation. It retains inference-required values and any values owned by the authored source, even if not used by inference. `artifact.resetTrainingState()` retains exact model values but initializes fresh generated training state using captured metadata: this starts a new phase and deliberately changes the continuation trajectory. It requires a training program. It is not a synonym for resume.

A portable artifact stores allowlisted logical graph records, not arbitrary Java serialization, class-name-driven object loading, frontend lambdas, PJRT executables or IREE VMFB files. On a target machine it must still be specialized/compiled using a compatible installed [backend](../backends/index.md). Logical portability does not imply every operation/dtype/device is supported by every backend or that floating results are bit-identical across backends.

**Host-only excerpt.** The supplied detached SGD state has `step=7` and momentum `3`. Compare inference projection, which removes that history, with reset, which zeros it while keeping the FLOAT64 scalar `weight=2`. Capturing the graph does not execute those seven updates.

<ApiExample file="DataPersistenceExamples.java" region="artifactStateTransforms" />

## Resume a coherent run

The execution layer's `RunFiles.save/load(path[,limits])` persists `RunCheckpoint` in the `.synmodel` continuation section. Export at the runner's safe boundary so model state, source acknowledgment and metrics describe one coherent point. Manually pairing weights from step $k$ with a cursor from $k+1$ skips data; pairing state from $k+1$ with a cursor from $k$ repeats an update. Here $k$ counts acknowledged batches, not necessarily accepted optimizer updates: loss-scale skips and gradient accumulation can separate those clocks.

The optional run section binds source cursors, progress, controller state, metrics and launch settings to the exact saved snapshot and selected training and evaluation phases. `Artifacts.load` can open its model without interpreting the continuation; `RunFiles.decode` validates the section before resume. Convert V1–V7 `.synrun` files explicitly with `RunMigration.migrate(oldPath, newPath)`. A saved run is not an instruction to restore only the “best weights”; monitor decisions and current/latest state remain distinct.

Properties-pipeline cursors now use parsed settings and ordered data contents rather than the spelling of the configuration. To continue a run saved with the previous identity, convert a current `.synmodel` to a new file with `RunMigration.migratePipeline(oldPath, newPath)`. For an older model or `.synrun`, use its existing `RunMigration` converter. The saved training and validation recipes and their external data must prove their original cursors; the converter rejects unverifiable inputs without starting a new run. Reopening does not try the old identity as a fallback.

Follow [Reopen the exact saved run](training-resume.md#reopen-the-exact-saved-run) for the procedure. If you need to reuse a saved runtime optimization profile, [restore the selection](execution.md#current-measured-runtime-selection) before opening the runtime.

**Restore failure boundary.** `TrainingRunner.resume` prepares both saved cursors without mutating either source and commits them only after both preparations succeed. An incompatible validation source does not move the training cursor or discard its prefetched work.

A dataset's identity is not its path. File datasets hash ordered content lengths/digests and decoder policy; moving identical files is compatible, while changing contents/order/policy is not. Indexed and map callbacks need caller-authored identities covering code/configuration. Queued work, external mutable RNGs, open files and arbitrary callback state are not saved. Prefetch depth may change because it is execution policy; seed/order and deterministic context restore from the source payload. See [data determinism](data.md#determinism-prefetch-and-resume) and the [run reference](../reference/persistence/runs.md).

## Admission, integrity and atomic replacement

There are three separate safety questions:

- **Compatibility:** are version, operation records, port relationships, descriptors and exact state declarations supported and coherent?
- **Resource admission:** do file bytes, aggregate metadata, nesting, names, ranks and value lengths stay within configured limits before allocation?
- **Integrity:** do nested/outer SHA-256 digests and exact block lengths/EOF agree?

SHA-256 detects accidental corruption. It does not authenticate the sender: an attacker can replace contents and recompute a digest. These readers are not a general-purpose sandbox or a model trust policy. Obtain artifacts from an appropriately trusted source.

```mermaid
sequenceDiagram
  participant App as Application
  participant Writer as File save
  participant FS as Filesystem
  App->>Writer: path + detached validated data + limits
  Writer->>FS: create sibling temporary file
  Writer->>FS: stream metadata, values, checksums
  Writer->>FS: flush and force temporary file
  Writer->>FS: close then ATOMIC_MOVE + REPLACE_EXISTING
  alt atomic move succeeds
    FS-->>App: new target published
  else any write/force/move failure
    Writer->>FS: delete temporary file
    Writer-->>App: failure; no non-atomic fallback
  end
```

File saves require an existing writable parent and atomic replacement support. They force the temporary file and do not promise parent-directory power-loss durability. They do not create parent directories or silently fall back to copying over the target. Loading publishes a detached value only after complete validation; file loads require EOF. Stream overloads instead leave enclosing EOF to their framing owner.

## Related topics

- [Persistence reference](../reference/persistence/index.md): schemas, all overloads, formats and run constraints.
- [Data guide](data.md), [execution](execution.md), [training](training.md).
- [NN reference](../reference/nn/index.md), [graph architecture](../architecture/index.md).
- [Generated Java API](../reference/api/index.md), [artifact](../appendix/glossary.md#artifact), [resume](../appendix/glossary.md#resume).
