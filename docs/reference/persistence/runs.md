<!-- docusaurus
title: Run checkpoints and source resume
sidebar_position: 5
-->

# Run checkpoints and source resume

Use a run checkpoint to continue a data-driven training run from its last acknowledged batch boundary. It adds source cursors and run/controller progress to a [model artifact](artifacts.md), which already contains frozen code and current values. Unlike [raw state](state.md), it preserves the information needed to coordinate compatible source and model restore. Its API lives under `io.github.pho001.synaptik.execution.run`. See [training](../../guides/training.md), [execution](../../guides/execution.md) and [deterministic data](../../guides/data.md) for the application flow.

## RunCheckpoint fields and construction

Alongside its optional publication provenance, `RunCheckpoint` exposes:

| Argument | Required meaning |
|---|---|
| `model` | Detached `ModelArtifact` with a training program and exact complete current state |
| `options` | Run epoch/controller/accumulation policy coherent with captured program and progress |
| `source` | Training `BatchSourceState` at the acknowledged boundary |
| `progress` | Completed-batch/example/time/loss progress from that same boundary |
| `metrics` | Current training/validation stage, partial totals/counts, completed epoch/controller/schedule/accumulation state and history |
| `validationSource` | Optional source cursor present exactly with validation progress and supported evaluation metadata |
| `configuration` | Copied launch/reopen recipe string map; at most 4096 entries and nonblank keys; not arbitrary callback serialization |

Record accessors expose these immutable values. The six-argument overload omits configuration and uses an empty map, supporting externally supplied providers without a reopen recipe. The four-argument overload takes model/options/source/progress and derives initial metrics; it is not a way to discard genuine mid-validation/controller progress. `withConfiguration(values)` constructs a new checkpoint with the same model/progress but a copied replacement map and the same constructor validation.

Construction rejects inference-only models, mismatched schedule/accumulation progress, inconsistent metric names, validation source/progress mismatch and incoherent controller histories. Authoritative schedule/accumulation values come from exact raw model state, not merely human-readable counters. Use a runner export from a safe boundary instead of constructing mutually inconsistent records by hand.

## RunFiles I/O and budgets

- `save(path,checkpoint[,limits])` publishes one complete `.synmodel` and requires atomic replacement. Saving a path-loaded checkpoint back to its opened path checks the original document version.
- `load(path[,limits])` publishes a detached checkpoint only after file and run admission. `Artifacts.load(path)` opens the same file for inference or inspection without decoding its run payload.
- `decode(artifact)` returns an empty result for a model-only document and rejects an invalid or mismatched run section. A run decoded from a stream must be rebased from its known original location before publication. A header probe cannot tell whether a document is resumable.

`RunCheckpointLimits(maxFileBytes,maxStringBytes,maxSourceStateBytes,artifactLimits)` supplies nonnegative outer-file, per-UTF-8-string, per-provider-payload and nested artifact ceilings. Defaults are 2 GiB envelope, 4 KiB/string, 1 MiB source payload and default `ArtifactLimits`; nested value limits remain independently enforced. Aggregate metadata admission also prevents unbounded file-directed lists/maps. No public stream embedding overload is exposed for run files; do not infer one from the value/artifact APIs.

## Current and imported formats

**Current:** The one SYNMODEL V23 file contains the model/values and an optional run section bound to the exact snapshot and selected phase computations. Relative launch paths are resolved from the document location; use the run API to relocate a document when saving it to a new directory. A saved run at a failed best publication retains that pending write and can retry it without redoing the epoch. An automatically published best retains its role even when opened through a different hard link. Use `RunFiles.load(path)` to keep the exact version needed for conditional replacement. When saved as a copy with document-relative paths rebased, it still uses the original best file's expected version, not the copy's version.

When an ordinary checkpoint is saved directly to its monitored best path, the run binding records that the document’s own version protects that path. This preserves conditional replacement after a file copy or a hard-link split without marking the checkpoint as an automatically selected improvement. Use the checkpoint returned by `RunFiles.save` for subsequent edits.

**Historical:** `RunFiles.load` does not open V22 or `.synrun` files. Use `RunMigration.migrateModel(source,destination)` for a historical `.synmodel` that contains a continuation, or `RunMigration.migrate(source,destination)` for V1–V7 `.synrun`. For a V23 run saved with the previous properties-pipeline identity, use `RunMigration.migratePipeline(source,destination)`. The converters prove a properties pipeline from its saved recipe and actual external data before converting its cursors. They do not compile the model or perform a training batch. The destination must not alias the input, saved data or other configured outputs. Configured outputs, including retargeted best checkpoints, must not alias pipeline inputs or samples. Relative data paths still resolve to their original targets, even when the new document is in a different directory. For `.synrun` only, best checkpoints and historical Studio run outputs are retargeted to `.synmodel` names.

`RunMigration.load` explicitly admits a V1–V7 `.synrun` without promoting its embedded model. The resulting `AdmittedRun` exposes the detached `checkpoint()` and the embedded `archive()` for inspection. `RunMigration.loadModel` provides the same access to a historical `.synmodel` with a continuation. These calls do not convert properties-pipeline cursors. Sources without saved pipeline provenance are left unchanged by the file converters; SDK clients that stored a pipeline recipe separately can load or restore the recipe, then explicitly prove and restore its cursor with `config.openMigrated(cursor)`. V1 lacks metric progress; V1/V2 lack monitor history; V1–V3 lack learning-rate/plateau metadata; V1–V4 default to one microbatch and no accumulation progress; V1–V5 lack launch configuration. Historical absence cannot recover callback code or a launch recipe that was never stored. See [format safety](formats.md) for atomicity/integrity limitations.

**Legacy NN definitions:** Conversion checks the continuation against the original model and state before changing it. It promotes a legacy hierarchy only if the authored definition reproduces saved inference. If there was no definition, the computation stays captured. Frozen phases, exact values, cursors, metrics, and publication state are retained; the converted continuation is bound to the new model.

Call `admitted.promoteDefinition()` to verify the hierarchy and obtain a checkpoint with editable source without writing a file. It uses the model, values and checkpoint from the same admission and preserves existing opening provenance. Decoding a model with `RunFiles.decode(artifact)` alone does not capture the original file version needed for conditional replacement or for copying a published best when no destination version is already recorded. Saved runtime optimization profiles remain subject to the normal compatibility checks.

## BatchSourceState and acknowledged progress

`BatchSourceState(kind,identity,epoch,position,payload)` contains:

- `kind`: nonblank provider/format identifier.
- `identity`: nonblank content and immutable-plan identity.
- `epoch`, `position`: nonnegative provider cursor coordinates; fixed samplers use the next batch position and permit EOF.
- `payload`: defensively copied opaque provider-versioned bytes, including complete mutable sampler/order/context policy where required.

`payload()` returns another defensive copy. Equality/hash use byte contents, not array identity. The envelope does not interpret arbitrary provider payloads or prove that a caller's callback declaration is honest.

```mermaid
sequenceDiagram
  participant Source
  participant Worker as Optional CPU prefetch
  participant Runner
  participant Session
  Source->>Worker: immutable index/context plan
  Runner->>Source: peek (non-consuming)
  Source-->>Runner: current typed batch
  Runner->>Session: checked step
  Session-->>Runner: coherent committed result
  Runner->>Source: advance acknowledgment (no I/O)
  Runner->>Runner: export model + acknowledged cursor + metrics
```

`BatchSource.peek()` returns null exactly at epoch EOF without changing the cursor. Valid `advance()` requires successful current peek and performs no I/O; `nextEpoch()` requires EOF. `snapshot()` records acknowledged progress, not queued work. `inputSignatures()` declares every concrete signature in stable order. Its first entry is representative. A source with no inputs declares one empty signature. `BatchSource.prepareRestore(state)` validates the full restore without changing the source or its queue and returns a commit action. Composite sources and the runner prepare every affected cursor before committing any of them. Sources are owner-thread-only and close joins/releases their CPU work.

## Compatibility constraints

A full run file does **not** embed sample payloads, dataset callbacks, file descriptors, vocabulary fitting logic, shared mutable augmentation RNGs or queued prefetch batches. To resume, reconstruct compatible providers and preprocessing first:

1. Same immutable index domain, content/order and declared transform/decoder policy.
2. Same sample descriptors, fixed batch size, last-batch policy and compatible signature family.
3. Same provider kind/version semantics and valid opaque payload.
4. Matching training/validation graph ABI and full state schema.
5. Supported target backend/runtime for compiling the stored logical program.

File dataset identity hashes content rather than path; relocation is fine when ordered bytes and decode policy agree. Indexed/map IDs are caller declarations covering data/code/configuration. Eager memory batch sources hash captured canonical raw slot content and fixed plan. Lazy sources require an addressed dataset and explicit per-sample descriptors. Queue depth is opener execution policy and may change without invalidating content identity. Saved seed/shuffle/context state overrides opener defaults.

For multiple length buckets, global source state includes the interleaving schedule and child samplers. It does not turn each bucket into an independent optimizer trajectory: one coordinated session retains complete current training state, and only global EOF determines finite accumulation-tail handling. Manually handing off independent sessions instead requires an exact compatible **full** training snapshot, not a parameter-only projection.

**Guarantee boundary:** Exact saved bytes and deterministic CPU preprocessing do not promise bitwise-identical future floating results across compilers or devices. Resume compatibility is not universal backend support or authentication of a model's origin.

## Related topics

[Persistence guide](../../guides/persistence.md) · [Data identities](../data/datasets.md) · [Sampling](../data/sampling.md) · [Sequence buckets](../data/sequences.md) · [Execution API](../api/index.md) · [NN](../nn/index.md) · [Glossary](../../appendix/glossary.md)
