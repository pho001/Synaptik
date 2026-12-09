<!-- docusaurus
title: Run checkpoints and source resume
sidebar_position: 5
-->

# Run checkpoints and source resume

Use a run checkpoint to continue a data-driven training run from its last acknowledged batch boundary. It adds source cursors and run/controller progress to a [model artifact](artifacts.md), which already contains frozen code and current values. Unlike [raw state](state.md), it preserves the information needed to coordinate compatible source and model restore. Its API lives under `io.github.pho001.synaptik.execution.run`. See [training](../../guides/training.md), [execution](../../guides/execution.md) and [deterministic data](../../guides/data.md) for the application flow.

## RunCheckpoint fields and construction

The canonical record is `RunCheckpoint(model,options,source,progress,metrics,validationSource,configuration)`:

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

## RunCheckpoints I/O and budgets

- `hasHeader(path)` probes the eight-byte `SYNAPRUN` magic only. False includes a truncated magic. A true result does not validate version, model, cursor or checksum.
- `save(path,checkpoint)` uses defaults; `save(path,checkpoint,limits)` uses explicit budgets. Both stream one complete file to a forced sibling temporary and require atomic replacement.
- `load(path)` and `load(path,limits)` open/close the file and publish a detached checkpoint only after complete format, integrity, nested artifact and coherence validation, including EOF.

`RunCheckpointLimits(maxFileBytes,maxStringBytes,maxSourceStateBytes,artifactLimits)` supplies nonnegative outer-file, per-UTF-8-string, per-provider-payload and nested artifact ceilings. Defaults are 2 GiB envelope, 4 KiB/string, 1 MiB source payload and default `ArtifactLimits`; nested value limits remain independently enforced. Aggregate metadata admission also prevents unbounded file-directed lists/maps. No public stream embedding overload is exposed for run files; do not infer one from the value/artifact APIs.

## Current and imported formats

**Written version:** `SYNAPRUN` **V7** contains eight-byte magic, big-endian version and run metadata/source/progress, optional validation/monitor/LR/plateau/accumulation fields, launch configuration map, bounded epoch loss history, one complete SYNMODEL artifact and outer SHA-256. Nested model and value checksums are checked as well. This is one file, not an artifact plus sidecar.

**Imported versions:** V1–V6 remain supported imports with version-specific defaults. V1 lacks metric progress; V1/V2 lack monitor history; V1–V3 lack learning-rate/plateau metadata; V1–V4 default to one microbatch and no accumulation progress; V1–V5 lack launch configuration. Historical absence cannot recover callback code or a launch recipe that was never stored. See [format safety](formats.md) for atomicity/integrity limitations.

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

`BatchSource.peek()` returns null exactly at epoch EOF without changing the cursor. Valid `advance()` requires successful current peek and performs no I/O; `nextEpoch()` requires EOF. `snapshot()` records acknowledged progress, not queued work. `inputDescriptors()` is a stable representative signature, while `inputSignatures()` declares every admitted fixed signature for bucketed execution. Provider-specific `validateRestore(state)` is complete cold nonmutating preflight; composites need that hook to validate children before any cursor/queue mutation. `restore(state)` must validate everything before replacing configuration/cursor. Sources are owner-thread-only and close joins/releases their CPU work.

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
