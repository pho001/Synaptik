<!-- docusaurus
title: Named state and snapshots
sidebar_position: 2
-->

# Named state and snapshots

Use `StateSchema` to declare the exact names, roles and descriptors of persistent values. Use `StateSnapshot` to keep their detached host bytes. A snapshot is not a symbolic [Tensor](../../appendix/glossary.md#tensor), a model recipe or a runtime allocation. See the [ownership guide](../../guides/tensors-and-state.md) and [dtype/shape reference](../frontend/index.md) for those distinctions.

<ApiExample file="DataPersistenceExamples.java" region="stateRoundTrip" />

## StateRole

`PARAMETER`, `BUFFER` and `RNG` are semantic classifications. Parameters are model parameter declarations; buffers represent persistent nonparameter values; RNG marks graph random-generator state. Roles do not impose dtype restrictions or storage placement. Optimizer parameter selection remains explicit and generated training-slot schema is defined by the training layer. Different roles are not schema-compatible simply because their byte representations happen to match.

## StateEntry

`new StateEntry(name,role,descriptor)` requires:

| Parameter | Meaning |
|---|---|
| `name` | Nonempty exact Unicode path, slash-separated; no empty, `.` or `..` segments, backslash, control character or malformed UTF-16 |
| `role` | Nonnull semantic `StateRole`, preserved in equality and wire metadata |
| `descriptor` | Nonnull `TensorDescriptor` with fully static shape and nonoverflowing dense byte size |

Accessors `name()`, `role()`, `descriptor()` expose those immutable declarations. `byteSize()` computes the dense row-major lane count × dtype bytes, with BOOL occupying one byte. Scalars contain one lane, an extent zero produces zero bytes, and overflow rejects. `StateEntry.validateName(name)` applies the same reusable path checks without constructing storage. No case folding, slash cleanup or Unicode normalization occurs.

## StateSchema

`new StateSchema(entries)` copies, validates nonnull entries and sorts them in Java `String.compareTo` name order. Duplicate exact names reject; an empty list is valid. This is metadata only and allocates no tensor payload.

- `entries()` returns the immutable canonical list.
- `indexOf(name)` resolves an exact nonnull path to its zero-based canonical list index; an unknown path throws `IllegalArgumentException`.
- `entry(name)` resolves the exact immutable declaration, with the same unknown-name failure.
- `equals`/`hashCode` use the full canonical list: name, role, dtype and extents all matter. `toString` is descriptive diagnostics, not a persistence representation.

Two schemas differing only in input construction order compare equal after canonical sorting. Equal total byte size alone does not make schemas equal. Persisted ordering is canonical, not insertion order.

## StateSnapshot construction and ownership

| Factory / call | Parameters | Result |
|---|---|---|
| `of(schema,Map<String,byte[]>)` | Exact key coverage and exact native-order payload lengths | Defensive copy of every array into immutable host ownership |
| `copyOf(schema,Map<String,MemorySegment>)` | Exact key coverage; live current-thread-accessible source segments, read-only allowed | Defensive copy independent of source arena/native owner |
| `schema()` | None | Original immutable exact declarations |
| `data(name)` | Exact known path | Read-only snapshot-owned segment in native lane order |
| `project(projection)` | Exact declaration subset, possibly empty | Immutable projection sharing only internal immutable arrays; same object if schemas equal |

Factory maps must have no missing/extra names. Neither factory converts a dtype, changes lane bits, normalizes paths nor broadcasts values. The same canonical representation is required for raw host values and device uploads: BOOL bytes are 0 or 1, narrow integers fit their logical range, and encoded lanes fit their declared code width. Each snapshot value must fit `Integer.MAX_VALUE-8` bytes and sufficient aggregate heap must be available; this is a host snapshot limit, not the low-level device-buffer limit. Segment source closure/inaccessible thread fails before publication. Do not mutate caller inputs concurrently with copying.

`data(name)` does not require closing and is not writable. Snapshot storage is byte-backed: interpret multibyte lanes in native order with unaligned layouts, for example `snapshot.data("encoder/weight").toArray(ValueLayout.JAVA_FLOAT_UNALIGNED)` for a declared FLOAT32 value. Use a correctly typed raw accessor rather than treating floating bits as an integer conversion.

`project` requires every requested entry to match the source **name, role and descriptor**, not merely name. It cannot rename, reshape, cast or initialize missing state. Sharing is safe because source-owned arrays are immutable and no caller-owned arena is retained.

<ApiExample file="DataPersistenceExamples.java" region="rawSnapshotProjection" />

```mermaid
flowchart LR
  A[Caller arrays / live segments] -->|copy and validate| S[Immutable StateSnapshot]
  S -->|read-only view| R[MemorySegment for one exact name]
  S -->|exact declaration subset| P[Projected snapshot]
  P --> I[Shared internal immutable bytes]
  S --> I
```

<ApiExample file="DataPersistenceExamples.java" region="stateProjectionAndStreams" />

## Initial state versus resume

- **Start training from model values:** supply the model-only schema. Training initialization may create optimizer, scaler, schedule and accumulation values fresh.
- **Restore training state:** supply the exact complete training schema, including the generated values. A `StateSnapshot` stores no optimizer policy or source position.
- **Preserve more than values:** use [ModelArtifact](artifacts.md) for the frozen program/configuration and [RunCheckpoint](runs.md) for coherent data-driven continuation.

## Related topics

[Value wire format](formats.md) · [Artifacts](artifacts.md) · [Runs](runs.md) · [Training](../../guides/training.md) · [Execution](../../guides/execution.md) · [Java API](../api/index.md) · [Glossary](../../appendix/glossary.md)
