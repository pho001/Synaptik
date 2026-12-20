<!-- docusaurus
title: Wire formats, limits and atomic save
sidebar_position: 4
-->

# Wire formats, limits and atomic save

Use this page to check wire layout, supported versions and publication guarantees. For what to save or restore, start with [state](state.md), [logical artifacts](artifacts.md) or [run resume](runs.md).

Wire metadata integers are big-endian; checksums detect corruption, not authenticity. The public format contracts are `artifact.checkpoint.Checkpoint`, `artifact.Artifacts` and `execution.run.RunFiles`. Internal codec classes are not extension SPIs.

## SYNSTATE V1 layout

In order:

1. Eight ASCII bytes `SYNSTATE`, int32 version `1`, int32 entry count.
2. **All** entry metadata in ascending Java `String.compareTo` name order: int32 UTF-8 name-byte length; strict UTF-8 bytes without terminator; int32 role ID; int32 dtype ID; int32 rank; `rank` int64 nonnegative extents; int64 payload-byte length.
3. Dense row-major payloads in the same entry order. Multibyte raw lanes are big-endian on disk, native order in the returned snapshot. Byte swapping never numerically converts floats.
4. Exactly 32 SHA-256 bytes covering header, metadata and payloads, then EOF for file loading.

Frozen role IDs are PARAMETER=1, BUFFER=2, RNG=3. Frozen dtype IDs are FLOAT64=1, FLOAT32=2, BFLOAT16=3, FLOAT16=4, FLOAT8_E4M3=5, FLOAT8_E5M2=6, INT32=7, INT64=8, BOOL=9. These are explicit wire IDs, not enum ordinals. BOOL bytes must be canonical 0/1; raw NaN/FP8 bits survive a round trip. Names are not Unicode-normalized.

If a name has $u$ encoded bytes and rank $r$, its metadata consumes $24+u+8r$ bytes. Total file bytes are

$$F=16+\sum_{j=0}^{m-1}(24+u_j+8r_j+n_j)+32,$$

where $m$ is entry count, $u_j$ UTF-8 name bytes, $r_j$ rank and $n_j$ dense payload bytes of entry $j$. Arithmetic is checked for overflow. This formula is also checked against exact framing rather than trusting a payload-length field independently.

## Checkpoint call families

| Call | Parameters and effect |
|---|---|
| `Checkpoint.save(path,snapshot)` | Detached snapshot, destination file with existing parent; uses default limits |
| `Checkpoint.save(path,snapshot,limits)` | Same with explicit count/rank/name/value/file ceilings; forced temporary + required atomic replacement |
| `Checkpoint.load(path,expected)` | Opens/closes source file, uses default limits, requires exact expected schema and EOF |
| `Checkpoint.load(path,expected,limits)` | Same with explicit resource ceilings |
| `Checkpoint.writeTo(output,snapshot,limits)` | Borrows and flushes destination, never closes; writes one complete V1 block including checksum |
| `Checkpoint.readFrom(input,encodedBytes,expected,limits)` | Borrows source, reads exactly one known-size V1 block; caller retains enclosing framing and EOF checks |

`expected` means exact canonical names, roles, dtypes and static extents, not merely an allowed byte size. File load checks metadata before allocating payload arrays and publishes only after integrity/BOOL validation. Stream read does not require enclosing EOF and must receive the correct complete encoded block length. A stream write can leave partial bytes on failure; the caller must implement any container-level atomic publication.

`CheckpointLimits(maxEntries,maxRank,maxNameBytes,maxValueBytes,maxFileBytes)` requires nonnegative fields. Limits apply on save **and** load. Defaults: 10,000 entries, rank 64, 4096 name bytes, 256 MiB per value and 1 GiB per file. Per-value heap ceiling remains `Integer.MAX_VALUE-8`; sufficient aggregate heap is additionally required for staging and defensive snapshot copies. I/O uses bounded 64 KiB chunks, not a whole-file byte array.

<ApiExample file="DataPersistenceExamples.java" region="stateRoundTrip" />

### Explicit bounded stream embedding

<ApiExample file="DataPersistenceExamples.java" region="stateProjectionAndStreams" />

This preserves an INT64 value beyond double's exact integer range. The explicit byte count includes
the checksum; the receiving schema is declared independently of the encoded metadata. The empty
projection also demonstrates that projection is a declaration subset, not byte truncation.

## SYNMODEL versions and historical admission

The V24 block contains, in order:

1. Eight ASCII bytes `SYNMODEL`, int32 version `24`, then one flags byte (source `1`, inference `2`, training `4`, evaluation `8`, graph-defined training `16`).
2. If source is present, three 32-byte origin receipts for inference, training and evaluation. An absent optional phase has an all-zero receipt.
3. Seven int64 length-prefixed sections: authored computation, inference, training, evaluation, graph-defined training, descriptions and extra stored values. Length zero denotes absence.
4. An int64 run section extent (`-1` for absence), followed by that many opaque bytes when present.
5. One complete SYNSTATE V1 block, then an outer 32-byte SHA-256 covering all preceding bytes. File load checks exact EOF. For embedding, see the [artifact API](artifacts.md).

The V24 descriptions record (type ID `936`) contains, in order: authored structure, metadata, annotations, ports, declared dimensions and an optional presentation precision for captured tensor inference. That precision is separate from application metadata and does not change the stored graph.

`ModelMetadata` stores portable `properties` and `graphProperties` alongside a separate `applicationProperties` map for local settings. The same key may have a different value in each map. All three maps count towards the same metadata limits. Application settings survive native saves and do not change phase identities or run continuation. ONNX exports only the two portable maps. The historical V22 record (type ID `933`) instead contains standalone legacy structure as its second field, and no separate precision field. V24 cannot write standalone legacy structure. Phase encodings, origin receipts, nested SYNSTATE V1, and program ABI, profile and run identities are unchanged from V22.

**Reader admission:** `Artifacts.load`, `open` and `readFrom` admit V24 only. `ArtifactMigration.load`, `open` and `readFrom` explicitly admit V1–V22 only, without conversion. The archive owns any detached historical hierarchy separately from the executable `ModelProgram`. `ArtifactMigration.migrate` preserves the frozen phases and exact named values and requires a new destination. For every historical version, a legacy NN hierarchy becomes editable source only when verified against the saved inference. Conversion rejects unverifiable declarations. Programs without NN declarations remain captured; this includes default raw Java `Custom` placeholders and canonical captured projections. V22 and V24 file reads associate the run section with the file's directory; stream reads do not. Use `RunMigration.migrateModel` to convert a document with a continuation, including exact resume from V22.

Historical imports are deliberate frozen layouts, not “best effort” interpretation using today's record shapes:

| Version | Import behavior |
|---|---|
| V1 | Frozen layout with empty metrics and no evaluation graph |
| V2 | Metrics but no learning-rate metadata |
| V3 | Scheduled training, no parameter groups/accumulation |
| V4 | Frozen model layout without frontend structure metadata |
| V5 | Optional detached frontend structure and default inference port names |
| V6 | Adds explicit public inference port names |
| V21 | Monolithic program encoding supporting aliased publications |
| V22 | Sectioned encoding with optional run continuation and a separate legacy structure field |

V1–V3 use the historical explicit three-field SGD layout with zero dampening and no Nesterov. V1–V4 lack frontend structure. Loading does not invent missing construction callbacks or native executables. Program objects/collections/strings/depth/rank are bounded by `ArtifactLimits`, and embedded state by its nested `CheckpointLimits`.

Historical SYNAPRUN V1–V7 files are expressly converted by `RunMigration`. V22 and V24 store run continuation alongside (not around a duplicate of) the model and state. See the [run reference](runs.md).

## Atomic file publication

```mermaid
sequenceDiagram
  participant Caller
  participant Save
  participant FS as Filesystem
  Caller->>Save: target + snapshot/artifact/run + limits
  Save->>FS: create sibling temporary
  Save->>FS: bounded streaming encoding and digest(s)
  Save->>FS: flush; force file; close
  Save->>FS: ATOMIC_MOVE + REPLACE_EXISTING
  alt supported and successful
    FS-->>Caller: new complete target
  else failure
    Save->>FS: clean temporary, retain failure/suppressed cleanup
    Save-->>Caller: exception; no non-atomic fallback
  end
```

The destination parent must already exist. SYNMODEL publishers in the same directory coordinate through its hidden `.synaptik-model-write.lock`; do not delete the lock while any writer can use the directory. `Artifacts.replace` compares the complete document token under that lock. Saving never silently falls back to copying/truncating the target if atomic replacement is unavailable. Temporary cleanup is attempted on failure and cleanup failures are retained as suppressed exceptions. Forcing the file is **not** a promise of parent-directory power-loss durability. Filesystem permissions, free space and atomic-rename behavior remain environmental prerequisites.

No checksum authenticates an artifact's origin. Semantic admission and resource limits prevent incompatible/oversized formats from being accepted; they are not a guarantee that executing arbitrary admitted models is safe under an untrusted-origin threat model.

## Related topics

[Artifacts API](artifacts.md) · [Run API](runs.md) · [Persistence guide](../../guides/persistence.md) · [Backend/runtime](../../backends/index.md) · [Java API](../api/index.md) · [Glossary](../../appendix/glossary.md)
