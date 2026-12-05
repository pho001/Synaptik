<!-- docusaurus
title: Datasets, transforms and identities
sidebar_position: 2
-->

# Datasets, transforms and identities

A `Dataset<T>` is an indexed collection, possibly empty. `T` is an ordinary detached CPU type: a string, image value, primitive array or application record. The dataset interface has no retained-resource close lifecycle; a provider must close resources opened for an individual read before returning. Prerequisites: [data guide](../../guides/data.md) and [host ownership](../../guides/tensors-and-state.md).

## Factories and initialization

| Call | Parameters and ownership | Result / evaluation |
|---|---|---|
| `Datasets.memory(values)` | `List<? extends T>` in sample order; outer list copied, null samples rejected, element objects shared | `MemoryDataset<T>`; no declared identity |
| `Datasets.indexed(size,identity,reader)` | Nonnegative fixed count; nonblank data/code/config ID; `SampleReader<T>` callback | Lazy `Dataset<T>`; identity hashes count and supplied declaration |
| `Datasets.files(paths,decoderId,decoder)` | Ordered file list copied; nonblank decoder-code/config ID; borrowed-stream `FileDecoder<T>` | `FileDataset<T>`; construction streams content manifest, does not decode |
| `Datasets.texts(paths)` | Ordered UTF-8 text paths; built-in strict decoder/default-limit ID | Lazy file dataset of exact untrimmed strings |
| `Datasets.images(paths)` | Ordered encoded image paths; built-in frame-zero ImageIO/default-limit ID | Lazy file dataset of ARGB8/sRGB `ImageData` |

`FileDataset`/`MemoryDataset` constructors are package-private: use the factories. `files`, `texts` and `images` can fail with `IOException` while constructing the manifest, even though decoding is lazy. No factory recursively searches directories, downloads data, sorts your manifest or creates labels. Define that ordering explicitly in the caller.

<ApiExample file="DataPersistenceExamples.java" region="deterministicTransforms" />

## Interface call families

- `size()` returns the immutable provider index-domain size; zero is permitted.
- `get(index)` reads one zero-based position; positions outside `[0,size)` reject. Built-in context-aware views use `SampleContext(0,0,index)` for this convenience call.
- `get(index,context)` supplies explicit coordinates. The interface default ignores context and delegates to `get(index)`, so custom providers must override it if augmentation needs coordinates.
- `identity()` returns `Optional<String>`. Empty means no stable compatible content/config identity has been promised, not “hash of an empty dataset.” Lazy execution batching requires a nonblank identity.
- `map(transformId,transform)` returns a same-sized lazy view. The ID must be nonblank; the callback receives parent sample and the context for its own stage. Parent identity plus transform ID form the view identity when the parent is addressed; otherwise identity remains empty.
- `select(indices)` copies and validates ordered parent indices, including duplicates. Returned size equals array length. Parent identity plus exact selected indices form its identity. It is a view, not materialization/caching.

A custom `SampleReader<T>.read(index,context)` owns determinism, thread compatibility, immutable index meaning and any opened resources. `SampleTransform<T,R>.apply(sample,context)` has the same obligations and must not retain borrowed resources. `FileDecoder<T>.decode(input)` borrows a forward-only stream; its returned object must already be fully materialized. Arbitrary callback state is not inspected or serialized.

## File manifest and same-stream verification

Construction records each file's byte length and SHA-256 in supplied order and hashes those records with decoder identity. Paths are excluded: a relocated identical manifest remains compatible. `get(index)` reopens that selected file, passes one verified stream to the decoder, drains remaining bytes and compares length/digest before returning. `skip` is hashed as well; an early-stopping decoder cannot bypass trailer verification. Growth beyond manifest length rejects. Decoder closure does not steal the dataset's stream ownership.

The manifest detects changes between construction and access; it is neither an authentication signature nor a proof that a decoder returns the same answer for the same bytes. Include charset, decode limits, normalization parameters and decoder version in a custom decoder ID.

```mermaid
sequenceDiagram
  participant App
  participant Dataset as FileDataset
  participant Decoder
  participant File
  App->>Dataset: files(paths, decoderId, decoder)
  Dataset->>File: stream once for ordered length/digest manifest
  App->>Dataset: get(i)
  Dataset->>File: open selected source once
  Dataset->>Decoder: borrow verified stream
  Decoder-->>Dataset: materialized CPU sample
  Dataset->>File: drain unread bytes and verify digest/length
  Dataset-->>App: sample only after successful verification
```

## Deterministic contexts and selection order

`new SampleContext(seed,epoch,index)` accepts any signed-long seed and nonnegative epoch/index. Accessors return exactly those immutable coordinates. `random(stream)` accepts any signed-long stream identifier and returns a fresh `SplittableRandom` seeded by the frozen `samplecontext.v1` SplitMix64 mixing policy. Repeated calls for the same tuple restart the stream; they do not advance a hidden global RNG.

Let $M$ denote the SplitMix64 finalizer and $g=\mathtt{0x9e3779b97f4a7c15}$. With signed-long wraparound and bitwise XOR $\oplus$, the derived generator seed is

$$M\left(M\left(M\left(M(s+g)\oplus e\right)\oplus i\right)\oplus u\right).$$

Here $s$ is run seed, $e$ epoch, $i$ stage-local index and $u$ stream ID. This policy makes augmentation independent of read ordering and worker scheduling, provided the callback itself is pure with respect to these coordinates.

Selection rewrites only the context index for its parent, preserving seed/epoch. For `parent.map(A).select([2,0]).map(B)`, callback A sees parent index 2 when view index 0 is read; B sees view index 0. A duplicate selection can therefore repeat A's augmentation while B may differ at different selected positions. Moving maps across selection is a semantic/configuration change, not an optimization that is always safe.

## Related topics

[Reader reference](readers.md) · [Sampling](sampling.md) · [Sequence batching](sequences.md) · [Run identity and resume](../persistence/runs.md) · [Execution](../../guides/execution.md) · [Generated Javadocs](../api/index.md) · [Glossary](../../appendix/glossary.md)
