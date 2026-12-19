<!-- docusaurus
title: Datasets, transforms and identities
sidebar_position: 2
-->

# Datasets, transforms and identities

Choose between a supplied list, a lazy indexed reader and an ordered file manifest. All produce a `Dataset<T>`: an indexed collection, possibly empty, of detached CPU samples such as strings, images, primitive arrays or application records.

The dataset has no retained-resource close lifecycle. A provider closes resources opened for an individual read before it returns. See the [data guide](../../guides/data.md) for how datasets feed batching and [host ownership](../../guides/tensors-and-state.md) for where sample values live.

## Factories and initialization

| Call | Parameters and ownership | Result / evaluation |
|---|---|---|
| `Datasets.memory(values)` | `List<? extends T>` in sample order; outer list copied, null samples rejected, element objects shared | `MemoryDataset<T>`; no declared identity |
| `Datasets.indexed(size,identity,reader)` | Nonnegative fixed count; nonblank data/code/config ID; `SampleReader<T>` callback | Lazy `Dataset<T>`; identity hashes count and supplied declaration |
| `Datasets.files(paths,decoderId,decoder)` | Ordered file list copied; nonblank decoder-code/config ID; borrowed-stream `FileDecoder<T>` | Lazy `Dataset<T>`; construction streams the content manifest without decoding |
| `Datasets.texts(paths)` | Ordered UTF-8 text paths; built-in strict decoder/default-limit ID | Lazy `Dataset<String>` of exact untrimmed strings |
| `Datasets.images(paths)` | Ordered encoded image paths; built-in frame-zero ImageIO/default-limit ID | Lazy `Dataset<ImageData>` of ARGB8/sRGB images |

- **Construction:** `files`, `texts` and `images` expose only `Dataset` and can throw `IOException` while building the manifest, before any sample is decoded. `memory` still returns `MemoryDataset<T>`, whose `get(index)` does not declare `IOException`.
- **Ordering:** the caller defines the manifest and labels. No factory searches directories recursively, downloads data, sorts files or creates labels.

<ApiExample file="DataPersistenceExamples.java" region="deterministicTransforms" />

## Interface call families

- `size()` returns the immutable provider index-domain size; zero is permitted.
- `get(index)` reads one zero-based position; positions outside `[0,size)` reject. Built-in context-aware views use `SampleContext(0,0,index)` for this convenience call.
- `get(index,context)` supplies explicit coordinates. The interface default ignores context and delegates to `get(index)`, so custom providers must override it if augmentation needs coordinates.
- `identity()` returns `Optional<String>`. Empty means the provider has not declared a stable identity. Provider, transform and decoder IDs must be nonblank, well-formed Unicode strings. Dataset factories, views and lazy batch sources reject unpaired UTF-16 surrogates before hashing. Valid IDs are hashed using their exact UTF-8 encoding.
- `map(transformId,transform)` returns a same-sized lazy view. The ID must be nonblank; the callback receives parent sample and the context for its own stage. Parent identity plus transform ID form the view identity when the parent is addressed; otherwise identity remains empty.
- `select(indices)` copies and validates ordered parent indices, including duplicates. Returned size equals array length. Parent identity plus exact selected indices form its identity. It is a view, not materialization/caching.

**For custom callbacks:** `SampleReader<T>.read(index,context)` owns determinism, thread compatibility, stable index meaning and any opened resources. `SampleTransform<T,R>.apply(sample,context)` has the same obligations and must not retain borrowed resources. Callback state is not inspected or serialized.

`FileDecoder<T>.decode(input)` borrows a forward-only stream and must return a fully materialized sample.

## File manifest and same-stream verification

- **What identifies the files:** byte lengths and SHA-256 digests in supplied order, plus the decoder identity. Paths are not part of the digest: a relocated identical manifest remains compatible.
- **What a read checks:** the dataset opens the selected file once, lets the decoder borrow the stream, and verifies the entire stream before publishing the sample. Skipped and unread bytes are verified too. Growth beyond the manifest length rejects; closing the borrowed decoder stream does not take ownership from the dataset.
- **What this does not prove:** the manifest detects changes since construction. It neither authenticates the files nor proves deterministic decoding. Include charset, decode limits, normalization and version in a custom decoder ID when they affect decoding.

```mermaid
sequenceDiagram
  participant App
  participant Factory as Datasets
  participant Dataset
  participant Decoder
  participant File
  App->>Factory: files(paths, decoderId, decoder)
  Factory->>File: stream once for ordered length/digest manifest
  Factory-->>App: file-backed Dataset
  App->>Dataset: get(i)
  Dataset->>File: open selected source once
  Dataset->>Decoder: borrow verified stream
  Decoder-->>Dataset: materialized CPU sample
  Dataset->>File: drain unread bytes and verify digest/length
  Dataset-->>App: sample only after successful verification
```

## Deterministic contexts and selection order

**Use `SampleContext` for repeatable augmentation.** `new SampleContext(seed,epoch,index)` accepts any signed-long seed and nonnegative epoch and index, exposed unchanged by its accessors. `random(stream)` accepts any signed-long stream ID and returns a fresh `SplittableRandom`. Repeating the same coordinates and stream ID restarts that stream; it does not advance a hidden global RNG.

The frozen `samplecontext.v1` policy derives the generator seed as follows. Let $M$ denote the SplitMix64 finalizer and $g=\mathtt{0x9e3779b97f4a7c15}$. With signed-long wraparound and bitwise XOR $\oplus$:

$$M\left(M\left(M\left(M(s+g)\oplus e\right)\oplus i\right)\oplus u\right).$$

Here $s$ is run seed, $e$ epoch, $i$ stage-local index and $u$ stream ID. This policy makes augmentation independent of read ordering and worker scheduling, provided the callback itself is pure with respect to these coordinates.

**Selection changes the index, not the seed or epoch.** For `parent.map(A).select([2,0]).map(B)`, reading view index 0 passes index 2 to A and index 0 to B. Duplicate selections can repeat A's augmentation while B may differ at each view position. Moving a transform across `select` can therefore change the data and its identity.

## Related topics

[Reader reference](readers.md) · [Sampling](sampling.md) · [Sequence batching](sequences.md) · [Run identity and resume](../persistence/runs.md) · [Execution](../../guides/execution.md) · [Generated Javadocs](../api/index.md) · [Glossary](../../appendix/glossary.md)
