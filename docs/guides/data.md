<!-- docusaurus
title: Data, preprocessing and batches
sidebar_position: 5
-->

# Data, preprocessing and batches

Start with ordinary CPU samples and end with typed host batches ready for [execution](execution.md). The `data` module uses only the JDK, so you can test decoding and preprocessing without a compiler, accelerator or model.

1. [Create or decode samples](#start-with-generated-data) and give the dataset a stable index.
2. [Fix preprocessing](#freeze-tokenization-before-training): choose the vocabulary, transforms, widths and layout before compiling.
3. [Choose order and tail handling](#order-and-acknowledged-cursors), then [collate typed batches](#from-samples-to-execution-batches).
4. [Preserve source identity and acknowledged progress](#determinism-prefetch-and-resume) if the run must resume.

Keep a [batch](../appendix/glossary.md#batch), an [epoch](../appendix/glossary.md#epoch) and an optimizer [step](../appendix/glossary.md#step) distinct. See [tensor and state ownership](tensors-and-state.md) and the [frontend reference](../reference/frontend/index.md) for descriptor rules.

```mermaid
flowchart TB
  F[Encoded files or indexed provider] --> R[Bounded CPU decoder]
  R --> D[Dataset: stable index and identity]
  D --> M[Identified map/select stages]
  M --> C[Sample collation into HostValue slots]
  S[Seed + epoch + batch cursor] --> C
  C --> P[Optional CPU prefetch queue]
  P --> H[Fixed typed host batch]
  H --> U[Execution upload]
  U --> T[TrainingSession]
  T --> A[Commit then source acknowledgment]
  A --> S
```

## Start with generated data

**CPU excerpt.** Generate `[10, 11, 12]`, double each sample and select positions `2` and `0` in that order. Reading the selected view yields `[24, 20]` without a download or tensor allocation.

<ApiExample file="DataPersistenceExamples.java" region="deterministicTransforms" />

1. **Declare the samples.** `Datasets.indexed(size, identity, reader)` records an immutable index domain and an identity covering data, code and configuration. It calls your reader lazily with the index and `SampleContext`; return materialized data and close anything the callback opens. `Datasets.memory(values)` copies only the outer list. Mutable element arrays remain shared and there is no declared content identity. Use it with eager batching, or provide an explicitly addressed provider for lazy resume.
2. **Transform on access.** `map(transformId, transform)` runs at `get`. Change the nonblank ID when code, normalization, vocabulary, constants or configuration change. The ID asserts compatibility; it cannot prove the callback is pure.
3. **Choose membership and order.** `select(indices)` copies the ordered indices, accepts duplicates and derives identity from the parent and exact selection. Empty views are valid here, but fixed batch sources need at least one full batch.

## Decode text, images and embeddings deliberately

**CPU excerpt.** Generate temporary text, PNG and vector files. Check that the readers return lines `["red", "blue"]`, RGB channels `[18, 52, 86]`, and the selected embedding `[3, 4]` while marking the absent word missing.

<ApiExample file="DataPersistenceExamples.java" region="tinyReaders" />

`TextReaders.read` preserves the content produced by its strict decoder, without an additional trimming or normalization pass. Default UTF-8 decoding preserves an encoded BOM as U+FEFF; explicit charsets retain their own decoder semantics—for example, `UTF_16` consumes an initial BOM as byte-order metadata, so that BOM does not count toward decoded characters. UTF-8/default-limit overloads and explicit `(Path|InputStream, Charset, TextReadLimits)` overloads are available. `lines` applies the same whole-content limits **before** splitting CR, LF and CRLF; a final terminator does not manufacture an extra trailing empty line. Malformed/unmappable encoding fails with `IOException`, rather than silent replacement.

Path overloads open and close their streams. InputStream overloads borrow and never close the caller's stream, including on failure. `TextReadLimits(maxBytes,maxChars)` bounds encoded bytes and decoded UTF-16 code units, not Unicode code points. Defaults are 64 MiB and 16 Mi code units.

`ImageReaders.read(Path|InputStream[, ImageReadLimits])` content-detects a JDK ImageIO reader and reads frame zero. It bounds all encoded bytes, including trailers, before decoding; validates dimensions before pixel allocation; and returns nonpremultiplied ARGB8 in sRGB, row-major. Defaults are 64 MiB encoded bytes and 16 million pixels. This is not a sandbox against codec/plugin resource behavior. No resize, orientation correction or numerical normalization is implied. `argb(x,y)` preserves alpha, `argbPixels()` returns a defensive packed copy, and `rgb()` returns HWC components in `[0,255]`, discarding alpha **without compositing**.

`GloveReader.read(path, requestedTokens)` streams strict UTF-8, retaining only requested rows in requested order, including duplicates. All source rows need the same positive width; only retained numeric fields are parsed and must be finite. Missing rows are represented by `contains(row)==false`, not silently treated as zero vectors. `copyRowTo(row,destination,offset)` copies one present row into caller storage. The tiny generated example is sufficient to understand the API; a real pretrained embedding download must separately pin its source and checksum.

See [reader overloads and ownership](../reference/data/readers.md) for complete call families.

## Freeze tokenization before training

`WhitespaceTokenizer.of(ordinaryTokens)` assigns PAD=0, UNK=1, then IDs 2 onward in supplied order. Vocabulary entries must be distinct, nonempty and contain no `Character.isWhitespace` code points. Encoding is case-sensitive and does not normalize Unicode, repair surrogates or split punctuation. Nonbreaking spaces are ordinary characters under this definition. There is no vocabulary fitting, decoding or automatic persistence. Keep the ordinary token list and preprocessing policy as application assets and include their semantics in dataset identity.

**CPU excerpt.** Freeze `red` and `blue`, then encode `"red green"` as `[2, 1]`. Choose length `3`, right padding and batch-major layout to collate it with `"blue"` as `[[2, 1, 0], [3, 0, 0]]`; the mask marks three positions valid.

<ApiExample file="DataPersistenceExamples.java" region="tokenPadding" />

For a batch of strings, encode in input order with `texts.stream().map(tokenizer::encode).toList()` and pass the resulting rows to `LongSequenceBatcher.batch`. Set `.paddingValue(tokenizer.paddingId())`, the padding side and the axis order on the builder. Without `.length(L)`, width is the largest sequence in this batch, possibly zero; that does not guarantee that a compiled fixed-signature program accepts every batch. `.length(L)` fixes a nonnegative width. Overlong rows reject unless `.truncate(LEFT|RIGHT)` explicitly chooses which side to remove. LEFT truncation keeps the suffix; RIGHT keeps the prefix.

For batch size $B$ and selected width $T$, the flattened batch-major index is $bT+t$ and the time-major index is $tB+b$. Here $b\in[0,B)$ is a sample position and $t\in[0,T)$ a time position. `tokens()` and `validMask()` use that same selected layout; `lengths()` always follows batch order. The validity mask is determined by retained positions, **never** by comparing tokens with PAD. A legitimate zero token remains valid. LEFT padding creates valid suffixes and is not compatible with an RNN interface that assumes every valid sequence is a prefix; use masks or RIGHT padding as required by the [NN layer](../reference/nn/index.md).

`LengthBuckets.partition(sampleLengths, maximumLengths...)` is metadata planning: each nonnegative length goes to the smallest fitting nonnegative, strictly increasing boundary; only nonempty buckets are returned, preserving original order inside each. It neither reads samples nor truncates/drops them. `dataset.select(bucket.indices())` creates the corresponding view. Distinct widths mean distinct input signatures, not arbitrary dynamic shapes. The execution layer's bucketed source/session route coordinates a signature family and one logical current training state; manually switching independent programs instead requires complete compatible state, not just weights.

## Order and acknowledged cursors

**CPU excerpt.** Use the sampler to distinguish reading the current order from advancing the cursor, and snapshot the position for restoration.

<ApiExample file="DataPersistenceExamples.java" region="samplerCursor" />

`BatchSampler(sampleCount,batchSize,lastBatch,seed,shuffled)` requires positive counts and at least one full batch. `REQUIRE_FULL` rejects a remainder; `DROP` explicitly discards the tail **after** all samples have been ordered or shuffled. Neither policy pads examples or changes the compiled batch axis.

If there are $N$ samples and batch size $B$, then full batches per epoch are $\lfloor N/B\rfloor$ and examples used are $B\lfloor N/B\rfloor$. `sampleIndex(offset)` reads the current batch, while `sampleIndex(batchPosition,offset)` looks up another batch in the same epoch without advancing. `advance()` only changes the sampler position; `nextEpoch()` is legal only at EOF. `snapshot()` captures seed, shuffled flag, epoch and next-batch position, with `batchesPerEpoch()` denoting EOF. `restore(state)` replaces all four mutable coordinates, including opener seed/order defaults. A bare sampler state contains no dataset identity: the caller must match the fixed plan.

## From samples to execution batches

Pack each sample as `List<HostValue>` in model input order, with the target last for simple supervised training. Give each slot a consistent concrete dtype and per-sample shape, **before** the source adds the leading batch axis.

| Source | At build time | Identity for resume |
|---|---|---|
| `BatchSources.from(dataset)` | Reads and captures every sample, checks slot descriptors and prepends a fixed batch dimension; does not retain the dataset | Hashes raw sample content and the batch plan |
| `BatchSources.lazy(dataset)` | Captures metadata only; does not read samples or start a worker | Requires a declared dataset identity and explicit per-sample `.sampleDescriptors(...)`, `.batchSize(...)` and `.lastBatch(...)` |

For lazy batching, select `.ordered()` or `.shuffle(seed)`; use `.seed(seed)` to control augmentation without enabling shuffle. `.prefetch(ahead)` counts future batches in addition to the current batch, and zero runs on the owner thread.

**CPU excerpt.** The same generated values and acknowledged position restore across different prefetch depths.

<ApiExample file="DataPersistenceExamples.java" region="lazySource" />

To execute these host batches, see [execution](execution.md) and [training](training.md).

A source `peek()` loads the current batch non-consumingly. Repeated peek does not acknowledge another step. `advance()` acknowledges an already successful peek; it performs no I/O or scheduling. The runner acknowledges only after a coherent accepted session transition. Readback can fail after a device-state commit, so manual loops must honor the execution layer's unsafe-acknowledgment/export constraints rather than pretending a failed host call always means no update.

## Determinism, prefetch and resume

A deterministic augmentation is a function of data, code/configuration and `(seed, epoch, stageIndex, stream)`, not queue order. `SampleContext.random(stream)` returns a **fresh** deterministic generator every call. Choose separate stream IDs for independent augmentations; retain a returned generator locally if multiple draws should advance it. Captured mutable RNG state is neither inspected nor saved.

Selection changes index coordinates at its boundary: maps below `select` see the parent index; maps above it see the selected-view index. Moving a map across selection can therefore change augmentation values and identity. These are intentional stage-local semantics.

Lazy prefetch is bounded CPU-only work: at most `ahead+1` batches, one worker, no crossing an epoch, no native runtime/session objects. A snapshot records the **acknowledged** cursor, never the most advanced queued read. Valid restore, epoch change and close discard/join stale work; invalid restore must not mutate the live source. Prefetch depth can change on resume because it is execution policy, not content identity. The source payload records provider-specific ordering/context state; it does not serialize queued batches or callbacks.

`Datasets.files`, `Datasets.texts` and `Datasets.images` return the `Dataset` interface. Their identity includes ordered byte lengths, SHA-256 hashes and decoder ID, but excludes paths. Construction streams files once; each `get` decodes and verifies one actual stream, including unread trailers and skipped bytes. Relocation with identical ordered content is compatible; changing bytes, order or decoder policy is not. `indexed`/`map` identities depend on honest caller declarations. Reconstruct equivalent application providers and preprocessing before resuming a [full run checkpoint](persistence.md#choose-the-correct-persistence-boundary).

## Related topics

- [Data API reference](../reference/data/index.md): complete readers, sequence and sampling families.
- [Persistence](persistence.md): values, programs and coherent run state.
- [Tensor and state ownership](tensors-and-state.md): host versus symbolic/device representations.
- [Execution](execution.md), [training](training.md), [NN reference](../reference/nn/index.md).
- [Generated Java API](../reference/api/index.md) and [glossary](../appendix/glossary.md).
