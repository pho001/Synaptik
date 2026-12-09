<!-- docusaurus
title: Tokenization, padding and length buckets
sidebar_position: 4
-->

# Tokenization, padding and length buckets

Use `LongSequenceBatcher` for already encoded IDs or `TextSequenceBatcher` to tokenize text and collate it. Both return CPU arrays with explicit layout and validity metadata; neither infers an attention mask convention, executes an RNN or allocates native storage. Use [length buckets](#metadata-only-length-buckets) to group samples by fixed width before batching. See the [reader reference](readers.md), [shape notation](../../appendix/notation.md), and [NN sequence consumers](../nn/index.md).

## Exact frozen whitespace tokenization

`WhitespaceTokenizer.of(ordinaryTokens)` copies a list of distinct nonempty strings without `Character.isWhitespace` code points. IDs are assigned in list order from 2. PAD=0 and UNK=1 are reserved numeric IDs, not ordinary vocabulary entries that you must add yourself.

| Call | Arguments | Result |
|---|---|---|
| `of(List<String>)` | Exact ordered ordinary vocabulary; duplicate/null/empty/whitespace-containing entries reject | Immutable tokenizer |
| `vocabularySize()` | None | Ordinary count + 2, including reserved IDs |
| `paddingId()`, `unknownId()` | None | 0 and 1 respectively |
| `ordinaryTokens()` | None | Immutable ordinary-token list in ID order, excluding reserved IDs |
| `encode(text)` | Nonnull string, with exact case/Unicode spelling | Fresh caller-owned `long[]`; unknown runs become 1 |

Splitting recognizes only `Character.isWhitespace(int)` code points; punctuation is retained, nonbreaking spaces are ordinary characters, and no lowercasing, Unicode normalization, surrogate repair or vocabulary fitting happens. Empty/all-whitespace input returns an empty encoding. Persist vocabulary order and preprocessing policy separately; the tokenizer has no save/load or decode API.

<ApiExample file="DataPersistenceExamples.java" region="tokenPadding" />

## LongSequenceBatcher builder

`LongSequenceBatcher.builder()` creates a reusable mutable builder; built configurations are independent immutable objects. All fluent methods return that same builder and last setting wins.

| Method | Meaning / constraints | Required? |
|---|---|---|
| `paddingValue(long)` | Any exact signed-long value used only in padded positions | Yes |
| `paddingSide(PaddingSide)` | `RIGHT`: valid prefix, padding suffix; `LEFT`: padding prefix, valid suffix | Yes |
| `axisOrder(SequenceAxisOrder)` | `BATCH_MAJOR`: dense `[B,T]`; `TIME_MAJOR`: dense `[T,B]` | Yes |
| `length(int)` | Fixed nonnegative time width, including zero | No; default is maximum input length per batch |
| `truncate(TruncationSide)` | `RIGHT` removes suffix/keeps prefix; `LEFT` removes prefix/keeps suffix | Optional; requires fixed `length` before build |
| `build()` | Validates all required choices and truncation/width relationship | Returns immutable batcher |

`batch(List<long[]>)` requires nonnull list/rows and no concurrent mutation during collation. It reads source arrays without retaining them and returns immutable owned output. With fixed width, an overlong row rejects unless truncation was selected explicitly. Batch size × selected width must fit a Java array. Empty rows are valid; empty batch maximum width is zero unless fixed width was set. There is no implicit clipping or vocabulary-range validation.

## TextSequenceBatcher builder

`TextSequenceBatcher.builder(tokenizer)` freezes the supplied nonnull immutable tokenizer and supplies `paddingValue(tokenizer.paddingId())`. It offers `paddingSide`, `axisOrder`, `length`, `truncate`, `build` with the same meanings and requirements as the long batcher; side/order are still mandatory. `batch(List<String>)` encodes each nonnull text once, then delegates once to long-sequence collation. The result is the same `PaddedSequenceBatch` type, not a second text-specific tensor wrapper.

<ApiExample file="DataPersistenceExamples.java" region="textSequenceBatching" />


Imports are from `io.github.pho001.synaptik.data.text`, `...data.sequence` and `java.util.List`. These are CPU arrays compatible with an eventual INT64 host value; no runtime upload is implicit.

## PaddedSequenceBatch results

`batchSize()` is original row count; `maxLength()` selected width; `paddingSide()` and `axisOrder()` report exact configuration. `tokens()` returns a defensive `long[]` in selected flattened layout. `lengths()` returns defensive retained (post-truncation) lengths in batch order. `validCount()` sums retained lengths. `validMask()` allocates a boolean array in the token layout and marks retained positions.

For sample $b$, retained length $\ell_b$, width $T$ and time $t$, RIGHT padding uses validity $0\le t<\ell_b$; LEFT uses $T-\ell_b\le t<T$. Batch-major offset is $bT+t$; time-major is $tB+b$, where $B$ is batch size. The total valid positions are $\sum_{b=0}^{B-1}\ell_b$. Every symbol refers to a position/count, never the token's numerical value. Thus an input token equal to PAD is still valid. LEFT padding requires a mask-aware consumer and cannot be substituted for prefix-length RNN semantics.

```mermaid
flowchart LR
  A[Input arrays / encoded strings] --> T{Fixed width exceeded?}
  T -->|No| P[Apply explicit left/right padding]
  T -->|Yes, no truncation| E[Reject]
  T -->|Yes, truncation selected| C[Keep chosen prefix or suffix]
  C --> P
  P --> L[Flatten in selected axis order]
  L --> R[Tokens + retained lengths + positional mask]
```

## Metadata-only length buckets

`LengthBuckets.partition(sampleLengths, maximumLengths...)` takes one nonnegative length per original sample and at least one nonnegative strictly increasing maximum width. Every length must fit the largest boundary. Input arrays are not retained and must not be mutated during planning. It returns an immutable list of only nonempty `LengthBucket` plans in boundary order; each sample goes to the smallest fitting width, preserving original sample order inside that bucket.

`LengthBucket.length()` is the fixed width, `size()` the sample count, and `indices()` a defensive copy of original positions. Example: lengths `[3,1,5,2]`, boundaries `[2,4,8]` produce width 2→indices `[1,3]`, width 4→`[0]`, width 8→`[2]`. Planning neither reads samples nor silently drops/truncates them.

Use `dataset.select(bucket.indices())` and a batcher fixed to `bucket.length()`. Include width/padding/truncation in transform identity. Each width requires a compatible compiled signature. The execution layer can coordinate a declared bucketed signature family; separate manually switched sessions require full compatible training-state handoff to preserve optimizer/scaler/RNG clocks. See [training execution](../../guides/training.md) and [resume constraints](../persistence/runs.md).

<ApiExample file="DataPersistenceExamples.java" region="lengthBucketPlans" />

## Related topics

[Data guide](../../guides/data.md) · [Sampling](sampling.md) · [NN reference](../nn/index.md) · [Persistence](../persistence/index.md) · [Java API](../api/index.md) · [Glossary](../../appendix/glossary.md)
