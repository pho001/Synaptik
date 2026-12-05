<!-- docusaurus
title: Data API
sidebar_position: 1
-->

# Data API

The public `io.github.pho001.synaptik.data` packages operate on fully materialized CPU/JDK values. They do not depend on Tensor storage or a native runtime. Read the [data guide](../../guides/data.md) first for an end-to-end pipeline, then choose a family below. Source declarations are authoritative; [generated Javadocs](../api/index.md) provide individual signatures.

```mermaid
flowchart LR
  R[Readers and decoders] --> D[Dataset T]
  D --> V[map / select views]
  V --> S[Sample-level ordering]
  S --> Q[Sequence or typed collation]
  Q --> E[Execution BatchSource]
```

| Family | Public types | Detailed reference |
|---|---|---|
| Samples and views | `Dataset`, `Datasets`, `MemoryDataset`, `FileDataset`, `SampleReader`, `FileDecoder`, `SampleTransform`, `SampleContext` | [Datasets and identities](datasets.md) |
| Text/image/embedding decoding | `TextReaders`, `TextReadLimits`, `ImageReaders`, `ImageReadLimits`, `ImageData`, `GloveReader`, `EmbeddingVectors` | [Readers](readers.md) |
| Text and sequence collation | `WhitespaceTokenizer`, `TextSequenceBatcher`, `LongSequenceBatcher`, `PaddedSequenceBatch`, padding/layout/truncation enums, `LengthBuckets`, `LengthBucket` | [Sequences](sequences.md) |
| Fixed batching and deterministic ordering | `BatchSampler`, nested `State`, `LastBatch`, `Shuffles` | [Sampling](sampling.md) |

The execution adapter is a separate layer: `BatchSources.from` is eager, `BatchSources.lazy` defers decoding, and `BatchSources.bucketed` composes compatible signature variants into a global epoch. Those APIs use [HostValue](../../guides/tensors-and-state.md), not a second numerical array type. Source cursor and prefetch ownership are explained in the [guide](../../guides/data.md#from-samples-to-execution-batches) and [run persistence reference](../persistence/runs.md).

## Related topics

[Data guide](../../guides/data.md) · [Persistence](../persistence/index.md) · [Execution](../../guides/execution.md) · [Training](../../guides/training.md) · [NN](../nn/index.md) · [Glossary](../../appendix/glossary.md)
