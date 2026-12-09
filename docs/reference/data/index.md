<!-- docusaurus
title: Data API
sidebar_position: 1
-->

# Data API

Use the public `io.github.pho001.synaptik.data` packages to decode samples, transform indexed datasets, collate sequences or pick sample order. These APIs work with materialized CPU/JDK values, without Tensor storage or a native runtime. See the [data guide](../../guides/data.md) for an end-to-end pipeline and [generated Javadocs](../api/index.md) for exact signatures.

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

When samples are ready for a run, [choose an execution source](../execution/sources.md): `BatchSources.from` captures rows up front, `BatchSources.lazy` defers decoding, and `BatchSources.bucketed` coordinates compatible signatures in one global epoch. All use [HostValue](../../guides/tensors-and-state.md). See the [guide](../../guides/data.md#from-samples-to-execution-batches) and [run persistence reference](../persistence/runs.md) for cursor and prefetch ownership.

## Related topics

[Data guide](../../guides/data.md) · [Persistence](../persistence/index.md) · [Execution](../../guides/execution.md) · [Training](../../guides/training.md) · [NN](../nn/index.md) · [Glossary](../../appendix/glossary.md)
