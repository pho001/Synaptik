<!-- docusaurus
title: Sampling and epoch cursors
sidebar_position: 5
-->

# Sampling and epoch cursors

Use `BatchSampler` to order sample indices into fixed-size batches and track the next batch position. It does not decode data or upload values. Use an [execution source](../execution/sources.md) if you also need typed batches and acknowledged progress. See [dataset index domains](datasets.md), [batch/epoch terminology](../../appendix/glossary.md#batch), and [training execution](../../guides/training.md).

<ApiExample file="DataPersistenceExamples.java" region="samplerCursor" />

## Constructor and policy

`new BatchSampler(sampleCount,batchSize,lastBatch,seed,shuffled)` has five explicit controls:

- `sampleCount`: positive immutable dataset domain size. This sampler requires at least one full batch.
- `batchSize`: positive fixed examples per batch; no short final batch is emitted.
- `lastBatch`: nonnull `LastBatch.REQUIRE_FULL` rejects a nondivisible count; `DROP` discards a remainder after ordering **all** samples for the epoch.
- `seed`: signed-long seed, any bit pattern; affects shuffled ordering and is stored in snapshots.
- `shuffled`: false uses increasing sample order with no permutation allocation; true allocates one complete epoch permutation.

For sample count $N$ and batch size $B$, `batchesPerEpoch()` is $K=\lfloor N/B\rfloor$, and `examplesPerEpoch()` is $KB$. In REQUIRE_FULL mode $N=KB$ is required. In DROP mode the tail of the epoch permutation, not necessarily the highest original indices, is omitted. `sampleCount()`, `batchSize()` and `lastBatch()` report immutable plan settings.

## Lookup, advance, epoch and restore

| Call | Parameters | Result / mutation |
|---|---|---|
| `epoch()` | None | Nonnegative current epoch |
| `position()` | None | Next/current batch position in `[0,K]`; `K` is EOF |
| `sampleIndex(offset)` | Offset in `[0,B)` | Sample index for current batch; EOF rejects |
| `sampleIndex(batchPosition,offset)` | Position in `[0,K)`, offset in `[0,B)` | Read-only lookup within current epoch; cursor unchanged |
| `advance()` | None | Consumes current batch position only; no I/O/allocation; EOF rejects |
| `nextEpoch()` | None | Requires EOF, increments epoch, installs new ordering and resets position to zero |
| `snapshot()` | None | New immutable `State(seed,shuffled,epoch,position)` |
| `restore(state)` | Nonnull nested state; nonnegative epoch and position in `[0,K]` | Replaces seed/order/epoch/position, overriding opener defaults |

`BatchSampler.State` is an immutable record with four accessors matching its fields. Its constructor itself does not bind or validate against any fixed plan; `restore` validates it for the receiving sampler. The state contains neither sample count/batch policy nor dataset identity. Never restore it into a different fixed plan merely because position happens to be in range. Execution sources wrap it with compatible plan/content identity.

Permutation allocation is completed before nextEpoch/restore mutates the live cursor; invalid input, epoch overflow or allocation failure does not partially replace that state. The mutable sampler is not thread-safe. Capture immutable index/context plans on the owner thread before sending work to a prefetch worker.

```mermaid
stateDiagram-v2
  [*] --> Current: construct / restore non-EOF
  Current --> Current: lookup (no change)
  Current --> Current: advance before final batch
  Current --> EOF: advance final batch
  EOF --> Current: nextEpoch
  Current --> Current: restore valid state
  EOF --> EOF: restore EOF state
```

The bare sampler permits `advance` without reading. Execution `BatchSource` adds a stronger protocol: successful non-consuming `peek` must precede acknowledgment. Only acknowledged progress is exported, not speculative queued reads. Read [prefetch and determinism](../../guides/data.md#determinism-prefetch-and-resume) before implementing a manual training loop.

## Frozen shuffle family

`Shuffles.permutation(count,seed,epoch)` returns a fresh caller-owned permutation of `0..count-1`. `count` is nonnegative and must fit the normal JVM array ceiling; zero is allowed here even though a BatchSampler needs a full batch. `epoch` is nonnegative; seed is unrestricted. The frozen v1 SplitMix64/Fisher–Yates algorithm and intentional wrapping arithmetic match fixed-batch source trajectories. Same triple gives the same permutation independently of thread scheduling; changing epoch changes the input to the deterministic algorithm, not a guarantee that small permutations must differ.

<ApiExample file="DataPersistenceExamples.java" region="shuffleAndMemory" />

The fragment checks both repeatability and complete index coverage; it does not assume that two different seeds must produce different permutations.

Ordered samplers allocate no permutation. Shuffled samplers retain one `int[count]`, including entries later dropped by policy; sufficient heap is a caller requirement. This is sample-level shuffling, not shuffling batches that were already serialized as fixed-batch files.

## Related topics

[Datasets](datasets.md) · [Sequence padding](sequences.md) · [Run checkpoints](../persistence/runs.md) · [Execution](../../guides/execution.md) · [Java API](../api/index.md) · [Glossary](../../appendix/glossary.md)
