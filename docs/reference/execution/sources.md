<!-- docusaurus
title: Batch, pipeline, split, and embedding adapters
-->

# Batch, pipeline, split, and embedding adapters

Choose how to supply detached CPU batches before opening a run. These adapters do not compile graphs or serialize dataset callbacks into checkpoints.

| If you have… | Choose | Reads and ownership |
| --- | --- | --- |
| A dataset whose samples you can capture up front | `BatchSources.from(dataset)` | Reads all rows at build time; retains values, not the dataset |
| An addressed dataset to decode on demand | `BatchSources.lazy(dataset)` | Borrows the dataset; optional bounded CPU prefetch |
| Several fixed signatures, such as sequence widths | `BatchSources.bucketed(children)` | Owns child sources and schedules them within one global epoch |
| Batches already stored in a fixed-batch file | [`BatchFiles.open`](#fixed-batch-files) | The returned source owns the file channel |

Use [pipeline properties](#closed-schema-pipeline-configuration) when the input is a declarative numeric, image or text recipe. See the [data guide](../../guides/data.md), [host values](host-values.md) and [runner ownership](runners.md) for how these pieces fit together.

## Sample sources and builder parameters

`BatchSources.from(dataset)` captures all individual sample slot lists into a `MemoryBatchSource`. Each sample is an ordered `List<HostValue>` in model input order, with the target last for simple training. Required `.batchSize(n)` is positive; required `.lastBatch(policy)` explicitly chooses `REQUIRE_FULL` or `DROP`. `.shuffle(seed)` enables deterministic sample permutation; `.ordered()` disables it. `build()` reads/captures rows before publication, retains immutable values rather than the dataset handle, and neither retains nor closes the borrowed dataset. Batch construction prepends a sample-count axis and requires equal per-slot sample descriptors.

<ApiExample file="TrainingExamples.java" region="sourceAdapters" />

`BatchSources.lazy(dataset)` instead creates a `LazyBuilder`. It requires `.sampleDescriptors(descriptors)`, `.batchSize(n)`, and `.lastBatch(policy)`. Sample descriptors must be nonempty, concrete and fixed; the dataset must have a stable nonblank identity and deterministic immutable-indexed callbacks safe to use on a CPU worker. `.seed(seed)` changes the seed without enabling shuffle, `.shuffle(seed)` does both, `.ordered()` disables shuffle, and `.prefetch(ahead)` permits a nonnegative number of future CPU batches beyond the current one. Zero uses the numerical owner thread. `build()` captures metadata without decoding a row or starting a worker, and borrows rather than owns the dataset.

`BatchSources.bucketed(children)` starts a `BucketBuilder`: children must be distinct, nonempty, pristine at epoch/position zero, with concrete declared signatures and compatible input counts/dtypes. `.shuffle(seed)`, `.ordered()`, and `.seed(seed)` control deterministic **global child scheduling**, preserving within-child order. `build()` returns a `BucketBatchSource` that owns and closes every child and exposes one global epoch/cursor. Child cursors must not be mutated independently after transfer. The composite validates all restore candidates before mutation, rolls children back on a partial failure, and becomes unusable if rollback itself cannot restore its invariants. One runner/session carries shared optimizer state across bucket widths; it does not train independent models per bucket.

```mermaid
flowchart LR
  D[Indexed samples and stable identity] --> L[Lazy metadata and sampler]
  L --> P[Current peeked batch]
  L --> Q[Bounded future CPU preparation]
  Q --> P
  P --> S[Session commits state]
  S --> A[Source advance acknowledgement]
  A --> C[Authoritative cursor snapshot]
  Q -.not serialized.-> X[Rebuilt after resume]
```

All source implementations support `inputDescriptors`, admitted `inputSignatures`, exact `batchesPerEpoch`/`examplesPerEpoch`, idempotent `peek`, `advance`, `nextEpoch`, `snapshot`, `validateRestore`, `restore`, and `close`. Prefetch completion is not consumption: snapshots represent acknowledged work, and resume reconstructs pending CPU work. `peek()` can perform I/O and return null at epoch exhaustion. `advance()` requires a current successful peek. See [runner acknowledgement ordering](runners.md#source-acknowledgement-and-failure-boundaries).

## Fixed-batch files

`BatchFiles.save(path,batches[,limits])` writes a nonempty captured list. `write(path,inputs,batchCount,batches[,limits])` streams an iterable with explicit ordered concrete input descriptors and exact declared batch count; all emitted batches must match. `open(path)`, `open(path,limits)`, `open(path,seed,shuffle)`, and the full four-argument form return an owned `FileBatchSource`. Default seed is zero and default ordering is not shuffled. The source owns its file channel and must be closed. It rechecks identity when restoring rather than trusting a matching path alone.

`BatchFileLimits(maxFileBytes,maxBatches,maxInputs,maxRank,maxValueBytes,maxBatchBytes)` takes nonnegative ceilings for total encoded size, batch count, input slots, rank, each dense value, and combined dense bytes per batch. Defaults are 64 GiB, 1,000,000 batches, 256 input slots, rank 64, 64 MiB/value, and 256 MiB/batch. These are parsing/storage limits, not an assertion that the entire file is loaded into memory. See [format and integrity rules](../../guides/persistence.md).

<ApiExample file="TrainingExamples.java" region="batchFiles" />

## Closed-schema pipeline configuration

`PipelineConfig.load(path)` parses strict UTF-8 Java Properties with a 1 MiB configuration ceiling; duplicate and unknown keys reject. `restore(originalFile,snapshot)` reuses saved normalized properties while resolving relative inputs against the original configuration's parent. It does not embed the corpus/vocabulary. `configuration()` returns detached properties; `configurationPath()` the original normalized location; `sourcePaths()` includes configuration, manifest, vocabulary and sample inputs for overwrite protection. `summary()` reports reader/geometry/batch/prefetch; `inputNames()` matches source ABI slot order. `sampleRows()` returns immutable `Sample(path,targetValues)` manifest rows and `batchSize()` the declared full size. `open()` constructs the source; text buckets may require bounded length metadata scans.

`previewSamples(maxSamples,maxTextChars)` returns an immutable list of detached `PreviewSample` values in **manifest order**, not membership in the next shuffled batch. Pass 0–4 for `maxSamples` and 0–512 UTF-16 code units for `maxTextChars`. A zero sample limit does not read sample files. Each sample has its resolved path and typed source data:

- `TextPreview`: an unescaped prefix that never splits a Unicode code point, with a truncation flag.
- `ImagePreview`: first-frame dimensions from a bounded ARGB8 sRGB decode, plus the configured RGB output dimensions, layout, resize, scale, offset and flip probability. It keeps no pixels and applies no output transforms.
- `NumericPreview`: an immutable `HostValue` with the declared per-sample shape, dtype and exact decoded values.

Previewing neither opens nor advances a batch source.

| Property family | Meaning |
| --- | --- |
| `reader`, `manifest` | Required `numeric`, `image`, or `text`; manifest rows are sample path, one TAB, target values; paths resolve against configuration directory |
| `batch.size`, `batch.last` | Positive size (up to 1,000,000); explicit `REQUIRE_FULL` or `DROP` |
| `shuffle`, `seed`, `prefetch` | Default false, 0, 0; prefetch range 0–64 |
| `target.dtype`, `target.shape` | Explicit target carrier and comma-separated extents; blank shape means scalar |
| `numeric.dtype`, `numeric.shape` | Numeric sample declaration; exact whitespace-separated lane count required |
| `image.layout`, `image.scale`, `image.offset` | Required `HWC`/`CHW`; finite explicit affine normalization of decoded RGB byte channels |
| `image.width`, `image.height` or `image.shape` | Positive resize dimensions together, or fixed three-RGB-channel shape; resize is nearest source-coordinate sampling |
| `image.flip.horizontal` | Finite probability in `[0,1]`, default 0, with deterministic sample context |
| `text.vocabulary`, `text.tokenizer` | Frozen vocabulary file; tokenizer is `whitespace` only |
| `text.length` or `text.buckets` | Exactly one; bucket widths positive, strictly increasing, at most 256 entries |
| `text.padding`, `text.truncate` | Required `LEFT`/`RIGHT` padding and `REJECT`/`LEFT`/`RIGHT` truncation policy |
| `text.mask`, `text.lengths` | Optional BOOL mask and I64 scalar length slots before target; default false |

For text the ABI is I64 token IDs, optional BOOL mask, optional I64 lengths, then target. Input/output sample storage is bounded (64 MiB/sample and 256 MiB/batch in this declarative pipeline). Limits, numeric carriers, image transforms, tokenizer behavior, and identity inputs are explained in [data](../../guides/data.md).

## Physical train/validation splits

`DataSplits.Request(source,pipeline,destination,validationFraction,seed,order,sampleAxes)` is an immutable reviewed request: `pipeline` chooses properties versus fixed-batch input; fraction is finite in `(0,1)`; `Order.RANDOM` uses seeded membership, `ORDERED` takes the trailing validation samples. `sampleAxes` is empty for unambiguous fixed-file inference or specifies one example axis per input tensor. Ambiguous equal-sized axes require explicit choices. This operates at **sample level**, not by assigning whole existing batches.

`plan(request)` selects and records the sample membership. Actual validation counts are rounded and fixed-batch splits preserve full batch geometry. `trainingSamples()`, `training()`, and `validation()` expose actual counts and entry points. For a raw pipeline, every nonempty length bucket in each partition must retain all its selected samples in full batches. The preview rejects an incompatible split under either `REQUIRE_FULL` or `DROP`, even if ordinary sampling could drop a tail.

`create(plan,cancelled,progress)` uses that membership and order without selecting again. It stages both outputs, verifies copied pipeline contents, targets and bucket assignments, or verifies each native batch it reuses against the reviewed file. It rechecks the original source before publishing the complete pair together. The parent must exist, destination must not. `Progress(completed,total,message)` describes copy/write work; `Result(training,validation,pipeline,files,trainingSamples,validationSamples)` describes the published pair. Validation disables shuffle and image horizontal augmentation. The original source stays unchanged; the published split is a new dataset pair, not a view that changes a running cursor.

<ApiExample file="TrainingExamples.java" region="pipelineAndSplit" />

## Explicit aligned GloVe loading

<ApiExample file="TrainingExamples.java" region="embeddingRows" />

`EmbeddingSources.glove(path)` defers file I/O. `GloveSource.alignTo(tokenizer)` is required and uses exact frozen token IDs: PAD 0, UNK 1, ordinary IDs from 2. `.padding(row)` and `.unknown(row)` configure reserved rows independently. `EmbeddingRow.zero()` emits zeros; `mean()` averages only ordinary target-vocabulary rows actually found, excluding reserved rows and extra source requests; no ordinary hits makes that mean undefined and rejects. `fromToken(token)` requests an exact nonempty whitespace-free source token even if it is outside the target vocabulary, and rejects if it is absent.

`.missingTokens(policy)` controls ordinary absent rows: `ERROR` (default), `ZERO`, or `USE_UNKNOWN`. Defaults for PAD/UNK are zero. `load()` streams the source and returns immutable independent F32 `EmbeddingWeights`; it requires alignment, validates dimensions/array size, and reports parse/I/O/missing-policy failures explicitly. Later model initialization can cast these values into its canonical parameter dtype. Freeze/train that model parameter via model/trainable selection, not by assuming the GloVe loader owns an optimizer.

<ApiExample file="TrainingExamples.java" region="embeddingPolicies" />

The missing-token example deliberately omits `dog` from the source and checks rejection, zeros, and copying the configured UNK row separately. It also shows `fromToken` loading an extra source token outside the target vocabulary and verifies that changing the builder does not mutate a previously returned table.

## Related topics

[Data and deterministic transformations](../../guides/data.md), [persistence](../../guides/persistence.md), [training](../../guides/training.md), [runner reference](runners.md), [NN layers](../nn/index.md), [Studio](../../extensions/studio.md).
