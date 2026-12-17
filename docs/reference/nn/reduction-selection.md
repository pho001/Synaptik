<!-- docusaurus
title: Reductions, pooling and selection
-->

# Reductions, pooling and selection

Use named `ModelBuilder` steps for reductions, window and global pooling, gathers, fixed-index selection, one-hot encoding and extrema indices. `Selection.topK` returns both values and indices.
These are stateless [models](models.md): no parameters, initializers, RNG or mode-dependent updates. Tensor operations supply inference, autodiff and lowering.

Terminology: [reduction](../../appendix/glossary.md#reduction), [pooling](../../appendix/glossary.md#pooling), [global pooling](../../appendix/glossary.md#global-pooling), [gather](../../appendix/glossary.md#gather) and [TopK](../../appendix/glossary.md#top-k). The [fluent catalogue](fluent-families.md) shows equivalent builder steps, including named runtime index inputs and explicit TopK port selection.

## Common arguments and boundaries

For a standalone step, `inputExact(input)` declares the complete runtime dtype and shape,
`precision(policy)` controls autocast, and `named(name)` sets the layer name shown in inspection.
The tensor operation decides dtype admission and output dtype.
Training and inference agree. Scalar, zero and symbolic dimensions are accepted wherever the
underlying Tensor operation permits them; backend support remains execution-route dependent.

All axis numbers are zero-based and permit negative indexing from the end. This page's snippets
initialize every argument, build the model, and forward actual symbolic operands. Each operation
has its own canonical region in `ReductionSelectionExamples.java`; `verify()` invokes every
region and evaluates representative outputs and reverse-mode derivatives on XLA CPU.

## Reductions

For a standalone sum, replace `Reductions.sum(name, input, axes, keepDimensions, policy)` with
`Model.builder().inputExact(input).precision(policy).named(name).sum(axes, keepDimensions).build()`.
All ten former `Reductions` factories migrate this way. Keep the method name, axes and
`keepDimensions`. Inside a longer model, append the reduction directly.
Artifacts saved by the former factories retain their original dtype when reopened.

`axes` is a defensively copied list of unique reduction axes; duplicates/out-of-range axes are
rejected by Tensor inference. An **empty list selects no axes**, not all axes. To reduce all
axes, enumerate them. `keepDimensions=true` replaces each selected dimension by one; otherwise
those dimensions are removed. Unselected dimensions and their order are retained. For example,
`[B,H,W]` over `{1,2}` becomes `[B,1,1]` when kept and `[B]` when removed.

Let $D$ be one selected contributor domain, $n=|D|$, and $\mu=n^{-1}\sum_{i\in D}x_i$.
The following formulas describe a nonempty domain; floating derivatives receive the upstream
cotangent by multiplication and broadcast it back across the selected axes.

| Reduction | Value | Derivative with respect to a contributor |
| --- | --- | --- |
| `sum` | $\sum_i x_i$ | $1$ |
| `mean` | $\mu$ | $1/n$ |
| `min` | $\min_i x_i$ | Equal shares among tied minima, zero elsewhere |
| `max` | $\max_i x_i$ | Equal shares among tied maxima, zero elsewhere |
| `prod` | $\prod_i x_i$ | $\prod_{j\ne i}x_j$, including zero-safe products |
| `logSumExp` | $\log\sum_i e^{x_i}$, computed stably | $e^{x_i-y}$ |
| `variance` | $n^{-1}\sum_i(x_i-\mu)^2$ | $2(x_i-\mu)/n$ |
| `standardDeviation` | $\sqrt{\mathrm{variance}(x)}$ | $(x_i-\mu)/(n\sigma)$ in the positive-statistic domain |
| `l1Norm` | $\sum_i|x_i|$ | Sign, with zero at zero |
| `l2Norm` | $\sqrt{\sum_i x_i^2}$ | $x_i/y$ in the nonzero domain; the norm is not differentiable at zero |

`min`, `max` and `prod` preserve the operand dtype, including `INT32` and `INT64`.
With `inputExact`, a `BFLOAT16` operand produces `BFLOAT16` under `MIXED_BFLOAT16`,
and a `FLOAT16` operand produces `FLOAT16` under `MIXED_FLOAT16`.
`sum` preserves `INT32` and `INT64` under autocast. `mean` rejects these signed integer inputs.
For a `BFLOAT16` input of known rank, both operations return `BFLOAT16` under the `BFLOAT16`
policy and `FLOAT32` under `MIXED_BFLOAT16`. With unknown rank, mixed `sum` returns `BFLOAT16`
and mixed `mean` returns `FLOAT32`.

`logSumExp`, `variance`, `standardDeviation`, `l1Norm` and `l2Norm` take floating inputs.
For a `BFLOAT16` operand they return `BFLOAT16` under the pure `BFLOAT16` policy and
`FLOAT32` under `MIXED_BFLOAT16`.
Integer values do not gain floating gradients. Variance and standard deviation use population correction
**zero**, not sample correction one. Statically known domain counts of zero are rejected for
these two statistics; unresolved counts remain an execution concern. Empty sums use zero and
empty products use one. Other empty-domain behavior, NaNs, infinities and finite dtype extrema
are inherited from Tensor/backend semantics, not replaced by NN-specific values.

All ten builder reductions include padded values on the selected axes.
For masked domains use the ordinary Tensor masked reduction within a custom model; do not
interpret an explicit empty `axes` list as an empty contributor domain.

### Edit a saved reduction

The current builder records each of the ten axis reductions as a logical use in an authored
[V22 model artifact](../persistence/artifacts.md#artifacts-all-io-and-identity-calls). After
`ModelRevision.open(Artifacts.load(path))`, find the reduction in `revision.definition()` and
check that both `useId()` and `anchor()` are present. Earlier V22 files may lack these fields
for reductions; they remain readable, but an unanchored reduction cannot be edited this way.

Call `revision.withReductionAxes(useId, axes, keepDimensions)` with the use's UUID. The new
revision preserves the signed axes in the order you supply them, including an explicit empty
list, and uses the same Tensor inference and precision rules as the builder. The output
shape can change. The original revision is unchanged. To save the edited inference artifact
with compatible state, use `Artifacts.save(path, edited.build(true).artifact())`.

ONNX export uses the same computational form as before; it does not carry the authored
reduction anchors or use IDs.

### `sum`

Sum of entries.

<ApiExample file="ReductionSelectionExamples.java" region="sum" />

### `mean`

Arithmetic mean.

<ApiExample file="ReductionSelectionExamples.java" region="mean" />

### `min`

Minimum entry.

<ApiExample file="ReductionSelectionExamples.java" region="min" />

### `max`

Maximum entry.

<ApiExample file="ReductionSelectionExamples.java" region="max" />

### `prod`

Product of entries.

<ApiExample file="ReductionSelectionExamples.java" region="prod" />

### `logSumExp`

Stable logarithm of the sum of exponentials.

<ApiExample file="ReductionSelectionExamples.java" region="logSumExp" />

### `variance`

Population variance (correction zero).

<ApiExample file="ReductionSelectionExamples.java" region="variance" />

### `standardDeviation`

Population standard deviation (correction zero).

<ApiExample file="ReductionSelectionExamples.java" region="standardDeviation" />

### `l1Norm`

Sum of absolute values.

<ApiExample file="ReductionSelectionExamples.java" region="l1Norm" />

### `l2Norm`

Square root of the sum of squares.

<ApiExample file="ReductionSelectionExamples.java" region="l2Norm" />

## Window pooling

To migrate `Pooling.maxPool1d(name, input, geometry, policy)`, use
`Model.builder().inputExact(input).precision(policy).named(name).maxPool1d(geometry).build()`.
The same pattern applies to maximum and average pooling in 1D, 2D and 3D. In a longer model,
append the pooling step directly. For calls from the former `Layers` factories, use
[`input(input)` to apply the model's input conversion](layers.md#pooling).

Window pooling accepts floating channels-first inputs of shape `[B,C,W]`, `[B,C,H,W]` or
`[B,C,D,H,W]`. It preserves the batch and channel dimensions and the dtype of its operand,
including after an explicit cast or under autocast. For example, an exact `FLOAT32` input
produces `FLOAT32` under `MIXED_BFLOAT16`. Spatial extents follow the supplied geometry.

For each spatial dimension, geometry supplies positive kernel sample count $K$, positive stride
$S$, nonnegative symmetric padding $P$, positive dilation $d$, and `ceilMode`. A kernel samples
coordinates $oS-P+jd$ for $j=0,\ldots,K-1$. Its effective extent is
$E=d(K-1)+1$. Ordinary output counting uses
$\lfloor(L+2P-E)/S\rfloor+1$; ceil mode uses ceiling and excludes starts wholly in right
padding. Tensor inference owns exact validity/extent checks.

Maximum pooling takes the window maximum, with native maximum and tied-gradient rules.
Average pooling sums window samples and divides by the **fixed product of kernel sample
counts**, including padded positions; padding contributes zero, not an excluded-count mask.
Its floating gradient contributes $1/\prod K$ to each in-bounds window contributor, accumulating
overlap. There is no validity-mask input or `countExcludePad` switch. Empty/invalid window
geometry follows Tensor admission and native operation semantics, without custom fallbacks.

### `maxPool1d`

Geometry: `MaxPool1dAttrs`.

<ApiExample file="ReductionSelectionExamples.java" region="maxPool1d" />

### `maxPool2d`

Geometry: `MaxPool2dAttrs`.

<ApiExample file="ReductionSelectionExamples.java" region="maxPool2d" />

### `maxPool3d`

Geometry: `MaxPool3dAttrs`.

<ApiExample file="ReductionSelectionExamples.java" region="maxPool3d" />

### `averagePool1d`

Geometry: `AveragePool1dAttrs`.

<ApiExample file="ReductionSelectionExamples.java" region="averagePool1d" />

### `averagePool2d`

Geometry: `AveragePool2dAttrs`.

<ApiExample file="ReductionSelectionExamples.java" region="averagePool2d" />

### `averagePool3d`

Geometry: `AveragePool3dAttrs`.

<ApiExample file="ReductionSelectionExamples.java" region="averagePool3d" />

## Global spatial pooling

To migrate `Pooling.globalAveragePool2d(name, input, policy)`, use
`Model.builder().inputExact(input).precision(policy).named(name).globalAveragePool2d().build()`.
The same pattern applies to all six global pooling methods. Inside a longer model, append the
pooling step directly. Models saved by the former factories reopen as editable named layers.

The 1D, 2D and 3D steps require channels-first inputs of rank 3, 4 and 5 respectively.
They reduce all axes after batch and channel and return `[B,C]`, including for symbolic spatial
extents. All spatial positions contribute, including explicitly padded values. Average uses
the dtype, empty-domain and gradient rules of tensor `mean`. With a `BFLOAT16` input it returns
`BFLOAT16` under the `BFLOAT16` policy and `FLOAT32` under `MIXED_BFLOAT16`. Maximum uses
tensor `max` and preserves the operand dtype under both policies.

ONNX export uses `ReduceMean` or `ReduceMax` with the spatial axes and `keepdims=0`.

### `globalAveragePool1d`

Reduces axes `[2]` to `[B,C]`.

<ApiExample file="ReductionSelectionExamples.java" region="globalAveragePool1d" />

### `globalAveragePool2d`

Reduces axes `[2, 3]` to `[B,C]`.

<ApiExample file="ReductionSelectionExamples.java" region="globalAveragePool2d" />

### `globalAveragePool3d`

Reduces axes `[2, 3, 4]` to `[B,C]`.

<ApiExample file="ReductionSelectionExamples.java" region="globalAveragePool3d" />

### `globalMaxPool1d`

Reduces axes `[2]` to `[B,C]`.

<ApiExample file="ReductionSelectionExamples.java" region="globalMaxPool1d" />

### `globalMaxPool2d`

Reduces axes `[2, 3]` to `[B,C]`.

<ApiExample file="ReductionSelectionExamples.java" region="globalMaxPool2d" />

### `globalMaxPool3d`

Reduces axes `[2, 3, 4]` to `[B,C]`.

<ApiExample file="ReductionSelectionExamples.java" region="globalMaxPool3d" />

## Selection and discrete boundaries

In authored V22 models, the `indices` input of Gather, GatherElements and GatherNd refers to a specific named value, even when other integer inputs have the same descriptor. `ModelRevision.withOperand(useId, 1, sourceAnchor)` changes that connection without replacing the data input. `withGatherAxis` edits Gather and GatherElements; `withGatherBatchDimensions` edits GatherNd. `withIndexSelection`, `withOneHotDepth`, and `withExtremumAxis` edit the corresponding anchored selection.

Standalone TopK stores two separately addressable results in order: `values`, then `indices` (`INT64`). `withTopK` edits `k` and the signed axis together when the results come directly from one native TopK operation. Result roles and use IDs survive saving and reopening. ONNX exports the computation, not its editable native UUIDs.

To migrate `Selection.gather(name, data, indices, axis, policy)`, declare the data with
`inputExact(data)`, register an INT32 or INT64 input with `.input("ids", indices)`, then call
`.precision(policy).named(name).gather("ids", axis).build()`. Use the same input declarations for
`gatherElements` and `gatherNd`. Pass `[data, indices]` to the one-step model at runtime.
In a longer sequence, each step reads its indices by name and multiple steps can share them.
Older standalone and wired artifacts retain their positional connections when reopened.

All three gathers preserve the data dtype under every precision policy. The tensor operation
checks the descriptors and defines index bounds. Gradients for floating data add at repeated
source coordinates. Integer indices, Boolean masks and discrete decisions do not receive gradients.

For a standalone layer, migrate `Selection.select(name, input, axis, index, policy)` to
`Model.builder().inputExact(input).precision(policy).named(name).select(axis, index).build()`. Use the same builder with `.oneHot(depth)`, `.argMax(axis, keepDimensions)` or `.argMin(axis, keepDimensions)` for the other three former factories. Within a sequence, append the step directly. Models saved by those factories reopen with editable layer settings.

### `ModelBuilder.select(int axis, long index)`

`axis` selects a dimension and `index` one coordinate (negative coordinates count from the
end). That axis is removed: `[B,C,W]` selected on axis one becomes `[B,W]`. The source gradient
is zero except at the selected coordinate.

<ApiExample file="ReductionSelectionExamples.java" region="select" />

### `ModelBuilder.gather(String indicesInput, int axis)`

`indicesInput` names the runtime indices and `axis` selects the data axis. If data shape
is $A+[N]+B$ and indices shape is $I$, output shape is $A+I+B$; the selected axis is replaced
by the entire index shape. Each output copies the addressed data value.

<ApiExample file="ReductionSelectionExamples.java" region="gather" />

### `ModelBuilder.gatherElements(String indicesInput, int axis)`

The index tensor has the same rank as data. Each non-selected extent can be at most the corresponding
data extent. The output takes the index shape. For output
coordinate $q$, $y_q=x_{q[axis\leftarrow indices_q]}$.

<ApiExample file="ReductionSelectionExamples.java" region="gatherElements" />

### `ModelBuilder.gatherNd(String indicesInput, int batchDimensions)`

The final indices dimension stores coordinate tuples of length $K$; `batchDimensions` is the
nonnegative number of shared leading batch axes in both inputs. With $b$ shared axes, output
shape is `indices.shape[:-1] + data.shape[b+K:]`, including shared batch axes only once.
Shared extents and tuple-depth constraints are validated by Tensor inference.

<ApiExample file="ReductionSelectionExamples.java" region="gatherNd" />

### `ModelBuilder.oneHot(long depth)`

`input` describes INT32/INT64 class indices; `depth` is the positive appended class-axis extent.
Output is BOOL, shape `input.shape + [depth]`, with $y_{q,c}=[x_q=c]$. A scalar ID produces a vector of length `depth`. All class comparisons and
out-of-range semantics remain those of Tensor one-hot.

<ApiExample file="ReductionSelectionExamples.java" region="oneHot" />

### `ModelBuilder.argMax(int axis, boolean keepDimensions)`

`axis` is reduced; `keepDimensions` retains it as one or removes it. Output is INT64 and chooses
the **first** index among tied maxima. With `inputExact`, the comparison uses the original input precision. A statically empty selected extent is rejected.
No derivative passes through the integer result.

<ApiExample file="ReductionSelectionExamples.java" region="argMax" />

### `ModelBuilder.argMin(int axis, boolean keepDimensions)`

The same shape, first-tie, empty-axis and discrete-gradient contract as `argMax`, selecting a
minimum instead. `axis` and `keepDimensions` have the same meanings.

<ApiExample file="ReductionSelectionExamples.java" region="argMin" />

### `topK(name,input,long k,int axis,policy)`

`k` is the nonnegative selected count, at most the selected extent; `axis` is the dimension to
rank. The model returns **two** tensors ordered `[values, indices]`: largest values in sorted
order and their original INT64 source indices. Both shapes replace the selected extent by
`k`; values retain input dtype. `k=0` is admitted and produces an empty selected dimension.
Ordering is stable for equal values under the Tensor sorting contract. Gradients flow only
through floating values and scatter to the saved selected source indices; they do not flow
through ordering decisions or the index output. Use `forward(List.of(data))` to retain the
whole tuple, not the unary `forward(data)` convenience intended for single-output models.

<ApiExample file="ReductionSelectionExamples.java" region="topK" />

## Source and related topics

- Layer entry points include [ModelBuilder.java](../../../nn/src/main/java/io/github/pho001/synaptik/nn/model/ModelBuilder.java) and [Selection.java](../../../nn/src/main/java/io/github/pho001/synaptik/nn/layers/Selection.java).
- Tensor semantics: [ReductionOps.java](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/ReductionOps.java), [PoolingOps.java](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/PoolingOps.java), [IndexOps.java](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/IndexOps.java).
- Shape/dtype inference: [ReductionInference.java](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/operation/ReductionInference.java), [IndexInference.java](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/operation/IndexInference.java), [SpatialInference.java](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/operation/SpatialInference.java).
- Derivatives: [ExtendedReductionVjpRules.java](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/autograd/ExtendedReductionVjpRules.java), [IndexVjpRules.java](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/autograd/IndexVjpRules.java), [PoolingVjp.java](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/autograd/PoolingVjp.java).
- [Model composition](models.md), [layers](layers.md), [precision](../../guides/precision.md), [Java API](../api/index.md).
