<!-- docusaurus
title: Reductions, pooling and selection
-->

# Reductions, pooling and selection

These stateless `nn.layers` factories return ordinary [models](models.md), without parameters,
initializers, RNG or mode-dependent updates. Their Tensor operations provide descriptor inference,
autodiff and backend lowering; a model boundary is not a new frontend or evaluator.

Terminology: [reduction](../../appendix/glossary.md#reduction), [pooling](../../appendix/glossary.md#pooling), [global pooling](../../appendix/glossary.md#global-pooling), [gather](../../appendix/glossary.md#gather) and [TopK](../../appendix/glossary.md#top-k). The [fluent catalogue](fluent-families.md) shows equivalent builder steps, including named runtime index inputs and explicit TopK port selection.

## Common arguments and boundaries

Every factory starts with `String name, TensorDescriptor input` and ends with
`PrecisionPolicy policy`. `name` is the validated inspection name; `input` is the **complete**
dtype/shape descriptor, not a tensor to capture. `policy` binds model autocast, not a request to
cast arbitrary input data. The Tensor operation decides dtype admission and output dtype.
Training and inference agree. Scalar, zero and symbolic dimensions are accepted wherever the
underlying Tensor operation permits them; backend support remains execution-route dependent.

All axis numbers are zero-based and permit negative indexing from the end. This page's snippets
initialize every argument, build the model, and forward actual symbolic operands. Each factory
has its own canonical region in `ReductionSelectionExamples.java`; `verify()` invokes every
region and evaluates representative outputs and reverse-mode derivatives on XLA CPU.

## Reductions

All ten factories have the signature
`(name, input, int[] axes, boolean keepDimensions, policy)`.
`axes` is a defensively copied list of unique reduction axes; duplicates/out-of-range axes are
rejected by Tensor inference. An **empty list selects no axes**, not all axes. To reduce all
axes, enumerate them. `keepDimensions=true` replaces each selected dimension by one; otherwise
those dimensions are removed. Unselected dimensions and their order are retained. For example,
`[B,H,W]` over `{1,2}` becomes `[B,1,1]` when kept and `[B]` when removed.

Let $D$ be one selected contributor domain, $n=|D|$, and $\mu=n^{-1}\sum_{i\in D}x_i$.
The following formulas describe a nonempty domain; floating derivatives receive the upstream
cotangent by multiplication and broadcast it back across the selected axes.

| Factory | Value | Derivative with respect to a contributor |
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

`sum`, `prod`, `min` and `max` admit numeric inputs. The remaining reductions require floating
inputs. Values retain the Tensor operation's dtype subject to policy autocast; integer values
do not gain floating gradients. Variance and standard deviation use population correction
**zero**, not sample correction one. Statically known domain counts of zero are rejected for
these two statistics; unresolved counts remain an execution concern. Empty sums use zero and
empty products use one. Other empty-domain behavior, NaNs, infinities and finite dtype extrema
are inherited from Tensor/backend semantics, not replaced by NN-specific values.

No factory in this family accepts a mask. Padding is not implicitly excluded from reductions.
For masked domains use the ordinary Tensor masked reduction within a custom model; do not
interpret an explicit empty `axes` list as an empty contributor domain.

### `sum`

Sum of entries. Arguments are `name`, `input`, `axes`, `keepDimensions`, `policy` as defined above.

<ApiExample file="ReductionSelectionExamples.java" region="sum" />

### `mean`

Arithmetic mean. Arguments are `name`, `input`, `axes`, `keepDimensions`, `policy` as defined above.

<ApiExample file="ReductionSelectionExamples.java" region="mean" />

### `min`

Minimum entry. Arguments are `name`, `input`, `axes`, `keepDimensions`, `policy` as defined above.

<ApiExample file="ReductionSelectionExamples.java" region="min" />

### `max`

Maximum entry. Arguments are `name`, `input`, `axes`, `keepDimensions`, `policy` as defined above.

<ApiExample file="ReductionSelectionExamples.java" region="max" />

### `prod`

Product of entries. Arguments are `name`, `input`, `axes`, `keepDimensions`, `policy` as defined above.

<ApiExample file="ReductionSelectionExamples.java" region="prod" />

### `logSumExp`

Stable logarithm of the sum of exponentials. Arguments are `name`, `input`, `axes`, `keepDimensions`, `policy` as defined above.

<ApiExample file="ReductionSelectionExamples.java" region="logSumExp" />

### `variance`

Population variance (correction zero). Arguments are `name`, `input`, `axes`, `keepDimensions`, `policy` as defined above.

<ApiExample file="ReductionSelectionExamples.java" region="variance" />

### `standardDeviation`

Population standard deviation (correction zero). Arguments are `name`, `input`, `axes`, `keepDimensions`, `policy` as defined above.

<ApiExample file="ReductionSelectionExamples.java" region="standardDeviation" />

### `l1Norm`

Sum of absolute values. Arguments are `name`, `input`, `axes`, `keepDimensions`, `policy` as defined above.

<ApiExample file="ReductionSelectionExamples.java" region="l1Norm" />

### `l2Norm`

Square root of the sum of squares. Arguments are `name`, `input`, `axes`, `keepDimensions`, `policy` as defined above.

<ApiExample file="ReductionSelectionExamples.java" region="l2Norm" />

## Window pooling

`Pooling.maxPool1d/2d/3d` and `averagePool1d/2d/3d` have the signature
`(name, input, geometry, policy)`. `geometry` is the corresponding immutable typed
`MaxPool1dAttrs`/`MaxPool2dAttrs`/`MaxPool3dAttrs` or
`AveragePool1dAttrs`/`AveragePool2dAttrs`/`AveragePool3dAttrs` descriptor.
Inputs are floating and channels-first: `[B,C,W]`, `[B,C,H,W]`, `[B,C,D,H,W]`.
Batch, channels and dtype are retained, while spatial extents follow the typed geometry.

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

`name`, `input` and `policy` follow the common contract; `geometry` is `MaxPool1dAttrs` and describes all 1 spatial axes. Input rank is 3.

<ApiExample file="ReductionSelectionExamples.java" region="maxPool1d" />

### `maxPool2d`

`name`, `input` and `policy` follow the common contract; `geometry` is `MaxPool2dAttrs` and describes all 2 spatial axes. Input rank is 4.

<ApiExample file="ReductionSelectionExamples.java" region="maxPool2d" />

### `maxPool3d`

`name`, `input` and `policy` follow the common contract; `geometry` is `MaxPool3dAttrs` and describes all 3 spatial axes. Input rank is 5.

<ApiExample file="ReductionSelectionExamples.java" region="maxPool3d" />

### `averagePool1d`

`name`, `input` and `policy` follow the common contract; `geometry` is `AveragePool1dAttrs` and describes all 1 spatial axes. Input rank is 3.

<ApiExample file="ReductionSelectionExamples.java" region="averagePool1d" />

### `averagePool2d`

`name`, `input` and `policy` follow the common contract; `geometry` is `AveragePool2dAttrs` and describes all 2 spatial axes. Input rank is 4.

<ApiExample file="ReductionSelectionExamples.java" region="averagePool2d" />

### `averagePool3d`

`name`, `input` and `policy` follow the common contract; `geometry` is `AveragePool3dAttrs` and describes all 3 spatial axes. Input rank is 5.

<ApiExample file="ReductionSelectionExamples.java" region="averagePool3d" />

## Global spatial pooling

`globalAveragePool1d/2d/3d` and `globalMaxPool1d/2d/3d` take only
`(name, input, policy)`. They validate rank `spatialDimensions+2` and reduce **only** axes
`2..rank-1`, always removing them to produce `[B,C]`. No channel or batch reduction occurs;
there is no flattening assumption or requirement that spatial extents be static. Average uses
Tensor `mean`; maximum uses Tensor `max`. These use reduction admission/gradient rules, not
window-pooling tie rules. In particular global average requires floating input; global maximum
inherits numeric reduction admission. There is no mask: all spatial positions contribute,
including explicitly padded values. Empty spatial domains inherit the corresponding reduction
semantics.

The NN factories use `tensor.ops.PoolingOps.global` with `keepDimensions=false`. ONNX global pooling uses the same reduction with the spatial axes retained as singletons.

### `globalAveragePool1d`

`name` is the inspection name, `input` the rank-3 channels-first descriptor, and `policy` the precision policy. Reduces axes `[2]` to `[B,C]`.

<ApiExample file="ReductionSelectionExamples.java" region="globalAveragePool1d" />

### `globalAveragePool2d`

`name` is the inspection name, `input` the rank-4 channels-first descriptor, and `policy` the precision policy. Reduces axes `[2, 3]` to `[B,C]`.

<ApiExample file="ReductionSelectionExamples.java" region="globalAveragePool2d" />

### `globalAveragePool3d`

`name` is the inspection name, `input` the rank-5 channels-first descriptor, and `policy` the precision policy. Reduces axes `[2, 3, 4]` to `[B,C]`.

<ApiExample file="ReductionSelectionExamples.java" region="globalAveragePool3d" />

### `globalMaxPool1d`

`name` is the inspection name, `input` the rank-3 channels-first descriptor, and `policy` the precision policy. Reduces axes `[2]` to `[B,C]`.

<ApiExample file="ReductionSelectionExamples.java" region="globalMaxPool1d" />

### `globalMaxPool2d`

`name` is the inspection name, `input` the rank-4 channels-first descriptor, and `policy` the precision policy. Reduces axes `[2, 3]` to `[B,C]`.

<ApiExample file="ReductionSelectionExamples.java" region="globalMaxPool2d" />

### `globalMaxPool3d`

`name` is the inspection name, `input` the rank-5 channels-first descriptor, and `policy` the precision policy. Reduces axes `[2, 3, 4]` to `[B,C]`.

<ApiExample file="ReductionSelectionExamples.java" region="globalMaxPool3d" />

## Selection and discrete boundaries

Selection preserves the data dtype except for explicit discrete outputs. All indices used by
`gather`, `gatherElements` and `gatherNd` are **separate runtime inputs**: the complete model
input tuple is `[data, indices]`, with INT32 or INT64 indices. Pass both tensors to `forward`;
there is no captured unbound leaf. Construction validates descriptors, not runtime index values.
Bounds/negative-index behavior is the existing Tensor operation's behavior; these factories
perform no host inspection, clamping, masking or sanitization. Floating source gradients scatter
back and **add** when multiple selected elements reference the same source coordinate. Integer
indices, Boolean masks and discrete decisions do not receive gradients.

### `select(name,input,int axis,long index,policy)`

`axis` selects a dimension and `index` one coordinate (negative coordinates count from the
end). That axis is removed: `[B,C,W]` selected on axis one becomes `[B,W]`. The source gradient
is zero except at the selected coordinate.

<ApiExample file="ReductionSelectionExamples.java" region="select" />

### `gather(name,input,indices,int axis,policy)`

`indices` is the full runtime index descriptor and `axis` the selected data axis. If data shape
is $A+[N]+B$ and indices shape is $I$, output shape is $A+I+B$; the selected axis is replaced
by the entire index shape. Each output copies the addressed data value.

<ApiExample file="ReductionSelectionExamples.java" region="gather" />

### `gatherElements(name,input,indices,int axis,policy)`

`indices` has the same rank as data and matching extents on every non-selected axis. Output
shape equals indices shape; `axis` says which input coordinate each index replaces. For output
coordinate $q$, $y_q=x_{q[axis\leftarrow indices_q]}$.

<ApiExample file="ReductionSelectionExamples.java" region="gatherElements" />

### `gatherNd(name,input,indices,int batchDimensions,policy)`

The final indices dimension stores coordinate tuples of length $K$; `batchDimensions` is the
nonnegative number of shared leading batch axes in both inputs. With $b$ shared axes, output
shape is `indices.shape[:-1] + data.shape[b+K:]`, including shared batch axes only once.
Shared extents and tuple-depth constraints are validated by Tensor inference.

<ApiExample file="ReductionSelectionExamples.java" region="gatherNd" />

### `oneHot(name,input,long depth,policy)`

`input` describes INT32/INT64 class indices; `depth` is the positive appended class-axis extent.
Output is BOOL, shape `input.shape + [depth]`, with $y_{q,c}=[x_q=c]$. This is a discrete mask,
not a floating differentiable embedding or an implicit cast. All class comparisons and
out-of-range semantics remain those of Tensor one-hot.

<ApiExample file="ReductionSelectionExamples.java" region="oneHot" />

### `argMax(name,input,int axis,boolean keepDimensions,policy)`

`axis` is reduced; `keepDimensions` retains it as one or removes it. Output is INT64 and chooses
the **first** index among tied maxima. A statically empty selected extent is rejected.
No derivative passes through the integer result.

<ApiExample file="ReductionSelectionExamples.java" region="argMax" />

### `argMin(name,input,int axis,boolean keepDimensions,policy)`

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

- Factories: [Reductions.java](../../../nn/src/main/java/io/github/pho001/synaptik/nn/layers/Reductions.java), [Pooling.java](../../../nn/src/main/java/io/github/pho001/synaptik/nn/layers/Pooling.java), [Selection.java](../../../nn/src/main/java/io/github/pho001/synaptik/nn/layers/Selection.java).
- Tensor semantics: [ReductionOps.java](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/ReductionOps.java), [PoolingOps.java](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/PoolingOps.java), [IndexOps.java](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/IndexOps.java).
- Shape/dtype inference: [ReductionInference.java](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/operation/ReductionInference.java), [IndexInference.java](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/operation/IndexInference.java), [SpatialInference.java](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/operation/SpatialInference.java).
- Derivatives: [ExtendedReductionVjpRules.java](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/autograd/ExtendedReductionVjpRules.java), [IndexVjpRules.java](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/autograd/IndexVjpRules.java), [PoolingVjp.java](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/autograd/PoolingVjp.java).
- [Model composition](models.md), [layers](layers.md), [precision](../../guides/precision.md), [Java API](../api/index.md).
