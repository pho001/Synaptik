<!-- docusaurus
title: Fluent layer families
-->

# Fluent layers over one tensor frontend

The same operation is available as a [Tensor expression](../frontend/index.md), a reusable family factory, and a ModelBuilder step. These are not separate numerical engines. A builder step imports the corresponding family Model; that Model uses ordinary Tensor inference and differentiation. Building neither uploads data nor performs a numerical forward pass. Read [models and state](models.md), [precision](../../guides/precision.md), [activation/transform factories](activation-transforms.md), [reduction/pooling/selection factories](reduction-selection.md), and [forks and merges](branching.md) together.

Terminology: [layer](../../appendix/glossary.md#layer), [fork](../../appendix/glossary.md#fork), [merging](../../appendix/glossary.md#merging), [global pooling](../../appendix/glossary.md#global-pooling), [constant](../../appendix/glossary.md#constant) and [TopK](../../appendix/glossary.md#top-k).

## Sequential and branched construction

<ApiExample file="FluentLayerExamples.java" region="fluentFork" />

Both branches consume the same activation; concatenation preserves declaration order and the final Linear returns logits, not automatic probabilities. Unlike [conditional execution](structured.md), all required fork branches are part of the executed graph. Fluent branch callback recipes receive a fresh builder at each outer build, with the final outer precision, seed and initialization defaults. They preserve an already-computed activation's dtype and shape: an explicit cast or a scalar reduction before a fork is not undone by another input-preparation cast. The ordinary public ModelBuilder input admission remains unchanged.

<ApiExample file="FluentLayerExamples.java" region="branchConfigured" />

<ApiExample file="FluentLayerExamples.java" region="branchExisting" />

A callback takes a fresh independent model recipe; passing the same existing Model instead shares its canonical state identities. Callback code must be pure and must not retain or mutate the supplied builder later. Its output must have a compatible precision and exactly one public input/output. For complete common multi-input tuples, use the standalone Merging factories. State updates are threaded in declaration order; no Java threads, hidden RNG or mutable Module registry are introduced.

A fork name scopes its state paths. Named initialization overrides may target the group, a callback branch, or a nested named parameterized step, for example weights("features/left/projection", initializer). Unmatched names still fail rather than being silently ignored. Branch-local explicit configuration can override inherited defaults; a branch may not change the final precision policy. Fresh outer builds create fresh automatic state leaves, while explicitly reused child Models retain their identities.

An open fork must be merged before appending another parent step, naming another step or building. A closed fork handle cannot append branches or merge again. Branch names must be distinct and every fork requires at least two branches. The merge endings are:

- concat(axis): join an existing axis; all other extents and dtype match.
- add(): exact-descriptor elementwise sum, without broadcasting.
- multiply(): exact-descriptor elementwise product, without broadcasting.
- stack(axis): insert a new axis; all branch output descriptors match.

<ApiExample file="FluentLayerExamples.java" region="branchAdd" />

<ApiExample file="FluentLayerExamples.java" region="branchMultiply" />

<ApiExample file="FluentLayerExamples.java" region="branchStack" />

## Per-call fluent catalogue

Every fragment initializes its own input boundary and operation parameters. Comments describe symbolic shapes and mathematical meanings, not downloaded runtime values. The factory chapters explain equations and detailed frontend admission. Array configuration is copied when the fluent method is called; mutating the caller's array later cannot change future builds. Negative axes use the corresponding frontend operation's normalization rules.

### identity() {#fluentIdentity}

Preserves the activation exactly, including dtype, without declaring state.

No explicit operation parameters; the current activation and model policy are inherited.

Returns this builder; the resulting symbolic descriptor in this example is FLOAT32[2,3]. Factory family: Activations.

<ApiExample file="FluentLayerExamples.java" region="fluentIdentity" />

### gelu() {#fluentGelu}

Applies exact erf-based Gaussian error linear activation elementwise.

No explicit operation parameters; the current activation and model policy are inherited.

Returns this builder; the resulting symbolic descriptor in this example is FLOAT32[2,3]. Factory family: Activations.

<ApiExample file="FluentLayerExamples.java" region="fluentGelu" />

### geluTanhApproximation() {#fluentGeluTanhApproximation}

Applies the tanh approximation of GELU, differentiating that approximation.

No explicit operation parameters; the current activation and model policy are inherited.

Returns this builder; the resulting symbolic descriptor in this example is FLOAT32[2,3]. Factory family: Activations.

<ApiExample file="FluentLayerExamples.java" region="fluentGeluTanhApproximation" />

### silu() {#fluentSilu}

Applies x times sigmoid(x) elementwise.

No explicit operation parameters; the current activation and model policy are inherited.

Returns this builder; the resulting symbolic descriptor in this example is FLOAT32[2,3]. Factory family: Activations.

<ApiExample file="FluentLayerExamples.java" region="fluentSilu" />

### softplus() {#fluentSoftplus}

Applies numerically stable log(1 + exp(x)) elementwise.

No explicit operation parameters; the current activation and model policy are inherited.

Returns this builder; the resulting symbolic descriptor in this example is FLOAT32[2,3]. Factory family: Activations.

<ApiExample file="FluentLayerExamples.java" region="fluentSoftplus" />

### leakyRelu(double negativeSlope) {#fluentLeakyRelu}

Applies x for positive values and negativeSlope times x otherwise.

- **negativeSlope**: finite activation coefficient; values must remain representable in the input work dtype.

Returns this builder; the resulting symbolic descriptor in this example is FLOAT32[2,3]. Factory family: Activations.

<ApiExample file="FluentLayerExamples.java" region="fluentLeakyRelu" />

### elu(double alpha) {#fluentElu}

Applies x for positive values and alpha times expm1(x) otherwise.

- **alpha**: finite activation coefficient; values must remain representable in the input work dtype.

Returns this builder; the resulting symbolic descriptor in this example is FLOAT32[2,3]. Factory family: Activations.

<ApiExample file="FluentLayerExamples.java" region="fluentElu" />

### softmax(int axis) {#fluentSoftmax}

Normalizes floating activations into probabilities along one axis.

- **axis**: normalization axis; negative values count from the end.

Returns this builder; the resulting symbolic descriptor in this example is FLOAT32[2,3]. Factory family: Activations.

<ApiExample file="FluentLayerExamples.java" region="fluentSoftmax" />

### logSoftmax(int axis) {#fluentLogSoftmax}

Computes stable log probabilities directly, not log of a rounded softmax.

- **axis**: normalization axis; negative values count from the end.

Returns this builder; the resulting symbolic descriptor in this example is FLOAT32[2,3]. Factory family: Activations.

<ApiExample file="FluentLayerExamples.java" region="fluentLogSoftmax" />

### reshape(Shape shape) {#fluentReshape}

Changes logical shape without prescribing physical device storage.

- **shape**: complete target logical shape, including any batch axes; element counts must agree.

Returns this builder; the resulting symbolic descriptor in this example is FLOAT32[3,2]. Factory family: Transforms.

<ApiExample file="FluentLayerExamples.java" region="fluentReshape" />

### reshape(long... dimensions) {#fluentReshapeExtents}

Changes logical shape using explicit static target extents.

- **dimensions**: complete nonnegative target extents, including any batch axes.

Returns this builder; the resulting symbolic descriptor in this example is FLOAT32[3,2]. Factory family: Transforms.

<ApiExample file="FluentLayerExamples.java" region="fluentReshapeExtents" />

### flatten(int startAxis, int endAxis) {#fluentFlatten}

Combines an inclusive range of logical axes, preserving all other dimensions.

- **startAxis**: first flattened axis, inclusive; negative values count from the end.
- **endAxis**: last flattened axis, inclusive; must not precede startAxis.

Returns this builder; the resulting symbolic descriptor in this example is FLOAT32[2,12]. Factory family: Transforms.

<ApiExample file="FluentLayerExamples.java" region="fluentFlatten" />

### permute(int... axes) {#fluentPermute}

Reorders logical axes; this is not a physical contiguity promise.

- **axes**: complete duplicate-free permutation of input axes, copied immediately.

Returns this builder; the resulting symbolic descriptor in this example is FLOAT32[3,2]. Factory family: Transforms.

<ApiExample file="FluentLayerExamples.java" region="fluentPermute" />

### squeeze(int axis) {#fluentSqueeze}

Removes one statically singleton axis.

- **axis**: statically singleton axis to remove; negative values count from the end.

Returns this builder; the resulting symbolic descriptor in this example is FLOAT32[2,3]. Factory family: Transforms.

<ApiExample file="FluentLayerExamples.java" region="fluentSqueeze" />

### expandDims(int axis) {#fluentExpandDims}

Inserts one singleton axis without changing logical values.

- **axis**: new singleton axis position in the output rank, with negative indexing allowed.

Returns this builder; the resulting symbolic descriptor in this example is FLOAT32[2,1,3]. Factory family: Transforms.

<ApiExample file="FluentLayerExamples.java" region="fluentExpandDims" />

### expand(Shape shape) {#fluentExpand}

Broadcasts activations to a target logical shape; gradients sum repeated contributions.

- **shape**: exact target shape; only singleton or leading axes may broadcast.

Returns this builder; the resulting symbolic descriptor in this example is FLOAT32[2,3]. Factory family: Transforms.

<ApiExample file="FluentLayerExamples.java" region="fluentExpand" />

### tile(long... repeats) {#fluentTile}

Repeats the activation along each axis.

- **repeats**: one positive repeat count per input axis, copied immediately.

Returns this builder; the resulting symbolic descriptor in this example is FLOAT32[2,6]. Factory family: Transforms.

<ApiExample file="FluentLayerExamples.java" region="fluentTile" />

### sliceAxis(int axis, long start, long end, long step) {#fluentSliceAxis}

Selects an end-exclusive strided slice along one axis.

- **axis**: axis to slice, with negative indexing allowed.
- **start**: inclusive slice start under frontend index normalization.
- **end**: exclusive slice end under frontend index normalization.
- **step**: nonzero strided traversal increment.

Returns this builder; the resulting symbolic descriptor in this example is FLOAT32[2,2]. Factory family: Transforms.

<ApiExample file="FluentLayerExamples.java" region="fluentSliceAxis" />

### pad(long[] before, long[] after, ScalarValue value) {#fluentPad}

Adds explicit constant padding around every axis.

- **before**: nonnegative padding before each axis, copied immediately.
- **after**: nonnegative padding after each axis, copied immediately.
- **value**: exact typed padding scalar; its dtype must match the activation.

Returns this builder; the resulting symbolic descriptor in this example is FLOAT32[2,5]. Factory family: Transforms.

<ApiExample file="FluentLayerExamples.java" region="fluentPad" />

### cast(DataType targetType) {#fluentCast}

Converts this activation only; it does not change parameter precision or global policy.

- **targetType**: explicit output dtype; conversion and gradient rules are those of Tensor.cast.

Returns this builder; the resulting symbolic descriptor in this example is FLOAT16[2,3]. Factory family: Transforms.

<ApiExample file="FluentLayerExamples.java" region="fluentCast" />

### sum(int[] axes, boolean keepDimensions) {#fluentSum}

Sums values over explicit axes.

- **axes**: reduction axes, copied immediately; negative axes follow frontend normalization.
- **keepDimensions**: whether reduced axes remain as singleton dimensions.

Returns this builder; the resulting symbolic descriptor in this example is FLOAT32[2,1]. Factory family: Reductions.

<ApiExample file="FluentLayerExamples.java" region="fluentSum" />

### sum(int axis, boolean keepDimensions) {#fluentSumAxis}

Sums values over explicit axes.

- **axis**: single reduction axis; negative values count from the end.
- **keepDimensions**: whether the reduced axis remains a singleton dimension.

Returns this builder; the resulting symbolic descriptor in this example is FLOAT32[2]. This convenience delegates to the explicit-axis-array overload.

<ApiExample file="FluentLayerExamples.java" region="fluentSumAxis" />

### mean(int[] axes, boolean keepDimensions) {#fluentMean}

Averages floating values over explicit axes.

- **axes**: reduction axes, copied immediately; negative axes follow frontend normalization.
- **keepDimensions**: whether reduced axes remain as singleton dimensions.

Returns this builder; the resulting symbolic descriptor in this example is FLOAT32[2,1]. Factory family: Reductions.

<ApiExample file="FluentLayerExamples.java" region="fluentMean" />

### mean(int axis, boolean keepDimensions) {#fluentMeanAxis}

Averages floating values over explicit axes.

- **axis**: single reduction axis; negative values count from the end.
- **keepDimensions**: whether the reduced axis remains a singleton dimension.

Returns this builder; the resulting symbolic descriptor in this example is FLOAT32[2]. This convenience delegates to the explicit-axis-array overload.

<ApiExample file="FluentLayerExamples.java" region="fluentMeanAxis" />

### min(int[] axes, boolean keepDimensions) {#fluentMin}

Reduces minima; floating tied extrema share gradient contributions.

- **axes**: reduction axes, copied immediately; negative axes follow frontend normalization.
- **keepDimensions**: whether reduced axes remain as singleton dimensions.

Returns this builder; the resulting symbolic descriptor in this example is FLOAT32[2,1]. Factory family: Reductions.

<ApiExample file="FluentLayerExamples.java" region="fluentMin" />

### min(int axis, boolean keepDimensions) {#fluentMinAxis}

Reduces minima; floating tied extrema share gradient contributions.

- **axis**: single reduction axis; negative values count from the end.
- **keepDimensions**: whether the reduced axis remains a singleton dimension.

Returns this builder; the resulting symbolic descriptor in this example is FLOAT32[2]. This convenience delegates to the explicit-axis-array overload.

<ApiExample file="FluentLayerExamples.java" region="fluentMinAxis" />

### max(int[] axes, boolean keepDimensions) {#fluentMax}

Reduces maxima; floating tied extrema share gradient contributions.

- **axes**: reduction axes, copied immediately; negative axes follow frontend normalization.
- **keepDimensions**: whether reduced axes remain as singleton dimensions.

Returns this builder; the resulting symbolic descriptor in this example is FLOAT32[2,1]. Factory family: Reductions.

<ApiExample file="FluentLayerExamples.java" region="fluentMax" />

### max(int axis, boolean keepDimensions) {#fluentMaxAxis}

Reduces maxima; floating tied extrema share gradient contributions.

- **axis**: single reduction axis; negative values count from the end.
- **keepDimensions**: whether the reduced axis remains a singleton dimension.

Returns this builder; the resulting symbolic descriptor in this example is FLOAT32[2]. This convenience delegates to the explicit-axis-array overload.

<ApiExample file="FluentLayerExamples.java" region="fluentMaxAxis" />

### prod(int[] axes, boolean keepDimensions) {#fluentProd}

Multiplies values over explicit axes.

- **axes**: reduction axes, copied immediately; negative axes follow frontend normalization.
- **keepDimensions**: whether reduced axes remain as singleton dimensions.

Returns this builder; the resulting symbolic descriptor in this example is FLOAT32[2,1]. Factory family: Reductions.

<ApiExample file="FluentLayerExamples.java" region="fluentProd" />

### prod(int axis, boolean keepDimensions) {#fluentProdAxis}

Multiplies values over explicit axes.

- **axis**: single reduction axis; negative values count from the end.
- **keepDimensions**: whether the reduced axis remains a singleton dimension.

Returns this builder; the resulting symbolic descriptor in this example is FLOAT32[2]. This convenience delegates to the explicit-axis-array overload.

<ApiExample file="FluentLayerExamples.java" region="fluentProdAxis" />

### logSumExp(int[] axes, boolean keepDimensions) {#fluentLogSumExp}

Computes a stable log of summed exponentials over explicit axes.

- **axes**: reduction axes, copied immediately; negative axes follow frontend normalization.
- **keepDimensions**: whether reduced axes remain as singleton dimensions.

Returns this builder; the resulting symbolic descriptor in this example is FLOAT32[2,1]. Factory family: Reductions.

<ApiExample file="FluentLayerExamples.java" region="fluentLogSumExp" />

### logSumExp(int axis, boolean keepDimensions) {#fluentLogSumExpAxis}

Computes a stable log of summed exponentials over explicit axes.

- **axis**: single reduction axis; negative values count from the end.
- **keepDimensions**: whether the reduced axis remains a singleton dimension.

Returns this builder; the resulting symbolic descriptor in this example is FLOAT32[2]. This convenience delegates to the explicit-axis-array overload.

<ApiExample file="FluentLayerExamples.java" region="fluentLogSumExpAxis" />

### variance(int[] axes, boolean keepDimensions) {#fluentVariance}

Computes population variance over explicit axes, with correction zero.

- **axes**: reduction axes, copied immediately; negative axes follow frontend normalization.
- **keepDimensions**: whether reduced axes remain as singleton dimensions.

Returns this builder; the resulting symbolic descriptor in this example is FLOAT32[2,1]. Factory family: Reductions.

<ApiExample file="FluentLayerExamples.java" region="fluentVariance" />

### variance(int axis, boolean keepDimensions) {#fluentVarianceAxis}

Computes population variance over explicit axes, with correction zero.

- **axis**: single reduction axis; negative values count from the end.
- **keepDimensions**: whether the reduced axis remains a singleton dimension.

Returns this builder; the resulting symbolic descriptor in this example is FLOAT32[2]. This convenience delegates to the explicit-axis-array overload.

<ApiExample file="FluentLayerExamples.java" region="fluentVarianceAxis" />

### standardDeviation(int[] axes, boolean keepDimensions) {#fluentStandardDeviation}

Computes population standard deviation over explicit axes, with correction zero.

- **axes**: reduction axes, copied immediately; negative axes follow frontend normalization.
- **keepDimensions**: whether reduced axes remain as singleton dimensions.

Returns this builder; the resulting symbolic descriptor in this example is FLOAT32[2,1]. Factory family: Reductions.

<ApiExample file="FluentLayerExamples.java" region="fluentStandardDeviation" />

### standardDeviation(int axis, boolean keepDimensions) {#fluentStandardDeviationAxis}

Computes population standard deviation over explicit axes, with correction zero.

- **axis**: single reduction axis; negative values count from the end.
- **keepDimensions**: whether the reduced axis remains a singleton dimension.

Returns this builder; the resulting symbolic descriptor in this example is FLOAT32[2]. This convenience delegates to the explicit-axis-array overload.

<ApiExample file="FluentLayerExamples.java" region="fluentStandardDeviationAxis" />

### l1Norm(int[] axes, boolean keepDimensions) {#fluentL1Norm}

Sums floating absolute values over explicit axes.

- **axes**: reduction axes, copied immediately; negative axes follow frontend normalization.
- **keepDimensions**: whether reduced axes remain as singleton dimensions.

Returns this builder; the resulting symbolic descriptor in this example is FLOAT32[2,1]. Factory family: Reductions.

<ApiExample file="FluentLayerExamples.java" region="fluentL1Norm" />

### l1Norm(int axis, boolean keepDimensions) {#fluentL1NormAxis}

Sums floating absolute values over explicit axes.

- **axis**: single reduction axis; negative values count from the end.
- **keepDimensions**: whether the reduced axis remains a singleton dimension.

Returns this builder; the resulting symbolic descriptor in this example is FLOAT32[2]. This convenience delegates to the explicit-axis-array overload.

<ApiExample file="FluentLayerExamples.java" region="fluentL1NormAxis" />

### l2Norm(int[] axes, boolean keepDimensions) {#fluentL2Norm}

Computes square root of summed squares over explicit axes.

- **axes**: reduction axes, copied immediately; negative axes follow frontend normalization.
- **keepDimensions**: whether reduced axes remain as singleton dimensions.

Returns this builder; the resulting symbolic descriptor in this example is FLOAT32[2,1]. Factory family: Reductions.

<ApiExample file="FluentLayerExamples.java" region="fluentL2Norm" />

### l2Norm(int axis, boolean keepDimensions) {#fluentL2NormAxis}

Computes square root of summed squares over explicit axes.

- **axis**: single reduction axis; negative values count from the end.
- **keepDimensions**: whether the reduced axis remains a singleton dimension.

Returns this builder; the resulting symbolic descriptor in this example is FLOAT32[2]. This convenience delegates to the explicit-axis-array overload.

<ApiExample file="FluentLayerExamples.java" region="fluentL2NormAxis" />

### globalAveragePool1d() {#fluentGlobalAveragePool1d}

Averages all channel-first spatial axes, retaining batch and channel.

No explicit operation parameters; the current activation and model policy are inherited.

Returns this builder; the resulting symbolic descriptor in this example is FLOAT32[2,3]. Factory family: Pooling.

<ApiExample file="FluentLayerExamples.java" region="fluentGlobalAveragePool1d" />

### globalMaxPool1d() {#fluentGlobalMaxPool1d}

Takes maxima over all channel-first spatial axes, retaining batch and channel.

No explicit operation parameters; the current activation and model policy are inherited.

Returns this builder; the resulting symbolic descriptor in this example is FLOAT32[2,3]. Factory family: Pooling.

<ApiExample file="FluentLayerExamples.java" region="fluentGlobalMaxPool1d" />

### globalAveragePool2d() {#fluentGlobalAveragePool2d}

Averages all channel-first spatial axes, retaining batch and channel.

No explicit operation parameters; the current activation and model policy are inherited.

Returns this builder; the resulting symbolic descriptor in this example is FLOAT32[2,3]. Factory family: Pooling.

<ApiExample file="FluentLayerExamples.java" region="fluentGlobalAveragePool2d" />

### globalMaxPool2d() {#fluentGlobalMaxPool2d}

Takes maxima over all channel-first spatial axes, retaining batch and channel.

No explicit operation parameters; the current activation and model policy are inherited.

Returns this builder; the resulting symbolic descriptor in this example is FLOAT32[2,3]. Factory family: Pooling.

<ApiExample file="FluentLayerExamples.java" region="fluentGlobalMaxPool2d" />

### globalAveragePool3d() {#fluentGlobalAveragePool3d}

Averages all channel-first spatial axes, retaining batch and channel.

No explicit operation parameters; the current activation and model policy are inherited.

Returns this builder; the resulting symbolic descriptor in this example is FLOAT32[2,3]. Factory family: Pooling.

<ApiExample file="FluentLayerExamples.java" region="fluentGlobalAveragePool3d" />

### globalMaxPool3d() {#fluentGlobalMaxPool3d}

Takes maxima over all channel-first spatial axes, retaining batch and channel.

No explicit operation parameters; the current activation and model policy are inherited.

Returns this builder; the resulting symbolic descriptor in this example is FLOAT32[2,3]. Factory family: Pooling.

<ApiExample file="FluentLayerExamples.java" region="fluentGlobalMaxPool3d" />

### select(int axis, long index) {#fluentSelect}

Selects one coordinate and removes its axis.

- **axis**: axis whose selected coordinate is removed.
- **index**: coordinate along that axis; negative normalization follows frontend rules.

Returns this builder; the resulting symbolic descriptor in this example is FLOAT32[2]. Factory family: Selection.

<ApiExample file="FluentLayerExamples.java" region="fluentSelect" />

### gather(String indicesInput, int axis) {#fluentGather}

Indexes activation data using an explicit named integral runtime input.

- **indicesInput**: name of a declared integral runtime auxiliary input.
- **axis**: data axis to index, with negative indexing allowed.

Returns this builder; the resulting symbolic descriptor in this example is FLOAT32[2,2]. Factory family: Selection.

<ApiExample file="FluentLayerExamples.java" region="fluentGather" />

### gatherElements(String indicesInput, int axis) {#fluentGatherElements}

Indexes activation data using an explicit named integral runtime input.

- **indicesInput**: name of a declared integral runtime auxiliary input.
- **axis**: data axis to index, with negative indexing allowed.

Returns this builder; the resulting symbolic descriptor in this example is FLOAT32[2,2]. Factory family: Selection.

<ApiExample file="FluentLayerExamples.java" region="fluentGatherElements" />

### gatherNd(String indicesInput, int batchDimensions) {#fluentGatherNd}

Indexes coordinate tuples using an explicit named integral runtime input.

- **indicesInput**: name of a declared integral runtime coordinate-tuple input.
- **batchDimensions**: number of common leading batch dimensions in data and indices.

Returns this builder; the resulting symbolic descriptor in this example is FLOAT32[1]. Factory family: Selection.

<ApiExample file="FluentLayerExamples.java" region="fluentGatherNd" />

### oneHot(long depth) {#fluentOneHot}

Appends a Boolean indicator axis to integral class IDs.

- **depth**: positive class-axis size appended to the integral activation shape.

Returns this builder; the resulting symbolic descriptor in this example is BOOL[2,3,4]. Factory family: Selection.

<ApiExample file="FluentLayerExamples.java" region="fluentOneHot" />

### argMax(int axis, boolean keepDimensions) {#fluentArgMax}

Returns nondifferentiable INT64 extremum indices.

- **axis**: numeric axis along which to choose the first tied extremum.
- **keepDimensions**: whether the selected axis remains as a singleton dimension.

Returns this builder; the resulting symbolic descriptor in this example is INT64[2,1]. Factory family: Selection.

<ApiExample file="FluentLayerExamples.java" region="fluentArgMax" />

### argMin(int axis, boolean keepDimensions) {#fluentArgMin}

Returns nondifferentiable INT64 extremum indices.

- **axis**: numeric axis along which to choose the first tied extremum.
- **keepDimensions**: whether the selected axis remains as a singleton dimension.

Returns this builder; the resulting symbolic descriptor in this example is INT64[2,1]. Factory family: Selection.

<ApiExample file="FluentLayerExamples.java" region="fluentArgMin" />

### topKValues(long k, int axis) {#fluentTopKValues}

Selects the values port of a largest, sorted TopK; gradients follow selected values.

- **k**: number of largest elements selected along the axis.
- **axis**: axis along which elements are ranked.

Returns this builder; the resulting symbolic descriptor in this example is FLOAT32[2,2]. Factory family: Selection.

<ApiExample file="FluentLayerExamples.java" region="fluentTopKValues" />

### topKIndices(long k, int axis) {#fluentTopKIndices}

Selects the nondifferentiable INT64 index port of a largest, sorted TopK.

- **k**: number of largest elements selected along the axis.
- **axis**: axis along which elements are ranked.

Returns this builder; the resulting symbolic descriptor in this example is INT64[2,2]. Factory family: Selection.

<ApiExample file="FluentLayerExamples.java" region="fluentTopKIndices" />

### zerosLike() {#fluentZerosLike}

Returns typed zeros matching the activation descriptor, not its values.

No explicit operation parameters; the current activation and model policy are inherited.

Returns this builder; the resulting symbolic descriptor in this example is FLOAT32[2,3]. Factory family: Constants.

<ApiExample file="FluentLayerExamples.java" region="fluentZerosLike" />

### onesLike() {#fluentOnesLike}

Returns typed ones matching the activation descriptor, not its values.

No explicit operation parameters; the current activation and model policy are inherited.

Returns this builder; the resulting symbolic descriptor in this example is FLOAT32[2,3]. Factory family: Constants.

<ApiExample file="FluentLayerExamples.java" region="fluentOnesLike" />

### full(Shape shape, ScalarValue value) {#fluentFull}

Replaces the activation with an explicitly shaped constant fill.

- **shape**: complete constant output shape, independent of activation values.
- **value**: typed constant fill whose dtype becomes the output dtype.

Returns this builder; the resulting symbolic descriptor in this example is FLOAT32[2,3]. Factory family: Constants.

<ApiExample file="FluentLayerExamples.java" region="fluentFull" />

### iota(Shape shape, int axis, DataType type) {#fluentIota}

Replaces the activation with an integer coordinate grid.

- **shape**: complete constant output shape.
- **axis**: axis along which zero-based integer coordinates vary.
- **type**: coordinate dtype, INT32 or INT64.

Returns this builder; the resulting symbolic descriptor in this example is INT64[2,3]. Factory family: Constants.

<ApiExample file="FluentLayerExamples.java" region="fluentIota" />

## Discrete outputs, precision and execution

Named gather indices are actual auxiliary runtime inputs, after the primary activation (and the existing shared scan-length input where applicable), not captured leaves or copied constant host values. TopK factories return both values and indices. The explicit topKValues and topKIndices fluent methods select the requested port without silently discarding an ambiguous tuple. Index outputs and one-hot class decisions are discrete; floating gather values accumulate gradients at repeated indices.

A cast changes only that activation; it neither changes stored parameter dtype nor rewrites the model's precision policy. Constants such as zerosLike do not depend on input element values. Large externally supplied tables remain [model state](../../guides/tensors-and-state.md), not huge literal nodes. Global pooling follows the existing channel-first spatial convention and removes only spatial axes, yielding [batch,channels].

FluentLayerExamples.verify() compiles representative fork outputs, common-input gradients and global pooling through real XLA CPU and IREE CPU runtimes; it also exercises named runtime gather indices. Family examples provide additional activation, transform, reduction, index and shared-state numerical probes. Passing a source/build check alone does not prove backend execution. See [verification practice](../../development/verifying-changes.md).

## Related topics

- [NN catalogue](index.md) and [model lifecycle](models.md)
- [Activations, shape transforms and constants](activation-transforms.md)
- [Reductions, pooling and selection](reduction-selection.md)
- [Reusable branching factories](branching.md) and [conditional/loop models](structured.md)
- [Adding a layer](../../development/adding-layer.md)
- [Public Java API](../api/index.md)
