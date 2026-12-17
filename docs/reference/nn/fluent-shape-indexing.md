<!-- docusaurus
title: Fluent shapes, indexing and constants
-->

# Fluent shapes, indexing and constants

Reshape the current activation, select values or indices, or replace it with a constant. These calls return the same builder; the descriptors below show each example’s symbolic output. See [transforms and constants](activation-transforms.md), [selection](reduction-selection.md#selection-and-discrete-boundaries), and the [shared builder rules](fluent-families.md#per-call-fluent-catalogue).

## Edit a saved model

In an authored V22 model, `ModelRevision` can edit a transform by its use UUID. `withTransformShape` accepts a typed `Shape`, including symbolic dimensions. Use `withTransformAxes`, `withSliceRange`, `withTileRepeats`, `withPadding`, or `withCastType` for the corresponding settings. `withFillValue` takes a `ScalarValue` so values such as large INT64 integers and floating-point bit patterns do not pass through decimal or floating-point conversion.

`full` has its own target shape. `zerosLike` and `onesLike` follow the shape and dtype of their reference, not its values; `withDescriptorReference` can change this reference without adding a data operand or gradient path. Reopen the edited file with `ModelRevision.open` to edit the same UUID again. Older artifacts without the corresponding authored anchors may not support these edits. ONNX exports the resulting computation, not the editable reference or UUID.

## Shape and dtype

### reshape(Shape shape) {#fluentReshape}

Pass a `Shape` when the target is already expressed as a logical descriptor. Reshape does not prescribe physical storage.

- **shape**: complete target logical shape, including any batch axes; element counts must agree.

Example output: `FLOAT32[3,2]`.

<ApiExample file="FluentLayerExamples.java" region="fluentReshape" />

### reshape(long... dimensions) {#fluentReshapeExtents}

Pass static extents directly when the target is known at the call site (e.g. `reshape(3, 2)`).

- **dimensions**: complete nonnegative target extents, including any batch axes.

Example output: `FLOAT32[3,2]`.

<ApiExample file="FluentLayerExamples.java" region="fluentReshapeExtents" />

### flatten(int startAxis, int endAxis) {#fluentFlatten}

Combines an inclusive range of logical axes, preserving all other dimensions.

- **startAxis**: first flattened axis, inclusive; negative values count from the end.
- **endAxis**: last flattened axis, inclusive; must not precede startAxis.

Example output: `FLOAT32[2,12]`.

<ApiExample file="FluentLayerExamples.java" region="fluentFlatten" />

### permute(int... axes) {#fluentPermute}

Reorders logical axes; this is not a physical contiguity promise.

- **axes**: complete duplicate-free permutation of input axes, copied immediately.

Example output: `FLOAT32[3,2]`.

<ApiExample file="FluentLayerExamples.java" region="fluentPermute" />

### squeeze(int axis) {#fluentSqueeze}

Removes one statically singleton axis.

- **axis**: statically singleton axis to remove; negative values count from the end.

Example output: `FLOAT32[2,3]`.

<ApiExample file="FluentLayerExamples.java" region="fluentSqueeze" />

### expandDims(int axis) {#fluentExpandDims}

Inserts one singleton axis without changing logical values.

- **axis**: new singleton axis position in the output rank, with negative indexing allowed.

Example output: `FLOAT32[2,1,3]`.

<ApiExample file="FluentLayerExamples.java" region="fluentExpandDims" />

### expand(Shape shape) {#fluentExpand}

Broadcasts activations to a target logical shape; gradients sum repeated contributions.

- **shape**: exact target shape; only singleton or leading axes may broadcast.

Example output: `FLOAT32[2,3]`.

<ApiExample file="FluentLayerExamples.java" region="fluentExpand" />

### tile(long... repeats) {#fluentTile}

Repeats the activation along each axis.

- **repeats**: one nonnegative repeat count per input axis, copied immediately.

Example output: `FLOAT32[2,6]`.

<ApiExample file="FluentLayerExamples.java" region="fluentTile" />

### sliceAxis(int axis, long start, long end, long step) {#fluentSliceAxis}

Selects an end-exclusive strided slice along one axis.

- **axis**: axis to slice, with negative indexing allowed.
- **start**: inclusive slice start under frontend index normalization.
- **end**: exclusive slice end under frontend index normalization.
- **step**: nonzero strided traversal increment.

Example output: `FLOAT32[2,2]`.

<ApiExample file="FluentLayerExamples.java" region="fluentSliceAxis" />

### pad(long[] before, long[] after, ScalarValue value) {#fluentPad}

Adds explicit constant padding around every axis.

- **before**: nonnegative padding before each axis, copied immediately.
- **after**: nonnegative padding after each axis, copied immediately.
- **value**: exact typed padding scalar; its dtype must match the activation.

Example output: `FLOAT32[2,5]`.

<ApiExample file="FluentLayerExamples.java" region="fluentPad" />

### cast(DataType targetType) {#fluentCast}

Converts this activation only; it does not change parameter precision or global policy.

- **targetType**: explicit output dtype; conversion and gradient rules are those of Tensor.cast.

Example output: `FLOAT16[2,3]`.

<ApiExample file="FluentLayerExamples.java" region="fluentCast" />

## Selection and constants

Gather operations take a named integral auxiliary declared on the builder; feed it at its declared position in the [ordered model boundary](models.md#declaration-initialization-execution). Floating cotangents accumulate at repeated indices.

| Want | Choose |
| --- | --- |
| One fixed coordinate; remove its axis | `select` |
| Replace one axis with an index tensor’s shape | `gather` |
| Choose one value per index element, preserving index shape | `gatherElements` |
| Index by coordinate tuples, optionally sharing batch axes | `gatherNd` |
| Largest sorted values, with gradients through those values | `topKValues` |
| Original INT64 positions of the largest sorted values | `topKIndices` |

The TopK factory returns both ports; a builder step takes one. Index outputs and one-hot class decisions are discrete.

Constants such as `zerosLike` do not depend on input element values. Keep large externally supplied tables as [model state](../../guides/tensors-and-state.md), not large literal nodes.

### select(int axis, long index) {#fluentSelect}

Selects one coordinate and removes its axis.

- **axis**: axis whose selected coordinate is removed.
- **index**: coordinate along that axis; negative normalization follows frontend rules.

Example output: `FLOAT32[2]`.

<ApiExample file="FluentLayerExamples.java" region="fluentSelect" />

### gather(String indicesInput, int axis) {#fluentGather}

Replaces the selected data axis with the entire shape of the runtime index tensor.

- **indicesInput**: name of a declared integral runtime auxiliary input.
- **axis**: data axis to index, with negative indexing allowed.

Example output: `FLOAT32[2,2]`.

<ApiExample file="FluentLayerExamples.java" region="fluentGather" />

### gatherElements(String indicesInput, int axis) {#fluentGatherElements}

Takes one index per output element. The index tensor determines the output shape. Its non-selected extents can be smaller than or equal to the corresponding data extents.

- **indicesInput**: name of a declared integral runtime auxiliary input.
- **axis**: data axis to index, with negative indexing allowed.

Example output: `FLOAT32[2,2]`.

<ApiExample file="FluentLayerExamples.java" region="fluentGatherElements" />

### gatherNd(String indicesInput, int batchDimensions) {#fluentGatherNd}

Indexes coordinate tuples using an explicit named integral runtime input.

- **indicesInput**: name of a declared integral runtime coordinate-tuple input.
- **batchDimensions**: number of common leading batch dimensions in data and indices.

Example output: `FLOAT32[1]`.

<ApiExample file="FluentLayerExamples.java" region="fluentGatherNd" />

### oneHot(long depth) {#fluentOneHot}

Appends a Boolean indicator axis to integral class IDs.

- **depth**: positive class-axis size appended to the integral activation shape.

Example output: `BOOL[2,3,4]`.

<ApiExample file="FluentLayerExamples.java" region="fluentOneHot" />

### argMax(int axis, boolean keepDimensions) {#fluentArgMax}

Returns nondifferentiable INT64 extremum indices.

- **axis**: numeric axis along which to choose the first tied extremum.
- **keepDimensions**: whether the selected axis remains as a singleton dimension.

Example output: `INT64[2,1]`.

<ApiExample file="FluentLayerExamples.java" region="fluentArgMax" />

### argMin(int axis, boolean keepDimensions) {#fluentArgMin}

Returns nondifferentiable INT64 extremum indices.

- **axis**: numeric axis along which to choose the first tied extremum.
- **keepDimensions**: whether the selected axis remains as a singleton dimension.

Example output: `INT64[2,1]`.

<ApiExample file="FluentLayerExamples.java" region="fluentArgMin" />

### topKValues(long k, int axis) {#fluentTopKValues}

Selects the values port of a largest, sorted TopK; gradients follow selected values.

- **k**: number of largest elements selected along the axis.
- **axis**: axis along which elements are ranked.

Example output: `FLOAT32[2,2]`.

<ApiExample file="FluentLayerExamples.java" region="fluentTopKValues" />

### topKIndices(long k, int axis) {#fluentTopKIndices}

Selects the nondifferentiable INT64 index port of a largest, sorted TopK.

- **k**: number of largest elements selected along the axis.
- **axis**: axis along which elements are ranked.

Example output: `INT64[2,2]`.

<ApiExample file="FluentLayerExamples.java" region="fluentTopKIndices" />

### zerosLike() {#fluentZerosLike}

Returns typed zeros matching the activation descriptor, not its values.

No explicit operation parameters; the current activation and model policy are inherited.

Example output: `FLOAT32[2,3]`.

<ApiExample file="FluentLayerExamples.java" region="fluentZerosLike" />

### onesLike() {#fluentOnesLike}

Returns typed ones matching the activation descriptor, not its values.

No explicit operation parameters; the current activation and model policy are inherited.

Example output: `FLOAT32[2,3]`.

<ApiExample file="FluentLayerExamples.java" region="fluentOnesLike" />

### full(Shape shape, ScalarValue value) {#fluentFull}

Replaces the activation with an explicitly shaped constant fill.

- **shape**: complete constant output shape, independent of activation values.
- **value**: typed constant fill whose dtype becomes the output dtype.

Example output: `FLOAT32[2,3]`.

<ApiExample file="FluentLayerExamples.java" region="fluentFull" />

### iota(Shape shape, int axis, DataType type) {#fluentIota}

Replaces the activation with an integer coordinate grid.

- **shape**: complete constant output shape.
- **axis**: axis along which zero-based integer coordinates vary.
- **type**: coordinate dtype, INT32 or INT64.

Example output: `INT64[2,3]`.

<ApiExample file="FluentLayerExamples.java" region="fluentIota" />
