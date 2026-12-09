<!-- docusaurus
title: Shape transforms, slicing and composition
-->

# Shape transforms, slicing and composition

Choose a transform based on what should change:

| If you need to… | Use |
| --- | --- |
| Change rank, logical shape, or axis order | [Shape and axis reordering](shape-reordering.md) |
| Take a region or return a tensor with an updated region | [Slicing and functional updates](slicing-updates.md) |
| Add a border, repeat data, or combine tensors | [Padding, repetition and joining](padding-joining.md) |

These are [logical coordinate maps](concepts.md#shape), not mutable views or storage copies. They preserve dtype and generally accept every dtype except where numeric additive updates are required. `contiguous` is a logical marker, not a physical-stride or allocation guarantee.

## Shape and coordinate maps

Use [`reshape`](shape-reordering.md#reshape) to preserve logical linear order, or [`permute`](shape-reordering.md#permute) to move entire axes.

## Slices and functional updates

Use [`slice`](slicing-updates.md#slice) for exclusive endpoints, [`sliceByLength`](slicing-updates.md#sliceByLength) for explicit lengths, or [`sliceUpdate`](slicing-updates.md#sliceUpdate) to replace a region without mutating the base.

## Padding, repetition and joining

Use [`concat`](padding-joining.md#concat) to join along an existing axis or [`stack`](padding-joining.md#stack) to add a new axis enumerating the inputs.

## Implementation and limits

[TransformOps](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/TransformOps.java), [CompositionOps](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/CompositionOps.java), [IndexInference](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/operation/IndexInference.java), and [ShapeTransforms](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/shape/ShapeTransforms.java) are the source contracts. Symbolic shape acceptance does not promise a runtime-dynamic allocation backend: concrete specialization must satisfy retained equalities and bounds. Checked long overflow is an error even before device allocation.

Construction errors concern metadata and operation configuration; runtime value-domain and backend requirements still apply.

## Complete operation and overload catalogue

Follow an operation for its descriptions, overloads, and examples.


### [addSlice](slicing-updates.md#addSlice) {#addSlice}

### [concat](padding-joining.md#concat) {#concat}

### [contiguous](shape-reordering.md#contiguous) {#contiguous}

### [cropToShape](slicing-updates.md#cropToShape) {#cropToShape}

### [expand](shape-reordering.md#expand) {#expand}

### [expandDims](shape-reordering.md#expandDims) {#expandDims}

### [flip](slicing-updates.md#flip) {#flip}

### [pad](padding-joining.md#pad) {#pad}

### [permute](shape-reordering.md#permute) {#permute}

### [reshape](shape-reordering.md#reshape) {#reshape}

### [slice](slicing-updates.md#slice) {#slice}

### [sliceAxis](slicing-updates.md#sliceAxis) {#sliceAxis}

### [sliceByLength](slicing-updates.md#sliceByLength) {#sliceByLength}

### [sliceUpdate](slicing-updates.md#sliceUpdate) {#sliceUpdate}

### [squeeze](shape-reordering.md#squeeze) {#squeeze}

### [stack](padding-joining.md#stack) {#stack}

### [tile](padding-joining.md#tile) {#tile}

### [transpose](shape-reordering.md#transpose) {#transpose}

### [unstack](padding-joining.md#unstack) {#unstack}

## Related topics

- [Frontend index and all operation names](index.md)
- [Dtype, shapes, precision and casting](concepts.md)
- [Supporting public API members](support-api.md)
- [Backend constraints](../../backends/index.md)
