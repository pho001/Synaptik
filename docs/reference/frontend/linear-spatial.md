<!-- docusaurus
title: Matrix products, convolution, pooling and windows
-->

# Matrix products, convolution, pooling and windows

Choose by what the result should represent:

| If you need… | Use |
| --- | --- |
| A vector or matrix product, or an affine map with optional bias | [Matrix products and affine maps](linear-algebra.md) |
| Weighted spatial windows, window maxima, or window averages | [Convolution and pooling](convolution-pooling.md) |
| Individual windows or their summed contributions | [Window extraction and overlap-add](windows.md) |

See [dtype and shape rules](concepts.md) for the shared frontend conventions.

## Matmul and affine maps

Use [`matmul`](linear-algebra.md#matmul) for a contraction and [`linear`](linear-algebra.md#linear) for weight-plus-optional-bias with explicit feature dimensions.

## Spatial geometry and output-size equation

See [spatial geometry](convolution-pooling.md#spatial-geometry-and-output-size-equation) for how stride, dilation and padding determine output extents.

### Convolution

See [grouped cross-correlation](convolution-pooling.md#convolution) for channel and weight layout.

### Pooling

See [max and average pooling](convolution-pooling.md#pooling) for window coverage, divisors and cotangents.

## Window extraction and overlap-add

See [window extraction and overlap-add](windows.md) for extracting windows and accumulating their contributions.

## Implementation and backend qualifications

See [LinearOps](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/LinearOps.java), [ConvolutionOps](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/ConvolutionOps.java), [PoolingOps](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/PoolingOps.java), [WindowOps](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/WindowOps.java) and [SpatialInference](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/operation/SpatialInference.java). Autocast inserts explicit casts at selected factories; compiler/device support still constrains dtype, geometry and empty-domain execution. No frontend method promises a Java fallback when native lowering is unavailable.

Construction errors concern metadata and operation configuration; runtime value-domain and backend requirements still apply.

## Complete operation and overload catalogue

Follow an operation for its overloads and examples.

### [averagePool1d](convolution-pooling.md#averagePool1d) {#averagePool1d}

### [averagePool2d](convolution-pooling.md#averagePool2d) {#averagePool2d}

### [averagePool3d](convolution-pooling.md#averagePool3d) {#averagePool3d}

### [conv1d](convolution-pooling.md#conv1d) {#conv1d}

### [conv2d](convolution-pooling.md#conv2d) {#conv2d}

### [conv3d](convolution-pooling.md#conv3d) {#conv3d}

### [fold2d](windows.md#fold2d) {#fold2d}

### [fold3d](windows.md#fold3d) {#fold3d}

### [foldAxis](windows.md#foldAxis) {#foldAxis}

### [linear](linear-algebra.md#linear) {#linear}

### [matmul](linear-algebra.md#matmul) {#matmul}

### [maxPool1d](convolution-pooling.md#maxPool1d) {#maxPool1d}

### [maxPool2d](convolution-pooling.md#maxPool2d) {#maxPool2d}

### [maxPool3d](convolution-pooling.md#maxPool3d) {#maxPool3d}

### [unfold](windows.md#unfold) {#unfold}

### [unfold2d](windows.md#unfold2d) {#unfold2d}

### [unfold3d](windows.md#unfold3d) {#unfold3d}

## Related topics

- [Frontend index and all operation names](index.md)
- [Dtype, shapes, precision and casting](concepts.md)
- [Supporting public API members](support-api.md)
- [Backend constraints](../../backends/index.md)
