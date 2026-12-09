<!-- docusaurus
title: Image processing
-->

# Image processing

Use `io.github.pho001.synaptik.image` (`synaptik-image`) to resample supplied pixels, build sampling grids or process detections. The calls build symbolic tensor expressions. Use the [data reader reference](../data/readers.md) to decode files and [Execution](../../guides/execution.md) to run graphs on an installed [backend](../../backends/index.md).

## Resize along selected axes

[`Resize.resize`](../../../image/src/main/java/io/github/pho001/synaptik/image/Resize.java) builds a separable resampling operation. The short form resizes **all axes**; for NCHW images use the explicit axes overload to preserve batch and channels. Controls are ordered to match the axes list, not sorted by axis number.

| Target | When to use it |
| --- | --- |
| `Resize.sizes(long...)` or `Resize.sizes(Tensor)` | Choose output extents, literally or from an INT64 vector. |
| `Resize.scales(float...)` or `Resize.scales(Tensor)` | Supply nominal scales, literally or from a FLOAT32 vector. Positive fractions downsample. `upscales(Tensor)` additionally rejects factors below one. |
| `Resize.descriptorSizes(vector, dimensions)` | Use when you can prove that the INT64 vector computes exactly those dimensions; this avoids specializing on the vector contents. |

Use `Resize.plan(...)` when you also need the new extents that require runtime graph staging.

[`ResizeOptions`](../../../image/src/main/java/io/github/pho001/synaptik/image/ResizeOptions.java) separates interpolation (`NEAREST`, `LINEAR`, `CUBIC`) from coordinate mapping and nearest tie-breaking. `defaults()` is nearest, half-pixel coordinates, ties toward the smaller source index, and independent sizes (`STRETCH`). With requested sizes, `NOT_LARGER` and `NOT_SMALLER` choose a uniform nominal scale bounded by the request. An empty source axis must stay empty. Antialiasing applies only to linear or cubic interpolation. In `TF_CROP`, a crop vector contains all starts followed by all ends, in selected-axis order; coordinates outside `[0,1]` are allowed. An absent or empty crop vector uses the full extent. [`ResizeGeometry`](../../../image/src/main/java/io/github/pho001/synaptik/image/ResizeGeometry.java) exposes the geometry calculations for concrete host-side controls.

```java
var x = Tensor.input(DataType.FLOAT32, Shape.of(1, 1, 1, 3));
var y = Resize.resize(x, Resize.sizes(6), Optional.empty(), ResizeOptions.defaults(), -1);
```

For `[10, 20, 30]` along the last axis, `y` has shape `[1, 1, 1, 6]` and values `[10, 10, 20, 20, 30, 30]`. `Optional` is from `java.util`. Use [polymorphic execution](../../guides/execution.md#shape-polymorphism-is-specialization) for value-dependent output shapes.

## Grids and layout

| Call in [`Image`](../../../image/src/main/java/io/github/pho001/synaptik/image/Image.java) | Geometry and result |
| --- | --- |
| `gridSample(input, grid, mode, padding, alignCorners)` | `[N,C,spatial...]` plus a floating `[N,outSpatial...,spatialRank]` grid yields `[N,C,outSpatial...]`. Coordinates within a tuple run from the last spatial axis to the first: `(x,y)` for NCHW. `alignCorners` distinguishes corner-pixel centers from outer edges. `GridSampleOps.Mode` selects nearest, linear or cubic; `Padding` selects zeros, border or reflection. |
| `affineGrid(theta, batch, spatial, alignCorners)` | Generate a normalized grid from batched affine matrices and descriptor extents. A second overload takes INT64 runtime sizes `[N,C,spatial...]` and an explicit spatial rank. Use the same `alignCorners` setting in the sampler. |
| `centerCropPad(input, sizes, axes...)` | Center-crop or zero-pad to literal or runtime sizes. An odd difference puts the extra cell at the end. No axes means all axes. |
| `depthToSpace` / `spaceToDepth` | Rearrange NCHW channels and square spatial blocks. The block size is positive; `depthToSpace` divides `C` by its square, while `spaceToDepth` divides both `H` and `W` by the block size. `ChannelPacking` chooses channel-first or block-first ordering within the rearrangement. |
| `foldColumns(columns, imageSize, blockSize, padding, strides, dilations)` | Fold window columns back into a channels-first image. Overlapping contributors are added, not averaged. |

## Regions and detections

- `roiAlign` takes NCHW data, `[R,4]` boxes `(x1,y1,x2,y2)` and `[R]` INT64 batch indices. It returns pooled `[R,C,outputHeight,outputWidth]`. A zero sampling ratio derives the lattice per box. Average mode averages bilinear samples; max mode takes the maximum weighted corner contribution.
- `maxRoiPool` pools NCHW regions over rounded bins instead of bilinearly sampling a grid.
- `nonMaxSuppression` takes FLOAT32 boxes `[batch,boxes,4]` and scores `[batch,classes,boxes]`. Coordinates are `[y1,x1,y2,x2]` or `[x,y,width,height]` with `centerPointBox`. It returns data-dependent INT64 rows `[batch,class,box]` in batch/class and descending score order, with equal scores favoring the lower box index. An optional score cutoff admits only scores strictly greater than it; overlaps suppress only when IoU is strictly greater than the threshold. This operation belongs in the root graph.

See the [resize tests](../../../image/src/test/java/io/github/pho001/synaptik/image/ResizeTest.java), [grid sampler tests](../../../image/src/test/java/io/github/pho001/synaptik/image/GridSampleTest.java) and the separate [ONNX compatibility reference](../../extensions/onnx-compatibility.md) for export and backend qualifications.
