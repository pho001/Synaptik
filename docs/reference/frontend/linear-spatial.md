<!-- docusaurus
title: Matrix products, convolution, pooling and windows
-->

# Matrix products, convolution, pooling and windows

Prerequisites: [dtype/shape rules](concepts.md). Matrix products accept same-category numeric operands and promote within that category. Convolutions and pooling require floating operands. Spatial layouts are **channel first**: `[N,C,L]`, `[N,C,H,W]` or `[N,C,D,H,W]`; $N$ denotes batch, $C$ channels and the remaining symbols spatial extents. There is no automatic channels-last conversion.

## Matmul and affine maps

`matmul(right)` contracts the last left dimension with the second-last right dimension, or the only right dimension for a vector. Rank-zero operands are invalid. `[K]@[K]` yields scalar, `[M,K]@[K]` yields `[M]`, `[K]@[K,P]` yields `[P]`, and `[...,M,K]@[...,K,P]` yields broadcast batch shape plus `[M,P]`. Paired inner extents must agree, not broadcast. Unresolved batch dimensions are accepted only where an exact result can be derived; two unrelated symbolic batch extents can be rejected rather than guessed equal.

For matrices $A\in\mathbb R^{M\times K}$ and $B\in\mathbb R^{K\times P}$, $Y_{mp}=\sum_{k=0}^{K-1}A_{mk}B_{kp}$. With output cotangent $G$, input cotangents are $GB^T$ and $A^TG$, followed by batch unbroadcasting. Integral products have no floating gradient and use their integral operation domain.

`linear(weight[,bias])` uses a rank-two `[outFeatures,inFeatures]` weight and computes $Y=XW^T+b$. Input has rank at least one and its final extent equals `inFeatures`. Optional bias must be **exactly rank one**, `[outFeatures]`; a broadcast-compatible `[1,outFeatures]` bias is rejected. That vector is shared across all output prefix axes. The no-bias form omits addition. All supplied operands must be floating or all signed integral; same-category numeric promotion applies, subject to active autocast for floating operands. BOOL and mixed integral/floating operands are rejected.

<ApiExample file="FrontendExamples.java" region="linearAlgebra" />

## Spatial geometry and output-size equation

For one axis with input size $L$, kernel width $K$, symmetric padding $p$, stride $s>0$ and dilation $d>0$, effective kernel width is $K_{eff}=d(K-1)+1$ and the floor-mode output size is

$$O=\left\lfloor\frac{L+2p-K_{eff}}s\right\rfloor+1.$$

The calculation uses checked arithmetic and operation-specific validation; invalid/nonpositive windows are not silently repaired. Pool/window `ceilMode` chooses the corresponding ceiling geometry with its trailing-window boundary adjustment. Apply the equation independently on each spatial axis. Convolution kernel extents are positive and static; dynamic spatial extents retain supported symbolic output expressions.

`Conv1dAttrs`, `Conv2dAttrs`, `Conv3dAttrs` specify stride, padding, dilation and positive groups. Pool/window records additionally specify kernel size and ceil mode. Average pooling uses the fixed kernel element count, including padded positions; there is no countIncludePad or divisorOverride option in these records. Their constructors are documented in the [operation Javadocs](/api/java/io/github/pho001/synaptik/tensor/operation/package-summary.html).

### Convolution

`conv1d`, `conv2d`, and `conv3d` accept `(weight,geometry)` or `(weight,bias,geometry)`. For $G$ groups, weights are `[Cout,Cin/G,K...]`; both input/output channel counts must be divisible by $G$, and optional rank-one bias has `Cout` elements. Floating operands promote to a common floating dtype. This is cross-correlation, without reversing the kernel. In one dimension,

$$Y_{n,o,t}=b_o+\sum_{c\in group(o)}\sum_{j=0}^{K-1}X_{n,c,ts-p+jd}W_{o,c',j},$$

where $c'$ is the channel's group-local index and out-of-domain padded input contributes zero. Reverse mode computes convolution input/weight adjoints and sums bias cotangents over batch/spatial positions; groups and dilation remain part of the derivative geometry.

### Pooling

`maxPool1d/2d/3d(geometry)` keeps batch/channels and chooses a window maximum. Max pooling is nonsmooth: cotangents follow the implementation's selected maximum route; do not replace that rule with average-pooling gradients at ties. `averagePool1d/2d/3d` sums contributors (zero outside the input) and divides by the fixed full kernel element count, distributing cotangents back to included contributors with overlap accumulation. Padding, dilation and ceil mode affect coverage but do not switch to a valid-only divisor.

### Window extraction and overlap-add

`unfold(axis,size,step)` requires a static selected extent, positive size/step and a fitting window. It replaces that axis with $\lfloor(L-size)/step\rfloor+1$ windows and appends a trailing `size` axis. `foldAxis(axis,outputSize,step)` removes the trailing window axis and reconstructs the chosen extent, **summing overlaps**. Fold input has rank at least two; its axis is normalized against the effective rank `input.rank()-1`, excluding that trailing window axis. With effective rank $r$, valid axes are `[-r,r-1]`; for rank-three input, `-1` selects axis one.

`unfold2d(window[,paddingValue])` turns `[N,C,H,W]` into `[N,C*Kh*Kw,Oh*Ow]`. The 3D variant includes kernel depth and output depth in those products. Omitted padding fill is typed zero; explicit padding must match input dtype. `fold2d(outputShape,window)` and `fold3d` validate column geometry against the exact requested channel-first output shape and sum overlapping contributions. Folding is the linear adjoint of extraction with zero padding, not generally its inverse: `fold(unfold(x))` multiplies each coordinate by its coverage count. To average, a caller must account for that count explicitly.

```mermaid
flowchart LR
  X["image [N,C,H,W]"] --> U["unfold: duplicate overlapping coordinates"]
  U --> C["columns [N,C*Kh*Kw,Oh*Ow]"]
  C --> F["fold: add contributions at shared coordinates"]
  F --> Y["image multiplied by coverage counts"]
```

## Implementation and backend qualifications

See [LinearOps](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/LinearOps.java), [ConvolutionOps](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/ConvolutionOps.java), [PoolingOps](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/PoolingOps.java), [WindowOps](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/WindowOps.java) and [SpatialInference](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/operation/SpatialInference.java). FLOAT16 matmul accumulates in FLOAT32 and rounds to FLOAT16 at the result. Other matmul dtypes use native default dot precision. Autocast inserts explicit casts at selected factories; compiler/device support still constrains dtype, geometry and empty-domain execution. No frontend method promises a Java fallback when native lowering is unavailable.

## Complete operation and overload catalogue
The signatures below include the fluent `Tensor` facade and the equivalent public factory forms. In a fluent signature the receiver is the input (or query/table/base) operand; in a static form that operand is explicit. Family rules above, the operation description below, and each parameter table apply together. Construction errors concern metadata/configuration; runtime value-domain and backend requirements still apply.


### `averagePool1d` {#averagePool1d}

Averages floating values in 1D channel-first spatial windows using the fixed kernel element count, including padded positions.

<ApiExample file="FrontendExamples.java" region="opAveragePool1d" />

**PoolingOps**

```java
Tensor averagePool1d(Tensor input, AveragePool1dAttrs geometry)
```

**Tensor**

```java
Tensor averagePool1d(AveragePool1dAttrs geometry)
```

| Parameter | Meaning |
| --- | --- |
| `input` | symbolic data operand; its dtype/shape must meet this operation family contract |
| `geometry` | validated spatial kernel, stride, padding, dilation and grouping or ceil-mode configuration |

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/PoolingOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/PoolingOps.html)


### `averagePool2d` {#averagePool2d}

Averages floating values in 2D channel-first spatial windows using the fixed kernel element count, including padded positions.

<ApiExample file="FrontendExamples.java" region="opAveragePool2d" />

**PoolingOps**

```java
Tensor averagePool2d(Tensor input, AveragePool2dAttrs geometry)
```

**Tensor**

```java
Tensor averagePool2d(AveragePool2dAttrs geometry)
```

| Parameter | Meaning |
| --- | --- |
| `input` | symbolic data operand; its dtype/shape must meet this operation family contract |
| `geometry` | validated spatial kernel, stride, padding, dilation and grouping or ceil-mode configuration |

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/PoolingOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/PoolingOps.html)


### `averagePool3d` {#averagePool3d}

Averages floating values in 3D channel-first spatial windows using the fixed kernel element count, including padded positions.

<ApiExample file="FrontendExamples.java" region="opAveragePool3d" />

**PoolingOps**

```java
Tensor averagePool3d(Tensor input, AveragePool3dAttrs geometry)
```

**Tensor**

```java
Tensor averagePool3d(AveragePool3dAttrs geometry)
```

| Parameter | Meaning |
| --- | --- |
| `input` | symbolic data operand; its dtype/shape must meet this operation family contract |
| `geometry` | validated spatial kernel, stride, padding, dilation and grouping or ceil-mode configuration |

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/PoolingOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/PoolingOps.html)


### `conv1d` {#conv1d}

Describes 1D channel-first grouped floating cross-correlation with optional per-output-channel bias.

<ApiExample file="FrontendExamples.java" region="opConv1d" />

**ConvolutionOps**

```java
Tensor conv1d(Tensor input, Tensor weight, Conv1dAttrs geometry)
Tensor conv1d(Tensor input, Tensor weight, Tensor bias, Conv1dAttrs geometry)
```

**Tensor**

```java
Tensor conv1d(Tensor weight, Conv1dAttrs geometry)
Tensor conv1d(Tensor weight, Tensor bias, Conv1dAttrs geometry)
```

| Parameter | Meaning |
| --- | --- |
| `input` | symbolic data operand; its dtype/shape must meet this operation family contract |
| `weight` | floating rank-three kernels [outChannels,inChannels/groups,kernelWidth] |
| `geometry` | validated spatial kernel, stride, padding, dilation and grouping or ceil-mode configuration |
| `bias` | optional floating rank-one [outChannels] additive offsets, shared across batch and spatial positions |

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/ConvolutionOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/ConvolutionOps.html)


### `conv2d` {#conv2d}

Describes 2D channel-first grouped floating cross-correlation with optional per-output-channel bias.

<ApiExample file="FrontendExamples.java" region="opConv2d" />

**ConvolutionOps**

```java
Tensor conv2d(Tensor input, Tensor weight, Conv2dAttrs geometry)
Tensor conv2d(Tensor input, Tensor weight, Tensor bias, Conv2dAttrs geometry)
```

**Tensor**

```java
Tensor conv2d(Tensor weight, Conv2dAttrs geometry)
Tensor conv2d(Tensor weight, Tensor bias, Conv2dAttrs geometry)
```

| Parameter | Meaning |
| --- | --- |
| `input` | symbolic data operand; its dtype/shape must meet this operation family contract |
| `weight` | floating rank-four kernels [outChannels,inChannels/groups,kernelHeight,kernelWidth] |
| `geometry` | validated spatial kernel, stride, padding, dilation and grouping or ceil-mode configuration |
| `bias` | optional floating rank-one [outChannels] additive offsets, shared across batch and spatial positions |

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/ConvolutionOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/ConvolutionOps.html)


### `conv3d` {#conv3d}

Describes 3D channel-first grouped floating cross-correlation with optional per-output-channel bias.

<ApiExample file="FrontendExamples.java" region="opConv3d" />

**ConvolutionOps**

```java
Tensor conv3d(Tensor input, Tensor weight, Conv3dAttrs geometry)
Tensor conv3d(Tensor input, Tensor weight, Tensor bias, Conv3dAttrs geometry)
```

**Tensor**

```java
Tensor conv3d(Tensor weight, Conv3dAttrs geometry)
Tensor conv3d(Tensor weight, Tensor bias, Conv3dAttrs geometry)
```

| Parameter | Meaning |
| --- | --- |
| `input` | symbolic data operand; its dtype/shape must meet this operation family contract |
| `weight` | floating rank-five kernels [outChannels,inChannels/groups,kernelDepth,kernelHeight,kernelWidth] |
| `geometry` | validated spatial kernel, stride, padding, dilation and grouping or ceil-mode configuration |
| `bias` | optional floating rank-one [outChannels] additive offsets, shared across batch and spatial positions |

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/ConvolutionOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/ConvolutionOps.html)


### `fold2d` {#fold2d}

Sums overlapping 2D window columns into an exact output shape; this is an adjoint, not an overlap-normalized inverse.

<ApiExample file="FrontendExamples.java" region="opFold2d" />

**WindowOps**

```java
Tensor fold2d(Tensor input, Shape outputShape, Window2dAttrs window)
```

**Tensor**

```java
Tensor fold2d(Shape outputShape, Window2dAttrs window)
```

| Parameter | Meaning |
| --- | --- |
| `input` | symbolic data operand; its dtype/shape must meet this operation family contract |
| `outputShape` | exact target dimensions for the folded spatial tensor |
| `window` | validated kernel, stride, padding, dilation and ceil-mode geometry for window extraction or overlap summation |

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/WindowOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/WindowOps.html)


### `fold3d` {#fold3d}

Sums overlapping 3D window columns into an exact output shape; this is an adjoint, not an overlap-normalized inverse.

<ApiExample file="FrontendExamples.java" region="opFold3d" />

**WindowOps**

```java
Tensor fold3d(Tensor input, Shape outputShape, Window3dAttrs window)
```

**Tensor**

```java
Tensor fold3d(Shape outputShape, Window3dAttrs window)
```

| Parameter | Meaning |
| --- | --- |
| `input` | symbolic data operand; its dtype/shape must meet this operation family contract |
| `outputShape` | exact target dimensions for the folded spatial tensor |
| `window` | validated kernel, stride, padding, dilation and ceil-mode geometry for window extraction or overlap summation |

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/WindowOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/WindowOps.html)


### `foldAxis` {#foldAxis}

Sums windows back into one axis of an explicit output extent, accumulating overlaps.

<ApiExample file="FrontendExamples.java" region="opFoldAxis" />

**WindowOps**

```java
Tensor foldAxis(Tensor input, int axis, long outputSize, long step)
```

**Tensor**

```java
Tensor foldAxis(int axis, long outputSize, long step)
```

| Parameter | Meaning |
| --- | --- |
| `input` | symbolic data operand; its dtype/shape must meet this operation family contract |
| `axis` | selected non-window axis; normalize against r = input.rank()-1, with valid range [-r,r-1]; the trailing window-size axis is excluded |
| `outputSize` | nonnegative extent of the reconstructed fold axis |
| `step` | strictly positive distance between adjacent reconstructed window starts |

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/WindowOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/WindowOps.html)


### `linear` {#linear}

Applies input.matmul(weight.transpose()) with optional exact rank-one [outFeatures] bias shared across output prefix axes. Weight is [outFeatures,inFeatures]; all operands are floating or all signed integral, with same-category numeric promotion subject to active autocast.

<ApiExample file="FrontendExamples.java" region="opLinear" />

**LinearOps**

```java
Tensor linear(Tensor input, Tensor weight)
Tensor linear(Tensor input, Tensor weight, Tensor bias)
```

**Tensor**

```java
Tensor linear(Tensor weight)
Tensor linear(Tensor weight, Tensor bias)
```

| Parameter | Meaning |
| --- | --- |
| `input` | rank-at-least-one floating or signed integral tensor with final extent inFeatures |
| `weight` | rank-two [outFeatures,inFeatures] matrix in the same numeric category as input; within-category dtype promotion applies |
| `bias` | optional exact rank-one [outFeatures] vector in the same numeric category as input and weight; added across output prefix axes, not an arbitrary broadcast-compatible shape |

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/LinearOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/LinearOps.html)


### `matmul` {#matmul}

Contracts vector/matrix inner dimensions and broadcasts leading batch axes; scalar operands are rejected.

<ApiExample file="FrontendExamples.java" region="opMatmul" />

**LinearOps**

```java
Tensor matmul(Tensor left, Tensor right)
```

**Tensor**

```java
Tensor matmul(Tensor right)
```

| Parameter | Meaning |
| --- | --- |
| `left` | ordered left-hand numeric operand; tensor-pair promotion and broadcasting apply where specified |
| `right` | ordered right-hand tensor operand, with dtype and shape compatibility required by this operation |

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/LinearOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/LinearOps.html)


### `maxPool1d` {#maxPool1d}

Selects floating maxima in 1D channel-first spatial windows, preserving batch/channel axes.

<ApiExample file="FrontendExamples.java" region="opMaxPool1d" />

**PoolingOps**

```java
Tensor maxPool1d(Tensor input, MaxPool1dAttrs geometry)
```

**Tensor**

```java
Tensor maxPool1d(MaxPool1dAttrs geometry)
```

| Parameter | Meaning |
| --- | --- |
| `input` | symbolic data operand; its dtype/shape must meet this operation family contract |
| `geometry` | validated spatial kernel, stride, padding, dilation and grouping or ceil-mode configuration |

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/PoolingOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/PoolingOps.html)


### `maxPool2d` {#maxPool2d}

Selects floating maxima in 2D channel-first spatial windows, preserving batch/channel axes.

<ApiExample file="FrontendExamples.java" region="opMaxPool2d" />

**PoolingOps**

```java
Tensor maxPool2d(Tensor input, MaxPool2dAttrs geometry)
```

**Tensor**

```java
Tensor maxPool2d(MaxPool2dAttrs geometry)
```

| Parameter | Meaning |
| --- | --- |
| `input` | symbolic data operand; its dtype/shape must meet this operation family contract |
| `geometry` | validated spatial kernel, stride, padding, dilation and grouping or ceil-mode configuration |

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/PoolingOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/PoolingOps.html)


### `maxPool3d` {#maxPool3d}

Selects floating maxima in 3D channel-first spatial windows, preserving batch/channel axes.

<ApiExample file="FrontendExamples.java" region="opMaxPool3d" />

**PoolingOps**

```java
Tensor maxPool3d(Tensor input, MaxPool3dAttrs geometry)
```

**Tensor**

```java
Tensor maxPool3d(MaxPool3dAttrs geometry)
```

| Parameter | Meaning |
| --- | --- |
| `input` | symbolic data operand; its dtype/shape must meet this operation family contract |
| `geometry` | validated spatial kernel, stride, padding, dilation and grouping or ceil-mode configuration |

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/PoolingOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/PoolingOps.html)


### `unfold` {#unfold}

Extracts fixed-size windows along a static axis, replacing it by window count and appending the window-size axis.

<ApiExample file="FrontendExamples.java" region="opUnfold" />

**WindowOps**

```java
Tensor unfold(Tensor input, int axis, long size, long step)
```

**Tensor**

```java
Tensor unfold(int axis, long size, long step)
```

| Parameter | Meaning |
| --- | --- |
| `input` | symbolic data operand; its dtype/shape must meet this operation family contract |
| `axis` | selected axis; negative indices count from the end of the input rank |
| `size` | positive number of elements in each extracted window |
| `step` | nonzero slice stride, or positive distance between adjacent windows for unfold/fold |

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/WindowOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/WindowOps.html)


### `unfold2d` {#unfold2d}

Extracts 2D spatial windows as [batch,channel-times-kernel,window-count] columns; default padding is typed zero.

<ApiExample file="FrontendExamples.java" region="opUnfold2d" />

**WindowOps**

```java
Tensor unfold2d(Tensor input, Window2dAttrs window)
Tensor unfold2d(Tensor input, Window2dAttrs window, ScalarValue paddingValue)
```

**Tensor**

```java
Tensor unfold2d(Window2dAttrs window)
Tensor unfold2d(Window2dAttrs window, ScalarValue paddingValue)
```

| Parameter | Meaning |
| --- | --- |
| `input` | symbolic data operand; its dtype/shape must meet this operation family contract |
| `window` | validated kernel, stride, padding, dilation and ceil-mode geometry for window extraction or overlap summation |
| `paddingValue` | exact scalar used for out-of-domain window coordinates, matching the input dtype |

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/WindowOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/WindowOps.html)


### `unfold3d` {#unfold3d}

Extracts 3D spatial windows as [batch,channel-times-kernel,window-count] columns; default padding is typed zero.

<ApiExample file="FrontendExamples.java" region="opUnfold3d" />

**WindowOps**

```java
Tensor unfold3d(Tensor input, Window3dAttrs window)
Tensor unfold3d(Tensor input, Window3dAttrs window, ScalarValue paddingValue)
```

**Tensor**

```java
Tensor unfold3d(Window3dAttrs window)
Tensor unfold3d(Window3dAttrs window, ScalarValue paddingValue)
```

| Parameter | Meaning |
| --- | --- |
| `input` | symbolic data operand; its dtype/shape must meet this operation family contract |
| `window` | validated kernel, stride, padding, dilation and ceil-mode geometry for window extraction or overlap summation |
| `paddingValue` | exact scalar used for out-of-domain window coordinates, matching the input dtype |

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/WindowOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/WindowOps.html)

## Related topics

- [Frontend index and all operation names](index.md)
- [Dtype, shapes, precision and casting](concepts.md)
- [Supporting public API members](support-api.md)
- [Backend constraints](../../backends/index.md)
