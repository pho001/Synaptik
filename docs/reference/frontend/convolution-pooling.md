<!-- docusaurus
title: Convolution and pooling
-->

# Convolution and pooling

Choose by what each spatial window should produce. All of these operations require floating operands and channel-first layout; there is no automatic channels-last conversion. To extract whole windows rather than combine them, see [window extraction and overlap-add](windows.md).

| Result | 1D `[N,C,L]` | 2D `[N,C,H,W]` | 3D `[N,C,D,H,W]` |
| --- | --- | --- | --- |
| Weighted cross-correlation with optional bias; output channel count comes from the filters | [`conv1d`](#conv1d) | [`conv2d`](#conv2d) | [`conv3d`](#conv3d) |
| Largest value in each window; keeps batch and channels | [`maxPool1d`](#maxPool1d) | [`maxPool2d`](#maxPool2d) | [`maxPool3d`](#maxPool3d) |
| Average with a fixed, padding-inclusive divisor; keeps batch and channels | [`averagePool1d`](#averagePool1d) | [`averagePool2d`](#averagePool2d) | [`averagePool3d`](#averagePool3d) |

`N` is batch, `C` channels, and the remaining dimensions are spatial.

## Spatial geometry and output-size equation

For one axis with input size $L$, kernel width $K$, symmetric padding $p$, stride $s>0$ and dilation $d>0$, effective kernel width is $K_{eff}=d(K-1)+1$ and the floor-mode output size is

$$O=\left\lfloor\frac{L+2p-K_{eff}}s\right\rfloor+1.$$

Apply the equation independently on each spatial axis. Geometry uses checked arithmetic and operation-specific validation; invalid or nonpositive windows are not repaired. Pool/window `ceilMode` instead uses ceiling geometry with a trailing-window boundary adjustment.

**Dynamic spatial extents:** convolution requires positive, static kernel extents. Supported unresolved spatial extents retain symbolic output expressions.

Pass `Conv1dAttrs`, `Conv2dAttrs`, or `Conv3dAttrs` for stride, padding, dilation, and positive groups. Pool/window geometry instead carries kernel size, stride, padding, dilation, and ceil mode. See the [operation Javadocs](/api/java/io/github/pho001/synaptik/tensor/operation/package-summary.html) for record constructors.

### Convolution

Use `(weight,geometry)` or `(weight,bias,geometry)`. For $G$ groups, `weight` is `[Cout,Cin/G,K...]`: one kernel extent per spatial axis, after the two channel dimensions. Both `Cin` and `Cout` must be divisible by $G$. Optional `bias` is a rank-one `[Cout]` vector shared across batch and spatial positions. Floating operands promote to a common floating dtype.

The kernel is not reversed. In one dimension:

$$Y_{n,o,t}=b_o+\sum_{c\in group(o)}\sum_{j=0}^{K-1}X_{n,c,ts-p+jd}W_{o,c',j},$$

where $c'$ is the channel's group-local index and out-of-domain padded input contributes zero. Reverse mode computes convolution input/weight adjoints and sums bias cotangents over batch/spatial positions; groups and dilation remain part of the derivative geometry.

### Pooling

- **Max pooling:** choose a window maximum. This operation is nonsmooth; cotangents follow the implementation's selected maximum route. Do not substitute the average-pooling derivative at ties.
- **Average pooling:** sum contributors (zero outside the input) and divide by the fixed full kernel element count. Gradients return to included contributors, accumulating overlaps. Padding, dilation, and ceil mode affect coverage but do not switch to a valid-only divisor. There is no `countIncludePad` or `divisorOverride` option in these records.

## Operations and overloads

The fluent receiver is the input; static factories take it explicitly. See [shared backend qualifications](linear-spatial.md#implementation-and-backend-qualifications).

### `conv1d` {#conv1d}

The weight shape is `[Cout,Cin/groups,K]`.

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


### `conv2d` {#conv2d}

The weight shape is `[Cout,Cin/groups,Kh,Kw]`.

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


### `conv3d` {#conv3d}

The weight shape is `[Cout,Cin/groups,Kd,Kh,Kw]`.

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


### `averagePool1d` {#averagePool1d}

Use for a floating average along `[N,C,L]`'s spatial axis.

<ApiExample file="FrontendExamples.java" region="opAveragePool1d" />

**PoolingOps**

```java
Tensor averagePool1d(Tensor input, AveragePool1dAttrs geometry)
```

**Tensor**

```java
Tensor averagePool1d(AveragePool1dAttrs geometry)
```


### `averagePool2d` {#averagePool2d}

Use for floating averages across the spatial axes of `[N,C,H,W]`.

<ApiExample file="FrontendExamples.java" region="opAveragePool2d" />

**PoolingOps**

```java
Tensor averagePool2d(Tensor input, AveragePool2dAttrs geometry)
```

**Tensor**

```java
Tensor averagePool2d(AveragePool2dAttrs geometry)
```


### `averagePool3d` {#averagePool3d}

Use for floating averages across the spatial axes of `[N,C,D,H,W]`.

<ApiExample file="FrontendExamples.java" region="opAveragePool3d" />

**PoolingOps**

```java
Tensor averagePool3d(Tensor input, AveragePool3dAttrs geometry)
```

**Tensor**

```java
Tensor averagePool3d(AveragePool3dAttrs geometry)
```


### `maxPool1d` {#maxPool1d}

Use for maxima along the spatial axis of `[N,C,L]`.

<ApiExample file="FrontendExamples.java" region="opMaxPool1d" />

**PoolingOps**

```java
Tensor maxPool1d(Tensor input, MaxPool1dAttrs geometry)
```

**Tensor**

```java
Tensor maxPool1d(MaxPool1dAttrs geometry)
```


### `maxPool2d` {#maxPool2d}

Use for maxima across the spatial axes of `[N,C,H,W]`.

<ApiExample file="FrontendExamples.java" region="opMaxPool2d" />

**PoolingOps**

```java
Tensor maxPool2d(Tensor input, MaxPool2dAttrs geometry)
```

**Tensor**

```java
Tensor maxPool2d(MaxPool2dAttrs geometry)
```


### `maxPool3d` {#maxPool3d}

Use for maxima across the spatial axes of `[N,C,D,H,W]`.

<ApiExample file="FrontendExamples.java" region="opMaxPool3d" />

**PoolingOps**

```java
Tensor maxPool3d(Tensor input, MaxPool3dAttrs geometry)
```

**Tensor**

```java
Tensor maxPool3d(MaxPool3dAttrs geometry)
```

## Source and Java API

[ConvolutionOps source](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/ConvolutionOps.java) · [ConvolutionOps Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/ConvolutionOps.html)

[PoolingOps source](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/PoolingOps.java) · [PoolingOps Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/PoolingOps.html)
