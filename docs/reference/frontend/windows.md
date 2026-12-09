<!-- docusaurus
title: Window extraction and overlap-add
-->

# Window extraction and overlap-add

Choose the operation by whether you want a tensor of windows or want to sum those windows back into an output. For spatial windows, use channel-first tensors and the [spatial output-size rules](convolution-pooling.md#spatial-geometry-and-output-size-equation).

## Window and output shapes

| Domain | Extract | Sum back |
| --- | --- | --- |
| One axis | [`unfold`](#unfold) replaces the chosen extent by window count and appends the window-size axis | [`foldAxis`](#foldAxis) removes the trailing window axis and sums into an explicit extent |
| 2D spatial | [`unfold2d`](#unfold2d) turns `[N,C,H,W]` into columns `[N,C*Kh*Kw,Oh*Ow]` | [`fold2d`](#fold2d) sums columns into the exact requested channel-first shape |
| 3D spatial | [`unfold3d`](#unfold3d) turns `[N,C,D,H,W]` into columns `[N,C*Kd*Kh*Kw,Od*Oh*Ow]` | [`fold3d`](#fold3d) sums columns into the exact requested channel-first shape |

**One axis:** `unfold` requires a static extent $L$, positive `size` and `step`, and a fitting window. The count is $\lfloor(L-size)/step\rfloor+1$. For `foldAxis`, pass a nonnegative `outputSize` and positive `step`. Fold input has rank at least two; normalize its `axis` against the effective rank $r=\mathrm{input.rank()}-1$, excluding the trailing window axis. Valid axes are `[-r,r-1]`; for rank-three input, `-1` selects axis one.

**Spatial windows:** `window` carries validated kernel, stride, padding, dilation, and ceil mode. Omitted padding fill is typed zero; an explicit `paddingValue` supplies out-of-domain coordinates and must match input dtype. Fold validates column geometry against `outputShape`.

**Overlaps add, not average:** folding is the linear adjoint of zero-padded extraction, not generally its inverse. `fold(unfold(x))` multiplies each coordinate by its coverage count. Account for the count explicitly if you need an average.

```mermaid
flowchart LR
  X["image [N,C,H,W]"] --> U["unfold: duplicate overlapping coordinates"]
  U --> C["columns [N,C*Kh*Kw,Oh*Ow]"]
  C --> F["fold: add contributions at shared coordinates"]
  F --> Y["image multiplied by coverage counts"]
```

## Operations and overloads

The fluent receiver is the input; static factories take it explicitly. See [shared backend qualifications](linear-spatial.md#implementation-and-backend-qualifications).

### `unfold` {#unfold}

Pass a static `axis` (negative axes count from the end), window `size`, and positive distance `step` between window starts.

<ApiExample file="FrontendExamples.java" region="opUnfold" />

**WindowOps**

```java
Tensor unfold(Tensor input, int axis, long size, long step)
```

**Tensor**

```java
Tensor unfold(int axis, long size, long step)
```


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

## Source and Java API

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/WindowOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/WindowOps.html)
