<!-- docusaurus
title: Slicing and functional updates
-->

# Slicing and functional updates

Slices select logical coordinates. Updates return new expressions rather than mutating the base tensor. To reorder whole axes instead, see [shape and axis reordering](shape-reordering.md).

## Slices and functional updates

| If you know… | Use |
| --- | --- |
| End-exclusive bounds on one axis | [`sliceAxis`](#sliceAxis); default `step` is one |
| End-exclusive bounds on multiple axes | [`slice`](#slice) |
| Explicit starts, lengths, and strides | [`sliceByLength`](#sliceByLength) |
| An exact same-rank shape and a start offset on every axis | [`cropToShape`](#cropToShape) |
| Which axes to reverse | [`flip`](#flip) |
| Which values to replace or add | [`sliceUpdate`](#sliceUpdate) or [`addSlice`](#addSlice) |

**Coordinate rule:** with normalized start $s$, nonzero stride $h$, and selected length $L$, output coordinate $j$ reads $s+jh$ for $0\le j<L$. Unlisted axes are unchanged. `starts`, `ends` or `lengths`, `axes`, and `steps` must have equal lengths. Negative axes count from the end; axes must be unique after normalization. An empty axis array selects no axes. Negative strides reverse coordinate order.

**Endpoint slices:** `slice` and `sliceAxis` normalize negative and clipped bounds against the static selected extents. Unselected dimensions need not be static, and empty results are valid. `flip` also requires the selected extents to be static and uses canonical reverse slices.

**Explicit lengths and symbolic extents:** `sliceByLength` uses nonnegative `starts` and `lengths`, nonzero `steps`, and checked endpoint arithmetic. Negative final coordinates are invalid; upper bounds can be deferred for symbolic extents. The static `SliceSpec` overload takes canonical nonnegative axes/starts and explicit lengths/strides, not raw Python-style endpoints.

**Offsets on every axis:** `prefixShape` encodes one nonnegative offset per axis, at input rank. `cropToShape` extracts the exact same-rank `targetShape`, not a reshape or broadcast. For each axis, offset plus target extent must fit the input extent; this is checked at construction when all three are static.

**Functional updates:** pass `update`, with the base dtype and rank and exactly the selected shape. There is no implicit broadcast or mutation; the result retains the base descriptor. Choose coordinate arrays, a canonical `SliceSpec` (static forms only), or `prefixShape` offsets. `addSlice` adds the update rather than replacing values; it is implemented as base plus an update into a zero tensor.

For a selection matrix $P$ representing a slice, $y=Px$ and the data cotangent is $P^Tg$: zeros outside the selected region and contributions inside it. Replacement updates route cotangents to the base outside the replaced region and to the update inside it; additive updates leave the base derivative as identity. These statements apply to floating domains; indices and bounds are parameters, not differentiable values.

```mermaid
flowchart LR
  B["base tensor"] --> U["sliceUpdate: replace region"]
  X["update tensor"] --> U
  U --> D["new tensor; base unchanged"]
  G["output cotangent"] --> O["outside region → base"]
  G --> I["inside region → update"]
```

## Operations and overloads

Fluent forms use the receiver as input or base; static factories take it explicitly. See [transform implementation and limits](transforms.md#implementation-and-limits).

### `addSlice` {#addSlice}

Use when the original region should contribute to the result alongside the update.

<ApiExample file="FrontendExamples.java" region="opAddSlice" />

**TransformOps**

```java
Tensor addSlice(Tensor base, Tensor update, Shape prefixShape)
Tensor addSlice(Tensor base, Tensor update, SliceSpec slice)
Tensor addSlice(Tensor base, Tensor update, long[] starts, int[] axes, long[] steps)
```

**Tensor**

```java
Tensor addSlice(Tensor update, Shape prefixShape)
Tensor addSlice(Tensor update, long[] starts, int[] axes, long[] steps)
```


### `cropToShape` {#cropToShape}

Pass the output region's shape and the per-axis starting offsets.

<ApiExample file="FrontendExamples.java" region="opCropToShape" />

**TransformOps**

```java
Tensor cropToShape(Tensor input, Shape targetShape, Shape prefixShape)
```

**Tensor**

```java
Tensor cropToShape(Shape targetShape, Shape prefixShape)
```


### `flip` {#flip}

Pass the axes to reverse.

<ApiExample file="FrontendExamples.java" region="opFlip" />

**TransformOps**

```java
Tensor flip(Tensor input, int... axes)
```

**Tensor**

```java
Tensor flip(int... axes)
```


### `slice` {#slice}

Use end-exclusive bounds or pass an already canonical `SliceSpec` to the static factory.

<ApiExample file="FrontendExamples.java" region="opSlice" />

**TransformOps**

```java
Tensor slice(Tensor input, long[] starts, long[] ends, int[] axes, long[] steps)
Tensor slice(Tensor input, SliceSpec slice)
```

**Tensor**

```java
Tensor slice(long[] starts, long[] ends, int[] axes, long[] steps)
```


### `sliceAxis` {#sliceAxis}

Pass `start`/`fromInclusive` and `end`/`toExclusive` for one selected axis. Omit `step` for a unit stride.

<ApiExample file="FrontendExamples.java" region="opSliceAxis" />

**TransformOps**

```java
Tensor sliceAxis(Tensor input, int axis, long start, long end)
Tensor sliceAxis(Tensor input, int axis, long start, long end, long step)
```

**Tensor**

```java
Tensor sliceAxis(int axis, long fromInclusive, long toExclusive)
Tensor sliceAxis(int axis, long fromInclusive, long toExclusive, long step)
```


### `sliceByLength` {#sliceByLength}

Pass the number of selected positions per axis instead of exclusive endpoints.

<ApiExample file="FrontendExamples.java" region="opSliceByLength" />

**TransformOps**

```java
Tensor sliceByLength(Tensor input, long[] starts, long[] lengths, int[] axes, long[] steps)
```

**Tensor**

```java
Tensor sliceByLength(long[] starts, long[] lengths, int[] axes, long[] steps)
```


### `sliceUpdate` {#sliceUpdate}

Use when the supplied update should replace the original region.

<ApiExample file="FrontendExamples.java" region="opSliceUpdate" />

**TransformOps**

```java
Tensor sliceUpdate(Tensor base, Tensor update, long[] starts, int[] axes, long[] steps)
Tensor sliceUpdate(Tensor base, Tensor update, SliceSpec slice)
Tensor sliceUpdate(Tensor base, Tensor update, Shape prefixShape)
```

**Tensor**

```java
Tensor sliceUpdate(Tensor update, long[] starts, int[] axes, long[] steps)
Tensor sliceUpdate(Tensor update, Shape prefixShape)
```

## Source and Java API

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/TransformOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/TransformOps.html)
