<!-- docusaurus
title: Ordering and selection
-->

# Ordering and selection

[Reductions index and shared rules](reductions.md) · [Axes and broadcasting](concepts.md#shape)

## Choose by the result you need

| Use | Result along the selected axis | Default |
| --- | --- | --- |
| [`argMax`](#argMax) or [`argMin`](#argMin) | One INT64 index; removes the axis unless you keep it as size one | First index when extrema tie |
| [`sort`](#sort) | All values in sorted order; same shape and dtype | Ascending |
| [`argsort`](#argsort) | INT64 source indices in sorted order; same shape | Ascending |
| [`topK`](#topK) | Both values and INT64 source indices; replaces the axis extent by `k` | Largest values, sorted |

For input `[3, 1, 2]`, sorting gives `[1, 2, 3]`, `argsort` gives `[1, 2, 0]`, and `topK(2, 0)` gives values `[3, 2]` with indices `[0, 2]`.

### Shared rules

- **Axis:** negative axes count from the end of the input rank. In the static `ReductionOps` calls, `input` is the same symbolic operand as the fluent `Tensor` receiver.
- **Types:** arg-extrema require a numeric input. Descriptor inference admits numeric and BOOL input for `sort`, `argsort` and `topK`; execution is backend-qualified.
- **Gradients and ties:** indices are nondifferentiable. For floating values, `sort` and `topK` route cotangents to the selected source positions. Ties and changes of order are nonsmooth. Do not assume stable NaN or source-tie ordering beyond the backend and explicit tie policy.

## Operations

### `argMax` {#argMax}

Returns the index of the maximum. Set `keepDimensions` (`keep` in `ReductionOps`) to `true` to leave a singleton axis. Pass an `ArgExtremaTiePolicy` to override `FIRST_INDEX`.

<ApiExample file="FrontendExamples.java" region="opArgMax" />

```java
// Static ReductionOps forms
Tensor argMax(Tensor input, int axis)
Tensor argMax(Tensor input, int axis, boolean keep)
Tensor argMax(Tensor input, int axis, boolean keep, ArgExtremaTiePolicy tiePolicy)

// Fluent Tensor forms
Tensor argMax(int axis)
Tensor argMax(int axis, boolean keepDimensions)
Tensor argMax(int axis, boolean keepDimensions, ArgExtremaTiePolicy tiePolicy)
```

### `argMin` {#argMin}

Returns the index of the minimum. The singleton-axis and tie-policy options are the same as for [`argMax`](#argMax).

<ApiExample file="FrontendExamples.java" region="opArgMin" />

```java
// Static ReductionOps forms
Tensor argMin(Tensor input, int axis)
Tensor argMin(Tensor input, int axis, boolean keep)
Tensor argMin(Tensor input, int axis, boolean keep, ArgExtremaTiePolicy tiePolicy)

// Fluent Tensor forms
Tensor argMin(int axis)
Tensor argMin(int axis, boolean keepDimensions)
Tensor argMin(int axis, boolean keepDimensions, ArgExtremaTiePolicy tiePolicy)
```

### `argsort` {#argsort}

Returns indices into the original input, not sorted values. Pass `descending=true` to reverse the default ascending value order.

<ApiExample file="FrontendExamples.java" region="opArgsort" />

```java
// Static ReductionOps forms
Tensor argsort(Tensor input, int axis)
Tensor argsort(Tensor input, int axis, boolean descending)

// Fluent Tensor forms
Tensor argsort(int axis)
Tensor argsort(int axis, boolean descending)
```

### `sort` {#sort}

Returns the values themselves in sorted order, not their indices. Pass `descending=true` to reverse the default ascending value order.

<ApiExample file="FrontendExamples.java" region="opSort" />

```java
// Static ReductionOps forms
Tensor sort(Tensor input, int axis)
Tensor sort(Tensor input, int axis, boolean descending)

// Fluent Tensor forms
Tensor sort(int axis)
Tensor sort(int axis, boolean descending)
```

### `topK` {#topK}

Returns `TopKResult(values, indices)`. Set `largest=false` for the smallest values. Set `sorted=false` if you do not require ordering by selected value.

**Check `k`:** zero returns an empty selection and negative values are rejected. `k` must fit the axis extent. A known extent is checked during inference; otherwise the upper-bound check is deferred.

<ApiExample file="FrontendExamples.java" region="opTopK" />

```java
// Static ReductionOps forms
TopKResult topK(Tensor input, long k, int axis)
TopKResult topK(Tensor input, long k, int axis, boolean largest, boolean sorted)

// Fluent Tensor forms
TopKResult topK(long k, int axis)
TopKResult topK(long k, int axis, boolean largest, boolean sorted)
```

## Source and Java API

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/ReductionOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/ReductionOps.html)
