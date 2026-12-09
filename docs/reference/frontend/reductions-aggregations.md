<!-- docusaurus
title: Aggregations, statistics and norms
-->

# Aggregations, statistics and norms

[Reductions index and shared rules](reductions.md) · [Axes and broadcasting](concepts.md#shape)

## Choose by the value you need

| Result | Use | Input |
| --- | --- | --- |
| Total, product, or an extremum value | [`sum`](#sum), [`prod`](#prod), [`min`](#min), [`max`](#max) | Floating or signed integral; fixed-width integral results retain their dtype |
| Average or spread | [`mean`](#mean), [`variance`](#variance), [`standardDeviation`](#standardDeviation) | Floating |
| Magnitude or log of a sum of exponentials | [`l1Norm`](#l1Norm), [`l2Norm`](#l2Norm), [`logSumExp`](#logSumExp) | Floating |
| Whether every element, or any element, is true | [`all`](#all), [`any`](#any) | BOOL |
| Sum or average of only the included values | [Masked `sum` and `mean`](#masked-sum-and-mean) | Floating values and a broadcast-compatible BOOL mask |
| Sum back to the exact shape of a broadcast operand | [`sumToShape`](#sumToShape) | Numeric; preserves the input dtype |

For extremum **indices** rather than values, use [`argMax` or `argMin`](reductions-ordering.md).

## Overload conventions

- **Static vs. fluent:** `ReductionOps` takes the symbolic `input` as its first argument. On `Tensor`, that operand is the receiver. A single axis can use static varargs when no `keep` argument is needed.
- **Axes:** `axis` selects one axis; `axes` selects unique axes after normalization. Negative axes count from the end. `keep` or `keepDimensions` leaves the selected axes as singleton dimensions; otherwise they are removed.
- **All axes vs. no axes:** `sum`, `mean`, `prod`, `min`, `max`, `all`, and `any` have dedicated all-axis overloads (for example `x.sum()`). An explicit empty array selects no axes. The other axis reductions (`logSumExp`, `variance`, `standardDeviation`, `l1Norm`, and `l2Norm`) have no dedicated all-axis overload: calling their varargs form with no axes selects none.

<ApiExample file="FrontendExamples.java" region="sumKeepDimensions" />

### Formulas and edge cases

Let $D$ be the selected reduction coordinate domain, $N=|D|$ its element count, $x_j$ input values within one unreduced output position, and $\mu=N^{-1}\sum_{j\in D}x_j$. The incoming cotangent at that output position is $g$.

| Operation | Definition | Floating reverse-mode meaning |
| --- | --- | --- |
| sum | $\sum_jx_j$ | broadcast $g$ to every reduced position |
| mean | $\mu$ | broadcast $g/N$ |
| prod | $\prod_jx_j$ | $g\prod_{k\ne j}x_k$; zero cases must not be replaced blindly by output/input |
| min / max | $\min_jx_j$ / $\max_jx_j$ | share $g$ among tied extrema |
| all / any | conjunction / disjunction | no floating derivative |
| variance | $\sum_j(x_j-\mu)^2/(N-c)$ | $2g(x_j-\mu)/(N-c)$, where $c$ is correction |
| standardDeviation | $\sqrt{\mathrm{variance}}$ | chain rule through variance and square root |
| l1Norm | $\sum_j|x_j|$ | $g\operatorname{sign}(x_j)$, chosen zero at zero |
| l2Norm | $\sqrt{\sum_jx_j^2}$ | $gx_j/\lVert x\rVert_2$ in the nonzero domain |
| logSumExp | $m+\log\sum_j e^{x_j-m}$, $m=\max_jx_j$ | normalized exponential weights times $g$ |

- **Empty domains:** sum and product use typed zero and one; all and any use true and false. Empty extrema and undefined statistics depend on the operation/backend path; they have no promised finite identity.
- **Variance correction:** `correction` is a nonnegative subtraction from the contributor count in the denominator, defaulting to zero (population variance). A known $N\le c$ is rejected during descriptor inference; a symbolic domain must satisfy $N>c$ when specialized.
- **Gradients:** integral arithmetic and BOOL reductions are nondifferentiable. Square roots and log normalizers can have singular derivatives on empty or constant-valued domains.

### Masked sum and mean

Use `sum(axis,mask)` or `mean(axis,mask)` to reduce one axis and remove it. A true mask element includes the value; false excludes it **by selection**, not by multiplying by zero. A masked NaN therefore does not enter the reduction. Mean divides by the included count.

**All excluded:** the current StableHLO route returns zero for sum and NaN for mean (zero divided by zero). This is not the zero-loss policy of sparse ignore-index cross entropy.

Masks are nondifferentiable, and excluded positions receive zero data cotangent. See [masked loss use](neural.md).

## Operations

### `all` {#all}

Tests whether every value in the selected domain is true.

<ApiExample file="FrontendExamples.java" region="opAll" />

**ReductionOps**

```java
Tensor all(Tensor input)
Tensor all(Tensor input, int... axes)
Tensor all(Tensor input, int axis, boolean keep)
Tensor all(Tensor input, int[] axes, boolean keep)
```

**Tensor**

```java
Tensor all()
Tensor all(int axis)
Tensor all(int... axes)
Tensor all(int axis, boolean keepDimensions)
Tensor all(int[] axes, boolean keepDimensions)
```

### `any` {#any}

Tests whether at least one value in the selected domain is true.

<ApiExample file="FrontendExamples.java" region="opAny" />

**ReductionOps**

```java
Tensor any(Tensor input)
Tensor any(Tensor input, int... axes)
Tensor any(Tensor input, int axis, boolean keep)
Tensor any(Tensor input, int[] axes, boolean keep)
```

**Tensor**

```java
Tensor any()
Tensor any(int axis)
Tensor any(int... axes)
Tensor any(int axis, boolean keepDimensions)
Tensor any(int[] axes, boolean keepDimensions)
```

### `l1Norm` {#l1Norm}

Use for the sum of absolute values over the selected axes.

<ApiExample file="FrontendExamples.java" region="opL1Norm" />

**ReductionOps**

```java
Tensor l1Norm(Tensor input, int... axes)
Tensor l1Norm(Tensor input, int[] axes, boolean keep)
```

**Tensor**

```java
Tensor l1Norm(int... axes)
Tensor l1Norm(int[] axes, boolean keepDimensions)
```

### `l2Norm` {#l2Norm}

Use for the Euclidean norm over the selected axes. Zero norm is mathematically singular.

<ApiExample file="FrontendExamples.java" region="opL2Norm" />

**ReductionOps**

```java
Tensor l2Norm(Tensor input, int... axes)
Tensor l2Norm(Tensor input, int[] axes, boolean keep)
```

**Tensor**

```java
Tensor l2Norm(int... axes)
Tensor l2Norm(int[] axes, boolean keepDimensions)
```

### `logSumExp` {#logSumExp}

Use for the log of a sum of exponentials; a maximum shift stabilizes the calculation.

<ApiExample file="FrontendExamples.java" region="opLogSumExp" />

**ReductionOps**

```java
Tensor logSumExp(Tensor input, int... axes)
Tensor logSumExp(Tensor input, int[] axes, boolean keep)
```

**Tensor**

```java
Tensor logSumExp(int... axes)
Tensor logSumExp(int[] axes, boolean keepDimensions)
```

### `max` {#max}

Returns the maximum value, not its index.

<ApiExample file="FrontendExamples.java" region="opMax" />

**ReductionOps**

```java
Tensor max(Tensor input)
Tensor max(Tensor input, int... axes)
Tensor max(Tensor input, int axis, boolean keep)
Tensor max(Tensor input, int[] axes, boolean keep)
```

**Tensor**

```java
Tensor max()
Tensor max(int axis)
Tensor max(int... axes)
Tensor max(int axis, boolean keepDimensions)
Tensor max(int[] axes, boolean keepDimensions)
```

### `mean` {#mean}

Use the mask overload for [an average of only included values](#masked-sum-and-mean).

<ApiExample file="FrontendExamples.java" region="opMean" />

**ReductionOps**

```java
Tensor mean(Tensor input)
Tensor mean(Tensor input, int... axes)
Tensor mean(Tensor input, int axis, boolean keep)
Tensor mean(Tensor input, int[] axes, boolean keep)
Tensor mean(Tensor input, int axis, Tensor mask)
```

**Tensor**

```java
Tensor mean()
Tensor mean(int axis)
Tensor mean(int... axes)
Tensor mean(int axis, boolean keepDimensions)
Tensor mean(int[] axes, boolean keepDimensions)
Tensor mean(int axis, Tensor mask)
```

### `min` {#min}

Returns the minimum value, not its index.

<ApiExample file="FrontendExamples.java" region="opMin" />

**ReductionOps**

```java
Tensor min(Tensor input)
Tensor min(Tensor input, int... axes)
Tensor min(Tensor input, int axis, boolean keep)
Tensor min(Tensor input, int[] axes, boolean keep)
```

**Tensor**

```java
Tensor min()
Tensor min(int axis)
Tensor min(int... axes)
Tensor min(int axis, boolean keepDimensions)
Tensor min(int[] axes, boolean keepDimensions)
```

### `prod` {#prod}

Multiplies values over the selected axes, preserving dtype.

<ApiExample file="FrontendExamples.java" region="opProd" />

**ReductionOps**

```java
Tensor prod(Tensor input)
Tensor prod(Tensor input, int... axes)
Tensor prod(Tensor input, int axis, boolean keep)
Tensor prod(Tensor input, int[] axes, boolean keep)
```

**Tensor**

```java
Tensor prod()
Tensor prod(int axis)
Tensor prod(int... axes)
Tensor prod(int axis, boolean keepDimensions)
Tensor prod(int[] axes, boolean keepDimensions)
```

### `standardDeviation` {#standardDeviation}

Returns the square root of [`variance`](#variance). Zero variance is mathematically singular.

<ApiExample file="FrontendExamples.java" region="opStandardDeviation" />

**ReductionOps**

```java
Tensor standardDeviation(Tensor input, int... axes)
Tensor standardDeviation(Tensor input, int[] axes, boolean keep)
Tensor standardDeviation(Tensor input, int[] axes, boolean keep, long correction)
```

**Tensor**

```java
Tensor standardDeviation(int... axes)
Tensor standardDeviation(int[] axes, boolean keepDimensions)
Tensor standardDeviation(int[] axes, boolean keepDimensions, long correction)
```

### `sum` {#sum}

Use the mask overload to [sum only included values](#masked-sum-and-mean).

<ApiExample file="FrontendExamples.java" region="opSum" />

**ReductionOps**

```java
Tensor sum(Tensor input)
Tensor sum(Tensor input, int... axes)
Tensor sum(Tensor input, int axis, boolean keepDimensions)
Tensor sum(Tensor input, int[] axes, boolean keepDimensions)
Tensor sum(Tensor input, int axis, Tensor mask)
```

**Tensor**

```java
Tensor sum()
Tensor sum(int... axes)
Tensor sum(int axis, boolean keepDimensions)
Tensor sum(int[] axes, boolean keepDimensions)
Tensor sum(int axis)
Tensor sum(int axis, Tensor mask)
```

### `sumToShape` {#sumToShape}

Use this directional reduction to reverse broadcasting. It sums away leading source axes, and sums aligned axes where the target extent is one. The numeric dtype is unchanged.

**Target shape:** its rank cannot exceed the input rank. Right-align the dimensions: each target extent must equal the corresponding input extent or be one. Equal element counts are not enough; `[2,3]` cannot reduce to `[3,2]`. Incompatible static extents are rejected during construction. Symbolic compatibility is checked later.

<ApiExample file="FrontendExamples.java" region="opSumToShape" />

**ReductionOps**

```java
Tensor sumToShape(Tensor input, Shape targetShape)
```

**Tensor**

```java
Tensor sumToShape(Shape targetShape)
```

### `variance` {#variance}

Pass `correction` to change the denominator from $N$ to $N-\mathrm{correction}$. The same option is available for [`standardDeviation`](#standardDeviation).

<ApiExample file="FrontendExamples.java" region="opVariance" />

**ReductionOps**

```java
Tensor variance(Tensor input, int... axes)
Tensor variance(Tensor input, int[] axes, boolean keep)
Tensor variance(Tensor input, int[] axes, boolean keep, long correction)
```

**Tensor**

```java
Tensor variance(int... axes)
Tensor variance(int[] axes, boolean keepDimensions)
Tensor variance(int[] axes, boolean keepDimensions, long correction)
```

## Source and Java API

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/ReductionOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/ReductionOps.html)
