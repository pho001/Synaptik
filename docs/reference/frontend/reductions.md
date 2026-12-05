<!-- docusaurus
title: Reductions, statistics and ordering
-->

# Reductions, statistics and ordering

Prerequisites: [axes and broadcasting](concepts.md#shape). Every selected axis refers to the **input** rank. Negative axes normalize once; duplicates after normalization are rejected. `keepDimensions=true` replaces each selected extent with one. False removes it. Dtype is preserved unless the output is explicitly an index; BOOL reductions accept BOOL only and numeric reductions do not interpret booleans as zero/one.

## Overload conventions

`sum`, `mean`, `prod`, `min`, `max`, `all`, and `any` offer `()`, `(int axis)`, `(int... axes)`, `(int axis,boolean keepDimensions)` and `(int[] axes,boolean keepDimensions)` on Tensor. The static ReductionOps spelling supplies `input` first and uses the varargs form for a single axis. **No-argument** means reduce all axes; **an explicit empty array** means reduce no axes. This distinction matters in Java because `sum()` resolves to its dedicated overload. `logSumExp`, `variance`, `standardDeviation`, `l1Norm`, and `l2Norm` instead have explicit varargs/array axes; empty varargs mean no axes, not all axes.

<ApiExample file="FrontendExamples.java" region="sumKeepDimensions" />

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

`sum`/`prod`/`min`/`max` and cumulative sums/products accept floating or signed integral input; `mean`, statistics, norms, logSumExp, and masked reductions require floating input. Integral arithmetic retains its fixed-width dtype and is not differentiable. Sum and product use zero/one empty identities; all/any use true/false. Empty extrema and undefined statistics are governed by the actual operation/backend path, not a fabricated finite identity. A nonnegative `correction` defaults to zero (population variance); a statically known $N\le c$ is rejected during descriptor inference. A symbolic domain must satisfy the same contributor-count requirement once specialized. Empty and constant-valued domains can also make derivatives of square roots or log normalizers singular.

### Masked sum and mean

`sum(axis,mask)` and `mean(axis,mask)` select one axis, remove it, and require a broadcast-compatible BOOL mask. A true element is included; false elements are excluded **by selection**, not by multiplication that would turn masked NaN into NaN. Mean divides by the included count. On the current StableHLO route an all-excluded mean divides zero by zero and yields NaN, whereas all-excluded sum yields zero; it is not the zero-loss policy of sparse ignore-index cross entropy. Masks are nondifferentiable and excluded positions receive zero data cotangent. See [masked loss use](neural.md).

### Cumulative scans

`cumSum(axis[,exclusive,reverse])` and `cumProd(...)` preserve shape. Inclusive-forward sum is $y_i=\sum_{j\le i}x_j$; exclusive-forward excludes $j=i$. Reverse changes traversal to descending coordinates, not output shape. The sum's exclusive identity is zero, product's is one. Reverse-mode cumulative sum reverses accumulation direction; cumulative product must retain its zero-factor semantics. These are primitive axis scans, not [structured Scan bodies](random-control.md#scan).

### Ordering and source indices

`argMin`/`argMax` reduce one numeric axis, return INT64, optionally retain it, and default to `FIRST_INDEX`; explicit `ArgExtremaTiePolicy` controls tie choice. `sort(axis[,descending])` returns values; `argsort` returns same-shape INT64 source indices. `topK(k,axis[,largest,sorted])` returns `TopKResult(values,indices)` replacing the chosen extent by $k$. The short form uses `largest=true,sorted=true`; $k$ must fit the selected static extent. Descriptor inference also admits BOOL for sort/argsort/topK, unlike numeric-only arg-extrema; execution remains backend-qualified. Top-k accepts $k=0$, rejects negative k, checks k against a known extent, and defers the upper-bound obligation for an unresolved extent. Indices do not carry derivatives. Sort/top-k value cotangents route through selected source positions; order changes and ties are nonsmooth. Do not infer stable NaN/source-tie behavior beyond the concrete backend and tie-policy contract.

`sumToShape(targetShape)` is a distinct numeric directional reduction used to reverse broadcasting: leading source axes disappear and aligned target singleton axes are summed. Target rank cannot exceed input rank. After right alignment, each target extent must equal its input extent or be one; incompatible static pairs are rejected during construction, while symbolic aligned compatibility is deferred. Equal element counts alone do not suffice (for example, `[2,3]` cannot reduce to `[3,2]`).

## Implementation and backend scope

[ReductionOps](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/ReductionOps.java) canonicalizes axes, [ReductionInference](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/operation/ReductionInference.java) determines descriptors, and [ExtendedReductionVjpRules](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/autograd/ExtendedReductionVjpRules.java) constructs extended derivatives. Autocast can insert wider working inputs at designated reduction sites. Floating sums/products depend on a backend reduction tree; equality to Java's left-to-right loop is not promised.

## Complete operation and overload catalogue
The signatures below include the fluent `Tensor` facade and the equivalent public factory forms. In a fluent signature the receiver is the input (or query/table/base) operand; in a static form that operand is explicit. Family rules above, the operation description below, and each parameter table apply together. Construction errors concern metadata/configuration; runtime value-domain and backend requirements still apply.


### `all` {#all}

Reduces BOOL conjunction with empty-domain identity true; the operation is nondifferentiable.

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

| Parameter | Meaning |
| --- | --- |
| `input` | symbolic data operand; its dtype/shape must meet this operation family contract |
| `axes` | unique selected axes; negative entries count from the end, and an explicit empty array selects no axes |
| `axis` | selected axis; negative indices count from the end of the input rank |
| `keep` | whether selected reduction axes remain as singleton dimensions |
| `keepDimensions` | whether each reduced axis remains as a singleton instead of being removed |

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/ReductionOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/ReductionOps.html)


### `any` {#any}

Reduces BOOL disjunction with empty-domain identity false; the operation is nondifferentiable.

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

| Parameter | Meaning |
| --- | --- |
| `input` | symbolic data operand; its dtype/shape must meet this operation family contract |
| `axes` | unique selected axes; negative entries count from the end, and an explicit empty array selects no axes |
| `axis` | selected axis; negative indices count from the end of the input rank |
| `keep` | whether selected reduction axes remain as singleton dimensions |
| `keepDimensions` | whether each reduced axis remains as a singleton instead of being removed |

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/ReductionOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/ReductionOps.html)


### `argMax` {#argMax}

Returns INT64 maximum indices along one numeric axis; tie policy defaults to FIRST_INDEX and indices are nondifferentiable.

<ApiExample file="FrontendExamples.java" region="opArgMax" />

**ReductionOps**

```java
Tensor argMax(Tensor input, int axis)
Tensor argMax(Tensor input, int axis, boolean keep)
Tensor argMax(Tensor input, int axis, boolean keep, ArgExtremaTiePolicy tiePolicy)
```

**Tensor**

```java
Tensor argMax(int axis)
Tensor argMax(int axis, boolean keepDimensions)
Tensor argMax(int axis, boolean keepDimensions, ArgExtremaTiePolicy tiePolicy)
```

| Parameter | Meaning |
| --- | --- |
| `input` | symbolic data operand; its dtype/shape must meet this operation family contract |
| `axis` | selected axis; negative indices count from the end of the input rank |
| `keep` | whether selected reduction axes remain as singleton dimensions |
| `tiePolicy` | deterministic choice of source index when multiple extrema compare equal |
| `keepDimensions` | whether each reduced axis remains as a singleton instead of being removed |

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/ReductionOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/ReductionOps.html)


### `argMin` {#argMin}

Returns INT64 minimum indices along one numeric axis; tie policy defaults to FIRST_INDEX and indices are nondifferentiable.

<ApiExample file="FrontendExamples.java" region="opArgMin" />

**ReductionOps**

```java
Tensor argMin(Tensor input, int axis)
Tensor argMin(Tensor input, int axis, boolean keep)
Tensor argMin(Tensor input, int axis, boolean keep, ArgExtremaTiePolicy tiePolicy)
```

**Tensor**

```java
Tensor argMin(int axis)
Tensor argMin(int axis, boolean keepDimensions)
Tensor argMin(int axis, boolean keepDimensions, ArgExtremaTiePolicy tiePolicy)
```

| Parameter | Meaning |
| --- | --- |
| `input` | symbolic data operand; its dtype/shape must meet this operation family contract |
| `axis` | selected axis; negative indices count from the end of the input rank |
| `keep` | whether selected reduction axes remain as singleton dimensions |
| `tiePolicy` | deterministic choice of source index when multiple extrema compare equal |
| `keepDimensions` | whether each reduced axis remains as a singleton instead of being removed |

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/ReductionOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/ReductionOps.html)


### `argsort` {#argsort}

Returns INT64 ordering indices along one axis, ascending by default; descriptor inference also accepts BOOL and indices are nondifferentiable.

<ApiExample file="FrontendExamples.java" region="opArgsort" />

**ReductionOps**

```java
Tensor argsort(Tensor input, int axis)
Tensor argsort(Tensor input, int axis, boolean descending)
```

**Tensor**

```java
Tensor argsort(int axis)
Tensor argsort(int axis, boolean descending)
```

| Parameter | Meaning |
| --- | --- |
| `input` | symbolic data operand; its dtype/shape must meet this operation family contract |
| `axis` | selected axis; negative indices count from the end of the input rank |
| `descending` | whether to reverse the default ascending value ordering |

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/ReductionOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/ReductionOps.html)


### `cumProd` {#cumProd}

Describes a same-shape cumulative numeric product; default order is inclusive and forward.

<ApiExample file="FrontendExamples.java" region="opCumProd" />

**ReductionOps**

```java
Tensor cumProd(Tensor input, int axis)
Tensor cumProd(Tensor input, int axis, boolean exclusive, boolean reverse)
```

**Tensor**

```java
Tensor cumProd(int axis)
Tensor cumProd(int axis, boolean exclusive, boolean reverse)
```

| Parameter | Meaning |
| --- | --- |
| `input` | symbolic data operand; its dtype/shape must meet this operation family contract |
| `axis` | selected axis; negative indices count from the end of the input rank |
| `exclusive` | whether each prefix excludes the element at the current position |
| `reverse` | whether to traverse from the last coordinate toward the first |

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/ReductionOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/ReductionOps.html)


### `cumSum` {#cumSum}

Describes a same-shape cumulative numeric sum; default order is inclusive and forward.

<ApiExample file="FrontendExamples.java" region="opCumSum" />

**ReductionOps**

```java
Tensor cumSum(Tensor input, int axis)
Tensor cumSum(Tensor input, int axis, boolean exclusive, boolean reverse)
```

**Tensor**

```java
Tensor cumSum(int axis)
Tensor cumSum(int axis, boolean exclusive, boolean reverse)
```

| Parameter | Meaning |
| --- | --- |
| `input` | symbolic data operand; its dtype/shape must meet this operation family contract |
| `axis` | selected axis; negative indices count from the end of the input rank |
| `exclusive` | whether each prefix excludes the element at the current position |
| `reverse` | whether to traverse from the last coordinate toward the first |

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/ReductionOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/ReductionOps.html)


### `l1Norm` {#l1Norm}

Sums floating absolute values over selected axes; the chosen derivative at zero is zero.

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

| Parameter | Meaning |
| --- | --- |
| `input` | symbolic data operand; its dtype/shape must meet this operation family contract |
| `axes` | unique selected axes; negative entries count from the end, and an explicit empty array selects no axes |
| `keep` | whether selected reduction axes remain as singleton dimensions |
| `keepDimensions` | whether each reduced axis remains as a singleton instead of being removed |

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/ReductionOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/ReductionOps.html)


### `l2Norm` {#l2Norm}

Describes floating sqrt(sum(x*x)) over selected axes; zero norm is a singular point mathematically.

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

| Parameter | Meaning |
| --- | --- |
| `input` | symbolic data operand; its dtype/shape must meet this operation family contract |
| `axes` | unique selected axes; negative entries count from the end, and an explicit empty array selects no axes |
| `keep` | whether selected reduction axes remain as singleton dimensions |
| `keepDimensions` | whether each reduced axis remains as a singleton instead of being removed |

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/ReductionOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/ReductionOps.html)


### `logSumExp` {#logSumExp}

Describes stable floating log(sum(exp(x))) over explicit axes using a maximum shift.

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

| Parameter | Meaning |
| --- | --- |
| `input` | symbolic data operand; its dtype/shape must meet this operation family contract |
| `axes` | unique selected axes; negative entries count from the end, and an explicit empty array selects no axes |
| `keep` | whether selected reduction axes remain as singleton dimensions |
| `keepDimensions` | whether each reduced axis remains as a singleton instead of being removed |

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/ReductionOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/ReductionOps.html)


### `max` {#max}

Reduces numeric maxima over selected axes; floating reverse mode distributes cotangents across tied extrema.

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

| Parameter | Meaning |
| --- | --- |
| `input` | symbolic data operand; its dtype/shape must meet this operation family contract |
| `axes` | unique selected axes; negative entries count from the end, and an explicit empty array selects no axes |
| `axis` | selected axis; negative indices count from the end of the input rank |
| `keep` | whether selected reduction axes remain as singleton dimensions |
| `keepDimensions` | whether each reduced axis remains as a singleton instead of being removed |

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/ReductionOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/ReductionOps.html)


### `mean` {#mean}

Averages floating values over selected axes; reverse mode divides the broadcast cotangent by the reduced count.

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

| Parameter | Meaning |
| --- | --- |
| `input` | symbolic data operand; its dtype/shape must meet this operation family contract |
| `axes` | unique selected axes; negative entries count from the end, and an explicit empty array selects no axes |
| `axis` | selected axis; negative indices count from the end of the input rank |
| `keep` | whether selected reduction axes remain as singleton dimensions |
| `mask` | BOOL keep-mask broadcast over the input or attention score domain |
| `keepDimensions` | whether each reduced axis remains as a singleton instead of being removed |

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/ReductionOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/ReductionOps.html)


### `min` {#min}

Reduces numeric minima over selected axes; floating reverse mode distributes cotangents across tied extrema.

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

| Parameter | Meaning |
| --- | --- |
| `input` | symbolic data operand; its dtype/shape must meet this operation family contract |
| `axes` | unique selected axes; negative entries count from the end, and an explicit empty array selects no axes |
| `axis` | selected axis; negative indices count from the end of the input rank |
| `keep` | whether selected reduction axes remain as singleton dimensions |
| `keepDimensions` | whether each reduced axis remains as a singleton instead of being removed |

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/ReductionOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/ReductionOps.html)


### `prod` {#prod}

Multiplies numeric values over selected axes, preserving dtype; the empty-domain identity is typed one.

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

| Parameter | Meaning |
| --- | --- |
| `input` | symbolic data operand; its dtype/shape must meet this operation family contract |
| `axes` | unique selected axes; negative entries count from the end, and an explicit empty array selects no axes |
| `axis` | selected axis; negative indices count from the end of the input rank |
| `keep` | whether selected reduction axes remain as singleton dimensions |
| `keepDimensions` | whether each reduced axis remains as a singleton instead of being removed |

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/ReductionOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/ReductionOps.html)


### `sort` {#sort}

Orders values along one axis, ascending by default; descriptor inference also accepts BOOL, and floating value gradients follow the selected permutation.

<ApiExample file="FrontendExamples.java" region="opSort" />

**ReductionOps**

```java
Tensor sort(Tensor input, int axis)
Tensor sort(Tensor input, int axis, boolean descending)
```

**Tensor**

```java
Tensor sort(int axis)
Tensor sort(int axis, boolean descending)
```

| Parameter | Meaning |
| --- | --- |
| `input` | symbolic data operand; its dtype/shape must meet this operation family contract |
| `axis` | selected axis; negative indices count from the end of the input rank |
| `descending` | whether to reverse the default ascending value ordering |

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/ReductionOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/ReductionOps.html)


### `standardDeviation` {#standardDeviation}

Describes square root of floating variance, with correction defaulting to zero; zero variance is a singular point mathematically.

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

| Parameter | Meaning |
| --- | --- |
| `input` | symbolic data operand; its dtype/shape must meet this operation family contract |
| `axes` | unique selected axes; negative entries count from the end, and an explicit empty array selects no axes |
| `keep` | whether selected reduction axes remain as singleton dimensions |
| `correction` | nonnegative degrees-of-freedom subtraction in the variance denominator N-correction |
| `keepDimensions` | whether each reduced axis remains as a singleton instead of being removed |

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/ReductionOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/ReductionOps.html)


### `sum` {#sum}

Sums numeric values over selected axes, preserving dtype; the empty-domain identity is typed zero.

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

| Parameter | Meaning |
| --- | --- |
| `input` | symbolic data operand; its dtype/shape must meet this operation family contract |
| `axes` | unique selected axes; negative entries count from the end, and an explicit empty array selects no axes |
| `axis` | selected axis; negative indices count from the end of the input rank |
| `keepDimensions` | whether each reduced axis remains as a singleton instead of being removed |
| `mask` | BOOL keep-mask broadcast over the input or attention score domain |

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/ReductionOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/ReductionOps.html)


### `sumToShape` {#sumToShape}

Sums leading and aligned broadcast axes to an exact target shape, preserving the numeric dtype.

<ApiExample file="FrontendExamples.java" region="opSumToShape" />

**ReductionOps**

```java
Tensor sumToShape(Tensor input, Shape targetShape)
```

**Tensor**

```java
Tensor sumToShape(Shape targetShape)
```

| Parameter | Meaning |
| --- | --- |
| `input` | symbolic data operand; its dtype/shape must meet this operation family contract |
| `targetShape` | reduction target of rank no greater than input; each right-aligned target extent must equal the source extent or be one (checked for static pairs, deferred for symbolic pairs); extra leading source axes are summed away |

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/ReductionOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/ReductionOps.html)


### `topK` {#topK}

Selects values and INT64 source indices; defaults to the largest values in sorted order.

<ApiExample file="FrontendExamples.java" region="opTopK" />

**ReductionOps**

```java
TopKResult topK(Tensor input, long k, int axis)
TopKResult topK(Tensor input, long k, int axis, boolean largest, boolean sorted)
```

**Tensor**

```java
TopKResult topK(long k, int axis)
TopKResult topK(long k, int axis, boolean largest, boolean sorted)
```

| Parameter | Meaning |
| --- | --- |
| `input` | symbolic data operand; its dtype/shape must meet this operation family contract |
| `k` | number of retained elements along the selected axis, bounded by its extent |
| `axis` | selected axis; negative indices count from the end of the input rank |
| `largest` | whether to select largest rather than smallest values |
| `sorted` | whether selected top-k outputs are ordered by selected value |

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/ReductionOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/ReductionOps.html)


### `variance` {#variance}

Describes floating sum((x-mean(x))^2)/(N-correction), with correction defaulting to zero.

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

| Parameter | Meaning |
| --- | --- |
| `input` | symbolic data operand; its dtype/shape must meet this operation family contract |
| `axes` | unique selected axes; negative entries count from the end, and an explicit empty array selects no axes |
| `keep` | whether selected reduction axes remain as singleton dimensions |
| `correction` | nonnegative degrees-of-freedom subtraction in the variance denominator N-correction |
| `keepDimensions` | whether each reduced axis remains as a singleton instead of being removed |

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/ReductionOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/ReductionOps.html)

## Related topics

- [Frontend index and all operation names](index.md)
- [Dtype, shapes, precision and casting](concepts.md)
- [Supporting public API members](support-api.md)
- [Backend constraints](../../backends/index.md)
