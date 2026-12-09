<!-- docusaurus
title: Cumulative scans
-->

# Cumulative scans

[Reductions index and shared rules](reductions.md) · [Axes and broadcasting](concepts.md#shape)

Use [`cumSum`](#cumSum) for running totals or [`cumProd`](#cumProd) for running products. Both preserve shape and accept floating or signed integral input. Integral arithmetic retains its fixed-width dtype and is not differentiable. These are primitive axis scans, not [structured `Scan` bodies](random-control.md#scan).

| Option | Default | Set to `true` for |
| --- | --- | --- |
| `exclusive` | Include the current element | Exclude it; the first result in traversal order is typed zero for sum or typed one for product |
| `reverse` | Traverse forward | Traverse from the last coordinate to the first, without changing output shape |

For inclusive-forward `cumSum`, $y_i=\sum_{j\le i}x_j$; exclusive-forward omits $j=i$. In reverse mode, the sum reverses accumulation direction; the product must preserve its zero-factor semantics.

In the static `ReductionOps` forms, `input` is the fluent `Tensor` receiver. Negative `axis` values count from the end.

## Operations

### `cumProd` {#cumProd}

Multiplies the values reached so far along one axis.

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

### `cumSum` {#cumSum}

Adds the values reached so far along one axis.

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

## Source and Java API

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/ReductionOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/ReductionOps.html)
