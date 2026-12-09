<!-- docusaurus
title: Shape and axis reordering
-->

# Shape and axis reordering

These [logical shape](concepts.md#shape) operations preserve dtype and do not prescribe physical storage. For reversing coordinates within an axis, see [strided slices](slicing-updates.md#flip); for repeated values or new border elements, see [padding, repetition and joining](padding-joining.md).

## Shape and coordinate maps

| If you need to… | Use |
| --- | --- |
| Change dimensions but keep the element count and logical linear order | [`reshape`](#reshape) |
| Broadcast a singleton or add leading broadcast axes | [`expand`](#expand) |
| Add or remove one size-one axis | [`expandDims`](#expandDims), [`squeeze`](#squeeze) |
| Reorder all axes, or just swap the two axes of a matrix | [`permute`](#permute), [`transpose`](#transpose) |
| Mark contiguity without asking for a physical copy | [`contiguous`](#contiguous) |

**Shape checks:** `reshape(Shape)` compares known element counts and defers unresolved equality to specialization. `reshape(long...)` can infer one extent from `-1`, with checked size arithmetic. Other negative sizes, multiple `-1` entries, and ambiguous zero-product inference are rejected. `squeeze` requires a statically size-one axis, not a symbol that might later specialize to one.

**Axis order:** for permutation $p$, the output shape is $d_{p_0},\ldots,d_{p_{r-1}}$. Reverse mode uses the inverse permutation. `transpose()` accepts rank two only; it throws `IllegalStateException` otherwise.

<ApiExample file="FrontendExamples.java" region="shapeAndCasting" />

## Operations and overloads

Fluent forms use the receiver as the input; static factories take it explicitly. See [transform implementation and limits](transforms.md#implementation-and-limits).

### `contiguous` {#contiguous}

Creates a logical contiguous marker without allocation or a physical runtime-layout guarantee.

<ApiExample file="FrontendExamples.java" region="opContiguous" />

**TransformOps**

```java
Tensor contiguous(Tensor input)
```

**Tensor**

```java
Tensor contiguous()
```



### `expand` {#expand}

Broadcasts singleton or leading axes directionally to an exact shape; reverse mode sums duplicated contributions.

<ApiExample file="FrontendExamples.java" region="opExpand" />

**TransformOps**

```java
Tensor expand(Tensor input, Shape targetShape)
Tensor expand(Tensor input, long... requestedShape)
```

**Tensor**

```java
Tensor expand(Shape targetShape)
Tensor expand(long... requestedShape)
```

| Parameter | Meaning |
| --- | --- |
| `targetShape` | directional broadcast target with rank at least input rank; each right-aligned input extent must equal the target extent or be one |
| `requestedShape` | nonnegative static target sizes satisfying the same directional broadcast rules |

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/TransformOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/TransformOps.html)


### `expandDims` {#expandDims}

Inserts one statically singleton axis while preserving dtype and logical values.

<ApiExample file="FrontendExamples.java" region="opExpandDims" />

**TransformOps**

```java
Tensor expandDims(Tensor input, int axis)
```

**Tensor**

```java
Tensor expandDims(int axis)
```

| Parameter | Meaning |
| --- | --- |
| `axis` | insertion position in [-rank-1,rank]; negative indices normalize against output rank |

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/TransformOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/TransformOps.html)


### `permute` {#permute}

Pass a complete permutation of the input axes in output-axis order, with no duplicates after negative axes are normalized.

<ApiExample file="FrontendExamples.java" region="opPermute" />

**TransformOps**

```java
Tensor permute(Tensor input, int... axes)
```

**Tensor**

```java
Tensor permute(int... requestedAxes)
```



### `reshape` {#reshape}

Changes logical shape without changing logical element order; known element counts must agree and no physical layout is prescribed.

<ApiExample file="FrontendExamples.java" region="opReshape" />

**TransformOps**

```java
Tensor reshape(Tensor input, Shape targetShape)
Tensor reshape(Tensor input, long... requestedShape)
```

**Tensor**

```java
Tensor reshape(Shape targetShape)
Tensor reshape(long... requestedShape)
```

| Parameter | Meaning |
| --- | --- |
| `targetShape` | output shape preserving input element count wherever statically checkable; this is a reshape, not directional broadcasting |
| `requestedShape` | static output sizes preserving element count; at most one -1 requests an inferred extent |

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/TransformOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/TransformOps.html)


### `squeeze` {#squeeze}

Removes one statically known singleton axis while preserving dtype and logical values.

<ApiExample file="FrontendExamples.java" region="opSqueeze" />

**TransformOps**

```java
Tensor squeeze(Tensor input, int axis)
```

**Tensor**

```java
Tensor squeeze(int axis)
```

| Parameter | Meaning |
| --- | --- |
| `axis` | selected axis; negative indices count from the end of the input rank |

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/TransformOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/TransformOps.html)


### `transpose` {#transpose}

Swaps the two axes of a rank-two tensor; use permute for other ranks.

<ApiExample file="FrontendExamples.java" region="opTranspose" />

**TransformOps**

```java
Tensor transpose(Tensor input)
```

**Tensor**

```java
Tensor transpose()
```

## Source and Java API

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/TransformOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/TransformOps.html)
