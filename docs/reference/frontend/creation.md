<!-- docusaurus
title: Inputs and constant factories
-->

# Inputs and constant factories

Choose between an input to bind at execution and a value built into the symbolic graph. None of these factories creates a host array. See [lazy tensors and descriptors](concepts.md).

| If you need… | Use |
| --- | --- |
| A distinct input slot with no producer | [`Tensor.input`](#input); bind it when execution needs its value |
| One exact scalar or a constant over a shape | [`Tensor.scalar`](#scalar) or [`Tensor.full`](#full); the `ScalarValue` sets the dtype and the fill has no data dependencies |
| Integer coordinate values along an axis | [`Tensor.iota`](#iota); the requested dtype must be INT32 or INT64 |
| A seeded expression from your own recipe | [`Tensor.initialized`](#initialized) |
| Zeros or ones matching an existing descriptor | [`CreationOps.zerosLike`](#zerosLike) or [`CreationOps.onesLike`](#onesLike) |

For an index tuple $i=(i_0,\ldots,i_{r-1})$, `full(s,c)` means $y_i=c$ and `iota(s,a,t)` means $y_i=i_a$ in integral dtype $t$. Here $s$ is the output shape, $c$ the exact scalar, and $a$ a normalized axis of the output. A rank-zero fill contains one value; a zero extent gives an empty result. Iota requires an existing axis, so rank-zero iota is invalid. **Dynamic or empty iota:** symbolic construction accepts these shapes, but execution requires a supported specialization.

**Seeded recipe:** `initialized` invokes `TensorInitializer` during graph construction with `(shape,dataType,seed)`, passes the seed unchanged, and checks the output descriptor exactly. The recipe returns an expression, not parameter or state ownership.

**Descriptor-only constants:** `zerosLike` and `onesLike` copy only dtype and shape. There is no data dependency or derivative from those constants to the reference.

<ApiExample file="FrontendExamples.java" region="lazyConstants" />

## Implementation boundary

[CreationOps.java](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/CreationOps.java) creates the producers for constants and constructed values; `Tensor.input` creates an unbound leaf. Invalid or null dtype/shape is rejected before execution. A descriptor cannot prove numeric-value constraints, and a frontend dtype does not guarantee native backend support.

## Complete operation and overload catalogue

`CreationOps` and `Tensor` expose the static factories shown below. The instance methods `backward()`, `descriptor()`, and `provenance()` operate on existing symbolic tensors.


### `backward` {#backward}

Constructs symbolic reverse-mode gradients of this floating scalar; it does not execute a numerical backward pass.

<ApiExample file="FrontendExamples.java" region="opBackward" />

**Tensor**

```java
Gradients backward()
```

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/Tensor.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/Tensor.html)


### `descriptor` {#descriptor}

Inspects logical dtype and shape without evaluation or download.

<ApiExample file="FrontendExamples.java" region="opDescriptor" />

**Tensor**

```java
TensorDescriptor descriptor()
```

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/Tensor.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/Tensor.html)


### `full` {#full}

Describes an exact constant fill whose scalar determines the element dtype.

<ApiExample file="FrontendExamples.java" region="opFull" />

**CreationOps**

```java
Tensor full(Shape shape, ScalarValue value)
```

**Tensor**

```java
Tensor full(Shape shape, ScalarValue value)
```

| Parameter | Meaning |
| --- | --- |
| `shape` | non-null requested logical dimensions, independent of physical storage |
| `value` | exact typed scalar defining fill representation and result dtype |

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/CreationOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/CreationOps.html)


### `initialized` {#initialized}

Invokes a seeded symbolic initializer and requires the requested dtype and shape; no storage is allocated.

<ApiExample file="FrontendExamples.java" region="opInitialized" />

**CreationOps**

```java
Tensor initialized(Shape shape, DataType dataType, TensorInitializer initializer, long seed)
```

**Tensor**

```java
Tensor initialized(Shape shape, DataType dataType, TensorInitializer initializer, long seed)
```

Pass a non-null logical `shape` and the desired `dataType`, independent of physical storage.

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/CreationOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/CreationOps.html)


### `input` {#input}

Declares an unbound symbolic leaf, identified by object identity rather than by its descriptor.

<ApiExample file="FrontendExamples.java" region="opInput" />

**Tensor**

```java
Tensor input(TensorDescriptor descriptor)
Tensor input(DataType dataType, Shape shape)
```

Pass a non-null `descriptor`, or specify its `dataType` and `shape` separately.

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/Tensor.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/Tensor.html)


### `iota` {#iota}

Describes zero-based INT32 or INT64 coordinates along one axis, repeated on the other axes.

<ApiExample file="FrontendExamples.java" region="opIota" />

**CreationOps**

```java
Tensor iota(Shape shape, int axis, DataType dataType)
```

**Tensor**

```java
Tensor iota(Shape shape, int axis, DataType dataType)
```

Pass a non-null output `shape`. Negative `axis` values count from the end of that shape.

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/CreationOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/CreationOps.html)


### `onesLike` {#onesLike}

Creates a typed one constant matching only the reference descriptor; no value dependency remains.

<ApiExample file="FrontendExamples.java" region="opOnesLike" />

**CreationOps**

```java
Tensor onesLike(Tensor reference)
```

| Parameter | Meaning |
| --- | --- |
| `reference` | tensor supplying dtype and shape only, without a data dependency in the resulting constant |

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/CreationOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/CreationOps.html)


### `provenance` {#provenance}

Inspects the canonical producer and output position; unbound inputs have no producer.

<ApiExample file="FrontendExamples.java" region="opProvenance" />

**Tensor**

```java
Optional<TensorProvenance> provenance()
```

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/Tensor.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/Tensor.html)


### `scalar` {#scalar}

Describes one exact rank-zero constant with one logical element.

<ApiExample file="FrontendExamples.java" region="opScalar" />

**CreationOps**

```java
Tensor scalar(ScalarValue value)
```

**Tensor**

```java
Tensor scalar(ScalarValue value)
```

| Parameter | Meaning |
| --- | --- |
| `value` | exact typed scalar defining fill representation and result dtype |

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/CreationOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/CreationOps.html)


### `zerosLike` {#zerosLike}

Creates a typed zero constant matching only the reference descriptor; no value dependency remains.

<ApiExample file="FrontendExamples.java" region="opZerosLike" />

**CreationOps**

```java
Tensor zerosLike(Tensor reference)
```

| Parameter | Meaning |
| --- | --- |
| `reference` | tensor supplying dtype and shape only, without a data dependency in the resulting constant |

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/CreationOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/CreationOps.html)

## Related topics

- [Frontend index and all operation names](index.md)
- [Dtype, shapes, precision and casting](concepts.md)
- [Supporting public API members](support-api.md)
- [Backend constraints](../../backends/index.md)
