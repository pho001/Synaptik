<!-- docusaurus
title: Inputs and constant factories
-->

# Inputs and constant factories

Prerequisites: [lazy tensors and descriptors](concepts.md). These factories describe values, not host arrays. A `Full` operation has no data dependencies; its exact scalar determines the output dtype. An input instead has no producer and must be bound when its value is needed.

For an index tuple $i=(i_0,\ldots,i_{r-1})$, `full(s,c)` means $y_i=c$ and `iota(s,a,t)` means $y_i=i_a$ in integral dtype $t$. Here $s$ is the output shape, $c$ an exact scalar parameter and $a$ a normalized axis. A rank-zero full contains one value; an empty shape extent contains none. Iota requires a real axis, so rank-zero iota is invalid. Dynamic and empty output shapes are allowed by the symbolic iota contract; execution still requires supported specialization.

`initialized` calls the Java `TensorInitializer` recipe during construction with `(shape,dataType,seed)` and checks its output descriptor exactly. The recipe returns an expression; it does not confer parameter/state ownership. `zerosLike`/`onesLike` copy only the reference descriptor into constants, **not** its data dependency. Therefore no derivative flows from those constants to the reference merely because its shape was used.

<ApiExample file="FrontendExamples.java" region="lazyConstants" />

## Implementation boundary

[CreationOps.java](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/CreationOps.java) creates the producers, while `Tensor.input` creates an unbound leaf. Invalid/null dtype or shape is rejected before execution; numeric-value errors cannot be inferred by inspecting a leaf descriptor. A factory's accepted logical dtype does not guarantee a matching native backend capability.

## Complete operation and overload catalogue
The signatures below include the fluent `Tensor` facade and the equivalent public factory forms. In a fluent signature the receiver is the input (or query/table/base) operand; in a static form that operand is explicit. Family rules above, the operation description below, and each parameter table apply together. Construction errors concern metadata/configuration; runtime value-domain and backend requirements still apply.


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

| Parameter | Meaning |
| --- | --- |
| `shape` | non-null requested logical dimensions, independent of physical storage |
| `dataType` | requested logical element type; iota accepts only INT32 or INT64 |
| `initializer` | symbolic seeded recipe required to return exactly the requested dtype and shape |
| `seed` | deterministic seed passed unchanged to the symbolic initializer |

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/CreationOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/CreationOps.html)


### `input` {#input}

Declares an unbound symbolic leaf, identified by object identity rather than by its descriptor.

<ApiExample file="FrontendExamples.java" region="opInput" />

**Tensor**

```java
Tensor input(TensorDescriptor descriptor)
Tensor input(DataType dataType, Shape shape)
```

| Parameter | Meaning |
| --- | --- |
| `descriptor` | non-null logical dtype and shape of the unbound input |
| `dataType` | requested logical element type; iota accepts only INT32 or INT64 |
| `shape` | non-null requested logical dimensions, independent of physical storage |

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

| Parameter | Meaning |
| --- | --- |
| `shape` | non-null requested logical dimensions, independent of physical storage |
| `axis` | selected axis; negative indices count from the end of the input rank |
| `dataType` | requested logical element type; iota accepts only INT32 or INT64 |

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
