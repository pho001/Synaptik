<!-- docusaurus
title: Padding, repetition and joining
-->

# Padding, repetition and joining

Choose by where the extra elements or dimensions should come from. To extract a region without adding elements, see [slicing and functional updates](slicing-updates.md).

## Padding, repetition and joining

| Use | Result |
| --- | --- |
| [`pad`](#pad) | Add a constant border. Extent $i$ grows from $d_i$ to $d_i+b_i+a_i$ |
| [`tile`](#tile) | Repeat data. Extent $i$ becomes $r_id_i$ |
| [`Tensor.concat`](#concat) | Join inputs along an existing axis; its extent is the sum of input extents |
| [`Tensor.stack`](#stack) | Add a new axis whose extent is the number of inputs |
| [`unstack`](#unstack) | Return ordered selections with the chosen axis removed from each |

**Padding and repetition:** `before` and `after` supply one nonnegative count per axis. `repeats` supplies one strictly positive count per axis. `tile` can repeat an extent-two vector to extent six; singleton broadcasting cannot. The pad fill `constantValue` must match input dtype exactly: a `double` wraps FLOAT64, so for FLOAT32 pass `ScalarValue.float32(...)`.

**Joining and splitting:** `concat` and `stack` take nonempty ordered sequences of same-dtype tensors and do not promote dtype. For `concat`, ranks and all non-concatenated extents must match. `stack` instead requires identical shapes and uses insertion axes `[-rank-1,rank]`, normalizing negatives against output rank. For `concat` and `unstack`, negative axes count from the end of the input rank. `unstack` requires a static selected extent; a zero extent returns no selections.

**Gradients:** reverse mode crops padding away, sums repeated tile contributions, splits concatenated cotangents, or unpacks the stacked axis.

## Operations and overloads

`concat` and `stack` are static on both owning classes. For an instance method the receiver is the input; the factory takes it explicitly. See [transform implementation and limits](transforms.md#implementation-and-limits).

### `concat` {#concat}

Joins nonempty same-dtype inputs along an existing axis, requiring all other dimensions to match.

<ApiExample file="FrontendExamples.java" region="opConcat" />

**CompositionOps**

```java
Tensor concat(int axis, Tensor... inputs)
```

**Tensor**

```java
Tensor concat(int axis, Tensor... inputs)
```

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/CompositionOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/CompositionOps.html)


### `pad` {#pad}

Pads each axis by nonnegative before/after counts using an exactly dtype-matching scalar constant.

<ApiExample file="FrontendExamples.java" region="opPad" />

**TransformOps**

```java
Tensor pad(Tensor input, long[] before, long[] after, double constantValue)
Tensor pad(Tensor input, long[] before, long[] after, ScalarValue constantValue)
```

**Tensor**

```java
Tensor pad(long[] before, long[] after, double constantValue)
Tensor pad(long[] before, long[] after, ScalarValue constantValue)
```

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/TransformOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/TransformOps.html)


### `stack` {#stack}

Inserts an axis enumerating nonempty same-dtype, identical-shape inputs.

<ApiExample file="FrontendExamples.java" region="opStack" />

**CompositionOps**

```java
Tensor stack(int axis, Tensor... inputs)
```

**Tensor**

```java
Tensor stack(int axis, Tensor... inputs)
```

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/CompositionOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/CompositionOps.html)


### `tile` {#tile}

Repeats logical values by one positive repeat count per axis; reverse mode sums repeated contributions.

<ApiExample file="FrontendExamples.java" region="opTile" />

**TransformOps**

```java
Tensor tile(Tensor input, long... repeats)
```

**Tensor**

```java
Tensor tile(long... repeats)
```

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/TransformOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/TransformOps.html)


### `unstack` {#unstack}

Returns ordered selections along a statically known axis, removing it from each output.

<ApiExample file="FrontendExamples.java" region="opUnstack" />

**CompositionOps**

```java
List<Tensor> unstack(Tensor input, int axis)
```

**Tensor**

```java
java.util.List<Tensor> unstack(int axis)
```

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/CompositionOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/CompositionOps.html)
