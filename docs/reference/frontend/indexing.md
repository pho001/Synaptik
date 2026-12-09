<!-- docusaurus
title: Indexing, embedding and scatter
-->

# Indexing, embedding and scatter

Choose by how you specify a coordinate: a Java index, an index tensor along one axis, or a tensor of coordinate tuples. To write updates instead of reading values, use [the matching scatter operation](#scatter-is-functional-collision-handling).

**Shared parameters:** `data`, `input`, or the fluent receiver is the source tensor (the base for scatter). `axis` selects an existing dimension; negative axes count from the end. `indices` holds INT32 or INT64 coordinate values, not rounded floating values. Index tensors do not carry gradients.

See [shape and axis conventions](concepts.md#shape) and [functional updates](transforms.md).

## Gather coordinate algebra

Let data shape be $D=(d_0,\ldots,d_{r-1})$, index shape $I$, selected axis $a$, tuple depth $k$, and batch count $b$.

| API | Output shape / meaning |
| --- | --- |
| [`select(axis,index)`](#select) | $D[:a]+D[a+1:]$; choose one Java coordinate and remove axis $a$ |
| [`gather(indices,axis)`](#gather) | $D[:a]+I+D[a+1:]$; replace axis $a$ by the whole index shape |
| [`embedding(indices)`](#embedding) | $I+[E]$ for a rank-two floating table $[V,E]$; gather rows on axis zero |
| [`gatherElements(indices,axis)`](#gatherElements) | $I$; index rank equals data rank and nonselected extents may be smaller but not larger |
| [`gatherNd(indices,batchDimensions)`](#gatherNd) | $I[:-1]+D[b+k:]$; the last index extent is the static tuple depth $k$ |
| [`oneHot(depth)`](#oneHot) | $D+[depth]$ with BOOL output; append a positive category count to the integral index shape |

Here `+` concatenates dimension lists, $V$ is vocabulary size, and $E$ is embedding width. A scalar index tensor works with ordinary gather, not ND gather, which needs a tuple axis.

**ND tuples and batches:** `batchDimensions` defaults to zero. For $b$ batch dimensions, require $0\le b<\min(\operatorname{rank}(I),r)$ and exactly matching leading $b$ extents. Tuples index the next $k$ dimensions after the prefix, with static $1\le k\le r-b$. Any remaining data dimensions are copied as whole slices.

<ApiExample file="FrontendExamples.java" region="indexing" />

Floating gather reverse mode is scatter-add: if index 1 occurs twice, both uses contribute to source row 1. In the shared example, summing two copies of row 1 gives gradient `[0,0,2,2,0,0]` for a `[3,2]` table. Embedding is not a separate storage object or trainable layer: a table becomes model state only through a higher-level state owner.

## Scatter is functional collision handling

All scatter operations return a new tensor with the base shape and dtype. `updates` must match the base dtype exactly; there is no implicit promotion.

| Use | Required update shape |
| --- | --- |
| [`scatterAdd`](#scatterAdd) for additive updates along one axis | The exact output shape of `gather`; repeated destinations accumulate |
| [`scatterElements`](#scatterElements) for element updates along one axis | Same shape as `indices`, at base rank. Nonselected extents may be smaller than, but must not exceed, the base extents |
| [`scatterNd`](#scatterNd) for coordinate-tuple updates | The exact output shape of `gatherNd` |

The default `scatterElements`/`scatterNd` reduction is `NONE`; ND batch count defaults to zero. The explicit `ScatterReduction` controls collisions:

| Policy | Addressed output cell |
| --- | --- |
| NONE | replacement by its unique update; duplicate destinations are an execution error |
| ADD | base plus every addressed update |
| MUL | base times every addressed update |
| MIN / MAX | extremum of base and every addressed update |

**Preserved cells and numeric behavior:** an unaddressed cell retains its exact base representation. BOOL supports only `NONE`. Integral `ADD`/`MUL` are modular, without saturation. Floating `ADD`/`MUL` use rounded reduction trees, not an exact once-rounded result or guaranteed encounter order. `MIN`/`MAX` compare represented values including subnormals; NaN propagates without a source-payload promise, and opposite signed zeros choose negative zero for `MIN` and positive zero for `MAX`.

```mermaid
flowchart LR
  I["integral indices"] --> D["destination grouping"]
  U["updates"] --> D
  B["base value, included once"] --> R["NONE / ADD / MUL / MIN / MAX"]
  D --> R
  R --> O["new output; unaddressed cells unchanged"]
```

Floating gather/select and every listed scatter reduction have VJPs. Index outputs and BOOL one-hot are nondifferentiable.

- **`NONE`:** zero the base cotangent at replaced positions and gather the output cotangent for updates. This requires unique destinations.
- **`ADD`:** leave the base cotangent unchanged.
- **`MUL`:** differentiate the product of all other factors. Explicit zero counts let a sole zero factor receive the product of nonzero factors.
- **`MIN` / `MAX`:** split the cotangent equally among matching extrema. Count the base once and each repeated update separately. If NaN leaves no equality-matching winner, that route contributes zero.

See [IndexVjpRules](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/autograd/IndexVjpRules.java) for the selected subgradient and higher-order boundary.

## Implementation and bounds

[Factory/source implementation (`IndexOps`)](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/IndexOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/IndexOps.html) · [Descriptor inference (`IndexInference`)](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/operation/IndexInference.java) · [Collision numerics (`ScatterReduction`)](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/operation/ScatterReduction.java)

**At execution:** backend support, bounds checks, and duplicate detection need actual runtime values. Successful descriptor construction does not prove that the indices are in bounds, and the frontend does not promise silent clamping.

## Complete operation and overload catalogue

Use the fluent `Tensor` form on the source or the static `IndexOps` form with the source passed explicitly.

### `embedding` {#embedding}

Use when integral IDs address rows of a vocabulary table.

<ApiExample file="FrontendExamples.java" region="opEmbedding" />

**IndexOps**

```java
Tensor embedding(Tensor weights, Tensor indices)
```

**Tensor**

```java
Tensor embedding(Tensor indices)
```

### `gather` {#gather}

Use when the same index tensor selects slices along one axis.

<ApiExample file="FrontendExamples.java" region="opGather" />

**IndexOps**

```java
Tensor gather(Tensor data, Tensor indices, int axis)
```

**Tensor**

```java
Tensor gather(Tensor indices, int axis)
```

### `gatherElements` {#gatherElements}

Use when the index tensor specifies one source element per output position.

<ApiExample file="FrontendExamples.java" region="opGatherElements" />

**IndexOps**

```java
Tensor gatherElements(Tensor data, Tensor indices, int axis)
```

**Tensor**

```java
Tensor gatherElements(Tensor indices, int axis)
```

### `gatherNd` {#gatherNd}

Use when each index is a tuple of coordinates rather than a single coordinate along an axis.

<ApiExample file="FrontendExamples.java" region="opGatherNd" />

**IndexOps**

```java
Tensor gatherNd(Tensor data, Tensor indices)
Tensor gatherNd(Tensor data, Tensor indices, int batchDimensions)
```

**Tensor**

```java
Tensor gatherNd(Tensor indices)
Tensor gatherNd(Tensor indices, int batchDimensions)
```

### `oneHot` {#oneHot}

Returns a nondifferentiable indicator, not a floating category vector.

<ApiExample file="FrontendExamples.java" region="opOneHot" />

**IndexOps**

```java
Tensor oneHot(Tensor indices, long depth)
```

**Tensor**

```java
Tensor oneHot(long depth)
```

### `scatterAdd` {#scatterAdd}

Use for the additive counterpart of [`gather`](#gather).

<ApiExample file="FrontendExamples.java" region="opScatterAdd" />

**IndexOps**

```java
Tensor scatterAdd(Tensor data, Tensor indices, Tensor updates, int axis)
```

**Tensor**

```java
Tensor scatterAdd(Tensor indices, Tensor updates, int axis)
```

### `scatterElements` {#scatterElements}

Use for the update counterpart of [`gatherElements`](#gatherElements).

<ApiExample file="FrontendExamples.java" region="opScatterElements" />

**IndexOps**

```java
Tensor scatterElements(Tensor data, Tensor indices, Tensor updates, int axis)
Tensor scatterElements(Tensor data, Tensor indices, Tensor updates, int axis, ScatterReduction reduction)
```

**Tensor**

```java
Tensor scatterElements(Tensor indices, Tensor updates, int axis)
Tensor scatterElements(Tensor indices, Tensor updates, int axis, ScatterReduction reduction)
```

### `scatterNd` {#scatterNd}

Use for the update counterpart of [`gatherNd`](#gatherNd).

<ApiExample file="FrontendExamples.java" region="opScatterNd" />

**IndexOps**

```java
Tensor scatterNd(Tensor data, Tensor indices, Tensor updates)
Tensor scatterNd(Tensor data, Tensor indices, Tensor updates, ScatterReduction reduction)
Tensor scatterNd(Tensor data, Tensor indices, Tensor updates, ScatterReduction reduction, int batchDimensions)
```

**Tensor**

```java
Tensor scatterNd(Tensor indices, Tensor updates)
Tensor scatterNd(Tensor indices, Tensor updates, ScatterReduction reduction)
Tensor scatterNd(Tensor indices, Tensor updates, ScatterReduction reduction, int batchDimensions)
```

### `select` {#select}

Pass one Java `long index` to remove the selected axis. **Symbolic extent:** only nonnegative coordinates are accepted. With a static extent, a negative index counts from the end. This does not imply that negative index tensor values work on every gather or scatter path.

<ApiExample file="FrontendExamples.java" region="opSelect" />

**IndexOps**

```java
Tensor select(Tensor input, int axis, long index)
```

**Tensor**

```java
Tensor select(int axis, long index)
```

## Related topics

- [Frontend index and all operation names](index.md)
- [Dtype, shapes, precision and casting](concepts.md)
- [Supporting public API members](support-api.md)
- [Backend constraints](../../backends/index.md)
