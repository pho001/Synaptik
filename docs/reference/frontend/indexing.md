<!-- docusaurus
title: Indexing, embedding and scatter
-->

# Indexing, embedding and scatter

Prerequisites: [shape/axis conventions](concepts.md#shape) and [functional updates](transforms.md). Integral index **tensor values** are INT32 or INT64; they are not floating values rounded to integers. Index tensors do not carry gradients. Data-dependent index bounds are checked by the supported execution ABI; successful descriptor construction alone cannot prove them. Tensor operations never mutate their base input.

## Gather coordinate algebra

Let data shape be $D=(d_0,\ldots,d_{r-1})$, index shape $I$, selected axis $a$, tuple depth $k$, and batch count $b$.

| API | Output shape / meaning |
| --- | --- |
| select(axis,index) | $D[:a]+D[a+1:]$; choose one coordinate, removing axis $a$ |
| gather(indices,axis) | $D[:a]+I+D[a+1:]$; replace axis by the whole index shape |
| embedding(indices) | $I+[E]$ for table $[V,E]$; equivalent to gather on axis zero |
| gatherElements(indices,axis) | $I$; index rank equals data rank, and nonselected extents may be smaller but not larger |
| gatherNd(indices,batchDimensions) | $I[:-1]+D[b+k:]$; final index extent is static tuple depth $k$ |
| oneHot(depth) | $D+[depth]$ with BOOL output, for integral input indices |

Here `+` concatenates dimension lists; $V$ is vocabulary size and $E$ embedding width. `select` accepts a negative Java index only when the selected extent is static, allowing normalization from the end. A symbolic extent permits only nonnegative selection coordinates. Do not generalize this Java-coordinate normalization into a promise that arbitrary negative tensor IDs are valid for every gather/scatter path.

For ND indexing, $0\le b<\min(\operatorname{rank}(I),r)$ and the leading $b$ data/index dimensions must match exactly. The final index extent $k$ must be statically known and satisfy $1\le k\le r-b$. Index tuples address the next $k$ dimensions after the batch prefix; remaining data dimensions are copied as whole slices. The omitted `batchDimensions` defaults to zero. A scalar index tensor is valid for ordinary gather, but not for ND gather because ND needs its tuple axis.

<ApiExample file="FrontendExamples.java" region="indexing" />

Floating gather reverse mode is scatter-add: if index 1 occurs twice, both uses contribute to source row 1. In the shared example, summing two copies of row 1 gives gradient `[0,0,2,2,0,0]` for a `[3,2]` table. Embedding is not a separate storage object or trainable layer: a table becomes model state only through a higher-level state owner.

## Scatter is functional collision handling

`scatterAdd(indices,updates,axis)` uses the exact **gather** output shape for updates, preserves base dtype/shape, and accumulates repeated destinations. `scatterElements` instead uses equal index/update shapes of the base rank; nonselected extents may be smaller than, but must not exceed, the base extents. `scatterNd` uses the corresponding ND-gather shape for updates. Updates must exactly match base dtype; these APIs do not implicitly promote them.

The default `scatterElements`/`scatterNd` reduction is `NONE`; ND batch count defaults to zero. The explicit `ScatterReduction` controls collisions:

| Policy | Addressed output cell |
| --- | --- |
| NONE | replacement by its unique update; duplicate destinations are an execution error |
| ADD | base plus every addressed update |
| MUL | base times every addressed update |
| MIN / MAX | extremum of base and every addressed update |

An unaddressed cell retains its exact base representation. BOOL supports only NONE. Integral ADD/MUL are modular, without saturation. Floating ADD/MUL use rounded reduction trees, not an exact once-rounded result or guaranteed encounter order. MIN/MAX compare represented values including subnormals; NaN propagates without a source-payload promise, and opposite signed zeros choose negative zero for MIN and positive zero for MAX.

```mermaid
flowchart LR
  I["integral indices"] --> D["destination grouping"]
  U["updates"] --> D
  B["base value, included once"] --> R["NONE / ADD / MUL / MIN / MAX"]
  D --> R
  R --> O["new output; unaddressed cells unchanged"]
```

Floating gather/select and every listed scatter reduction have implemented VJPs; index outputs and BOOL one-hot are nondifferentiable. NONE zeros the base cotangent at replaced positions and gathers the output cotangent for updates. ADD leaves base cotangent unchanged. MUL differentiates the product of all other factors, using explicit zero counts so a sole zero factor still receives the product of nonzero factors. MIN/MAX split each cotangent equally among all matching base/update extrema, counting the base once and each duplicate update occurrence separately. If NaN leaves no equality-matching winner, that route contributes zero. `NONE` requires unique coordinates before replacement gradients are meaningful. Consult [IndexVjpRules](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/autograd/IndexVjpRules.java) for the selected subgradient and higher-order boundary rather than assuming every reduction is a smooth function.

## Implementation and bounds

[IndexOps](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/IndexOps.java) provides factories and [IndexInference](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/operation/IndexInference.java) checks descriptors. [ScatterReduction](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/operation/ScatterReduction.java) specifies collision numerics. Execution backend support, bounds checks and duplicate detection require real runtime values; there is no silent clamping fallback promised by the frontend.

## Complete operation and overload catalogue
The signatures below include the fluent `Tensor` facade and the equivalent public factory forms. In a fluent signature the receiver is the input (or query/table/base) operand; in a static form that operand is explicit. Family rules above, the operation description below, and each parameter table apply together. Construction errors concern metadata/configuration; runtime value-domain and backend requirements still apply.


### `embedding` {#embedding}

Gathers rows from this rank-two floating table using integral IDs; output shape is indices.shape followed by embedding width.

<ApiExample file="FrontendExamples.java" region="opEmbedding" />

**IndexOps**

```java
Tensor embedding(Tensor weights, Tensor indices)
```

**Tensor**

```java
Tensor embedding(Tensor indices)
```

| Parameter | Meaning |
| --- | --- |
| `weights` | rank-two floating embedding table [vocabularySize,embeddingWidth] |
| `indices` | INT32 or INT64 coordinates interpreted according to this indexing operation |

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/IndexOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/IndexOps.html)


### `gather` {#gather}

Replaces one data axis by the complete integral-index tensor shape; repeated indices accumulate data gradients.

<ApiExample file="FrontendExamples.java" region="opGather" />

**IndexOps**

```java
Tensor gather(Tensor data, Tensor indices, int axis)
```

**Tensor**

```java
Tensor gather(Tensor indices, int axis)
```

| Parameter | Meaning |
| --- | --- |
| `data` | source tensor being indexed or functionally updated |
| `indices` | INT32 or INT64 coordinates interpreted according to this indexing operation |
| `axis` | selected axis; negative indices count from the end of the input rank |

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/IndexOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/IndexOps.html)


### `gatherElements` {#gatherElements}

Gathers elements along one axis; integral indices have the data rank and no larger nonselected extents.

<ApiExample file="FrontendExamples.java" region="opGatherElements" />

**IndexOps**

```java
Tensor gatherElements(Tensor data, Tensor indices, int axis)
```

**Tensor**

```java
Tensor gatherElements(Tensor indices, int axis)
```

| Parameter | Meaning |
| --- | --- |
| `data` | source tensor being indexed or functionally updated |
| `indices` | INT32 or INT64 coordinates interpreted according to this indexing operation |
| `axis` | selected axis; negative indices count from the end of the input rank |

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/IndexOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/IndexOps.html)


### `gatherNd` {#gatherNd}

Gathers integral coordinate tuples with statically known last-axis tuple depth; batchDimensions defaults to zero.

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

| Parameter | Meaning |
| --- | --- |
| `data` | source tensor being indexed or functionally updated |
| `indices` | INT32 or INT64 coordinates interpreted according to this indexing operation |
| `batchDimensions` | number of leading data/index axes treated as matching independent batches, default zero |

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/IndexOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/IndexOps.html)


### `oneHot` {#oneHot}

Appends a positive-depth BOOL indicator axis to integral indices; the result is nondifferentiable.

<ApiExample file="FrontendExamples.java" region="opOneHot" />

**IndexOps**

```java
Tensor oneHot(Tensor indices, long depth)
```

**Tensor**

```java
Tensor oneHot(long depth)
```

| Parameter | Meaning |
| --- | --- |
| `indices` | INT32 or INT64 coordinates interpreted according to this indexing operation |
| `depth` | positive number of categories appended as the final BOOL indicator dimension |

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/IndexOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/IndexOps.html)


### `scatterAdd` {#scatterAdd}

Adds gather-shaped updates at integral-indexed destinations, accumulating repeats without mutating the base.

<ApiExample file="FrontendExamples.java" region="opScatterAdd" />

**IndexOps**

```java
Tensor scatterAdd(Tensor data, Tensor indices, Tensor updates, int axis)
```

**Tensor**

```java
Tensor scatterAdd(Tensor indices, Tensor updates, int axis)
```

| Parameter | Meaning |
| --- | --- |
| `data` | source tensor being indexed or functionally updated |
| `indices` | INT32 or INT64 coordinates interpreted according to this indexing operation |
| `updates` | same-dtype values with the exact shape prescribed by the corresponding gather operation |
| `axis` | selected axis; negative indices count from the end of the input rank |

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/IndexOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/IndexOps.html)


### `scatterElements` {#scatterElements}

Updates integral-indexed elements along one axis. Index and update shapes match, nonselected extents may be smaller than the base, and reduction defaults to NONE.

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

| Parameter | Meaning |
| --- | --- |
| `data` | source tensor being indexed or functionally updated |
| `indices` | INT32 or INT64 coordinates interpreted according to this indexing operation |
| `updates` | same-dtype values with the exact shape prescribed by the corresponding gather operation |
| `axis` | selected axis; negative indices count from the end of the input rank |
| `reduction` | ScatterReduction collision policy: NONE, ADD, MUL, MIN, or MAX; BOOL allows only NONE |

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/IndexOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/IndexOps.html)


### `scatterNd` {#scatterNd}

Updates coordinate-tuple destinations in a new tensor; updates have the corresponding gatherNd shape and base dtype.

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

| Parameter | Meaning |
| --- | --- |
| `data` | source tensor being indexed or functionally updated |
| `indices` | INT32 or INT64 coordinates interpreted according to this indexing operation |
| `updates` | same-dtype values with the exact shape prescribed by the corresponding gather operation |
| `reduction` | ScatterReduction collision policy: NONE, ADD, MUL, MIN, or MAX; BOOL allows only NONE |
| `batchDimensions` | number of leading data/index axes treated as matching independent batches, default zero |

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/IndexOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/IndexOps.html)


### `select` {#select}

Selects a coordinate and removes its axis; a negative index requires a static extent for normalization.

<ApiExample file="FrontendExamples.java" region="opSelect" />

**IndexOps**

```java
Tensor select(Tensor input, int axis, long index)
```

**Tensor**

```java
Tensor select(int axis, long index)
```

| Parameter | Meaning |
| --- | --- |
| `input` | symbolic data operand; its dtype/shape must meet this operation family contract |
| `axis` | selected axis; negative indices count from the end of the input rank |
| `index` | coordinate to select; negative coordinates require a static selected extent |

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/IndexOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/IndexOps.html)

## Related topics

- [Frontend index and all operation names](index.md)
- [Dtype, shapes, precision and casting](concepts.md)
- [Supporting public API members](support-api.md)
- [Backend constraints](../../backends/index.md)
