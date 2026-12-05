<!-- docusaurus
title: Shape transforms, slicing and composition
-->

# Shape transforms, slicing and composition

Prerequisites: [logical shapes](concepts.md#shape). These operations describe coordinate maps, not mutable views or Java storage copies. Dtype is preserved. Except for numeric additive updates, they generally accept every dtype. “Contiguous” is a logical operation marker, not a guarantee about strides or buffer allocation in Tensor.

## Shape and coordinate maps

`reshape(Shape)` preserves the logical linear element order and requires equal known element counts; unresolved equality remains a specialization obligation. `reshape(long...)` permits one `-1` inferred extent, with checked size arithmetic; negative sizes other than `-1`, multiple unknown slots and ambiguous zero-product inference are rejected. `expand(Shape|long...)` performs directional singleton/leading-axis broadcasting, not a reshape. `expandDims(axis)` inserts one extent-one axis; `squeeze(axis)` requires the selected extent to be statically one, not merely a symbolic size that might later be one.

`permute(requestedAxes...)` supplies one unique input axis for each output axis. If the permutation is $p$, then output shape is $d_{p_0},\ldots,d_{p_{r-1}}$; reverse mode uses the inverse permutation. `transpose()` is only rank two and throws `IllegalStateException` otherwise. `contiguous()` preserves descriptor/values and leaves physical layout decisions to lowering/runtime.

<ApiExample file="FrontendExamples.java" region="shapeAndCasting" />

## Slices and functional updates

For selected axis $a$, normalized start $s$, stride $h\ne0$ and selected length $L$, output coordinate $j$ reads input coordinate $s+jh$, $0\le j<L$. Unlisted axes remain unchanged. Arrays `starts`, `ends`/`lengths`, `axes`, and `steps` must have equal lengths; axes are unique after normalization.

- `slice(starts,ends,axes,steps)` uses **exclusive** endpoints, normalizes negative/clipped bounds against static selected extents, and supports negative strides. Only selected dimensions must be static. Empty results are valid.
- `sliceByLength(starts,lengths,axes,steps)` uses nonnegative starts and lengths, explicit nonzero steps, and checked endpoint arithmetic. Symbolic extents can retain deferred upper bounds; negative final coordinates are invalid.
- `sliceAxis(axis,fromInclusive,toExclusive[,step])` is the one-axis convenience form with default step one. `flip(axes...)` constructs reverse slices and requires selected static extents.
- Static `TransformOps.slice(input,SliceSpec)` accepts an already canonical slice: normalized nonnegative axes/starts and explicit lengths/strides. It does not reinterpret that record as raw Python-style endpoint syntax.
- `sliceUpdate(update,starts,axes,steps)` and the `SliceSpec` static form replace a selected region. Base/update dtype and rank match, and the update shape equals the selected slice shape exactly; there is no implicit broadcast or mutation.
- `sliceUpdate(update,prefixShape)` starts at one nonnegative offset per axis encoded as a same-rank shape. `cropToShape(targetShape,prefixShape)` extracts a region with exactly the input rank, not a reshape or broadcast. Target and prefix both have input rank; known bounds require each offset plus target size not to exceed the corresponding source extent.
- `addSlice` has coordinate-array, canonical `SliceSpec` static, and `prefixShape` forms; it adds updates rather than overwriting, implemented as base plus an update into a zero tensor.

For a selection matrix $P$ representing a slice, $y=Px$ and the data cotangent is $P^Tg$: zeros outside the selected region and contributions inside it. Replacement updates route cotangents to the base outside the replaced region and to the update inside it; additive updates leave the base derivative as identity. These statements apply to floating domains; indices and bounds are parameters, not differentiable values.

```mermaid
flowchart LR
  B["base tensor"] --> U["sliceUpdate: replace region"]
  X["update tensor"] --> U
  U --> D["new tensor; base unchanged"]
  G["output cotangent"] --> O["outside region → base"]
  G --> I["inside region → update"]
```

## Padding, repetition and joining

`pad(before,after,constantValue)` has one nonnegative count per input axis. Output extent is $d_i+b_i+a_i$, where $d_i$ is original extent and $b_i,a_i$ are before/after counts. Explicit scalar fill must exactly match dtype; the double convenience wraps FLOAT64, so FLOAT32 callers should pass `ScalarValue.float32(...)`. Reverse mode crops padding away.

`tile(repeats...)` requires one strictly positive repeat count per axis; output extent is $r_id_i$ and repeated data cotangents are summed. This differs from singleton broadcasting: an extent-two vector can tile to extent six but cannot expand directly to six.

`Tensor.concat(axis,inputs...)` joins a nonempty list of same-dtype, same-rank tensors, requiring equality on every non-concatenated dimension; the chosen extent is the sum of input extents. `stack` requires identical shapes and inserts an axis whose extent is input count. Stack uses insertion-axis normalization. `unstack(axis)` requires a statically known extent and returns ordered `select` outputs with that axis removed. Empty static axes therefore produce no selections. No join silently promotes dtypes. Reverse mode splits concatenated cotangents or unpacks the stacked axis.

## Implementation and limits

[TransformOps](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/TransformOps.java), [CompositionOps](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/CompositionOps.java), [IndexInference](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/operation/IndexInference.java), and [ShapeTransforms](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/shape/ShapeTransforms.java) are the source contracts. Symbolic shape acceptance does not promise a runtime-dynamic allocation backend: concrete specialization must satisfy retained equalities and bounds. Checked long overflow is an error even before device allocation.

## Complete operation and overload catalogue
The signatures below include the fluent `Tensor` facade and the equivalent public factory forms. In a fluent signature the receiver is the input (or query/table/base) operand; in a static form that operand is explicit. Family rules above, the operation description below, and each parameter table apply together. Construction errors concern metadata/configuration; runtime value-domain and backend requirements still apply.


### `addSlice` {#addSlice}

Adds an update into a region of a new expression, accumulating rather than replacing existing values.

<ApiExample file="FrontendExamples.java" region="opAddSlice" />

**TransformOps**

```java
Tensor addSlice(Tensor base, Tensor update, Shape prefixShape)
Tensor addSlice(Tensor base, Tensor update, SliceSpec slice)
Tensor addSlice(Tensor base, Tensor update, long[] starts, int[] axes, long[] steps)
```

**Tensor**

```java
Tensor addSlice(Tensor update, Shape prefixShape)
Tensor addSlice(Tensor update, long[] starts, int[] axes, long[] steps)
```

| Parameter | Meaning |
| --- | --- |
| `base` | immutable original data expression whose descriptor is retained by the updated output |
| `update` | same-dtype replacement or additive region values with the selected region shape |
| `prefixShape` | nonnegative per-axis offsets of the selected region, encoded as a same-rank shape |
| `slice` | canonical explicit-start/length/axis/stride record, not raw end-based slicing syntax |
| `starts` | per-selected-axis starting coordinates; explicit-length forms require nonnegative starts |
| `axes` | unique selected axes; negative entries count from the end, and an explicit empty array selects no axes |
| `steps` | nonzero per-selected-axis strides; negative strides reverse coordinate order |

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/TransformOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/TransformOps.html)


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

| Parameter | Meaning |
| --- | --- |
| `axis` | selected axis; negative indices count from the end of the input rank |
| `inputs` | nonempty ordered input sequence; composition requires matching dtypes and compatible shapes |

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/CompositionOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/CompositionOps.html)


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

| Parameter | Meaning |
| --- | --- |
| `input` | symbolic data operand; its dtype/shape must meet this operation family contract |

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/TransformOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/TransformOps.html)


### `cropToShape` {#cropToShape}

Extracts an exact shape starting at the per-axis offsets in prefixShape.

<ApiExample file="FrontendExamples.java" region="opCropToShape" />

**TransformOps**

```java
Tensor cropToShape(Tensor input, Shape targetShape, Shape prefixShape)
```

**Tensor**

```java
Tensor cropToShape(Shape targetShape, Shape prefixShape)
```

| Parameter | Meaning |
| --- | --- |
| `input` | symbolic data operand; its dtype/shape must meet this operation family contract |
| `targetShape` | output region sizes with exactly input rank; on each axis, prefix offset plus target size must fit the input extent (checked during construction when all three are static) |
| `prefixShape` | nonnegative per-axis offsets of the selected region, encoded as a same-rank shape |

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/TransformOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/TransformOps.html)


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
| `input` | symbolic data operand; its dtype/shape must meet this operation family contract |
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
| `input` | symbolic data operand; its dtype/shape must meet this operation family contract |
| `axis` | insertion position in [-rank-1,rank]; negative indices normalize against output rank |

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/TransformOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/TransformOps.html)


### `flip` {#flip}

Reverses selected statically sized axes through canonical strided slices.

<ApiExample file="FrontendExamples.java" region="opFlip" />

**TransformOps**

```java
Tensor flip(Tensor input, int... axes)
```

**Tensor**

```java
Tensor flip(int... axes)
```

| Parameter | Meaning |
| --- | --- |
| `input` | symbolic data operand; its dtype/shape must meet this operation family contract |
| `axes` | unique selected axes; negative entries count from the end, and an explicit empty array selects no axes |

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/TransformOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/TransformOps.html)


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

| Parameter | Meaning |
| --- | --- |
| `input` | symbolic data operand; its dtype/shape must meet this operation family contract |
| `before` | nonnegative padding count before the input along each axis, with one entry per rank |
| `after` | nonnegative padding count after the input along each axis, with one entry per rank |
| `constantValue` | padding fill represented in exactly the input dtype; the double overload creates a FLOAT64 scalar |

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/TransformOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/TransformOps.html)


### `permute` {#permute}

Reorders every logical axis using a complete duplicate-free permutation; reverse mode applies its inverse.

<ApiExample file="FrontendExamples.java" region="opPermute" />

**TransformOps**

```java
Tensor permute(Tensor input, int... axes)
```

**Tensor**

```java
Tensor permute(int... requestedAxes)
```

| Parameter | Meaning |
| --- | --- |
| `input` | symbolic data operand; its dtype/shape must meet this operation family contract |
| `axes` | unique selected axes; negative entries count from the end, and an explicit empty array selects no axes |
| `requestedAxes` | complete duplicate-free input-axis permutation in output-axis order |

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/TransformOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/TransformOps.html)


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
| `input` | symbolic data operand; its dtype/shape must meet this operation family contract |
| `targetShape` | output shape preserving input element count wherever statically checkable; this is a reshape, not directional broadcasting |
| `requestedShape` | static output sizes preserving element count; at most one -1 requests an inferred extent |

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/TransformOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/TransformOps.html)


### `slice` {#slice}

Selects end-exclusive strided slices; selected axes require static extents for end normalization.

<ApiExample file="FrontendExamples.java" region="opSlice" />

**TransformOps**

```java
Tensor slice(Tensor input, long[] starts, long[] ends, int[] axes, long[] steps)
Tensor slice(Tensor input, SliceSpec slice)
```

**Tensor**

```java
Tensor slice(long[] starts, long[] ends, int[] axes, long[] steps)
```

| Parameter | Meaning |
| --- | --- |
| `input` | symbolic data operand; its dtype/shape must meet this operation family contract |
| `starts` | per-selected-axis starting coordinates; explicit-length forms require nonnegative starts |
| `ends` | exclusive per-selected-axis slice endpoints, normalized against static extents |
| `axes` | unique selected axes; negative entries count from the end, and an explicit empty array selects no axes |
| `steps` | nonzero per-selected-axis strides; negative strides reverse coordinate order |
| `slice` | canonical explicit-start/length/axis/stride record, not raw end-based slicing syntax |

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/TransformOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/TransformOps.html)


### `sliceAxis` {#sliceAxis}

Selects one end-exclusive strided axis slice; the default step is one.

<ApiExample file="FrontendExamples.java" region="opSliceAxis" />

**TransformOps**

```java
Tensor sliceAxis(Tensor input, int axis, long start, long end)
Tensor sliceAxis(Tensor input, int axis, long start, long end, long step)
```

**Tensor**

```java
Tensor sliceAxis(int axis, long fromInclusive, long toExclusive)
Tensor sliceAxis(int axis, long fromInclusive, long toExclusive, long step)
```

| Parameter | Meaning |
| --- | --- |
| `input` | symbolic data operand; its dtype/shape must meet this operation family contract |
| `axis` | selected axis; negative indices count from the end of the input rank |
| `start` | first included coordinate of the selected slice |
| `end` | exclusive endpoint of the selected slice |
| `step` | nonzero slice stride, or positive distance between adjacent windows for unfold/fold |
| `fromInclusive` | first included coordinate, normalized against the selected static extent |
| `toExclusive` | exclusive slice boundary after endpoint normalization |

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/TransformOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/TransformOps.html)


### `sliceByLength` {#sliceByLength}

Selects explicit-length strided slices, retaining deferred upper-bound checks for symbolic extents.

<ApiExample file="FrontendExamples.java" region="opSliceByLength" />

**TransformOps**

```java
Tensor sliceByLength(Tensor input, long[] starts, long[] lengths, int[] axes, long[] steps)
```

**Tensor**

```java
Tensor sliceByLength(long[] starts, long[] lengths, int[] axes, long[] steps)
```

| Parameter | Meaning |
| --- | --- |
| `input` | symbolic data operand; its dtype/shape must meet this operation family contract |
| `starts` | per-selected-axis starting coordinates; explicit-length forms require nonnegative starts |
| `lengths` | nonnegative number of selected elements per explicitly listed slice axis |
| `axes` | unique selected axes; negative entries count from the end, and an explicit empty array selects no axes |
| `steps` | nonzero per-selected-axis strides; negative strides reverse coordinate order |

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/TransformOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/TransformOps.html)


### `sliceUpdate` {#sliceUpdate}

Replaces a region in a new expression with matching-dtype, matching-rank updates; no tensor is mutated.

<ApiExample file="FrontendExamples.java" region="opSliceUpdate" />

**TransformOps**

```java
Tensor sliceUpdate(Tensor base, Tensor update, long[] starts, int[] axes, long[] steps)
Tensor sliceUpdate(Tensor base, Tensor update, SliceSpec slice)
Tensor sliceUpdate(Tensor base, Tensor update, Shape prefixShape)
```

**Tensor**

```java
Tensor sliceUpdate(Tensor update, long[] starts, int[] axes, long[] steps)
Tensor sliceUpdate(Tensor update, Shape prefixShape)
```

| Parameter | Meaning |
| --- | --- |
| `base` | immutable original data expression whose descriptor is retained by the updated output |
| `update` | same-dtype replacement or additive region values with the selected region shape |
| `starts` | per-selected-axis starting coordinates; explicit-length forms require nonnegative starts |
| `axes` | unique selected axes; negative entries count from the end, and an explicit empty array selects no axes |
| `steps` | nonzero per-selected-axis strides; negative strides reverse coordinate order |
| `slice` | canonical explicit-start/length/axis/stride record, not raw end-based slicing syntax |
| `prefixShape` | nonnegative per-axis offsets of the selected region, encoded as a same-rank shape |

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
| `input` | symbolic data operand; its dtype/shape must meet this operation family contract |
| `axis` | selected axis; negative indices count from the end of the input rank |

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

| Parameter | Meaning |
| --- | --- |
| `axis` | insertion position in [-rank-1,rank]; negative indices normalize against output rank |
| `inputs` | nonempty ordered input sequence; composition requires matching dtypes and compatible shapes |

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

| Parameter | Meaning |
| --- | --- |
| `input` | symbolic data operand; its dtype/shape must meet this operation family contract |
| `repeats` | one positive logical repetition count per input axis |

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

| Parameter | Meaning |
| --- | --- |
| `input` | symbolic data operand; its dtype/shape must meet this operation family contract |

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

| Parameter | Meaning |
| --- | --- |
| `input` | symbolic data operand; its dtype/shape must meet this operation family contract |
| `axis` | selected axis; negative indices count from the end of the input rank |

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/CompositionOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/CompositionOps.html)

## Related topics

- [Frontend index and all operation names](index.md)
- [Dtype, shapes, precision and casting](concepts.md)
- [Supporting public API members](support-api.md)
- [Backend constraints](../../backends/index.md)
