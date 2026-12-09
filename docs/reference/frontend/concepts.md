<!-- docusaurus
title: Lazy tensors, dtype, shape and precision
sidebar_position: 2
-->

# Lazy tensors, dtype, shape and precision

Use `Tensor` to **describe** a computation and `Execution` to **run** it. A [tensor](../../appendix/glossary.md#tensor) is an immutable symbolic value, not a Java array or device allocation. For a runnable example, start with [first computation](../../start/first-computation.md).

| To… | Use |
| --- | --- |
| Declare a distinct input slot | `Tensor.input`; two leaves with the same descriptor still bind by identity |
| Inspect type and shape | `TensorDescriptor`; it records the carrier `DataType`, shape, and any narrow or encoded logical type |
| Build an expression | Tensor operations, which create producer/output relationships |
| Supply or read concrete values | `HostValue` and [execution](../../guides/index.md), with explicit input bindings |

```mermaid
flowchart LR
  A["Tensor.input: dtype + shape"] --> C["add / matmul / sum: symbolic DAG"]
  B["Tensor.full: exact scalar + shape"] --> C
  C --> G["Graph capture: explicit ordered inputs/outputs"]
  H["HostValue: concrete bytes"] --> E["Execution: compile, upload, invoke"]
  G --> E
  E --> R["HostValue: detached readback"]
```

**Differentiate or evaluate:** `backward()` extends the graph with symbolic derivative expressions. `Execution.backward` evaluates a loss and requested derivatives with explicit bindings.

**Check values at runtime:** a descriptor cannot reveal whether a value is NaN, an index is in bounds, or a data-dependent predicate is true. Closing a runtime invalidates resources it owns, not detached host values. See [architecture](../../architecture/index.md) for the distinction between frontend expressions, compiled argument slots, and runtime buffers.

<ApiExample file="FrontendExamples.java" region="lazyConstants" />

## Dtypes and exact scalar parameters {#dtype}

`DataType.category()`, `isFloating()`, `isIntegral()`, and `isBoolean()` distinguish the ordinary type families:

| Category | Types |
| --- | --- |
| Floating | `FLOAT64`, `FLOAT32`, `BFLOAT16`, `FLOAT16`, `FLOAT8_E4M3`, `FLOAT8_E5M2` |
| Signed integral | `INT32`, `INT64` |
| Boolean (not numeric) | `BOOL` |

`defaultFloating()` returns `FLOAT32`. `bitWidth()` gives the logical format width, not an allocation size. Element count and dtype do not define physical layout.

**Carrier vs. logical type:** `TensorDescriptor.dataType()` gives the ABI carrier, which by itself cannot tell you the logical type. For example, `UINT4` uses an `INT32` carrier and `UINT64` uses `INT64`. Read `narrowInteger()` or `encodedDataType()` to interpret the logical value, and `logicalBitWidth()` for its width. Use `hasSameElementType(other)` to compare both parts. An operator must explicitly support the logical format.

**Exact scalars:** use `ScalarValue.float64`, `float32`, `int32`, `int64`, or `bool` with the matching Java primitive. `bfloat16`, `float16`, `float8E4m3`, and `float8E5m2` quantize host floating values; the `*Bits` factories retain raw low-format bits. The matching `*Value`/`*Bits` inspectors reject the wrong dtype rather than converting it. Use `zero(type)` and `one(type)` for typed constants.

Scalar equality includes dtype and stored bits, so signed zeros and distinct NaN payloads are distinguishable. Arithmetic backends need not preserve those bits. The `Float16Bits`, `BFloat16Bits`, `Float8E4M3Bits`, and `Float8E5M2Bits` utilities implement the respective conversion and classification contracts in their [Javadocs](/api/java/io/github/pho001/synaptik/tensor/dtype/package-summary.html).

### Promotion is not casting {#promotion}

| Operands | Numeric promotion result |
| --- | --- |
| Two signed integers | `INT64` if either is `INT64`; otherwise `INT32` |
| Two floats | `FLOAT64` if present, then `FLOAT32` if present, otherwise the common low format or `FLOAT32` for two different low formats |
| Integer and float, or either operand is BOOL | No implicit promotion |

`DataTypePromotion.promoteNumeric` selects a descriptor dtype for ordinary `DataType` operands; it does not convert host data. `promoteFloating` rejects integral operands.

**Scalar operands must match exactly:** a Java `double` operand wraps a `FLOAT64` scalar and requires `FLOAT64` input. It neither rounds to the receiver dtype nor promotes a `FLOAT32` tensor. The same applies to double clipping bounds and padding fills. For `FLOAT32` input, pass `ScalarValue.float32(...)`.

### Explicit conversion {#cast}

`cast(targetDataType)` always creates a symbolic conversion, even for an unchanged dtype. Shape and logical order are preserved. Floating-to-floating reverse mode casts the cotangent back to the source dtype; any crossing into or out of an integral/BOOL domain is a differentiation barrier. `CastValueConversions.convert` is the **scalar semantic conversion** helper, not a device evaluator. Floating tensor conversion uses the backend's native conversion semantics; do not assume preservation of NaN payloads or a universally identical rounding implementation across devices.

<ApiExample file="FrontendExamples.java" region="shapeAndCasting" />

## Shapes, dimensions and axes {#shape}

For shape $s=(d_0,\ldots,d_{r-1})$, $r$ is rank and $d_i$ is the nonnegative extent at axis $i$. A static shape has element count $N=\prod_i d_i$. The empty product for rank zero is **one**: scalar `[]` differs from empty vector `[0]`. A zero static extent makes a tensor empty. Counts use checked long arithmetic; a fully known overflowing product is an error, not an allocation request.

**Choose a shape factory:** `Shape.scalar()` gives rank zero; `Shape.of(long...)` takes static extents; `Shape.ofDimensions(...)` accepts dimension objects. `StaticDimension` is fixed, `DynamicDimension` is a named symbolic identity, and `ExpressionDimension` retains arithmetic over unresolved dimensions.

**Symbolic extents:** use the same dynamic dimension when equality is intended. An unresolved extent is not a wildcard: operations may defer compatibility until specialization or reject cases where they cannot derive an exact output dimension. The backend still needs a supported concrete specialization.

**Read metadata:** use `rank()`, `dimension(axis)`, `dimensions()`, and `isFullyStatic()`. `knownElementCount()` is optional; `elementCount()` requires a known count.

**Select or insert an axis:** `normalizeAxis(a)` adds rank $r$ for a negative axis, then requires $0\le a<r$. Insertion uses $r+1$ and accepts raw positions `[-r-1,r]`. Thus axis `-1` means the **last existing** axis for a reduction, but **append** for `expandDims` or `stack`. Reduction axes must be unique after normalization. `ShapeReduction`, `ShapeTransforms`, `ShapeBroadcast`, and `DimensionExpressions` share the factory rules.

## Broadcasting {#broadcasting}

Right-align dimensions, treating absent leading dimensions as one. An aligned pair is compatible when equal or when one extent is one; its result is the other extent. For example `[2,1,3]` and `[4,3]` produce `[2,4,3]`, while `[2]` and `[3]` are incompatible. Zero and one are compatible with result zero; zero and two are not. `expand(targetShape)` is directional: it cannot shrink rank or replace a non-singleton known extent. `sumToShape` is the numeric adjoint that collapses duplicated leading/singleton dimensions.

```mermaid
flowchart TD
  A["Aligned dimensions a,b"] --> B{"a = b?"}
  B -->|yes| C["Keep that dimension"]
  B -->|no| D{"a=1 or b=1?"}
  D -->|yes| E["Keep the non-singleton dimension"]
  D -->|no, static| F["Reject incompatible dimensions"]
  D -->|unresolved| G["Apply operation-specific symbolic rule; defer or reject"]
```

If an operand was broadcast, its reverse-mode cotangent must sum all result positions that refer to the same original position. This is why a broadcast bias receives a sum over batch rows rather than a same-shape copy of the output gradient.

## Precision and autocast {#precision}

Use `Autocast.to(targetType).call(supplier)` or `.run(runnable)` to select a dtype policy **while constructing** the forward graph. Suppress an outer scope with `Autocast.disabled().call(...)` or `.run(...)`; inspect it with `currentType()` and `isEnabled()`.

**Check the result descriptor:** `AutocastRules` inserts ordinary casts at eligible factories. Matrix/conv-style sites and numerically sensitive reduction/normalization sites do not all use the same target rule. Autocast does not change existing tensors or rerun their operations; derivative graphs are built outside ambient autocast. Model [precision policies](../nn/index.md) are separate from tensor storage.

For raw tensors, this focused fragment shows both scope entry forms and preserves the original FLOAT32 operand:

<ApiExample file="FrontendExamples.java" region="supportAutocast" />

A raw [NN layer](../nn/index.md) also follows the surrounding scope, but its host parameter snapshot remains an explicit execution input. The following example additionally shows nested disabling, restoration and the absence of a leaked outer scope:

<ApiExample file="NeuralExamples.java" region="rawAutocast" />

Model precision policy is a different declaration: pure FLOAT16 keeps low-precision parameter state, FLOAT64 keeps double state, and MIXED_FLOAT16 retains authoritative FLOAT32 parameters while computing eligible forward sites in FLOAT16. These initialized model examples distinguish stored state from symbolic output dtype:

<ApiExample file="NeuralExamples.java" region="precisionVariants" />

The frontend's accepted dtype is not a guarantee that every [backend](../../backends/index.md) can execute every operation/type pair. FLOAT64 is not available on all accelerator routes, and FP8 support is route-specific. Ordinary matrix products use native default dot precision; low-format F32 accumulation, bitwise equality across compiler versions, exact reduction trees, and NaN payload propagation are not universal guarantees. See [notation](../../appendix/notation.md) for equations versus finite-precision implementation.

## Related topics

- [Complete operation index](index.md)
- [Random and structured state](random-control.md)
- [Generated frontend Javadocs](/api/java/io/github/pho001/synaptik/tensor/package-summary.html)
- [Autograd and graph architecture](../../architecture/index.md)
