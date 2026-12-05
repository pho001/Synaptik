<!-- docusaurus
title: Lazy tensors, dtype, shape and precision
sidebar_position: 2
-->

# Lazy tensors, dtype, shape and precision

Start with [first computation](../../start/first-computation.md). A [tensor](../../appendix/glossary.md#tensor) is an immutable **symbolic value**, not an array of Java numbers and not a device allocation. `Tensor.input` declares a leaf. Operations create producer/output relationships; a `TensorDescriptor` holds only its `DataType` and `Shape`. Two inputs with identical descriptors are still different input slots because tensor identity, not structural equality, binds values.

```mermaid
flowchart LR
  A["Tensor.input: dtype + shape"] --> C["add / matmul / sum: symbolic DAG"]
  B["Tensor.full: exact scalar + shape"] --> C
  C --> G["Graph capture: explicit ordered inputs/outputs"]
  H["HostValue: concrete bytes"] --> E["Execution: compile, upload, invoke"]
  G --> E
  E --> R["HostValue: detached readback"]
```

The diagram distinguishes three things often confused as “a tensor”: a frontend expression, a compiled argument slot, and a runtime buffer/value. `backward()` extends the symbolic graph with derivative expressions. `Execution.backward` evaluates a loss and requested derivatives with explicit bindings. A descriptor does not let the frontend inspect whether a value is NaN, whether an index is in bounds, or whether a data-dependent branch is true. Such checks belong to execution where required. Closing a runtime does not invalidate detached host values; it does invalidate resources that runtime owns. See [execution](../../guides/index.md) and [architecture](../../architecture/index.md).

<ApiExample file="FrontendExamples.java" region="lazyConstants" />

## Dtypes and exact scalar parameters {#dtype}

`FLOAT64`, `FLOAT32`, `BFLOAT16`, `FLOAT16`, `FLOAT8_E4M3`, and `FLOAT8_E5M2` are floating types; `INT32`/`INT64` are signed integral types; `BOOL` is not numeric. `DataType.category()`, `isFloating()`, `isIntegral()`, `isBoolean()` inspect those categories. `bitWidth()` is the logical format width, not an allocation-size promise. `defaultFloating()` returns FLOAT32. Element count and dtype do not encode a physical layout.

`ScalarValue` stores an exact typed scalar representation. `float64`, `float32`, `int32`, `int64`, and `bool` accept their corresponding Java primitives. `bfloat16`, `float16`, `float8E4m3`, and `float8E5m2` quantize host floating input; the `*Bits` factories instead retain a raw low-format bit pattern. Matching `*Value`/`*Bits` inspectors fail on the wrong dtype rather than performing a conversion. `zero(type)` and `one(type)` supply typed constants. Equality includes dtype and stored bits: positive/negative zero and distinct NaN payloads are distinguishable as scalar parameters, but this is **not** a promise that every arithmetic backend preserves those bits. The `Float16Bits`, `BFloat16Bits`, `Float8E4M3Bits`, and `Float8E5M2Bits` utilities implement the individual format conversion/classification contracts documented in their [Javadocs](/api/java/io/github/pho001/synaptik/tensor/dtype/package-summary.html).

### Promotion is not casting {#promotion}

Tensor/tensor arithmetic accepts two floats or two signed integers, never an implicit integer/float pair or BOOL. `DataTypePromotion.promoteNumeric` chooses INT64 over INT32; floating promotion chooses FLOAT64 first, then FLOAT32, then an identical low format. Two **different** low formats promote to FLOAT32, not to one another. `promoteFloating` rejects integral operands. Promotion is descriptor selection, not a host data conversion.

Scalar arithmetic is intentionally different. Explicit `ScalarValue` operands must exactly match the input dtype. A Java `double` convenience operand wraps a FLOAT64 scalar and therefore requires FLOAT64 input; it neither rounds to the receiver dtype nor promotes a FLOAT32 tensor. This also applies to double clipping bounds and padding fills. Use matching explicit scalars, such as `ScalarValue.float32(...)`, for FLOAT32 input.

### Explicit conversion {#cast}

`cast(targetDataType)` always creates a symbolic conversion, even for an unchanged dtype. Shape and logical order are preserved. Floating-to-floating reverse mode casts the cotangent back to the source dtype; any crossing into or out of an integral/BOOL domain is a differentiation barrier. `CastValueConversions.convert` is the **scalar semantic conversion** helper, not a device evaluator. Floating tensor conversion uses the backend's native conversion semantics; do not assume preservation of NaN payloads or a universally identical rounding implementation across devices.

<ApiExample file="FrontendExamples.java" region="shapeAndCasting" />

## Shapes, dimensions and axes {#shape}

For shape $s=(d_0,\ldots,d_{r-1})$, $r$ is rank and $d_i$ is the nonnegative extent at axis $i$. A static shape has element count $N=\prod_i d_i$. The empty product for rank zero is **one**: scalar `[]` differs from empty vector `[0]`. A zero static extent makes a tensor empty. Counts use checked long arithmetic; a fully known overflowing product is an error, not an allocation request.

`Shape.scalar()` makes rank zero; `Shape.of(long...)` makes nonnegative static extents; `Shape.ofDimensions` accepts dimension objects. `StaticDimension` stores a fixed extent; `DynamicDimension` represents a named symbolic identity; `ExpressionDimension` retains arithmetic over unresolved dimensions. Use the *same* dynamic dimension where equality is intended. Unresolved compatibility is not a wildcard promise: some operations retain a check for specialization, others reject cases where no exact output dimension can be derived. The compiled backend still needs a supported concrete specialization.

`rank()`, `dimension(axis)`, `dimensions()`, `isFullyStatic()`, `knownElementCount()` and `elementCount()` expose metadata; the Javadocs distinguish optional known counts from required known counts. `normalizeAxis(a)` maps $a<0$ to $a+r$ and requires $0\le a<r$. For insertion, normalization uses $r+1$: valid raw positions are `[-r-1,r]`. Thus axis `-1` means the **last existing** axis for a reduction but **append** for `expandDims`/`stack`. Reduction axes must be unique after normalization. Helpers `ShapeReduction`, `ShapeTransforms`, `ShapeBroadcast` and `DimensionExpressions` share these canonical descriptor rules with the operation factories.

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

`Autocast.to(targetType).call(supplier)` and `Autocast.to(targetType).run(runnable)` establish a lexical forward-construction scope; `Autocast.disabled().call(...)` / `.run(...)` suppress an enclosing scope and `currentType()` / `isEnabled()` report it. The scope is not a mutable tensor dtype setting and does not rerun existing operations. `AutocastRules` inserts ordinary casts at eligible factories; inspect the result descriptor, not just the original operand dtype. Low-precision matrix/conv-style sites and numerically sensitive reduction/normalization sites do not all use the same target rule. Autograd constructs derivative graphs outside ambient autocast. Model precision policies live in [NN reference](../nn/index.md), not in `Tensor` storage.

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
