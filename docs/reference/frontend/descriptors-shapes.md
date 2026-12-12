<!-- docusaurus
title: Tensor descriptors and symbolic shapes
-->

# Tensor descriptors and symbolic shapes

Use a descriptor to inspect type and shape, not storage. For exact scalar values and dtype rules, see [dtypes, scalars and precision](dtypes-scalars.md).

| To… | Start with |
| --- | --- |
| Inspect type/shape or trace an output to its producer | [`TensorDescriptor`](#tensordescriptor), [`TensorProducer`](#tensorproducer), [`TensorProvenance`](#tensorprovenance) |
| Replay expressions with explicit replacements | [`TensorExpressions.substitute`](#tensorexpressions) |
| Declare fixed, named, or derived extents | [`Shape`](#shape), [`Dimension`](#dimension), [`DimensionExpressions`](#dimensionexpressions) |
| Infer the shape of an operation without building a tensor | [`ShapeBroadcast`](#shapebroadcast), [`ShapeReduction`](#shapereduction), [`ShapeTransforms`](#shapetransforms) |

[Reading the supporting API catalogues](support-api.md) explains the declaration and example conventions.

## TensorDescriptor {#tensordescriptor}

Read the shape and element type here; the descriptor contains no data buffer, physical strides, or runtime state. For a narrow or encoded type, distinguish the [ABI carrier from the logical type](concepts.md#dtype).

```java
public record TensorDescriptor(DataType dataType, Shape shape)
```

See the [shared producer example](#tensorproducer) for descriptors, provenance, and substitution.

[Parameter meanings, exceptions and related Java APIs](/api/java/io/github/pho001/synaptik/tensor/TensorDescriptor.html) · [Implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/TensorDescriptor.java)


## TensorProducer {#tensorproducer}

Validated immutable operation boundary owning canonical output tensors. Output accessors return those same identities, not fresh aliases. Constructor inference checks operand descriptors before publication.

```java
public final class TensorProducer
public TensorProducer(Operation operation, List<Tensor> inputs)
public Operation operation()
public List<Tensor> inputs()
public List<TensorDescriptor> outputDescriptors()
public List<Tensor> outputs()
public Tensor output(int index)
```

<ApiExample file="FrontendExamples.java" region="supportProducer" />

[Parameter meanings, exceptions and related Java APIs](/api/java/io/github/pho001/synaptik/tensor/TensorProducer.html) · [Implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/TensorProducer.java)


## TensorProvenance {#tensorprovenance}

Canonical producer and nonnegative output position for a produced value; an unbound Tensor input instead has empty provenance.

```java
public record TensorProvenance(TensorProducer producer, int outputIndex)
```

See the [shared producer example](#tensorproducer) for canonical output identity.

[Parameter meanings, exceptions and related Java APIs](/api/java/io/github/pho001/synaptik/tensor/TensorProvenance.html) · [Implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/TensorProvenance.java)


## TensorExpressions {#tensorexpressions}

Identity-based descriptor-compatible symbolic substitution. Replaying outputs substitutes dependencies while preserving structured closure boundaries; original expressions remain unchanged.

```java
public final class TensorExpressions
public static List<Tensor> substitute(List<Tensor> outputs, Map<Tensor, Tensor> replacements)
public static List<Tensor> isolate(List<Tensor> outputs)
```

When branches or loop bodies capture a common constant, pass each body's output roots to `isolate` together. Each call creates fresh occurrences of zero-input producers such as constants. References to the same constant within that body share one copy. Input leaves, including state formals, keep their identity. See the [shared producer example](#tensorproducer).

[Parameter meanings, exceptions and related Java APIs](/api/java/io/github/pho001/synaptik/tensor/TensorExpressions.html) · [Implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/TensorExpressions.java)


## Shape {#shape}

Use `Shape.scalar()` for rank zero (one element), `Shape.of(...)` for static extents, or `Shape.ofDimensions(...)` for dimension objects. Any static zero extent makes the tensor empty. Counts use checked arithmetic; use `knownElementCount()` when the count can be unresolved and `elementCount()` when it must be known.

```java
public final class Shape
public static Shape scalar()
public static Shape of(long... sizes)
public static Shape ofDimensions(Dimension... dimensions)
public int rank()
public List<Dimension> dimensions()
public Dimension dimension(int axis)
public int normalizeAxis(int axis)
public boolean isFullyStatic()
public OptionalLong knownElementCount()
public long elementCount()
public long[] toLongArray()
public boolean equals(Object other)
public int hashCode()
public String toString()
```

<ApiExample file="FrontendExamples.java" region="supportShape" />

[Parameter meanings, exceptions and related Java APIs](/api/java/io/github/pho001/synaptik/tensor/shape/Shape.html) · [Implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/shape/Shape.java)


## Dimension {#dimension}

Read `staticSize()` for a known integer or `dynamicSymbol()` for a named unresolved extent. Neither method binds a runtime size.

```java
public sealed interface Dimension permits StaticDimension, DynamicDimension, ExpressionDimension
default boolean isStatic()
default boolean isDynamic()
default OptionalLong staticSize()
default Optional<String> dynamicSymbol()
```

<ApiExample file="FrontendExamples.java" region="supportDimensions" />

[Parameter meanings, exceptions and related Java APIs](/api/java/io/github/pho001/synaptik/tensor/shape/Dimension.html) · [Implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/shape/Dimension.java)


## StaticDimension {#staticdimension}

A nonnegative fixed long extent. Zero is valid and denotes an empty axis; it is distinct from an unresolved symbolic dimension.

```java
public record StaticDimension(long size) implements Dimension
public long size()
```

See the [shared dimension example](#dimension) for fixed and symbolic extents.

[Parameter meanings, exceptions and related Java APIs](/api/java/io/github/pho001/synaptik/tensor/shape/StaticDimension.html) · [Implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/shape/StaticDimension.java)

## DynamicDimension {#dynamicdimension}

Named symbolic extent with leading/trailing whitespace stripped. Equal canonical symbols identify the same logical dimension but do not supply a concrete runtime size.

```java
public record DynamicDimension(String symbol) implements Dimension
public String symbol()
```

See the [shared dimension example](#dimension) for named extents.

[Parameter meanings, exceptions and related Java APIs](/api/java/io/github/pho001/synaptik/tensor/shape/DynamicDimension.html) · [Implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/shape/DynamicDimension.java)


## ExpressionDimension {#expressiondimension}

Derived symbolic formula produced through DimensionExpressions, not a publicly constructible mutable runtime dimension. expression() permits typed inspection of the retained canonical form.

```java
public final class ExpressionDimension implements Dimension
public DimensionExpression expression()
public boolean equals(Object other)
public int hashCode()
public String toString()
```

See the [shared expression example](#dimensionexpressions) for derived extents.

[Parameter meanings, exceptions and related Java APIs](/api/java/io/github/pho001/synaptik/tensor/shape/ExpressionDimension.html) · [Implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/shape/ExpressionDimension.java)


## DimensionExpression {#dimensionexpression}

Read-only canonical linear, product, floor/ceiling-division or constrained-unknown metadata. Exact formulas have structural equality; separately created Unknown objects retain independent identity.

```java
public sealed interface DimensionExpression permits DimensionExpression.LinearCombination, DimensionExpression.Product, DimensionExpression.FloorDivision, DimensionExpression.CeilingDivision, DimensionExpression.Unknown
public Map<Dimension, Long> coefficients()
public long offset()
public boolean equals(Object other)
public int hashCode()
public String toString()
public Map<Dimension, Long> factors()
public long coefficient()
public Dimension dividend()
public long divisor()
public long minimum()
public Optional<Dimension> maximum()
```

Nested public value types (component accessors follow record components):

```java
final class LinearCombination implements DimensionExpression
final class Product implements DimensionExpression
final class FloorDivision implements DimensionExpression
final class CeilingDivision implements DimensionExpression
final class Unknown implements DimensionExpression
```

See the [shared expression example](#dimensionexpressions) for construction and inspection.

[Parameter meanings, exceptions and related Java APIs](/api/java/io/github/pho001/synaptik/tensor/shape/DimensionExpression.html) · [Implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/shape/DimensionExpression.java)


## DimensionExpressions {#dimensionexpressions}

Validated canonical arithmetic over dimensions with checked integer overflow. Static terms simplify; unresolved formulas retain symbolic identity and are not evaluated as tensor programs.

```java
public final class DimensionExpressions
public static Dimension add(Dimension left, Dimension right)
public static Dimension addConstant(Dimension input, long offset)
public static Dimension multiply(Dimension input, long factor)
public static Dimension multiply(Dimension left, Dimension right)
public static Dimension floorDivide(Dimension input, long divisor)
public static Dimension ceilingDivide(Dimension input, long divisor)
public static Dimension unknown(long minimum, Optional<Dimension> maximum)
```

<ApiExample file="FrontendExamples.java" region="supportDimensionExpressions" />

[Parameter meanings, exceptions and related Java APIs](/api/java/io/github/pho001/synaptik/tensor/shape/DimensionExpressions.html) · [Implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/shape/DimensionExpressions.java)


## ShapeBroadcast {#shapebroadcast}

Right-aligned symmetric broadcast inference: equal extents or a singleton are compatible; unresolved dimensions follow the helper’s exact derivation/deferred-check rules.

```java
public final class ShapeBroadcast
public static Shape broadcast(Shape left, Shape right)
```

<ApiExample file="FrontendExamples.java" region="supportBroadcast" />

[Parameter meanings, exceptions and related Java APIs](/api/java/io/github/pho001/synaptik/tensor/shape/ShapeBroadcast.html) · [Implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/shape/ShapeBroadcast.java)


## ShapeReduction {#shapereduction}

Normalizes unique possibly negative input axes and removes or retains their reduced dimensions. An explicit empty axis collection selects no axes.

```java
public final class ShapeReduction
public static List<Integer> normalizeAxes(Shape shape, int... axes)
public static Shape reduce(Shape input, List<Integer> axes, boolean keepDimensions)
```

<ApiExample file="FrontendExamples.java" region="supportShapeReduction" />

[Parameter meanings, exceptions and related Java APIs](/api/java/io/github/pho001/synaptik/tensor/shape/ShapeReduction.html) · [Implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/shape/ShapeReduction.java)


## ShapeTransforms {#shapetransforms}

Use `expandDims` or `squeeze` to change rank, `resolveReshape` or `reshape` to preserve element count, `expand` to infer a directional broadcast, and `sumToShape` to infer its reverse. These helpers apply operation-specific rank, count, and extent constraints; they are not interchangeable shape casts.

```java
public final class ShapeTransforms
public static int normalizeInsertionAxis(Shape input, int axis)
public static Shape expandDims(Shape input, int axis)
public static Shape squeeze(Shape input, int axis)
public static Shape resolveReshape(Shape input, long... requested)
public static Shape reshape(Shape input, Shape target)
public static Shape expand(Shape input, Shape target)
public static Shape sumToShape(Shape input, Shape target)
```

<ApiExample file="FrontendExamples.java" region="supportShapeTransforms" />

[Parameter meanings, exceptions and related Java APIs](/api/java/io/github/pho001/synaptik/tensor/shape/ShapeTransforms.html) · [Implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/shape/ShapeTransforms.java)
