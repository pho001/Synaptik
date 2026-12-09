<!-- docusaurus
title: Dtypes, scalars and precision
-->

# Dtypes, scalars and precision

Pick the helper by what you want to do. For tensor metadata and symbolic extents, see [tensor descriptors and symbolic shapes](descriptors-shapes.md).

| Task | Entry point |
| --- | --- |
| Inspect a format or reject a category | [`DataType`](#datatype), [`DataTypeRules`](#datatyperules) |
| Choose a common dtype without converting values | [`DataTypePromotion`](#datatypepromotion) |
| Construct a scalar or convert it explicitly | [`ScalarValue`](#scalarvalue), [`CastValueConversions.convert`](#castvalueconversions) |
| Convert a host float to or from raw low-format bits | [`BFloat16Bits`](#bfloat16bits), [`Float16Bits`](#float16bits), [`Float8E4M3Bits`](#float8e4m3bits), [`Float8E5M2Bits`](#float8e5m2bits) |
| Set a precision scope for new graph expressions | [`Autocast`](#autocast); factory rules are in [`AutocastRules`](#autocastrules) |
| Supply a seeded symbolic initialization recipe | [`TensorInitializer`](#tensorinitializer) |

[Reading the supporting API catalogues](support-api.md) explains the declaration and example conventions.

## DataType {#datatype}

Logical element categories and format widths. BOOL is not numeric; bitWidth is not a physical allocation-size promise.

```java
public enum DataType
public Category category()
public int bitWidth()
public boolean isFloating()
public boolean isIntegral()
public boolean isBoolean()
public static DataType defaultFloating()
```

Nested public value types (component accessors follow record components):

```java
public enum Category
```

<ApiExample file="FrontendExamples.java" region="supportDataType" />

[Parameter meanings, exceptions and related Java APIs](/api/java/io/github/pho001/synaptik/tensor/dtype/DataType.html) · [Implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/dtype/DataType.java)


## DataTypeRules {#datatyperules}

Category guards returning the unchanged accepted dtype. Diagnostic parameter names identify invalid inputs; these methods never implicitly cast values.

```java
public final class DataTypeRules
public static DataType requireNumeric(DataType dataType, String parameterName)
public static DataType requireFloating(DataType dataType, String parameterName)
```

<ApiExample file="FrontendExamples.java" region="supportDataTypeRules" />

[Parameter meanings, exceptions and related Java APIs](/api/java/io/github/pho001/synaptik/tensor/dtype/DataTypeRules.html) · [Implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/dtype/DataTypeRules.java)


## DataTypePromotion {#datatypepromotion}

Selects a common dtype within floating or signed-integral categories. Different low floating formats promote to FLOAT32; FLOAT64 dominates; integral pairs choose INT64 if either is INT64. Cross-category numeric pairs are rejected.

```java
public final class DataTypePromotion
public static DataType promoteFloating(DataType left, DataType right)
public static DataType promoteNumeric(DataType left, DataType right)
```

<ApiExample file="FrontendExamples.java" region="supportPromotion" />

[Parameter meanings, exceptions and related Java APIs](/api/java/io/github/pho001/synaptik/tensor/dtype/DataTypePromotion.html) · [Implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/dtype/DataTypePromotion.java)


## ScalarValue {#scalarvalue}

Use a typed value factory for ordinary host values or a `*Bits` factory to retain a raw low-format representation. Accessors require the matching dtype. Equality compares dtype and stored bits, so signed zeros and distinct raw NaN payloads can differ.

```java
public final class ScalarValue
public static ScalarValue zero(DataType dataType)
public static ScalarValue one(DataType dataType)
public static ScalarValue float64(double value)
public static ScalarValue float32(float value)
public static ScalarValue bfloat16(float value)
public static ScalarValue bfloat16Bits(short bits)
public static ScalarValue float16(float value)
public static ScalarValue float16Bits(short bits)
public static ScalarValue float8E4m3(float value)
public static ScalarValue float8E4m3Bits(byte bits)
public static ScalarValue float8E5m2(float value)
public static ScalarValue float8E5m2Bits(byte bits)
public static ScalarValue int32(int value)
public static ScalarValue int64(long value)
public static ScalarValue bool(boolean value)
public DataType dataType()
public double float64Value()
public float float32Value()
public short bfloat16Bits()
public short float16Bits()
public byte float8E4m3Bits()
public byte float8E5m2Bits()
public int int32Value()
public long int64Value()
public boolean booleanValue()
public boolean equals(Object other)
public int hashCode()
public String toString()
```

<ApiExample file="FrontendExamples.java" region="supportScalarValue" />

[Parameter meanings, exceptions and related Java APIs](/api/java/io/github/pho001/synaptik/tensor/dtype/ScalarValue.html) · [Implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/dtype/ScalarValue.java)


## CastValueConversions {#castvalueconversions}

Converts an exact scalar parameter into a requested dtype using scalar semantic conversion rules. It does not evaluate a Tensor or download device data.

```java
public final class CastValueConversions
public static ScalarValue convert(ScalarValue source, DataType targetDataType)
```

<ApiExample file="FrontendExamples.java" region="supportScalarCast" />

[Parameter meanings, exceptions and related Java APIs](/api/java/io/github/pho001/synaptik/tensor/dtype/CastValueConversions.html) · [Implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/dtype/CastValueConversions.java)


## BFloat16Bits {#bfloat16bits}

Host scalar conversion between raw BFLOAT16 patterns and Java float. This is a format utility, not a tensor cast or device arithmetic guarantee.

```java
public final class BFloat16Bits
public static float toFloat(short bits)
public static short fromFloat(float value)
```

<ApiExample file="FrontendExamples.java" region="supportBFloat16Bits" />

[Parameter meanings, exceptions and related Java APIs](/api/java/io/github/pho001/synaptik/tensor/dtype/BFloat16Bits.html) · [Implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/dtype/BFloat16Bits.java)


## Float16Bits {#float16bits}

Host conversion between IEEE FLOAT16 raw patterns and Java float/double, with the utility-specific rounding and exceptional-value contract documented in Javadoc.

```java
public final class Float16Bits
public static float toFloat(short bits)
public static short fromFloat(float value)
public static short fromDouble(double value)
```

<ApiExample file="FrontendExamples.java" region="supportFloat16Bits" />

[Parameter meanings, exceptions and related Java APIs](/api/java/io/github/pho001/synaptik/tensor/dtype/Float16Bits.html) · [Implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/dtype/Float16Bits.java)


## Float8E4M3Bits {#float8e4m3bits}

Host conversion between FLOAT8_E4M3 raw patterns and Java float/double; represented range and exceptional values follow this format, not FLOAT16.

```java
public final class Float8E4M3Bits
public static float toFloat(byte bits)
public static byte fromFloat(float value)
public static byte fromDouble(double value)
```

<ApiExample file="FrontendExamples.java" region="supportFloat8E4M3Bits" />

[Parameter meanings, exceptions and related Java APIs](/api/java/io/github/pho001/synaptik/tensor/dtype/Float8E4M3Bits.html) · [Implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/dtype/Float8E4M3Bits.java)


## Float8E5M2Bits {#float8e5m2bits}

Host conversion between FLOAT8_E5M2 raw patterns and Java float/double; this format differs from E4M3 in range and precision.

```java
public final class Float8E5M2Bits
public static float toFloat(byte bits)
public static byte fromFloat(float value)
public static byte fromDouble(double value)
```

<ApiExample file="FrontendExamples.java" region="supportFloat8E5M2Bits" />

[Parameter meanings, exceptions and related Java APIs](/api/java/io/github/pho001/synaptik/tensor/dtype/Float8E5M2Bits.html) · [Implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/dtype/Float8E5M2Bits.java)


## Autocast {#autocast}

Use `Autocast.to(...)` for a lexical FLOAT16 or BFLOAT16 construction scope. `call` returns the construction result; `run` returns nothing. Use `Autocast.disabled()` to suppress an outer scope without mutating tensors.

```java
public final class Autocast
public static Autocast to(DataType type)
public static Autocast disabled()
public <T> T call(Supplier<T> body)
public void run(Runnable body)
public static boolean isEnabled()
public static Optional<DataType> currentType()
```

<ApiExample file="FrontendExamples.java" region="supportAutocast" />

[Parameter meanings, exceptions and related Java APIs](/api/java/io/github/pho001/synaptik/tensor/precision/Autocast.html) · [Implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/precision/Autocast.java)


## AutocastRules {#autocastrules}

Shared operation-boundary operand coercion and compute-dtype rules. Eligible low sites use the scoped dtype; sensitive sites widen eligible operands. F64/FP8 and discrete metadata retain their own admission rules.

```java
public final class AutocastRules
public static List<Tensor> lowPrecision(List<Tensor> operands)
public static List<Tensor> fullPrecision(List<Tensor> operands)
public static DataType computeType(DataType declared)
public static TensorProducer produce(Operation operation, List<Tensor> operands)
```

<ApiExample file="FrontendExamples.java" region="supportAutocastRules" />

[Parameter meanings, exceptions and related Java APIs](/api/java/io/github/pho001/synaptik/tensor/precision/AutocastRules.html) · [Implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/precision/AutocastRules.java)


## TensorInitializer {#tensorinitializer}

Pass a recipe to `Tensor.initialized` to construct a symbolic value from the requested shape, dtype, and seed. The result descriptor must match exactly. A recipe does not itself declare mutable model parameters.

```java
public interface TensorInitializer
Tensor initialize(Shape shape, DataType dataType, long seed)
```

<ApiExample file="FrontendExamples.java" region="supportInitializer" />

[Parameter meanings, exceptions and related Java APIs](/api/java/io/github/pho001/synaptik/tensor/initialization/TensorInitializer.html) · [Implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/initialization/TensorInitializer.java)
