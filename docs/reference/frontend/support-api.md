<!-- docusaurus
title: Supporting public APIs and value records
-->

# Supporting public APIs and value records

Prerequisites: [lazy values, dtypes and dimensions](concepts.md). This catalogue complements the [operation index](index.md): it describes public frontend descriptors, scalar conversions, shape helpers, precision scopes, initialization recipes, structured bodies and result records. Metadata inspection and symbolic construction are not device readback.

Each entry contains the declared public signatures, a focused initialized example, and parameter/exception links. Record declarations also define an accessor for each component; their compact constructors validate the same component parameters. Java-generated record Object methods and enum values/valueOf keep ordinary Java contracts. Private constructors and implementation switch branches are not public members.

## How the helper families relate

```mermaid
flowchart LR
  T["DataType + Shape"] --> D["TensorDescriptor"]
  D --> I["input leaf"]
  S["ScalarValue / dimension helpers"] --> O["operation attributes"]
  I --> P["TensorProducer: ordered inputs, canonical outputs"]
  O --> P
  P --> G["Gradients / structured-body capture"]
  A["Autocast: lexical construction scope"] --> P
```

[Scalar and shape concepts](concepts.md) explain why an exact scalar parameter, rank-zero symbolic Tensor and concrete host scalar are different. [RNG and structured control](random-control.md) explains positional formals, state threading and saved histories. The examples below execute only ordinary Java construction unless an explicit execution API is shown.


## BatchNormTrainingResult {#batchnormtrainingresult}

Normalized output and explicit next running statistics. The three record components are symbolic tensors; constructing or copying the record does not apply updates to old state.

```java
public record BatchNormTrainingResult(Tensor output, Tensor nextRunningMean, Tensor nextRunningVariance)
```

<ApiExample file="FrontendExamples.java" region="supportBatchNormResult" />

[Parameter meanings, exceptions and related Java APIs](/api/java/io/github/pho001/synaptik/tensor/BatchNormTrainingResult.html) · [Implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/BatchNormTrainingResult.java)


## DropoutResult {#dropoutresult}

Dropout output and the RNG state to thread into the next stochastic call. The public record deliberately does not expose the private saved mask as an independent differentiable root.

```java
public record DropoutResult(Tensor output, GraphRngState nextState)
```

<ApiExample file="FrontendExamples.java" region="supportRngResults" />

[Parameter meanings, exceptions and related Java APIs](/api/java/io/github/pho001/synaptik/tensor/DropoutResult.html) · [Implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/DropoutResult.java)


## FunctionBody {#functionbody}

Closed, immutable nested function with positional leaf formals and symbolic outputs. Every dependency must be declared or derived inside the body; recomputing selects replay rather than executing a Java callback at runtime.

```java
public final class FunctionBody
public FunctionBody(List<Tensor> formals, List<Tensor> outputs)
public static FunctionBody recomputing(List<Tensor> formals, List<Tensor> outputs)
public List<Tensor> formals()
public List<Tensor> outputs()
public List<Tensor> retainedValues()
public List<TensorProducer> producers()
public List<TensorDescriptor> inputDescriptors()
public List<TensorDescriptor> outputDescriptors()
```

<ApiExample file="FrontendExamples.java" region="supportFunctionBody" />

[Parameter meanings, exceptions and related Java APIs](/api/java/io/github/pho001/synaptik/tensor/FunctionBody.html) · [Implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/FunctionBody.java)


## Gradients {#gradients}

Immutable identity-keyed symbolic derivatives of a floating scalar. get(target) returns a retained derivative or a fresh matching typed zero for a disconnected floating target; it does not evaluate or mutate the map.

```java
public final class Gradients
public Gradients(Tensor output, Map<Tensor, Tensor> derivatives)
public Gradients(Tensor output, Map<Tensor, Tensor> derivatives, List<PrimalBinding> primalBindings)
public Tensor output()
public Tensor get(Tensor target)
public Map<Tensor, Tensor> asMap()
public List<PrimalBinding> primalBindings()
```

Nested public value types (component accessors follow record components):

```java
public record PrimalBinding(List<Tensor> originals, List<Tensor> replacements, List<Tensor> shared)
```

<ApiExample file="FrontendExamples.java" region="supportGradients" />

[Parameter meanings, exceptions and related Java APIs](/api/java/io/github/pho001/synaptik/tensor/Gradients.html) · [Implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/Gradients.java)


## GraphRngState {#graphrngstate}

Explicit INT64 [2] key/counter graph value. Sampling returns nextState instead of modifying an ambient generator; fromTensor requires that exact descriptor.

```java
public final class GraphRngState
public static GraphRngState initial(long key, long counter)
public static GraphRngState fromTensor(Tensor tensor)
public Tensor tensor()
public RandomResult uniform(Shape shape, DataType dataType)
public RandomResult normal(Shape shape, DataType dataType)
public DropoutResult dropout(Tensor input, double probability)
```

<ApiExample file="FrontendExamples.java" region="supportRngResults" />

[Parameter meanings, exceptions and related Java APIs](/api/java/io/github/pho001/synaptik/tensor/GraphRngState.html) · [Implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/GraphRngState.java)


## If {#if}

Structured runtime branch selected by one scalar BOOL predicate, with matching positional branch signatures and corresponding output descriptors.

```java
public final class If
public static List<Tensor> apply(Tensor predicate, List<Tensor> operands, FunctionBody whenTrue, FunctionBody whenFalse)
```

<ApiExample file="FrontendExamples.java" region="supportIf" />

[Parameter meanings, exceptions and related Java APIs](/api/java/io/github/pho001/synaptik/tensor/If.html) · [Implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/If.java)


## LstmRecurrentScanResult {#lstmrecurrentscanresult}

Time-major sequence output, terminal hidden state and terminal cell state from one LSTM occurrence. Accessors retain the original symbolic tensor identities.

```java
public record LstmRecurrentScanResult(Tensor outputs, Tensor finalHidden, Tensor finalCell)
```

<ApiExample file="FrontendExamples.java" region="supportRecurrentResults" />

[Parameter meanings, exceptions and related Java APIs](/api/java/io/github/pho001/synaptik/tensor/LstmRecurrentScanResult.html) · [Implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/LstmRecurrentScanResult.java)


## RandomResult {#randomresult}

Symbolic sample tensor and explicit continuation RNG state from one sampling producer.

```java
public record RandomResult(Tensor output, GraphRngState nextState)
```

<ApiExample file="FrontendExamples.java" region="supportRngResults" />

[Parameter meanings, exceptions and related Java APIs](/api/java/io/github/pho001/synaptik/tensor/RandomResult.html) · [Implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/RandomResult.java)


## RecurrentScan {#recurrentscan}

Named time-major length-aware RNN, GRU and LSTM factories, with explicit initial state, packed gate weights, optional rank-one bias and traversal direction. Floating inputs share one dtype and fully static shapes.

```java
public final class RecurrentScan
public static RecurrentScanResult rnn(Tensor input, Tensor validLengths, Tensor initialHidden, Tensor inputWeight, Tensor hiddenWeight, RecurrentDirection direction)
public static RecurrentScanResult rnn(Tensor input, Tensor validLengths, Tensor initialHidden, Tensor inputWeight, Tensor hiddenWeight, Tensor bias, RecurrentDirection direction)
public static RecurrentScanResult gru(Tensor input, Tensor validLengths, Tensor initialHidden, Tensor inputWeight, Tensor hiddenWeight, RecurrentDirection direction)
public static RecurrentScanResult gru(Tensor input, Tensor validLengths, Tensor initialHidden, Tensor inputWeight, Tensor hiddenWeight, Tensor bias, RecurrentDirection direction)
public static LstmRecurrentScanResult lstm(Tensor input, Tensor validLengths, Tensor initialHidden, Tensor initialCell, Tensor inputWeight, Tensor hiddenWeight, RecurrentDirection direction)
public static LstmRecurrentScanResult lstm(Tensor input, Tensor validLengths, Tensor initialHidden, Tensor initialCell, Tensor inputWeight, Tensor hiddenWeight, Tensor bias, RecurrentDirection direction)
```

<ApiExample file="FrontendExamples.java" region="supportRecurrentResults" />

[Parameter meanings, exceptions and related Java APIs](/api/java/io/github/pho001/synaptik/tensor/RecurrentScan.html) · [Implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/RecurrentScan.java)


## RecurrentScanResult {#recurrentscanresult}

Time-major sequence output and final hidden state from one RNN or GRU occurrence.

```java
public record RecurrentScanResult(Tensor outputs, Tensor finalHidden)
```

<ApiExample file="FrontendExamples.java" region="supportRecurrentResults" />

[Parameter meanings, exceptions and related Java APIs](/api/java/io/github/pho001/synaptik/tensor/RecurrentScanResult.html) · [Implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/RecurrentScanResult.java)


## ScaledDotProductAttentionResult {#scaleddotproductattentionresult}

Attention output and its canonical normalized probability weights from the same producer, not two independently computed results.

```java
public record ScaledDotProductAttentionResult(Tensor output, Tensor weights)
```

<ApiExample file="FrontendExamples.java" region="supportAttentionResult" />

[Parameter meanings, exceptions and related Java APIs](/api/java/io/github/pho001/synaptik/tensor/ScaledDotProductAttentionResult.html) · [Implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ScaledDotProductAttentionResult.java)


## Scan {#scan}

Static-time structured scan facade. The two apply overloads distinguish all-valid traversal from explicit per-row lengths and row-isolation metadata. ValueSemantics records a row axis, terminal status and sorted contributor indices.

```java
public final class Scan
public static ScanResult apply(List<Tensor> initialCarry, List<Tensor> sequences, List<Tensor> invariants, ScanBody body, boolean reverse)
public static ScanResult apply(List<Tensor> initialCarry, List<Tensor> sequences, List<Tensor> invariants, Tensor validLengths, int rowCarryCount, List<OptionalInt> sequenceRowAxes, ScanBody body, boolean reverse)
```

Nested public value types (component accessors follow record components):

```java
public record ValueSemantics(OptionalInt rowAxis, boolean terminal, List<Integer> directInputs)
```

<ApiExample file="FrontendExamples.java" region="supportScan" />

[Parameter meanings, exceptions and related Java APIs](/api/java/io/github/pho001/synaptik/tensor/Scan.html) · [Implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/Scan.java)


## ScanBody {#scanbody}

Closed per-step DAG with separate carry, sequence-slice and invariant formals, descriptor-invariant next carry and emissions. Optional activity metadata describes lexical cotangent presence, not numeric zero replacement.

```java
public final class ScanBody
public ScanBody(List<Tensor> carry, List<Tensor> step, List<Tensor> invariants, List<Tensor> nextCarry, List<Tensor> emissions)
public ScanBody(List<Tensor> carry, List<Tensor> step, List<Tensor> invariants, List<Tensor> nextCarry, List<Tensor> emissions, ScanActivity activity)
public List<Tensor> carry()
public List<Tensor> step()
public List<Tensor> invariants()
public List<Tensor> nextCarry()
public List<Tensor> emissions()
public List<Tensor> retainedValues()
public List<TensorProducer> producers()
public Optional<ScanActivity> activity()
public List<Tensor> formals()
public static <T> Set<T> identitySet()
public static void requireShape(Shape shape, DynamicDimension batch)
```

<ApiExample file="FrontendExamples.java" region="supportScan" />

[Parameter meanings, exceptions and related Java APIs](/api/java/io/github/pho001/synaptik/tensor/ScanBody.html) · [Implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ScanBody.java)


## ScanResult {#scanresult}

Terminal carry list, time-stacked public emissions and retained symbolic residual histories. The residuals support differentiation and are not extra application emissions.

```java
public record ScanResult(List<Tensor> finalCarry, List<Tensor> outputs, List<Tensor> residuals)
```

<ApiExample file="FrontendExamples.java" region="supportScan" />

[Parameter meanings, exceptions and related Java APIs](/api/java/io/github/pho001/synaptik/tensor/ScanResult.html) · [Implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ScanResult.java)


## StructuredScopes {#structuredscopes}

Validates lexical structured-body boundaries for symbolic roots; it does not lower, compile or execute them.

```java
public final class StructuredScopes
public static void validate(List<Tensor> roots)
```

<ApiExample file="FrontendExamples.java" region="supportProducer" />

[Parameter meanings, exceptions and related Java APIs](/api/java/io/github/pho001/synaptik/tensor/StructuredScopes.html) · [Implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/StructuredScopes.java)


## TensorDescriptor {#tensordescriptor}

Immutable pair of logical element dtype and shape, with no data buffer, physical strides or runtime state.

```java
public record TensorDescriptor(DataType dataType, Shape shape)
```

<ApiExample file="FrontendExamples.java" region="supportProducer" />

[Parameter meanings, exceptions and related Java APIs](/api/java/io/github/pho001/synaptik/tensor/TensorDescriptor.html) · [Implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/TensorDescriptor.java)


## TensorExpressions {#tensorexpressions}

Identity-based descriptor-compatible symbolic substitution. Replaying outputs substitutes dependencies while preserving structured closure boundaries; original expressions remain unchanged.

```java
public final class TensorExpressions
public static List<Tensor> substitute(List<Tensor> outputs, Map<Tensor, Tensor> replacements)
```

<ApiExample file="FrontendExamples.java" region="supportProducer" />

[Parameter meanings, exceptions and related Java APIs](/api/java/io/github/pho001/synaptik/tensor/TensorExpressions.html) · [Implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/TensorExpressions.java)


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

<ApiExample file="FrontendExamples.java" region="supportProducer" />

[Parameter meanings, exceptions and related Java APIs](/api/java/io/github/pho001/synaptik/tensor/TensorProvenance.html) · [Implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/TensorProvenance.java)


## TopKResult {#topkresult}

Selected values and INT64 source indices, with the selected axis replaced by k in both result shapes.

```java
public record TopKResult(Tensor values, Tensor indices)
```

<ApiExample file="FrontendExamples.java" region="supportTopKResult" />

[Parameter meanings, exceptions and related Java APIs](/api/java/io/github/pho001/synaptik/tensor/TopKResult.html) · [Implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/TopKResult.java)


## While {#while}

Pre-test runtime loop over descriptor-invariant carry and explicit invariants. The shorter overload supplies no invariants. A false initial predicate returns initial carry unchanged.

```java
public final class While
public static List<Tensor> apply(List<Tensor> initialCarry, List<Tensor> invariants, FunctionBody condition, FunctionBody body)
public static List<Tensor> apply(List<Tensor> initialCarry, FunctionBody condition, FunctionBody body)
```

<ApiExample file="FrontendExamples.java" region="supportWhile" />

[Parameter meanings, exceptions and related Java APIs](/api/java/io/github/pho001/synaptik/tensor/While.html) · [Implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/While.java)


## BFloat16Bits {#bfloat16bits}

Host scalar conversion between raw BFLOAT16 patterns and Java float. This is a format utility, not a tensor cast or device arithmetic guarantee.

```java
public final class BFloat16Bits
public static float toFloat(short bits)
public static short fromFloat(float value)
```

<ApiExample file="FrontendExamples.java" region="supportBFloat16Bits" />

[Parameter meanings, exceptions and related Java APIs](/api/java/io/github/pho001/synaptik/tensor/dtype/BFloat16Bits.html) · [Implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/dtype/BFloat16Bits.java)


## CastValueConversions {#castvalueconversions}

Converts an exact scalar parameter into a requested dtype using scalar semantic conversion rules. It does not evaluate a Tensor or download device data.

```java
public final class CastValueConversions
public static ScalarValue convert(ScalarValue source, DataType targetDataType)
```

<ApiExample file="FrontendExamples.java" region="supportScalarCast" />

[Parameter meanings, exceptions and related Java APIs](/api/java/io/github/pho001/synaptik/tensor/dtype/CastValueConversions.html) · [Implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/dtype/CastValueConversions.java)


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


## DataTypePromotion {#datatypepromotion}

Selects a common dtype within floating or signed-integral categories. Different low floating formats promote to FLOAT32; FLOAT64 dominates; integral pairs choose INT64 if either is INT64. Cross-category numeric pairs are rejected.

```java
public final class DataTypePromotion
public static DataType promoteFloating(DataType left, DataType right)
public static DataType promoteNumeric(DataType left, DataType right)
```

<ApiExample file="FrontendExamples.java" region="supportPromotion" />

[Parameter meanings, exceptions and related Java APIs](/api/java/io/github/pho001/synaptik/tensor/dtype/DataTypePromotion.html) · [Implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/dtype/DataTypePromotion.java)


## DataTypeRules {#datatyperules}

Category guards returning the unchanged accepted dtype. Diagnostic parameter names identify invalid inputs; these methods never implicitly cast values.

```java
public final class DataTypeRules
public static DataType requireNumeric(DataType dataType, String parameterName)
public static DataType requireFloating(DataType dataType, String parameterName)
```

<ApiExample file="FrontendExamples.java" region="supportDataTypeRules" />

[Parameter meanings, exceptions and related Java APIs](/api/java/io/github/pho001/synaptik/tensor/dtype/DataTypeRules.html) · [Implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/dtype/DataTypeRules.java)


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


## ScalarValue {#scalarvalue}

Exact immutable dtype plus scalar bits. Typed factories/inspectors do not silently reinterpret another dtype; equality includes representation, so signed zeros and distinct raw NaN payloads can differ.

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


## TensorInitializer {#tensorinitializer}

Functional symbolic initialization recipe receiving requested shape, dtype and seed. Tensor.initialized checks its result descriptor exactly; the recipe does not itself declare mutable model parameters.

```java
public interface TensorInitializer
Tensor initialize(Shape shape, DataType dataType, long seed)
```

<ApiExample file="FrontendExamples.java" region="supportInitializer" />

[Parameter meanings, exceptions and related Java APIs](/api/java/io/github/pho001/synaptik/tensor/initialization/TensorInitializer.html) · [Implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/initialization/TensorInitializer.java)


## MetricValue {#metricvalue}

Additive total/count pair for weighted aggregation across unequal batch sizes. mean(values,mask) excludes false entries by selection; consumers combine totals and exact INT64 counts before dividing.

```java
public record MetricValue(Tensor total, Tensor count)
public static MetricValue mean(Tensor values)
public static MetricValue mean(Tensor values, Tensor validMask)
```

<ApiExample file="FrontendExamples.java" region="supportMetric" />

[Parameter meanings, exceptions and related Java APIs](/api/java/io/github/pho001/synaptik/tensor/metrics/MetricValue.html) · [Implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/metrics/MetricValue.java)


## Autocast {#autocast}

Lexically scoped FLOAT16/BFLOAT16 construction policy. call returns a supplied body result; run executes a construction body without returning a value. disabled suppresses an enclosing scope without mutating tensors.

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


## Dimension {#dimension}

Read-only static/dynamic extent classification. Optional static sizes and dynamic symbols distinguish a known integer from an unresolved named identity; neither method binds runtime sizes.

```java
public sealed interface Dimension permits StaticDimension, DynamicDimension, ExpressionDimension
default boolean isStatic()
default boolean isDynamic()
default OptionalLong staticSize()
default Optional<String> dynamicSymbol()
```

<ApiExample file="FrontendExamples.java" region="supportDimensions" />

[Parameter meanings, exceptions and related Java APIs](/api/java/io/github/pho001/synaptik/tensor/shape/Dimension.html) · [Implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/shape/Dimension.java)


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

<ApiExample file="FrontendExamples.java" region="supportDimensionExpressions" />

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


## DynamicDimension {#dynamicdimension}

Named symbolic extent with leading/trailing whitespace stripped. Equal canonical symbols identify the same logical dimension but do not supply a concrete runtime size.

```java
public record DynamicDimension(String symbol) implements Dimension
public String symbol()
```

<ApiExample file="FrontendExamples.java" region="supportDimensions" />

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

<ApiExample file="FrontendExamples.java" region="supportDimensionExpressions" />

[Parameter meanings, exceptions and related Java APIs](/api/java/io/github/pho001/synaptik/tensor/shape/ExpressionDimension.html) · [Implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/shape/ExpressionDimension.java)


## Shape {#shape}

Immutable ordered logical extents. Rank-zero scalar has one element; any static zero extent makes a tensor empty. Counts use checked arithmetic, and unresolved counts remain optional unless a known count is required.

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

Pure descriptor transforms for insertion, squeeze, inferred reshape, directional expand and broadcast-reversing sumToShape. Each method has its own rank/count/extent constraints; they are not interchangeable shape casts.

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


## StaticDimension {#staticdimension}

A nonnegative fixed long extent. Zero is valid and denotes an empty axis; it is distinct from an unresolved symbolic dimension.

```java
public record StaticDimension(long size) implements Dimension
public long size()
```

<ApiExample file="FrontendExamples.java" region="supportDimensions" />

[Parameter meanings, exceptions and related Java APIs](/api/java/io/github/pho001/synaptik/tensor/shape/StaticDimension.html) · [Implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/shape/StaticDimension.java)

## Related topics

- [Operation catalogue](index.md)
- [Dtype, shape and precision](concepts.md)
- [Random and structured state](random-control.md)
- [Java API index](../api/index.md)
