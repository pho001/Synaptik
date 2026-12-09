<!-- docusaurus
title: Supporting public APIs and value records
-->

# Supporting public APIs and value records

Use these supporting types to inspect tensor metadata, build graph bodies, or read the named outputs of a multi-result operation. Metadata inspection and symbolic construction are not device readback. For computation methods on tensors, go to the [operation index](index.md); for the underlying ideas, start with [lazy values, dtypes and dimensions](concepts.md).

In each family chapter, look for the public signatures, initialized examples, and links to Java API details. Record components define accessors; compact constructors validate the same component parameters. Generated record `Object` methods and enum `values()`/`valueOf(...)` follow ordinary Java contracts. Private constructors and implementation switch branches are not public API.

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

[Scalar and shape concepts](concepts.md) explain why an exact scalar parameter, rank-zero symbolic Tensor and concrete host scalar are different. [RNG and structured control](random-control.md) explains positional formals, state threading and saved histories. The family examples execute only ordinary Java construction unless an explicit execution API is shown.


## Find a type by family

| If you need to… | Start here |
| --- | --- |
| Inspect a tensor or infer its output shape | [Tensor descriptors and symbolic shapes](descriptors-shapes.md) |
| Make an exact scalar, pick a numeric format, or scope autocast | [Dtypes, scalars and precision](dtypes-scalars.md) |
| Build a closed body, advance RNG state, or inspect a derivative | [Graph control, randomness and gradients](graph-support.md) |
| Find additional outputs, updated statistics, or continuation state | [Frontend result records](result-records.md) |

## Type index

Already know the Java type name? Follow its link below for signatures and examples.

### [BatchNormTrainingResult](result-records.md#batchnormtrainingresult) {#batchnormtrainingresult}

### [DropoutResult](result-records.md#dropoutresult) {#dropoutresult}

### [FunctionBody](graph-support.md#functionbody) {#functionbody}

### [Gradients](graph-support.md#gradients) {#gradients}

### [GraphRngState](graph-support.md#graphrngstate) {#graphrngstate}

### [If](graph-support.md#if) {#if}

### [LstmRecurrentScanResult](result-records.md#lstmrecurrentscanresult) {#lstmrecurrentscanresult}

### [RandomResult](result-records.md#randomresult) {#randomresult}

### [RecurrentScan](graph-support.md#recurrentscan) {#recurrentscan}

### [RecurrentScanResult](result-records.md#recurrentscanresult) {#recurrentscanresult}

### [ScaledDotProductAttentionResult](result-records.md#scaleddotproductattentionresult) {#scaleddotproductattentionresult}

### [Scan](graph-support.md#scan) {#scan}

### [ScanBody](graph-support.md#scanbody) {#scanbody}

### [ScanResult](result-records.md#scanresult) {#scanresult}

### [StructuredScopes](graph-support.md#structuredscopes) {#structuredscopes}

### [TensorDescriptor](descriptors-shapes.md#tensordescriptor) {#tensordescriptor}

### [TensorExpressions](descriptors-shapes.md#tensorexpressions) {#tensorexpressions}

### [TensorProducer](descriptors-shapes.md#tensorproducer) {#tensorproducer}

### [TensorProvenance](descriptors-shapes.md#tensorprovenance) {#tensorprovenance}

### [TopKResult](result-records.md#topkresult) {#topkresult}

### [While](graph-support.md#while) {#while}

### [BFloat16Bits](dtypes-scalars.md#bfloat16bits) {#bfloat16bits}

### [CastValueConversions](dtypes-scalars.md#castvalueconversions) {#castvalueconversions}

### [DataType](dtypes-scalars.md#datatype) {#datatype}

### [DataTypePromotion](dtypes-scalars.md#datatypepromotion) {#datatypepromotion}

### [DataTypeRules](dtypes-scalars.md#datatyperules) {#datatyperules}

### [Float16Bits](dtypes-scalars.md#float16bits) {#float16bits}

### [Float8E4M3Bits](dtypes-scalars.md#float8e4m3bits) {#float8e4m3bits}

### [Float8E5M2Bits](dtypes-scalars.md#float8e5m2bits) {#float8e5m2bits}

### [ScalarValue](dtypes-scalars.md#scalarvalue) {#scalarvalue}

### [TensorInitializer](dtypes-scalars.md#tensorinitializer) {#tensorinitializer}

### [MetricValue](result-records.md#metricvalue) {#metricvalue}

### [Autocast](dtypes-scalars.md#autocast) {#autocast}

### [AutocastRules](dtypes-scalars.md#autocastrules) {#autocastrules}

### [Dimension](descriptors-shapes.md#dimension) {#dimension}

### [DimensionExpression](descriptors-shapes.md#dimensionexpression) {#dimensionexpression}

### [DimensionExpressions](descriptors-shapes.md#dimensionexpressions) {#dimensionexpressions}

### [DynamicDimension](descriptors-shapes.md#dynamicdimension) {#dynamicdimension}

### [ExpressionDimension](descriptors-shapes.md#expressiondimension) {#expressiondimension}

### [Shape](descriptors-shapes.md#shape) {#shape}

### [ShapeBroadcast](descriptors-shapes.md#shapebroadcast) {#shapebroadcast}

### [ShapeReduction](descriptors-shapes.md#shapereduction) {#shapereduction}

### [ShapeTransforms](descriptors-shapes.md#shapetransforms) {#shapetransforms}

### [StaticDimension](descriptors-shapes.md#staticdimension) {#staticdimension}

## Related topics

- [Operation catalogue](index.md)
- [Dtype, shape and precision](concepts.md)
- [Random and structured state](random-control.md)
- [Java API index](../api/index.md)
