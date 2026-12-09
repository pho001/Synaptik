<!-- docusaurus
title: Frontend result records
-->

# Frontend result records

Read these record components to get the symbolic outputs of an operation. Creating or reading a record does not evaluate its tensors. See [graph helpers](graph-support.md) for the corresponding state and control APIs.

| What the operation produces | Record |
| --- | --- |
| Normalized output and next running mean/variance | [`BatchNormTrainingResult`](#batchnormtrainingresult) |
| Attention output and weights from the same producer | [`ScaledDotProductAttentionResult`](#scaleddotproductattentionresult) |
| Selected values and INT64 source indices | [`TopKResult`](#topkresult) |
| Additive total and exact count | [`MetricValue`](#metricvalue) |
| Dropout output or random samples, with next RNG state | [`DropoutResult`](#dropoutresult), [`RandomResult`](#randomresult) |
| Final carry and stacked emissions | [`ScanResult`](#scanresult) |
| Time-major output and final hidden, plus final cell for LSTM | [`RecurrentScanResult`](#recurrentscanresult), [`LstmRecurrentScanResult`](#lstmrecurrentscanresult) |

[Reading the supporting API catalogues](support-api.md) explains the declaration and example conventions.

## BatchNormTrainingResult {#batchnormtrainingresult}

Use the next running mean and variance in later computations. The three components are symbolic tensors; constructing or copying the record does not update old state.

```java
public record BatchNormTrainingResult(Tensor output, Tensor nextRunningMean, Tensor nextRunningVariance)
```

<ApiExample file="FrontendExamples.java" region="supportBatchNormResult" />

[Parameter meanings, exceptions and related Java APIs](/api/java/io/github/pho001/synaptik/tensor/BatchNormTrainingResult.html) · [Implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/BatchNormTrainingResult.java)


## ScaledDotProductAttentionResult {#scaleddotproductattentionresult}

Attention output and its canonical normalized probability weights from the same producer, not two independently computed results.

```java
public record ScaledDotProductAttentionResult(Tensor output, Tensor weights)
```

<ApiExample file="FrontendExamples.java" region="supportAttentionResult" />

[Parameter meanings, exceptions and related Java APIs](/api/java/io/github/pho001/synaptik/tensor/ScaledDotProductAttentionResult.html) · [Implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ScaledDotProductAttentionResult.java)


## TopKResult {#topkresult}

Selected values and INT64 source indices, with the selected axis replaced by k in both result shapes.

```java
public record TopKResult(Tensor values, Tensor indices)
```

<ApiExample file="FrontendExamples.java" region="supportTopKResult" />

[Parameter meanings, exceptions and related Java APIs](/api/java/io/github/pho001/synaptik/tensor/TopKResult.html) · [Implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/TopKResult.java)


## MetricValue {#metricvalue}

Combine totals and exact INT64 counts before dividing to aggregate across unequal batch sizes. `MetricValue.mean(values, validMask)` excludes false entries by selection.

```java
public record MetricValue(Tensor total, Tensor count)
public static MetricValue mean(Tensor values)
public static MetricValue mean(Tensor values, Tensor validMask)
```

<ApiExample file="FrontendExamples.java" region="supportMetric" />

[Parameter meanings, exceptions and related Java APIs](/api/java/io/github/pho001/synaptik/tensor/metrics/MetricValue.html) · [Implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/metrics/MetricValue.java)


## DropoutResult {#dropoutresult}

Dropout output and the RNG state to thread into the next stochastic call. The public record deliberately does not expose the private saved mask as an independent differentiable root.

```java
public record DropoutResult(Tensor output, GraphRngState nextState)
```

<ApiExample file="FrontendExamples.java" region="supportRngResults" />

[Parameter meanings, exceptions and related Java APIs](/api/java/io/github/pho001/synaptik/tensor/DropoutResult.html) · [Implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/DropoutResult.java)


## RandomResult {#randomresult}

Symbolic sample tensor and explicit continuation RNG state from one sampling producer.

```java
public record RandomResult(Tensor output, GraphRngState nextState)
```

See the [shared RNG result example](#dropoutresult) for both record types.

[Parameter meanings, exceptions and related Java APIs](/api/java/io/github/pho001/synaptik/tensor/RandomResult.html) · [Implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/RandomResult.java)


## ScanResult {#scanresult}

Terminal carry list, time-stacked public emissions and retained symbolic residual histories. The residuals support differentiation and are not extra application emissions.

```java
public record ScanResult(List<Tensor> finalCarry, List<Tensor> outputs, List<Tensor> residuals)
```

<ApiExample file="FrontendExamples.java" region="supportScan" />

[Parameter meanings, exceptions and related Java APIs](/api/java/io/github/pho001/synaptik/tensor/ScanResult.html) · [Implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ScanResult.java)


## RecurrentScanResult {#recurrentscanresult}

Time-major sequence output and final hidden state from one RNN or GRU occurrence.

```java
public record RecurrentScanResult(Tensor outputs, Tensor finalHidden)
```

<ApiExample file="FrontendExamples.java" region="supportRecurrentResults" />

[Parameter meanings, exceptions and related Java APIs](/api/java/io/github/pho001/synaptik/tensor/RecurrentScanResult.html) · [Implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/RecurrentScanResult.java)


## LstmRecurrentScanResult {#lstmrecurrentscanresult}

Time-major sequence output, terminal hidden state and terminal cell state from one LSTM occurrence. Accessors retain the original symbolic tensor identities.

```java
public record LstmRecurrentScanResult(Tensor outputs, Tensor finalHidden, Tensor finalCell)
```

See the [shared recurrent result example](#recurrentscanresult) for hidden and cell outputs.

[Parameter meanings, exceptions and related Java APIs](/api/java/io/github/pho001/synaptik/tensor/LstmRecurrentScanResult.html) · [Implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/LstmRecurrentScanResult.java)
