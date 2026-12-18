<!-- docusaurus
title: Fluent reductions
-->

# Fluent reductions

Choose `int axis` for one axis or `int[] axes` for an explicit list. The one-axis form delegates to the array form; it is not varargs. Builder methods copy the array immediately. Negative axes count from the end, and an empty array selects no axes, not all axes.

Set `keepDimensions=true` to leave singleton axes (the array examples produce `FLOAT32[2,1]`), or `false` to remove them (the single-axis examples produce `FLOAT32[2]`). See the [reduction reference](reduction-selection.md#reductions) for dtype admission and gradient rules and the [fluent catalogue](fluent-families.md) for shared builder conventions.

To change the axes or `keepDimensions` of an anchored reduction in an authored V23 artifact, [edit the saved reduction](reduction-selection.md#edit-a-saved-reduction) with `ModelRevision.withReductionAxes`.

## Reduction calls

### sum(int[] axes, boolean keepDimensions) {#fluentSum}

Sums values over explicit axes.

<ApiExample file="FluentLayerExamples.java" region="fluentSum" />

### sum(int axis, boolean keepDimensions) {#fluentSumAxis}

<ApiExample file="FluentLayerExamples.java" region="fluentSumAxis" />

### mean(int[] axes, boolean keepDimensions) {#fluentMean}

Averages floating values over explicit axes.

<ApiExample file="FluentLayerExamples.java" region="fluentMean" />

### mean(int axis, boolean keepDimensions) {#fluentMeanAxis}

<ApiExample file="FluentLayerExamples.java" region="fluentMeanAxis" />

### min(int[] axes, boolean keepDimensions) {#fluentMin}

Reduces minima; floating tied extrema share gradient contributions.

<ApiExample file="FluentLayerExamples.java" region="fluentMin" />

### min(int axis, boolean keepDimensions) {#fluentMinAxis}

<ApiExample file="FluentLayerExamples.java" region="fluentMinAxis" />

### max(int[] axes, boolean keepDimensions) {#fluentMax}

Reduces maxima; floating tied extrema share gradient contributions.

<ApiExample file="FluentLayerExamples.java" region="fluentMax" />

### max(int axis, boolean keepDimensions) {#fluentMaxAxis}

<ApiExample file="FluentLayerExamples.java" region="fluentMaxAxis" />

### prod(int[] axes, boolean keepDimensions) {#fluentProd}

Multiplies values over explicit axes.

<ApiExample file="FluentLayerExamples.java" region="fluentProd" />

### prod(int axis, boolean keepDimensions) {#fluentProdAxis}

<ApiExample file="FluentLayerExamples.java" region="fluentProdAxis" />

### logSumExp(int[] axes, boolean keepDimensions) {#fluentLogSumExp}

Computes a stable log of summed exponentials over explicit axes.

<ApiExample file="FluentLayerExamples.java" region="fluentLogSumExp" />

### logSumExp(int axis, boolean keepDimensions) {#fluentLogSumExpAxis}

<ApiExample file="FluentLayerExamples.java" region="fluentLogSumExpAxis" />

### variance(int[] axes, boolean keepDimensions) {#fluentVariance}

Computes population variance over explicit axes, with correction zero.

<ApiExample file="FluentLayerExamples.java" region="fluentVariance" />

### variance(int axis, boolean keepDimensions) {#fluentVarianceAxis}

<ApiExample file="FluentLayerExamples.java" region="fluentVarianceAxis" />

### standardDeviation(int[] axes, boolean keepDimensions) {#fluentStandardDeviation}

Computes population standard deviation over explicit axes, with correction zero.

<ApiExample file="FluentLayerExamples.java" region="fluentStandardDeviation" />

### standardDeviation(int axis, boolean keepDimensions) {#fluentStandardDeviationAxis}

<ApiExample file="FluentLayerExamples.java" region="fluentStandardDeviationAxis" />

### l1Norm(int[] axes, boolean keepDimensions) {#fluentL1Norm}

Sums floating absolute values over explicit axes.

<ApiExample file="FluentLayerExamples.java" region="fluentL1Norm" />

### l1Norm(int axis, boolean keepDimensions) {#fluentL1NormAxis}

<ApiExample file="FluentLayerExamples.java" region="fluentL1NormAxis" />

### l2Norm(int[] axes, boolean keepDimensions) {#fluentL2Norm}

Computes square root of summed squares over explicit axes.

<ApiExample file="FluentLayerExamples.java" region="fluentL2Norm" />

### l2Norm(int axis, boolean keepDimensions) {#fluentL2NormAxis}

<ApiExample file="FluentLayerExamples.java" region="fluentL2NormAxis" />
