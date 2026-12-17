<!-- docusaurus
title: Fluent activation layers
-->

# Fluent activation layers

Choose an elementwise function to preserve the activation shape, or `softmax` / `logSoftmax` to normalize one axis. These [builder steps](fluent-families.md) use the current activation and model policy and declare no state. All examples preserve `FLOAT32[2,3]`. For symbolic formulas and dtype admission, see [activations, transforms and constants](activation-transforms.md).

The current builder includes a stable use ID and graph anchor for each activation in an authored V22 artifact. Earlier V22 files may not have saved these fields for activations. For an anchored activation, [edit a coefficient, normalization axis or GELU variant](activation-transforms.md#edit-a-saved-activation) with `ModelRevision`. The edit uses the same tensor computation as the fluent call and leaves the original revision unchanged.

## Activation calls

### identity() {#fluentIdentity}

Preserves the activation exactly, including dtype, without declaring state.

<ApiExample file="FluentLayerExamples.java" region="fluentIdentity" />

### gelu() {#fluentGelu}

Applies exact erf-based Gaussian error linear activation elementwise.

<ApiExample file="FluentLayerExamples.java" region="fluentGelu" />

### geluTanhApproximation() {#fluentGeluTanhApproximation}

Applies the tanh approximation of GELU, differentiating that approximation.

<ApiExample file="FluentLayerExamples.java" region="fluentGeluTanhApproximation" />

### silu() {#fluentSilu}

Applies x times sigmoid(x) elementwise.

<ApiExample file="FluentLayerExamples.java" region="fluentSilu" />

### softplus() {#fluentSoftplus}

Applies numerically stable log(1 + exp(x)) elementwise.

<ApiExample file="FluentLayerExamples.java" region="fluentSoftplus" />

### leakyRelu(double negativeSlope) {#fluentLeakyRelu}

Keeps nonnegative inputs unchanged; multiplies negative inputs by `negativeSlope`.

- **negativeSlope**: finite coefficient rounded for computation in the input dtype. A FLOAT64 input retains the supplied double precision.

<ApiExample file="FluentLayerExamples.java" region="fluentLeakyRelu" />

### elu(double alpha) {#fluentElu}

Keeps nonnegative inputs unchanged; applies `alpha * expm1(x)` to negative inputs.

- `alpha` is a finite coefficient rounded to the input dtype. FLOAT16 and BFLOAT16 inputs use FLOAT32 for the calculation and retain their dtype on output.

<ApiExample file="FluentLayerExamples.java" region="fluentElu" />

### softmax(int axis) {#fluentSoftmax}

Normalizes floating activations into probabilities along one axis.

- **axis**: normalization axis; negative values count from the end.

<ApiExample file="FluentLayerExamples.java" region="fluentSoftmax" />

### logSoftmax(int axis) {#fluentLogSoftmax}

Computes stable log probabilities directly, not log of a rounded softmax.

- **axis**: normalization axis; negative values count from the end.

<ApiExample file="FluentLayerExamples.java" region="fluentLogSoftmax" />
