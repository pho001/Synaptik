<!-- docusaurus
title: Normalization, losses and attention
-->

# Normalization, losses and attention

Use these named symbolic operations for normalization, losses, and attention. They do not own mutable layer state; see the [NN catalogue](../nn/index.md) for layers and models.

| If you need… | Use |
| --- | --- |
| Probabilities or log probabilities along one axis | [`softmax`](#softmax) or [`logSoftmax`](#logSoftmax); both preserve shape |
| Normalize a trailing domain with or without subtracting its mean | [`layerNorm`](#layerNorm) with centering, or [`rmsNorm`](#rmsNorm) without |
| Normalize with supplied or current-batch statistics | [`batchNormInference`](#batchNormInference) for output only, or [`batchNormTraining`](#batchNormTraining) for output and next statistics |
| An unreduced loss or scalar objective | [`meanSquaredError`](#meanSquaredError) or [`categoricalCrossEntropyWithLogits`](#categoricalCrossEntropyWithLogits) |
| Attention output, optionally with its weights | [`scaledDotProductAttention`](#scaledDotProductAttention) or [`scaledDotProductAttentionWithWeights`](#scaledDotProductAttentionWithWeights) |

Data and affine operands are floating except for sparse categorical IDs and BOOL attention masks. See [floating promotion and precision](concepts.md#precision) and [reduction axes](reductions.md).

## Softmax and log-softmax

For an axis vector $x$, $m=\max_jx_j$, $Z=\sum_j\exp(x_j-m)$ and $p_i=\exp(x_i-m)/Z$. `softmax(axis)` yields $p_i$; `logSoftmax(axis)` yields $x_i-m-\log Z$ directly. Shape is unchanged and the axis can be negative. The maximum shift avoids the ordinary finite-logit overflow of naive `exp(x)/sum(exp(x))`; it does not make all-NaN or all-infinite inputs well-defined.

For incoming cotangents $g_i$, softmax's VJP is $p_i(g_i-\sum_jg_jp_j)$, and log-softmax's is $g_i-p_i\sum_jg_j$. The sum runs along the normalized axis.

<ApiExample file="FrontendExamples.java" region="normalization" />

## Layer, RMS and batch normalization

**Match scalar metadata to the result dtype:** promote the floating input, affine, and statistic operands together. `epsilon` must be finite and positive; BatchNorm `momentum` must be finite in `[0,1]`. Both are FLOAT64, FLOAT32, or BFLOAT16 and must match the promoted result, except FLOAT16 or FP8 results require FLOAT32 metadata. Autocast may insert casts before inference; inspect the actual result descriptor rather than matching `epsilon` to the original input alone.

`layerNorm(normalizedShape,epsilon)` and its `(normalizedShape,scale,bias,epsilon)` affine form normalize a positive-rank trailing domain. For $n$ values, let $\mu=n^{-1}\sum_ix_i$, $v=n^{-1}\sum_i(x_i-\mu)^2$, and $r=(v+\epsilon)^{-1/2}$. The output is $(x_i-\mu)r$, or $\gamma_i(x_i-\mu)r+\beta_i$ with scale and bias. Both affine shapes must equal `normalizedShape` exactly and are shared across prefix axes.

`rmsNorm(normalizedShape,epsilon)` instead uses $r=(n^{-1}\sum_ix_i^2+\epsilon)^{-1/2}$ and output $x_ir$, optionally multiplied by `scale` with the exact trailing `normalizedShape`. It has no bias overload and does **not** subtract the mean.

**Data and affine gradients:** for effective cotangent $h=g\gamma$ (or $g$ without scale), layer norm's data VJP is $r[h-\operatorname{mean}(h)-(x-\mu)r^2\operatorname{mean}(h(x-\mu))]$. RMS norm's is $rh-xr^3\operatorname{mean}(hx)$. Affine gradients sum over prefix axes, not normalized axes.

**BatchNorm inputs:** `channelAxis` selects the channel dimension of an input at rank two or higher. `scale`, `bias`, `runningMean`, and `runningVariance` must be rank-one tensors matching that extent. `batchNormInference` uses the supplied statistics in $\gamma(x-\mu_{run})/\sqrt{v_{run}+\epsilon}+\beta$. They are ordinary symbolic inputs, so inference can differentiate them as well as input, scale, and bias; “running” does not detach them.

`batchNormTraining(...,momentum,epsilon)` computes current-batch mean/population variance over every non-channel axis. For $n$ contributors it normalizes using population variance but updates running variance using the unbiased estimate $v\,n/(n-1)$. With momentum $q\in[0,1]$,

$$\mu'_{run}=(1-q)\mu_{run}+q\mu,\qquad v'_{run}=(1-q)v_{run}+q\frac{n}{n-1}v.$$

**Training output and gradients:** momentum weights the **new** statistic. For nonzero channel extent, a known contributor count must be at least two; symbolic domains retain that obligation at execution. [`BatchNormTrainingResult`](result-records.md#batchnormtrainingresult) exposes normalized output and updated running mean/variance without mutating arguments. The normalized output's VJP does not differentiate old running statistics; using the updated-statistic outputs adds their own derivative paths. Private saved statistics are not independent public cotangent roots.

## Losses and reduction policy

`meanSquaredError(target,reduction)` requires equal logical shapes (not arbitrary broadcasting) and floating targets. Before aggregation, $\ell_i=(p_i-t_i)^2$ with gradients $2(p_i-t_i)$ for prediction and its negative for target. NONE preserves prediction shape; SUM/MEAN return scalar, with MEAN dividing by element count. Empty mean has no ordinary finite mathematical definition; choose a valid objective domain rather than assume a useful empty loss.

`categoricalCrossEntropyWithLogits(target,classAxis,reduction[,ignoreIndex])` chooses its target interpretation from target dtype:

- Dense floating target shape matches logits. For class coordinate $c$, $\ell=-\sum_ct_c\log p_c$. Targets are weights; they are **not** automatically normalized to mass one. Logit derivative is $p_c\sum_kt_k-t_c$, not universally $p_c-t_c$. Target derivative is $-\log p_c$.
- Sparse INT32/INT64 targets have the class axis removed. For valid ID $y$, $\ell=-\log p_y$ and logit derivative is $p_c-1[c=y]$. IDs have no derivative and must be in bounds unless exactly equal to an explicit ignore ID.
- `ignoreIndex` is integral and exactly matches target dtype; dense targets cannot use it. Ignored examples contribute zero loss and zero gradient and are omitted from MEAN's denominator. This is not equivalent to multiplying an already invalid loss by zero. An all-ignored sparse domain uses the implementation's zero-loss/zero-gradient masked route.

NONE preserves the sample shape (logits with class axis removed); SUM totals samples; MEAN averages valid samples, not class entries. Dense target mass is retained under all reductions. Dtype is floating promotion for dense targets and logit dtype for sparse IDs. Class extents, runtime ID bounds and empty domains are checked by inference/lowering at the boundary where they become known.

## Scaled dot-product attention

Query $Q$ has trailing `[Lq,D]`, key $K$ `[Lk,D]` and value $V$ `[Lk,Dv]`, each rank at least two. Leading batch dimensions broadcast. Query/key depth $D$ must match and be positive; key/value sequence extents $Lk$ match. Scores $S=\alpha QK^T$ have shape `batch+[Lq,Lk]`, probabilities $P=softmax(S)$ over keys, and output $O=PV$ has shape `batch+[Lq,Dv]`.

All four overload choices exist for both `scaledDotProductAttention` and `scaledDotProductAttentionWithWeights`: `(key,value)`, plus explicit parameters, plus mask, or both mask and parameters. Defaults are noncausal and $\alpha=1/\sqrt D$. `ScaledDotProductAttentionParameters` carries an optional scale and causal flag. Scale metadata uses FLOAT32 for FLOAT16/FP8 result types and otherwise the promoted result type; it is a scalar attribute, not a learnable tensor argument.

**Masking:** the optional BOOL `mask` must broadcast exactly to the score shape. True keeps a key and false excludes it; the causal flag also excludes keys beyond the causal query position. Fully excluded rows produce zero probabilities, output, and input contribution, avoiding an undefined all-masked softmax.

**Output and weights:** `WithWeights` returns the canonical $P$ used by output, not a separately recomputed approximation. The output-only form retains the same canonical probability ports privately for differentiation. Neither form applies probability dropout; use explicit stochastic state in a higher-level attention construction or a separate dropout operation.

Given output cotangent $G$, attention uses $\bar V=P^TG$, $\bar P=GV^T$, $\bar S=P\odot(\bar P-\sum_k\bar P_kP_k)$, $\bar Q=\alpha\bar SK$, and $\bar K=\alpha\bar S^TQ$, with masking and broadcast reductions applied. Here $\odot$ is elementwise multiplication and bars denote cotangents; masks and scalar attributes are not differentiable tensor inputs.

```mermaid
flowchart LR
  Q["Q [...,Lq,D]"] --> S["scaled Q @ Kᵀ"]
  K["K [...,Lk,D]"] --> S
  S --> M["Boolean keep-mask ∧ causal restriction"]
  M --> P["stable masked softmax: P"]
  P --> O["P @ V: [...,Lq,Dv]"]
  V["V [...,Lk,Dv]"] --> O
  P --> W["optional public weights [...,Lq,Lk]"]
```

## Implementation and backend scope

[NormalizationOps](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/NormalizationOps.java), [LossOps](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/LossOps.java), [AttentionOps](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/AttentionOps.java), [NeuralInference](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/operation/NeuralInference.java) and [NeuralVjpRules](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/autograd/NeuralVjpRules.java) define construction, shapes and derivatives. Stability improvements do not promise bit-identical compiler/device arithmetic or every low-format backend combination. For trainable layer/state ownership see [NN catalogue](../nn/index.md).

## Complete operation and overload catalogue

The fluent receiver is the input, prediction, logits, or query. The static factory takes that operand explicitly. Backend and runtime value-domain requirements still apply after construction.


### `batchNormInference` {#batchNormInference}

Normalizes using explicit per-channel running statistics, scale and bias, without mutating state.

<ApiExample file="FrontendExamples.java" region="opBatchNormInference" />

**NormalizationOps**

```java
Tensor batchNormInference(Tensor input, int channelAxis, Tensor scale, Tensor bias, Tensor runningMean, Tensor runningVariance, ScalarValue epsilon)
```

**Tensor**

```java
Tensor batchNormInference(int channelAxis, Tensor scale, Tensor bias, Tensor runningMean, Tensor runningVariance, ScalarValue epsilon)
```

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/NormalizationOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/NormalizationOps.html)


### `batchNormTraining` {#batchNormTraining}

Normalizes using current batch statistics and returns symbolic updated running mean/variance alongside output.

<ApiExample file="FrontendExamples.java" region="opBatchNormTraining" />

**NormalizationOps**

```java
BatchNormTrainingResult batchNormTraining(Tensor input, int channelAxis, Tensor scale, Tensor bias, Tensor runningMean, Tensor runningVariance, ScalarValue momentum, ScalarValue epsilon)
```

**Tensor**

```java
BatchNormTrainingResult batchNormTraining(int channelAxis, Tensor scale, Tensor bias, Tensor runningMean, Tensor runningVariance, ScalarValue momentum, ScalarValue epsilon)
```

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/NormalizationOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/NormalizationOps.html)


### `categoricalCrossEntropyWithLogits` {#categoricalCrossEntropyWithLogits}

Computes stable categorical cross entropy along classAxis; floating targets are dense weights and integral targets are class IDs.

<ApiExample file="FrontendExamples.java" region="opCategoricalCrossEntropyWithLogits" />

**LossOps**

```java
Tensor categoricalCrossEntropyWithLogits(Tensor logits, Tensor target, int classAxis, LossReduction reduction)
Tensor categoricalCrossEntropyWithLogits(Tensor logits, Tensor target, int classAxis, LossReduction reduction, ScalarValue ignoreIndex)
```

**Tensor**

```java
Tensor categoricalCrossEntropyWithLogits(Tensor target, int classAxis, LossReduction reduction)
Tensor categoricalCrossEntropyWithLogits(Tensor target, int classAxis, LossReduction reduction, ScalarValue ignoreIndex)
```

| Parameter | Meaning |
| --- | --- |
| `logits` | floating unnormalized class scores; classAxis enumerates alternatives |
| `target` | floating regression/dense class targets or integral sparse class IDs, as selected by the operation |
| `classAxis` | logit dimension enumerating classes, removed from sparse target and unreduced loss shapes |
| `reduction` | NONE for unreduced loss, SUM for scalar total, MEAN for valid-domain average |
| `ignoreIndex` | exact integral class ID to omit, in exactly the target dtype, including from MEAN denominator |

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/LossOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/LossOps.html)


### `layerNorm` {#layerNorm}

Normalizes exact trailing normalizedShape by population mean/variance with optional scale and bias.

<ApiExample file="FrontendExamples.java" region="opLayerNorm" />

**NormalizationOps**

```java
Tensor layerNorm(Tensor input, Shape normalizedShape, ScalarValue epsilon)
Tensor layerNorm(Tensor input, Shape normalizedShape, Tensor scale, Tensor bias, ScalarValue epsilon)
```

**Tensor**

```java
Tensor layerNorm(Shape normalizedShape, ScalarValue epsilon)
Tensor layerNorm(Shape normalizedShape, Tensor scale, Tensor bias, ScalarValue epsilon)
```

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/NormalizationOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/NormalizationOps.html)


### `logSoftmax` {#logSoftmax}

Describes stable floating log probabilities directly, rather than logging an already rounded softmax.

<ApiExample file="FrontendExamples.java" region="opLogSoftmax" />

**NormalizationOps**

```java
Tensor logSoftmax(Tensor input, int axis)
```

**Tensor**

```java
Tensor logSoftmax(int axis)
```

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/NormalizationOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/NormalizationOps.html)


### `meanSquaredError` {#meanSquaredError}

Computes squared prediction error under an explicit NONE, SUM or MEAN loss reduction.

<ApiExample file="FrontendExamples.java" region="opMeanSquaredError" />

**LossOps**

```java
Tensor meanSquaredError(Tensor prediction, Tensor target, LossReduction reduction)
```

**Tensor**

```java
Tensor meanSquaredError(Tensor target, LossReduction reduction)
```

Pass a floating `target` with the exact prediction shape and choose `NONE`, `SUM`, or `MEAN` according to the [loss reduction policy](#losses-and-reduction-policy).

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/LossOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/LossOps.html)


### `rmsNorm` {#rmsNorm}

Normalizes exact trailing normalizedShape by root mean square plus epsilon, without mean subtraction and with optional scale.

<ApiExample file="FrontendExamples.java" region="opRmsNorm" />

**NormalizationOps**

```java
Tensor rmsNorm(Tensor input, Shape normalizedShape, ScalarValue epsilon)
Tensor rmsNorm(Tensor input, Shape normalizedShape, Tensor scale, ScalarValue epsilon)
```

**Tensor**

```java
Tensor rmsNorm(Shape normalizedShape, ScalarValue epsilon)
Tensor rmsNorm(Shape normalizedShape, Tensor scale, ScalarValue epsilon)
```

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/NormalizationOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/NormalizationOps.html)


### `scaledDotProductAttention` {#scaledDotProductAttention}

Describes softmax(scale*query*key^T)*value with optional BOOL keep-mask and causal restriction; default scale is inverse square root of query depth.

<ApiExample file="FrontendExamples.java" region="opScaledDotProductAttention" />

**AttentionOps**

```java
Tensor scaledDotProductAttention(Tensor query, Tensor key, Tensor value)
Tensor scaledDotProductAttention(Tensor query, Tensor key, Tensor value, ScaledDotProductAttentionParameters parameters)
Tensor scaledDotProductAttention(Tensor query, Tensor key, Tensor value, Tensor mask)
Tensor scaledDotProductAttention(Tensor query, Tensor key, Tensor value, Tensor mask, ScaledDotProductAttentionParameters parameters)
```

**Tensor**

```java
Tensor scaledDotProductAttention(Tensor key, Tensor value)
Tensor scaledDotProductAttention(Tensor key, Tensor value, ScaledDotProductAttentionParameters parameters)
Tensor scaledDotProductAttention(Tensor key, Tensor value, Tensor mask)
Tensor scaledDotProductAttention(Tensor key, Tensor value, Tensor mask, ScaledDotProductAttentionParameters parameters)
```

See [attention shapes, parameters, and masking](#scaled-dot-product-attention) for both forms.

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/AttentionOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/AttentionOps.html)


### `scaledDotProductAttentionWithWeights` {#scaledDotProductAttentionWithWeights}

Returns attention output and canonical normalized probability weights from one producer.

<ApiExample file="FrontendExamples.java" region="opScaledDotProductAttentionWithWeights" />

**AttentionOps**

```java
ScaledDotProductAttentionResult scaledDotProductAttentionWithWeights(Tensor query, Tensor key, Tensor value)
ScaledDotProductAttentionResult scaledDotProductAttentionWithWeights(Tensor query, Tensor key, Tensor value, ScaledDotProductAttentionParameters parameters)
ScaledDotProductAttentionResult scaledDotProductAttentionWithWeights(Tensor query, Tensor key, Tensor value, Tensor mask)
ScaledDotProductAttentionResult scaledDotProductAttentionWithWeights(Tensor query, Tensor key, Tensor value, Tensor mask, ScaledDotProductAttentionParameters parameters)
```

**Tensor**

```java
ScaledDotProductAttentionResult scaledDotProductAttentionWithWeights(Tensor key, Tensor value)
ScaledDotProductAttentionResult scaledDotProductAttentionWithWeights(Tensor key, Tensor value, ScaledDotProductAttentionParameters parameters)
ScaledDotProductAttentionResult scaledDotProductAttentionWithWeights(Tensor key, Tensor value, Tensor mask)
ScaledDotProductAttentionResult scaledDotProductAttentionWithWeights(Tensor key, Tensor value, Tensor mask, ScaledDotProductAttentionParameters parameters)
```

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/AttentionOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/AttentionOps.html)


### `softmax` {#softmax}

Normalizes floating values along one axis using a maximum shift, preserving shape.

<ApiExample file="FrontendExamples.java" region="opSoftmax" />

**NormalizationOps**

```java
Tensor softmax(Tensor input, int axis)
```

**Tensor**

```java
Tensor softmax(int axis)
```

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/NormalizationOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/NormalizationOps.html)

## Related topics

- [Frontend index and all operation names](index.md)
- [Dtype, shapes, precision and casting](concepts.md)
- [Supporting public API members](support-api.md)
- [Backend constraints](../../backends/index.md)
