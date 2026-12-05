<!-- docusaurus
title: Normalization, losses and attention
-->

# Normalization, losses and attention

Prerequisites: [floating promotion and precision](concepts.md#precision) and [reduction axes](reductions.md). These are named symbolic operations, not mutable NN layers. All data/affine operands are floating except sparse categorical class IDs and Boolean attention masks. Normalization scalar metadata accepts only FLOAT64, FLOAT32 or BFLOAT16: epsilon must be finite and strictly positive, and BatchNorm momentum finite in [0,1]. Metadata must match the promoted operation result dtype; FLOAT16/FP8 results instead require FLOAT32 metadata. In affine normalization, promote all floating input/affine/statistic operands before applying that rule, rather than matching epsilon only to the original input. Autocast may insert casts before inference, so inspect the actual result descriptor.

## Softmax and log-softmax

For an axis vector $x$, $m=\max_jx_j$, $Z=\sum_j\exp(x_j-m)$ and $p_i=\exp(x_i-m)/Z$. `softmax(axis)` yields $p_i$; `logSoftmax(axis)` yields $x_i-m-\log Z$ directly. Shape is unchanged and the axis can be negative. The maximum shift avoids the ordinary finite-logit overflow of naive `exp(x)/sum(exp(x))`; it does not make all-NaN or all-infinite inputs well-defined.

For incoming cotangents $g_i$, softmax's VJP is $p_i(g_i-\sum_jg_jp_j)$, and log-softmax's is $g_i-p_i\sum_jg_j$. The sum runs along the normalized axis.

<ApiExample file="FrontendExamples.java" region="normalization" />

## Layer, RMS and batch normalization

`layerNorm(normalizedShape,epsilon)` and its `(normalizedShape,scale,bias,epsilon)` affine form normalize a positive-rank trailing domain. If this domain contains $n$ values, define $\mu=n^{-1}\sum_ix_i$, $v=n^{-1}\sum_i(x_i-\mu)^2$, and $r=(v+\epsilon)^{-1/2}$. Output is $(x_i-\mu)r$, or $\gamma_i(x_i-\mu)r+\beta_i$ with affine parameters. Scale/bias shape equals normalizedShape exactly; they are shared across prefix axes. `epsilon` is finite and strictly positive in its accepted representation.

`rmsNorm(normalizedShape,epsilon)` instead uses $r=(n^{-1}\sum_ix_i^2+\epsilon)^{-1/2}$ and output $x_ir$, optionally multiplied by scale; it has no bias overload and does **not** subtract the mean. For an incoming effective cotangent $h=g\gamma$ (or $g$ without scale), layer norm's data VJP is $r[h-\operatorname{mean}(h)-(x-\mu)r^2\operatorname{mean}(h(x-\mu))]$. RMS norm's is $rh-xr^3\operatorname{mean}(hx)$. Affine gradients sum over prefix axes, not normalized axes.

`batchNormInference(channelAxis,scale,bias,runningMean,runningVariance,epsilon)` requires input rank at least two and rank-one parameters/statistics matching the channel extent. It uses explicit running statistics in $\gamma(x-\mu_{run})/\sqrt{v_{run}+\epsilon}+\beta$. Since these are ordinary symbolic inputs, inference can differentiate the supplied statistics as well as input/scale/bias; “running” does not itself detach them.

`batchNormTraining(...,momentum,epsilon)` computes current-batch mean/population variance over every non-channel axis. For $n$ contributors it normalizes using population variance but updates running variance using the unbiased estimate $v\,n/(n-1)$. With momentum $q\in[0,1]$,

$$\mu'_{run}=(1-q)\mu_{run}+q\mu,\qquad v'_{run}=(1-q)v_{run}+q\frac{n}{n-1}v.$$

Thus momentum weights the **new** statistic. For nonzero channel extent, a statically known contributor count must be at least two; symbolic domains retain their execution obligations. `BatchNormTrainingResult` exposes normalized output and updated running mean/variance; nothing mutates the arguments. The normalized output's VJP does not differentiate through old running statistics, while explicitly using the updated-statistic outputs introduces their own derivative paths. Private saved-statistic ports are not independent public cotangent roots.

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

The optional BOOL mask broadcasts **exactly to the score shape**. True means keep, false means exclude. A causal flag additionally excludes keys beyond the causal query position; it combines with rather than replaces the mask. Fully excluded rows produce zero probabilities/output and no input contribution, avoiding an undefined softmax of all masked logits. The `WithWeights` result exposes the same canonical $P$ used by output; it does not request a separately recomputed approximation. The output-only facade retains canonical probability ports privately for differentiation. This primitive does not itself apply probability dropout; explicit stochastic state belongs to the higher-level attention construction or a separate dropout operation.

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
The signatures below include the fluent `Tensor` facade and the equivalent public factory forms. In a fluent signature the receiver is the input (or query/table/base) operand; in a static form that operand is explicit. Family rules above, the operation description below, and each parameter table apply together. Construction errors concern metadata/configuration; runtime value-domain and backend requirements still apply.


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

| Parameter | Meaning |
| --- | --- |
| `input` | symbolic data operand; its dtype/shape must meet this operation family contract |
| `channelAxis` | channel dimension whose extent matches the rank-one affine parameters and running statistics |
| `scale` | floating multiplicative affine coefficient matching normalizedShape or channel extent |
| `bias` | floating additive coefficient with normalizedShape for layer norm, or rank-one channel extent for batch norm |
| `runningMean` | explicit rank-one per-channel mean; training returns a new expression rather than mutating it |
| `runningVariance` | explicit rank-one per-channel variance; training returns a new expression rather than mutating it |
| `epsilon` | finite positive FLOAT64/FLOAT32/BFLOAT16 scalar matching the promoted result dtype; FLOAT16/FP8 results require FLOAT32 metadata |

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

| Parameter | Meaning |
| --- | --- |
| `input` | symbolic data operand; its dtype/shape must meet this operation family contract |
| `channelAxis` | channel dimension whose extent matches the rank-one affine parameters and running statistics |
| `scale` | floating multiplicative affine coefficient matching normalizedShape or channel extent |
| `bias` | floating additive coefficient with normalizedShape for layer norm, or rank-one channel extent for batch norm |
| `runningMean` | explicit rank-one per-channel mean; training returns a new expression rather than mutating it |
| `runningVariance` | explicit rank-one per-channel variance; training returns a new expression rather than mutating it |
| `momentum` | finite weight on the new statistic in [0,1], using FLOAT64/FLOAT32/BFLOAT16 matching the promoted result dtype, or FLOAT32 for FLOAT16/FP8 results |
| `epsilon` | finite positive FLOAT64/FLOAT32/BFLOAT16 scalar matching the promoted result dtype; FLOAT16/FP8 results require FLOAT32 metadata |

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

| Parameter | Meaning |
| --- | --- |
| `input` | symbolic data operand; its dtype/shape must meet this operation family contract |
| `normalizedShape` | exact trailing dimensions to normalize; affine parameters have this shape |
| `epsilon` | finite positive FLOAT64/FLOAT32/BFLOAT16 scalar matching the promoted input/affine result dtype; FLOAT16/FP8 results require FLOAT32 metadata |
| `scale` | floating multiplicative affine coefficient matching normalizedShape or channel extent |
| `bias` | floating additive coefficient with normalizedShape for layer norm, or rank-one channel extent for batch norm |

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

| Parameter | Meaning |
| --- | --- |
| `input` | symbolic data operand; its dtype/shape must meet this operation family contract |
| `axis` | selected axis; negative indices count from the end of the input rank |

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

| Parameter | Meaning |
| --- | --- |
| `prediction` | floating predicted values with the same logical shape as regression targets |
| `target` | floating regression/dense class targets or integral sparse class IDs, as selected by the operation |
| `reduction` | NONE for unreduced loss, SUM for scalar total, MEAN for valid-domain average |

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

| Parameter | Meaning |
| --- | --- |
| `input` | symbolic data operand; its dtype/shape must meet this operation family contract |
| `normalizedShape` | exact trailing dimensions to normalize; affine parameters have this shape |
| `epsilon` | finite positive FLOAT64/FLOAT32/BFLOAT16 scalar matching the promoted input/affine result dtype; FLOAT16/FP8 results require FLOAT32 metadata |
| `scale` | floating multiplicative affine coefficient matching normalizedShape or channel extent |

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

| Parameter | Meaning |
| --- | --- |
| `query` | floating attention queries with trailing [queryLength,queryDepth] |
| `key` | attention keys with trailing [keyLength,queryDepth] and compatible batch dimensions |
| `value` | floating values with trailing [keyLength,valueDepth] |
| `parameters` | attention scale override and causal-mask policy; omission selects inverse-square-root depth scale and noncausal behavior |
| `mask` | BOOL keep-mask broadcast over the input or attention score domain |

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

| Parameter | Meaning |
| --- | --- |
| `query` | floating attention queries with trailing [queryLength,queryDepth] |
| `key` | attention keys with trailing [keyLength,queryDepth] and compatible batch dimensions |
| `value` | floating values with trailing [keyLength,valueDepth] |
| `parameters` | attention scale override and causal-mask policy; omission selects inverse-square-root depth scale and noncausal behavior |
| `mask` | BOOL keep-mask broadcast over the input or attention score domain |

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

| Parameter | Meaning |
| --- | --- |
| `input` | symbolic data operand; its dtype/shape must meet this operation family contract |
| `axis` | selected axis; negative indices count from the end of the input rank |

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/NormalizationOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/NormalizationOps.html)

## Related topics

- [Frontend index and all operation names](index.md)
- [Dtype, shapes, precision and casting](concepts.md)
- [Supporting public API members](support-api.md)
- [Backend constraints](../../backends/index.md)
