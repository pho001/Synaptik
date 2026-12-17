<!-- docusaurus
title: Normalization, dropout and embeddings
-->

# Normalization, dropout and embeddings

Choose `layerNorm` or `rmsNorm` for an exact trailing feature domain; use `groupNorm` or `instanceNorm` for per-example statistics on channel-first activations. None of these layers keeps running statistics. `batchNorm` uses batch statistics in training and running buffers in inference. See [model state](models.md) and [precision](../../guides/precision.md).

## Standalone normalization models

Replace a call such as `Layers.batchNorm(name, input, axis, momentum, epsilon, policy)` with `Model.builder().input(input).precision(policy).named(name).batchNorm(axis, momentum, epsilon).build()`. Use the same pattern for `layerNorm`, `rmsNorm`, `groupNorm` and `instanceNorm`, passing the original geometry and epsilon to the step. Keeping the name preserves the parameter and buffer paths.

For an overload that took `Layers.Options init`, apply `.seed(init.seed()).biases(init.biases())` to the builder. All five normalizations initialize scale to one. RMSNorm has only that scale parameter.

## LayerNorm and RMSNorm

Builder `layerNorm(long...)`, `layerNorm(Shape)` and `layerNorm(Shape,epsilon)` normalize an exact trailing domain. The first two use $\epsilon=10^{-5}$. `rmsNorm` has the same overloads. The normalized shape must have positive rank and positive static extents and match the tensor's trailing dimensions; it is not an arbitrary axis list.

For a flattened trailing group of $m$ elements $x_i$, let $\mu=m^{-1}\sum_i x_i$ and $v=m^{-1}\sum_i(x_i-\mu)^2$. Then

$$
\operatorname{LN}(x)_i=\gamma_i\frac{x_i-\mu}{\sqrt{v+\epsilon}}+\beta_i,
\qquad \operatorname{RMS}(x)_i=\gamma_i\frac{x_i}{\sqrt{m^{-1}\sum_j x_j^2+\epsilon}}.
$$

$\gamma$ is trainable scale, $\beta$ trainable bias and $\epsilon>0$ a finite denominator stabilizer. Both preserve shape. LayerNorm declares `/scale` initialized to one and `/bias` using the bias initializer (zero by default). RMSNorm declares only `/scale`, initialized to one. Neither has running statistics, so training and inference have identical mathematical behavior. Custom global weight initialization does not replace the canonical unit scales.

Reverse mode differentiates through the trailing mean and variance for LayerNorm and through the trailing mean square for RMSNorm.

## GroupNorm and InstanceNorm

| Layer | Statistics computed separately for | Reduced values |
|---|---|---|
| `groupNorm(groups[, epsilon])` | Each example and channel group | All input channels in that group and all spatial positions |
| `instanceNorm([epsilon])` | Each example and channel | All spatial positions in that channel |

Both use the channel-first layout `[N,C,...]` and preserve the shape. `C` must be positive and static so that the layer can declare its state; batch and spatial extents may be symbolic. GroupNorm requires a positive group count that divides `C`. InstanceNorm requires at least one spatial axis.

Both layers declare trainable `/scale` and `/bias` of shape `[C]`, even when GroupNorm uses fewer groups. Scale starts at one, and bias starts at zero unless configured through the existing bias initializer. Training and inference use the same per-example statistics and emit no state updates. Gradients propagate through the statistics and the per-channel affine transform via the underlying tensor operations.

The builder defaults to `epsilon=1e-5`. Epsilon must remain positive and finite when converted to F32. Mixed policies promote low-precision activations to F32 for these layers. With pure F16 or BF16, statistics are computed in F32 and the result retains the low dtype.

Native GroupNorm computes variance from squared deviations about the group mean. This avoids subtracting two large, nearly equal moments when the values have a large common offset. ONNX `GroupNormalization` imports keep their original raw-moment calculation.

<ApiExample file="NeuralExamples.java" region="channelNormalization" />

## BatchNorm: two distinct forward graphs

`batchNorm(channelAxis)` uses momentum `.1` and epsilon `1e-5`; the full overload accepts both explicitly. Negative axes are normalized against rank. Rank must be at least two, channel count static and positive, momentum finite in `[0,1]`, epsilon finite and positive. Statistics reduce all axes except the channel axis.

For channel $c$, a training batch has $m$ observations, mean $\mu_c$ and biased variance $v_c$. The normalized output uses $v_c$; the running variance update uses the unbiased estimate $s_c^2=m v_c/(m-1)$:

$$
y=\gamma\frac{x-\mu}{\sqrt{v+\epsilon}}+\beta,
\quad r_\mu'=(1-a)r_\mu+a\mu,
\quad r_v'=(1-a)r_v+a s^2.
$$

$a$ is **the weight of the new batch**, not retention of the old value. Training requires enough reduced observations for the sample-variance estimate. Inference instead reads $r_\mu,r_v$ and emits no update. Canonical entries are `/scale` (one), `/bias` (configured bias initializer), `/runningMean` (zero) and `/runningVariance` (one). The last two are BUFFER roles, not trainable weights. Their descriptors use the policy parameter dtype; training results are cast back before publication.

```mermaid
flowchart TD
  X[Input] --> Mode{ForwardMode}
  Mode -->|TRAINING| S[Batch mean and variance]
  S --> Y[Affine normalized output]
  S --> U[Named runningMean / runningVariance updates]
  R[Explicit running buffers] --> U
  Mode -->|INFERENCE| I[Normalize using running buffers]
  R --> I
  I --> O[Output; empty updates]
```

<ApiExample file="NeuralExamples.java" region="normalizationModes" />

In saved authored models, `ModelRevision.withNormalizationEpsilon(useId, epsilon)` changes the stabilizer.
`withBatchNormMomentum(useId, momentum)` changes the weight of the new batch in the running statistics update.
Both edits preserve the layer identity and retain its compatible affine parameters and buffers.

## Dropout and checkpointable randomness

`dropout(probability)` requires finite $0\le p<1$. The `/rng` entry is INT64 `[2]`: key and counter.

- **Training:** applies $y=x\,z/(1-p)$ with Bernoulli keep probability $1-p$, and returns the next RNG expression.
- **Inference:** returns the input unchanged without consuming RNG.

Even `dropout(0)` in the builder declares a stream. Composite attention/MLP blocks declare one only when their dropout probability is nonzero. `ModelRevision.withDropoutProbability(useId, probability)` edits the saved training computation without resetting its RNG key or cursor.

To replace `Layers.dropout(name, input, p, policy, seed)`, use
`Model.builder().input(input).precision(policy).seed(seed).named(name).dropout(p).build()`.
Keep the name and seed to preserve the stream.

The dropout VJP follows the exact sampled mask from the primal graph. RNG keys/counters are discrete and not differentiation targets. Capturing a forward twice does not itself draw host samples or advance stored counters: feed/commit the update through execution or training.

## Random and pretrained embeddings

Builder `embedding(vocabularySize,embeddingSize)` declares `/weight` `[V,E]`, with fan-in `E` and fan-out `V`. IDs must be INT32/INT64. If the IDs have shape `S`, output has `S + [E]`; lookup is checked by the tensor operation, not clipped or wrapped. `embedding(Tensor weight)` borrows a static rank-two floating input leaf and requires detached initial values.

To migrate a random `Layers.embedding(name, input, V, E, policy, seed)`, give a one-step builder the same input, policy, seed and name. For the overload taking `Layers.Options init`, apply `.seed(init.seed()).weights(init.weights())`. The table is the only parameter.

<ApiExample file="NeuralExamples.java" region="callModelBuilderEmbedding0" />

For table $W\in\mathbb{R}^{V\times E}$ and integer ID $k$, $y_j=W_{k,j}$. $V$ is the vocabulary row count and $E$ embedding width. Repeated IDs accumulate gradients into the same table row; IDs themselves have no gradient.

<ApiExample file="NeuralExamples.java" region="embeddingTable" />

`EmbeddingWeights.copyOf(V,E,float[])` copies row-major F32 host values and validates the exact element count. Rows must already match tokenizer IDs, including special tokens: the NN layer performs no token remapping. `vocabularySize()` and `embeddingSize()` expose geometry; `copyValues()` returns a fresh copy. This explicitly loaded host container is not hidden storage on a symbolic tensor.

`EmbeddingBuilder.pretrained(name, ids, weights)` takes the loaded table at construction, replacing `Layers.embedding(name, ids).pretrained(weights)`. `precision(policy)` selects the canonical table type (default F32). `trainable(false)` excludes the table from default optimization without changing its PARAMETER role or checkpoint presence. Every `build()` declares a fresh table identity. Conversion to the chosen logical dtype occurs when initial state is requested. The builder does not read files, select a tokenizer, add rows, normalize vectors or upload device data.

## Trailing-domain example

<ApiExample file="NeuralExamples.java" region="normalizationFamilies" />

## Related topics

[Model contracts](models.md), [attention masks](attention.md), [initialization](../../guides/initialization.md), [adding a layer](../../development/adding-layer.md), [Java API](../api/index.md). Implementation: `ModelBuilder.normalization/batchNorm/dropout/embedding`, `EmbeddingBuilder` and `EmbeddingWeights` in `nn/src/main/java`.
