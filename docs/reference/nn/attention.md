<!-- docusaurus
title: Multi-head attention
-->

# Multi-head attention

Prerequisites: [affine layers](layers.md), [normalization and RNG](normalization-embedding.md), [precision](../../guides/precision.md). `Attention.self` and `Attention.cross` compose public tensor operations and return a `Model` with explicit projection/RNG state.

## Shapes and equation

Self attention takes `x[B,T,C]`. Cross attention takes `q[B,Q,Cq]`, `k[B,K,Ck]`, `v[B,K,Cv]`. Batch dimensions must be equal/proven; key/value time dimensions must match. All inputs are floating rank three with positive static feature widths. The output width is the **query width** $C=C_q$, divisible by head count $H$. Projection weights are `query/weight[C,Cq]`, `key/weight[C,Ck]`, `value/weight[C,Cv]`, and `output/weight[C,C]`, under the requested name, with optional corresponding biases `[C]`.

After projection and reshape, queries/keys/values have `[B,H,Q,D]`, `[B,H,K,D]`, `[B,H,K,D]`, where $D=C/H$. For batch/head indices omitted:

$$
S_{ij}=\frac{q_i\cdot k_j}{\sqrt D},\qquad
P_{ij}=\frac{\exp(S_{ij}-m_i)}{\sum_{j\in A_i}\exp(S_{ij}-m_i)},\qquad
Z_i=\sum_j P_{ij}v_j.
$$

$A_i$ is the set of allowed keys for query $i$ and $m_i$ its allowed-score maximum. Disallowed probabilities are zero; completely masked rows have zero attention output. Heads are merged to `[B,Q,C]` and passed through the output affine projection. The public layer additionally zeros fully inactive queries **after** that projection so its bias cannot create nonzero masked rows.

```mermaid
flowchart TB
  X[Query input] --> Q[Query affine + split heads]
  KX[Key input] --> K[Key affine + split heads]
  VX[Value input] --> V[Value affine + split heads]
  Q --> RQ[Optional RoPE]
  K --> RK[Optional RoPE]
  RQ --> S[Scaled dot products]
  RK --> S
  Mask[Allowed mask and causal constraint] --> S
  S --> P[Stable masked softmax]
  P --> Drop[Training probability dropout]
  Drop --> Z[Weighted values]
  V --> Z
  Z --> Merge[Merge heads + output affine]
  Merge --> Out[Mask inactive query rows]
```

## Options, defaults and exact boundaries

`Attention.Options(heads,bias,causal,dropout,mask,rotary,rotaryBase,returnWeights,precision,initialization)` is immutable. `defaults(heads,precision,seed)` sets bias true, causal false, dropout zero, mask NONE, rotary false, base 10000, returnWeights false, and default initializers. Copy-style methods `bias`, `causal`, `dropout`, `mask`, `rotary`, `rotaryBase`, `returnWeights`, `initialization` replace only that field. There is no hidden training flag in options.

- `heads`: positive head count; divisibility is checked against query width.
- `bias`: enables every affine projection bias, not an attention-score additive mask.
- `causal`: allows key index $j\le i$ and intersects any user mask. Indices are ordinary zero-based query/key positions; a different decoding offset is not inferred.
- `dropout`: finite `[0,1)` probability on **attention probabilities**, training only. State path is `name/dropout/rng` when nonzero.
- `mask`: NONE adds no boundary input. PADDING adds BOOL `[B,T]` for self attention, or query-valid `[B,Q]` then key-valid `[B,K]` for cross attention. ATTENTION adds exact BOOL `[B,H,Q,K]`. **True means allowed/valid**, not blocked. PADDING intersects query validity and key validity.
- `rotary`: rotates projected queries and keys, never values. Each head depth must be even. Positions are automatically zero-based per query/key sequence, not caller-provided offsets.
- `rotaryBase`: finite positive frequency base (validated even when rotary is disabled).
- `returnWeights`: returns a tuple `(output,weights)`; weights have `[B,H,Q,K]`. In training with probability dropout enabled these are the **dropped/rescaled** weights used for weighted values, not the original normalized probabilities.
- `precision`: parameter/compute policy; `initialization`: root seed and weight/bias recipes. Projection streams are independent declarations with deterministic seed offsets.

<ApiExample file="NeuralExamples.java" region="attentionBlock" />

`Layers.multiHeadSelfAttention` / `multiHeadCrossAttention` are aliases of these factories. Builder `selfAttention(heads)` uses defaults; its configure/mask-name overload declares matching named side inputs. `crossAttention(heads,keyName,valueName[,configure,masks...])` obtains keys and values from named boundaries; current activation is the query. Configuration cannot change policy or request implicit tuple weights in a single stream.

## Training, masking and gradients

Inference without returned weights uses the tensor attention output route. Requesting weights or enabling training dropout uses the weight-returning route. Dropped weights multiply values through a selected active-edge computation to avoid `0 * NaN` on inactive edges; low-precision weighted reductions use an F32 graph work type (F64 stays F64) and cast the attended result back. Primitive backend accumulation is still backend-owned.

Masks sanitize inactive query/key/value rows **before every affine projection**. This matters for parameter VJPs: multiplying a final zero mask by a NaN input would otherwise contaminate the weight gradient. Boolean masks and integer positions are nondifferentiable; floating Q/K/V and all projection parameters follow ordinary matmul, softmax, selection, transform and neural VJP paths. Gradients from repeated/shared projections accumulate by leaf identity. Source: [`Attention.java`](../../../nn/src/main/java/io/github/pho001/synaptik/nn/layers/Attention.java), tensor `NeuralVjpRules` and `LinearVjpRules`.

## Cross-attention with distinct feature widths

<ApiExample file="NeuralExamples.java" region="attentionCross" />

## Related topics

[Transformers](transformers.md), [positions](positions.md), [models](models.md), [Java API](../api/index.md), [adding a layer](../../development/adding-layer.md).
