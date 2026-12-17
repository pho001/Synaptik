<!-- docusaurus
title: Multi-head attention
-->

# Multi-head attention

Use `Attention.self` when one `[batch,time,features]` activation supplies query, key and value. Use `Attention.cross` when keys and values come from separate inputs; their feature widths may differ from the query width. Both return a symbolic `Model` with explicit projection state and, for nonzero dropout, RNG state.

A saved authored model exposes the actual data and mask ports. `ModelRevision.withOperand` reconnects an exact port in the same graph region without replacing any projections or advancing its RNG. An attention result with weights publishes the activation first and `weights` second.

## Shapes and equation

| Factory | Public data inputs | Attended output |
| --- | --- | --- |
| `Attention.self` | `x[B,T,C]` | `[B,T,C]` |
| `Attention.cross` | `q[B,Q,Cq]`, `k[B,K,Ck]`, `v[B,K,Cv]` | `[B,Q,Cq]` |

Use rank-three floating inputs with positive static feature widths. Batch dimensions must be provably equal, and key/value time dimensions must match. The projected width is the **query width** $C=C_q$, divisible by the head count $H$. Under the requested name, weights are `query/weight[C,Cq]`, `key/weight[C,Ck]`, `value/weight[C,Cv]`, and `output/weight[C,C]`, each with an optional bias `[C]`.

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
- `mask`: see the exact input layouts below.
- `rotary`: rotates projected queries and keys, never values. Each head depth must be even. Positions are automatically zero-based per query/key sequence, not caller-provided offsets.
- `rotaryBase`: finite positive frequency base (validated even when rotary is disabled).
- `returnWeights`: returns a tuple `(output,weights)`; weights have `[B,H,Q,K]`. In training with probability dropout enabled these are the **dropped/rescaled** weights used for weighted values, not the original normalized probabilities.
- `precision`: parameter/compute policy; `initialization`: root seed and weight/bias recipes. Projection streams are independent declarations with deterministic seed offsets.

| `mask` | Added BOOL inputs, in order |
| --- | --- |
| `NONE` | None |
| `PADDING` (self) | Validity `[B,T]` |
| `PADDING` (cross) | Query validity `[B,Q]`, then key validity `[B,K]` |
| `ATTENTION` | Exact allowed-edge shape `[B,H,Q,K]` |

**True means allowed/valid**, not blocked. Padding permits an edge only when both the query and the key are valid.
<ApiExample file="NeuralExamples.java" region="attentionBlock" />

Replace calls to `Layers.multiHeadSelfAttention` and `Layers.multiHeadCrossAttention` with `Attention.self` and `Attention.cross`, respectively. Keep the factory arguments and recompile the client.

Builder `selfAttention(heads)` uses defaults. Its configure/mask-name overload binds matching auxiliary inputs. `crossAttention(heads,keyName,valueName[,configure,masks...])` uses the activation as query and the named inputs as keys and values. The callback must keep the enclosing policy. To request weights, use the factory and keep both ports with `forward(List<Tensor>)`, or import the child using [`then` with an explicit output index](models.md#composition-overloads).

## Training, masking and gradients

**Select an execution graph with mode and outputs.** Inference without returned weights uses the tensor attention output route. Requesting weights or enabling training dropout uses the weight-returning route. The layer samples dropout and owns its RNG state, then calls `AttentionOps.weightedValuesSkippingZeros` with the dropped weights. The tensor operation excludes zero-weight edges before multiplication to avoid `0 * NaN`. It computes in F32 (F64 for F64 weights); the layer casts the result back to its attention dtype. Primitive accumulation remains backend-owned.

**Mask before projection as well as after it.** Inactive query/key/value rows are sanitized before their affine projections; masking only the final result would let inactive NaNs contaminate weight gradients. Boolean masks and integer positions are nondifferentiable. Floating Q/K/V and projection parameters follow ordinary matmul, softmax, selection, transform and neural VJPs. Shared projections accumulate gradients by leaf identity. See [`Attention.java`](../../../nn/src/main/java/io/github/pho001/synaptik/nn/layers/transformer/Attention.java), tensor `NeuralVjpRules` and `LinearVjpRules`.

## Cross-attention with distinct feature widths

<ApiExample file="NeuralExamples.java" region="attentionCross" />

## Related topics

[Transformers](transformers.md), [positions](positions.md), [models](models.md), [Java API](../api/index.md), [adding a layer](../../development/adding-layer.md).
