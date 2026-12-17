<!-- docusaurus
title: Feed-forward, encoder and decoder blocks
-->

# Feed-forward, encoder and decoder blocks

Choose `FeedForward` for a position-wise transform that preserves shape, `TransformerEncoder` for pre-normalized self attention plus a feed-forward block, or `TransformerDecoder` for causal self attention with optional cross attention to memory. These blocks do not provide autoregressive generation or a hidden KV cache.

Import `Attention`, `FeedForward`, `TransformerEncoder`, `TransformerDecoder`, `TransformerNormalization` and `Positions` from `io.github.pho001.synaptik.nn.layers.transformer`. To migrate a Java client, update imports of these types and recompile. Factory calls and builder chains keep the same spelling. Import `InitializationOptions` from `io.github.pho001.synaptik.nn.initialization` for custom seeds and initializer recipes.

## Position-wise FeedForward

`FeedForward.create(name,input,options)` accepts rank at least two with positive static final width $C$, preserving every input dimension. Let $F$ be `hiddenSize`, $V(x)=xW_v^T+b_v$ and $O(h)=hW_o^T+b_o$. The two supported `Activation` values mean

$$
\mathrm{GELU}:\quad y=O(\operatorname{Drop}(\operatorname{gelu}(V(x)))),
\qquad
\mathrm{SWIGLU}:\quad y=O(\operatorname{Drop}(V(x)\odot\operatorname{silu}(G(x)))).
$$

$G$ is an independently declared gate affine, $\odot$ elementwise multiplication, and `Drop` hidden-activation inverted dropout. Parameters are `name/value/weight[F,C]`, optional `name/gate/weight[F,C]`, `name/output/weight[C,F]` and their enabled biases. Nonzero dropout adds **`nameHiddenRng`** (without a slash before `HiddenRng`), preserved for checkpoint compatibility.

The feed-forward block delegates the gate calculation to `TransformerOps.swiGlu(gate, value, 1)`, shared with ONNX import. Unit alpha uses native SiLU, which does not round the sigmoid to the activation dtype before multiplying it by the gate. The affine projections and dropout remain part of the block.

`Options(hiddenSize,activation,bias,dropout,precision,initialization)` validates positive width and finite `[0,1)` dropout. `defaults(F,policy,seed)` selects GELU, bias true, dropout zero. Immutable `activation`, `bias`, `dropout`, `initialization` methods return updated options. Replace earlier `Layers.feedForward` calls with `FeedForward.create` using the same arguments. Builder `feedForward(F,Activation)` or `feedForward(F,configure)` creates the same block with global policy and initialization defaults. The output width is $C$.

<ApiExample file="NeuralExamples.java" region="feedForwardBlock" />

## Encoder composition

`TransformerEncoder.create(name,input,options)` requires `[B,T,C]`, static positive $C$ divisible by heads. With $N_1,N_2$ the selected feature normalization, $A$ self attention and $F$ the above MLP, its residual order is

$$
r=\operatorname{mask}(x+\operatorname{Drop}(A(N_1(x)))),\qquad
y=\operatorname{mask}(r+\operatorname{Drop}(F(N_2(r)))).
$$

Input is also masked before the first normalization. `mask` selects valid rows or exact zero; it is not multiplication that could preserve NaNs. A block does **not** append a final normalization after the second residual.

```mermaid
flowchart TD
  X[Masked input] --> N1[attentionNorm]
  N1 --> A[Self attention]
  A --> D1[Residual dropout]
  X --> R1[Add and mask]
  D1 --> R1
  R1 --> N2[feedForwardNorm]
  N2 --> F[FeedForward with hidden dropout]
  F --> D2[Residual dropout]
  R1 --> R2[Add and mask]
  D2 --> R2
```

Encoder state scopes are `/attentionNorm`, `/attention`, `/feedForwardNorm`, `/feedForward`; residual RNG names are `/attentionResidualRng` and `/feedForwardResidualRng` when nonzero. Attention itself owns `/dropout/rng` under its scope when attention dropout is nonzero. The MLP owns its hidden RNG independently. Each normalization has scale and, only for LayerNorm, bias.

## Decoder composition and memory

`TransformerDecoder.create(name,input,options)` performs causal self attention then the MLP. `create(name,input,memory,options)` inserts an independent cross-attention residual between them. Memory is `[B,K,Cm]`, with the same proven batch dimension but independently sized time/feature dimensions. Decoder input/output is `[B,Q,C]`.

```mermaid
flowchart TD
  X[Masked decoder input] --> N1[selfAttentionNorm]
  N1 --> S[Causal selfAttention]
  S --> D1[Residual dropout]
  X --> R1[Add and mask]
  D1 --> R1
  R1 --> N2[crossAttentionNorm, when memory supplied]
  N2 --> C[Noncausal crossAttention query]
  M[Masked encoder memory as key and value] --> C
  C --> D2[Residual dropout]
  R1 --> R2[Add and mask]
  D2 --> R2
  R2 --> N3[feedForwardNorm]
  N3 --> FF[FeedForward + residual dropout]
  R2 --> Y[Add and mask]
  FF --> Y
```

Without memory, the entire middle branch is absent. Self attention is **always causal**; there is no decoder `causal(false)` option. Cross attention is noncausal and does not apply RoPE, even when decoder self attention does. Empty/fully masked memory zeros only the cross branch, not a valid decoder residual.

| Decoder with `paddingMask` | Input order |
| --- | --- |
| No memory | `(x,queryValid)` |
| With memory | `(x,memory,queryValid,memoryValid)` |

Masks are BOOL `[B,Q]` and `[B,K]`, true for valid rows. State scopes are `/selfAttentionNorm`, `/selfAttention`, optional `/crossAttentionNorm`, `/crossAttention`, then `/feedForwardNorm`, `/feedForward`. Residual RNG names are `/selfAttentionResidualRng`, optional `/crossAttentionResidualRng`, and `/feedForwardResidualRng`.

In an authored artifact, decoder `memory`, `queryValid`, and `memoryValid` are separate named ports. Reconnect one with `ModelRevision.withOperand` to a value of the same logical descriptor in the same graph region. The edit retains the saved projections, normalizers and RNG cursors. Explicit fresh initialization instead uses the supported saved recipes for each slot.

<ApiExample file="NeuralExamples.java" region="transformerBlocks" />

## Every block option

Encoder `Options` components are `heads,feedForwardSize,normalization,feedForward,dropout,attentionDropout,causal,paddingMask,rotary,rotaryBase,epsilon,precision,initialization`. Decoder options omit `causal`. Record canonical constructors expose all fields; methods with the field names return immutable copies for the configurable nongeometry fields.

| Option | Meaning / defaults |
|---|---|
| `heads` | Positive attention-head count; divides feature width |
| `feedForwardSize` | Positive hidden width $F$, not output width |
| `normalization` | `TransformerNormalization.LAYER_NORM` (default) or `RMS_NORM`; pre-norm feature domain `[C]` |
| `feedForward` | `FeedForward.Activation.GELU` (default) or `SWIGLU` |
| `dropout` | Finite `[0,1)` probability shared as a configuration value by MLP hidden and each residual dropout; independent streams; default zero |
| `attentionDropout` | Separate finite `[0,1)` attention-probability dropout; default zero |
| `causal` (encoder only) | Optional lower-triangular self-attention constraint; default false |
| `paddingMask` | Adds explicit validity boundaries; default false |
| `rotary` | Projected self-attention Q/K rotation; default false, even per-head width required |
| `rotaryBase` | Positive finite frequency base, default 10000 |
| `epsilon` | Positive finite normalization stabilizer, default `1e-5` |
| `precision` | Explicit canonical-state and forward compute policy |
| `initialization` | Cold seed and weight/bias recipe configuration |

`defaults(heads,F,policy,seed)` establishes these defaults. Replace `Layers.transformerEncoder` with `TransformerEncoder.create` and both `Layers.transformerDecoder` overloads with `TransformerDecoder.create`. Keep the original arguments, including the memory descriptor for cross attention, and recompile. Builder `transformerEncoder(heads,F[,configure,masks...])`, `transformerDecoder(heads,F[,configure,masks...])` and the decoder overload with a named `memory` bind matching auxiliary inputs. They must retain the enclosing precision policy.

## Gradients, modes and implementation

There is no separate block VJP: reverse mode traverses normalization, affine, activation, dropout, selection, residual add and attention expressions. Residuals add a direct cotangent path to the nonlinear branch path. Selection before normalization/projection prevents invalid padded NaNs contaminating parameter gradients. Training publishes every active RNG update; inference disables dropout and returns no updates while preserving the same output descriptor. No block stores activations or advances state when building expressions.

Model inspection shows the named submodels created by these factories. See the [transformer package reference](/api/java/io/github/pho001/synaptik/nn/layers/transformer/package-summary.html).

## Independent regularization configuration

This example deliberately selects different hidden/residual and attention-probability
drop rates, rather than using one ambiguous “dropout” setting for both:

<ApiExample file="NeuralExamples.java" region="encoderOptions" />

The no-memory decoder overload omits the entire cross-attention branch and its state:

<ApiExample file="NeuralExamples.java" region="decoderWithoutMemory" />

## Related topics

[Positions](positions.md), [initialization](../../guides/initialization.md), [precision](../../guides/precision.md), [adding a layer](../../development/adding-layer.md), [Java API](../api/index.md).
