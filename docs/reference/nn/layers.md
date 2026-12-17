<!-- docusaurus
title: Affine, activation and spatial layers
-->

# Affine, activation and spatial layers

Use `linear` on the last feature axis and `conv1d/2d/3d` or window pooling on channel-first spatial tensors. These layers build expressions, not eager storage. See [model state](models.md) and [broadcasting](../../appendix/glossary.md#broadcasting).

## Linear orientation and derivatives

`Linear(name,inFeatures,outFeatures,bias,policy)` declares `name/weight` with shape **[out,in]**, and optionally `name/bias` with shape `[out]`. It has no initializer. `weight()`, `bias()`, `schema()`, `stateInputs()` and `parameters()` expose declarations, not values. `policy()` exposes the explicit policy. Feed those leaves explicitly, or use `ModelBuilder.linear(outFeatures)` to declare the parameters with initialization recipes.

For input $X\in\mathbb{R}^{N\times I}$, weight $W\in\mathbb{R}^{O\times I}$ and bias $b\in\mathbb{R}^{O}$:

$$
Y=XW^T+b,\qquad Y_{no}=\sum_{i=0}^{I-1}X_{ni}W_{oi}+b_o.
$$

Here $N$ denotes the product of leading batch dimensions, $I$ input width and $O$ output width; the bias broadcasts across every leading dimension. The API accepts rank-one or higher feature-last input `[...,I]` and produces `[...,O]`. A symbolic leading dimension is allowed when the underlying tensor operations can prove compatibility; the builder requires a positive static final width to declare automatic weights.

For upstream cotangent $G=\partial L/\partial Y$, reverse mode follows the actual transpose/matmul/add graph:

$$
\bar X=GW,\quad \bar W=G^TX,\quad \bar b=\sum_nG_{n,:}.
$$

Bars denote derivatives of scalar loss $L$; reductions include all leading batch axes. Broadcast gradients are reduced back to their original shapes. This is implemented through tensor `LinearVjpRules`, transform rules and binary broadcast rules, not a second NN autodiff engine.

```mermaid
flowchart LR
  W["weight O × I"] --> T[Transpose]
  X["input ... × I"] --> M[Matmul]
  T --> M
  M --> A[Broadcast add]
  B["bias O, optional"] --> A
  A --> Y["output ... × O"]
```

<ApiExample file="NeuralExamples.java" region="linearDeclaration" />

Builder `linear(outFeatures)` includes bias; `linear(outFeatures,bias)` can omit it. `linear(Tensor weight)` and `linear(weight,bias)` borrow static floating input leaves and require explicit initial bytes; the bias must match weight output extent/type. Reusing the same leaf shares its first canonical name.

To migrate `Layers.linear(name, input, out, policy, seed)`, give a one-step builder the same input, policy, seed and name, then call `.linear(out).build()`. The former overload with `Layers.Options init` maps to `.seed(init.seed()).weights(init.weights()).biases(init.biases())` and `.linear(out, bias)`. Reuse the resulting model instance wherever projections should share parameters.

<ApiExample file="NeuralExamples.java" region="callModelBuilderLinear0" />

Raw `Linear.forward` accepts policy parameter or compute dtype outside autocast, and eligible F32/F16/BF16 inputs within a raw autocast scope. It casts input, weight and bias to the effective compute type. F64 is not implicitly narrowed. A `Model` additionally owns a lexical precision scope, described in [precision](../../guides/precision.md).

## Stateless activations and flattening

Builder `relu()`, `tanh()`, `sigmoid()`, `gelu()`, `geluTanhApproximation()` and `silu()` append stateless transforms. `gelu()` uses the exact erf-based formula; `geluTanhApproximation()` selects the tanh approximation. Builder `then(transform)` accepts symbolic compositions that do not capture undeclared leaves.

`flatten()` preserves **axis zero**, multiplying every later static extent. `[B,C,H,W] -> [B,C*H*W]`, but `[T,B,H] -> [T,B*H]`, not `[B,T*H]`. Rank must be at least two. `lastTimeStep()` is specifically `[T,B,H] -> [B,H]` by selecting dense index `T-1`, regardless of valid lengths.

## Convolutions

`ModelRevision.withConvolutionStride(useId, strides...)` edits the spatial stride of a saved authored convolution or transposed convolution, in the declared spatial axis order. The layer keeps its UUID, group configuration, weights and optional bias. Output descriptors follow the revised geometry.

`conv1d`, `conv2d`, `conv3d` use NCW, NCHW and NCDHW layouts respectively. Automatic kernels have `[Cout,Cin/groups,K...]`, optional bias `[Cout]`; names end `/weight` and `/bias`. Output and input channels must divide by `groups`. Convolution is the tensor operation's cross-correlation, not an implicit spatial kernel reversal. For one output location $p$:

$$
Y_{n,o,p}=b_o+\sum_{c,k}X_{n,c,s p-\ell+d k}\,W_{o,c,k}.
$$

The sum runs over channels within the output's group and kernel positions $k$. $s$ is stride, $\ell$ low padding and $d$ dilation; out-of-range input positions contribute zero. Per-axis output size (ordinary floor mode) is

$$
L_{out}=\left\lfloor\frac{L_{in}+2p-d(K-1)-1}{s}\right\rfloor+1,
$$

where the public spatial attributes use symmetric padding $p$ per axis. Attributes select stride, padding, dilation and groups; their validation and exact shape rules belong to the [frontend reference](../frontend/index.md). The no-attributes overload uses unit stride/dilation/groups and no padding; bias defaults to enabled. The fullest overload accepts the appropriate `Conv*dAttrs` and a bias switch.

To migrate `Layers.conv2d(name, input, channels, height, width, attrs, bias, policy, seed)`, configure the input, precision, seed and name on a one-step builder.

<ApiExample file="NeuralExamples.java" region="callModelBuilderConv2d2" />

Use the same pattern for `conv1d`, `conv3d` and `convTranspose`. When migrating a `Layers.Options init`, apply `.seed(init.seed()).weights(init.weights()).biases(init.biases())` to the builder. Keep the original layer name, including any prefix, to reproduce its parameter paths and initial values.

Convolution fans are `fanIn=(Cin/groups)*kernelVolume`, `fanOut=(Cout/groups)*kernelVolume`. Reverse mode delegates to spatial convolution VJPs, including grouped input/kernel gradients and bias reduction. No compiler-specific implementation is selected in NN.

## Transposed convolution

`ModelBuilder.convTranspose(outChannels, geometry)` accepts one `TransposedConvolution.Axis` per spatial dimension in `[N,Cin,...]`. Each axis must declare a positive kernel size for automatic initialization. Stride, dilation, asymmetric padding, output adjustment and target size use the existing tensor geometry; no separate NN attributes are needed.

The layer declares weights `[Cin,Cout/groups,kernel...]`, not the `[Cout,Cin/groups,kernel...]` of forward convolution. Both channel counts must divide by `groups`, and `Cin` must be static. Bias is only declared when enabled in the descriptor and has shape `[Cout]`. The fans use the same logical input and output channel counts per group as forward convolution, regardless of the weight layout.

For explicit padding and no target size, each spatial axis has $L_{out}=(L_{in}-1)s-p_{\text{before}}-p_{\text{after}}+d(K-1)+1+a$, where $a$ is output padding. Forwards and gradients use the tensor operation.

<ApiExample file="NeuralExamples.java" region="transposedConvolution" />

## Pooling

`maxPool1d/2d/3d` and `averagePool1d/2d/3d` are parameter-free channel-first transforms. Kernel-only builder overloads use stride equal to kernel extent, zero padding, unit dilation and floor mode. Attribute overloads preserve the tensor operation's explicit spatial configuration. Average pooling divides by the **full kernel element count**, including padded positions (which contribute zero), not the number of in-bounds samples. Maximum-pool gradients select the **lowest logical input index among equal finite maxima**, including signed-zero ties; NaN winner order is unspecified.

<ApiExample file="NeuralExamples.java" region="spatialLayers" />

To migrate `Layers.maxPool1d(name, input, window, policy)`, use `Model.builder().input(input).precision(policy).named(name).maxPool1d(window).build()`. Apply the same pattern to all six window pooling methods. For a `FLOAT32` input and the `FLOAT64` policy, the model accepts `FLOAT32`, converts it to `FLOAT64` before pooling, and returns `FLOAT64`.

To migrate the corresponding `Pooling` factory, use `inputExact(input)`. The same `FLOAT32` data then produces a `FLOAT32` result under the `FLOAT64` policy. See the [exact-input window pooling examples](reduction-selection.md#window-pooling).

<ApiExample file="NeuralExamples.java" region="callModelBuilderMaxPool1d1" />

## Implementation references

[`Linear.java`](../../../nn/src/main/java/io/github/pho001/synaptik/nn/layers/Linear.java), [`ModelBuilder.java`](../../../nn/src/main/java/io/github/pho001/synaptik/nn/model/ModelBuilder.java), and tensor `LinearVjpRules`, `ConvolutionVjp`, `PoolingVjp`. NN forwards call public tensor operations; lowering/backend support remains a separate concern.

## Custom stateless activation

To replace `Layers.activation(name, input, transform, policy)`, use
`Model.builder().input(input).precision(policy).named(name).then(transform).build()`.
The example adds one rather than selecting GELU or SwiGLU:

<ApiExample file="NeuralExamples.java" region="callLayersActivation0" />

## Related topics

[Normalization and embedding](normalization-embedding.md), [transformer blocks](transformers.md), [initialization](../../guides/initialization.md), [adding a layer](../../development/adding-layer.md), [Java API](../api/index.md).
