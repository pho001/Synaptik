<!-- docusaurus
title: Activations, transforms and constants
-->

# Activations, transforms and constants

Use `ModelBuilder` for activations, shape changes, dtype conversions, constant fills and coordinate grids. All preserve an explicit [model input boundary](models.md), even when the result ignores the input values.

Terminology: [activation](../../appendix/glossary.md#activation), [ELU](../../appendix/glossary.md#elu), [LeakyReLU](../../appendix/glossary.md#leaky-relu), [SiLU](../../appendix/glossary.md#silu), [softplus](../../appendix/glossary.md#softplus), [constant](../../appendix/glossary.md#constant). For direct fluent spellings and per-overload examples, use the [builder catalogue](fluent-families.md).

For a standalone layer, `inputExact(input)` declares its input descriptor, `precision(policy)` selects its autocast scope and `named(name)` sets its inspection path. The stateless steps on this page infer output descriptors through tensor operations and behave the same in training and inference.

Arrays are copied before capture: later caller mutations of a permutation, repetition counts or either padding-width array cannot change a model's future forwards. A built model's shape and scalar parameters do not change in place. Unless explicitly noted, shapes and dtypes are preserved; frontend admission errors remain errors rather than being silently converted.

## Edit a saved activation

The current builder saves a separate logical use for each fluent activation, including `identity()`, in an authored [V23 model artifact](../persistence/artifacts.md#artifacts-all-io-and-identity-calls). After `ModelRevision.open(Artifacts.load(path))`, find the activation in `revision.definition()` and check that both `useId()` and `anchor()` are present. Migrate older files explicitly first. An activation whose saved declaration still has no anchor cannot be edited this way. Pass the use's UUID, not its name or an operation index, to the revision method.

| Revision method | Editable setting |
| --- | --- |
| `withActivationParameter(useId, coefficient)` | `negativeSlope` for LeakyReLU or `alpha` for ELU. The source retains the supplied `double`; the activation rounds it for computation as described below. |
| `withActivationAxis(useId, axis)` | The axis of Softmax or LogSoftmax. Negative axes count from the end. |
| `withGeluApproximation(useId, useTanh)` | `false` selects exact erf-based GELU; `true` selects the tanh approximation. |

An edit returns a new revision without changing the original. It uses the same symbolic tensor computation and precision policy as a builder call with the new setting, including for differentiation. Use `Artifacts.save(path, edited.build(true).artifact())` to save the edited inference artifact and retain compatible model state. The use's UUID remains the same on reopening, so it can be edited again. No execution backend is needed for the edit.

When a scope is too large to draw in Workbench, use **Focus large scope** to select a layer. If the layer has many inputs, use **Focus input** to inspect one connection at a time. For a supported connection edit, choose the source in the input's list instead of dragging a wire between views.

These settings apply to authored source, not a captured graph without authored activations. ONNX export represents the computation using standard operations, operands and attributes; it does not preserve the editable source or use UUIDs.

## Elementwise activations

For a standalone ReLU, migrate `Activations.relu(name, input, policy)` to `Model.builder().inputExact(input).precision(policy).named(name).relu().build()`. ReLU accepts floating and integer inputs and preserves their dtype and shape, including scalars and empty dimensions.

<ApiExample file="ActivationShapeExamples.java" region="activationRelu" />

Standalone calls to `Activations.tanh`, `sigmoid`, `gelu`, `geluTanhApproximation` and `silu` migrate the same way as ReLU. For example, `Activations.gelu(name, input, policy)` becomes `Model.builder().inputExact(input).precision(policy).named(name).gelu().build()`. Within an existing builder, append `.gelu()` directly. All five steps preserve the floating input dtype under every policy.

For a standalone pass-through model, migrate `Activations.identity(name, input, policy)` to `Model.builder().inputExact(input).precision(policy).named(name).identity().build()`. Its forward pass returns the original tensor for every dtype, including `BOOL`, `INT32` and `INT64`. The other operations in the table require floating input. Scalar, empty and symbolic shapes are supported wherever the tensor operation admits them.

| Java API | Mathematical value at each element $x$ |
| --- | --- |
| `ModelBuilder.identity` | $x$ |
| `ModelBuilder.tanh` | $\tanh(x)$ |
| `ModelBuilder.sigmoid` | $1/(1+e^{-x})$ |
| `ModelBuilder.gelu` | $x(1+\operatorname{erf}(x/\sqrt{2}))/2$ |
| `ModelBuilder.geluTanhApproximation` | $x[1+\tanh(\sqrt{2/\pi}(x+0.044715x^3))]/2$ |
| `ModelBuilder.silu` | $x\operatorname{sigmoid}(x)$ |
| `ModelBuilder.softplus` | $\log(1+e^x)$, evaluated stably as below |

<ApiExample file="ActivationShapeExamples.java" region="activationIdentity" />
<ApiExample file="ActivationShapeExamples.java" region="activationTanh" />
<ApiExample file="ActivationShapeExamples.java" region="activationSigmoid" />
<ApiExample file="ActivationShapeExamples.java" region="activationGelu" />
<ApiExample file="ActivationShapeExamples.java" region="activationGeluTanhApproximation" />
<ApiExample file="ActivationShapeExamples.java" region="activationSilu" />

### Stable softplus and parameterized negative branches

For a standalone layer, migrate `Activations.softplus(name, input, policy)` to `Model.builder().inputExact(input).precision(policy).named(name).softplus().build()`. Within an existing model, append `.softplus()`. The step preserves the floating input dtype and evaluates

$$
\operatorname{softplus}(x)=\max(x,0)+\log1p(e^{-|x|}).
$$

The tensor implementation selects $x + \log1p(e^{-x})$ for $x \geq 0$ and $\log1p(e^x)$ for $x < 0$. It selects the exponent's argument before exponentiation so large positive inputs stay finite. At zero the value is $\log 2$, the first derivative is $1/2$ and the second derivative is $1/4$.

<ApiExample file="ActivationShapeExamples.java" region="activationSoftplus" />

For a standalone layer, migrate `Activations.leakyRelu(name, input, negativeSlope, policy)` to `Model.builder().inputExact(input).precision(policy).named(name).leakyRelu(negativeSlope).build()`. For `Activations.elu(name, input, alpha, policy)`, use the same builder with `.elu(alpha)`. In an existing sequence, append either step directly.

For $x < 0$, LeakyReLU returns $\mathrm{negativeSlope}\,x$ and ELU returns $\alpha\operatorname{expm1}(x)$. Otherwise both return the input, preserving `-0`, `+0` and `NaN`. With a finite coefficient in the input dtype, autograd passes the incoming gradient through at each of these three inputs. Both layers require finite coefficients. LeakyReLU supports negative and zero slopes. ELU caps the exponential argument at zero before evaluating it, and `expm1` preserves accuracy near zero.

The coefficient uses the input dtype. A FLOAT64 input retains the supplied double precision. For FLOAT32, FLOAT16, BFLOAT16 and FP8, the coefficient rounds to that format.

On FLOAT16 and BFLOAT16 inputs, both ELU overloads round `alpha` directly to the input dtype. They evaluate `expm1` and multiplication in FLOAT32, then round the output back to the input dtype. For scaled ELU, `gamma` also rounds to the input dtype before the FLOAT32 multiplication.

<ApiExample file="ActivationShapeExamples.java" region="activationLeakyRelu" />
<ApiExample file="ActivationShapeExamples.java" region="activationElu" />

```mermaid
flowchart LR
  X[Input floating tensor] --> P[Nonnegative branch]
  X --> N[Negative branch]
  X --> C[Compare with typed zero]
  P --> W[Tensor.where]
  N --> W
  C --> W
  W --> Y[Same logical shape and dtype]
```

### Probability normalizations

For a standalone layer, migrate `Activations.softmax(name, input, axis, policy)` to `Model.builder().inputExact(input).precision(policy).named(name).softmax(axis).build()`. For `Activations.logSoftmax(name, input, axis, policy)`, use the same builder with `.logSoftmax(axis)`. Both steps preserve shape and normalize along the selected axis. For logits of shape `[2, 3]`, axis `-2` normalizes each column over its two rows. Rank-zero inputs have no valid axis.

$$
p_i=\frac{e^{x_i-m}}{\sum_j e^{x_j-m}},\qquad
\log p_i=x_i-m-\log\sum_j e^{x_j-m},\qquad m=\max_j x_j.
$$

The index $j$ ranges over the selected axis with every other coordinate fixed. `logSoftmax` is not implemented by taking the logarithm of already rounded probabilities.

Under either mixed-precision policy, both operations return `FLOAT32` for `FLOAT16` or `BFLOAT16` activations. With autocast disabled, they preserve the activation dtype.

Older standalone artifacts recorded the port dtypes and axis but omitted the policy. For a 16-bit floating input, the editor chooses the matching mixed policy when the output is `FLOAT32` and the matching pure policy when both port dtypes agree. The reconstructed model must reproduce the saved graph.

<ApiExample file="ActivationShapeExamples.java" region="activationSoftmax" />
<ApiExample file="ActivationShapeExamples.java" region="activationLogSoftmax" />

## Logical shape and dtype transforms

All transforms accept any input dtype, subject to the underlying frontend operation's rules. These are symbolic logical operations, not promises about contiguous buffers or physical layouts.

### Reshape and inclusive flatten

Migrate `Transforms.reshape(name, input, shape, policy)` to `Model.builder().inputExact(input).precision(policy).named(name).reshape(shape).build()`. Within an existing builder, append `.reshape(shape)`. Reshape preserves logical element order and dtype. Static extents must be nonnegative and known element counts must agree. A one-element vector can become a scalar with `Shape.scalar()`, and a symbolic input such as `[B, 3]` can become `[3, B]` before the batch size is known.

<ApiExample file="ActivationShapeExamples.java" region="transformReshape" />

Migrate `Transforms.flatten(name, input, startAxis, endAxis, policy)` to
`Model.builder().inputExact(input).precision(policy).named(name).flatten(startAxis, endAxis).build()`.
Within an existing builder, append `.flatten(startAxis, endAxis)`. The step preserves the operand dtype and replaces the inclusive range of axes with their product.

$$
[d_0,\ldots,d_{s-1},d_s,\ldots,d_e,d_{e+1},\ldots]
\longmapsto[d_0,\ldots,d_{s-1},\prod_{i=s}^{e}d_i,d_{e+1},\ldots].
$$

Both endpoints accept negative indices, and the normalized start must not exceed the end. For input `[B, H, W, 3]`, the range `-3..-2` produces `[B, H*W, 3]`. A known zero within the range yields zero even when another dimension is symbolic. A scalar has no valid flatten range. Use `reshape` to convert it to `[1]`. Models saved by the former factory reopen with both endpoints editable.

The layer delegates this computation to `tensor.ops.TransformOps.flattenRange`. It is not the ONNX-style split-axis flatten (`RuntimeShapeOps.flatten`), which always reshapes to a matrix.

<ApiExample file="ActivationShapeExamples.java" region="transformFlatten" />

### Axis movement and broadcasting

For a standalone layer, replace `Transforms.permute(name, input, axes, policy)` with
`Model.builder().inputExact(input).precision(policy).named(name).permute(axes).build()`.
Migrate `squeeze` and `expandDims` the same way, passing a single axis. In an existing builder,
append the step directly. All three preserve the operand dtype under every precision policy.
Models saved by the former factories reopen with editable axes.

Migrate `Transforms.expand(name, input, shape, policy)` to `Model.builder().inputExact(input).precision(policy).named(name).expand(shape).build()`. Both `reshape` and `expand` preserve the input dtype under every policy. Models saved by either factory reopen with an editable target shape, including named dimensions.

Migrate `Transforms.tile(name, input, repeats, policy)` to `Model.builder().inputExact(input).precision(policy).named(name).tile(repeats).build()`. Within an existing builder, append `.tile(repeats)`. The step copies the counts at declaration and preserves the operand dtype. Models saved by the former factory reopen with editable counts.

| Operation | Parameters and effect |
| --- | --- |
| `ModelBuilder.permute(int... axes)` | Copies the full permutation when the step is declared. Each input axis occurs once after negative axes are normalized. A scalar takes an empty permutation. |
| `ModelBuilder.squeeze(int axis)` | Removes one size-one axis. For example, `squeeze(-1)` takes `[1]` to a scalar. |
| `ModelBuilder.expandDims(int axis)` | Inserts a size-one axis at a position in `[-rank-1,rank]`. On a scalar, `expandDims(-1)` produces `[1]`. |
| `ModelBuilder.expand(Shape shape)` | Broadcast to a compatible exact target shape of at least the input rank. A scalar can expand to `[B, 3]`. |
| `ModelBuilder.tile(long... repeats)` | Supply one nonnegative count per axis. Each output extent is the input extent times its count. A zero count makes that axis empty. |

<ApiExample file="ActivationShapeExamples.java" region="transformPermute" />
<ApiExample file="ActivationShapeExamples.java" region="transformSqueeze" />
<ApiExample file="ActivationShapeExamples.java" region="transformExpandDims" />
<ApiExample file="ActivationShapeExamples.java" region="transformExpand" />
<ApiExample file="ActivationShapeExamples.java" region="transformTile" />

Broadcasting and tiling are distinct: expanding `[1,3]` to `[2,3]` broadcasts the row; tiling `[4,5]` by three yields `[4,5,4,5,4,5]`, not interleaved element repetitions. Reverse-mode differentiation uses the existing sum-over-broadcast/repetition rules.

### Slicing, padding and explicit casts

Migrate `Transforms.sliceAxis(name, input, axis, start, end, step, policy)` to
`Model.builder().inputExact(input).precision(policy).named(name).sliceAxis(axis, start, end, step).build()`.
Within an existing builder, append `.sliceAxis(axis, start, end, step)`. The selected axis must have a known extent. The slice includes `start` and excludes `end`, and its nonzero step determines the traversal order. On input `[2, 5]`, `.sliceAxis(-1, 4, 0, -2)` returns columns 4 and 2 in that order, preserving the operand dtype. Models saved by the former factory reopen with the axis, both bounds and the step editable.

<ApiExample file="ActivationShapeExamples.java" region="transformSliceAxis" />

Migrate `Transforms.pad(name, input, before, after, value, policy)` to
`Model.builder().inputExact(input).precision(policy).named(name).pad(before, after, value).build()`.
Within an existing builder, append `.pad(before, after, value)`. The step copies both width arrays at declaration. Supply one nonnegative width on each side of each axis and a `ScalarValue` of the input dtype. The output preserves that dtype and has extent $\mathrm{before}_i+d_i+\mathrm{after}_i$ on axis $i$. Models saved by the former factory reopen with editable widths and fill value.

<ApiExample file="ActivationShapeExamples.java" region="transformPad" />

Migrate `Transforms.cast(name, input, targetType, policy)` to
`Model.builder().inputExact(input).precision(policy).named(name).cast(targetType).build()`.
Within an existing builder, append `.cast(targetType)`. The conversion preserves shape. With `inputExact`, it converts directly from the declared input dtype to the requested target under every precision policy. The differentiation rules of `Tensor.cast` apply. Models saved by the former factory reopen with an editable target dtype.

<ApiExample file="ActivationShapeExamples.java" region="transformCast" />

## Constant sources with explicit reference boundaries

Every constant source still declares one explicit input because `Model` requires a nonempty boundary. That reference must match `input` when forwarding, even when its values are ignored. The source never captures an undeclared input leaf or silently removes the public port.

For a standalone layer, replace `Constants.zerosLike(name, input, policy)` with
`Model.builder().inputExact(input).precision(policy).named(name).zerosLike().build()`. Use `.onesLike()` in the same position for a fill of ones. In an existing sequence, append either step directly. Both use the current activation’s shape and dtype, including after an explicit cast. Models saved by either factory reopen with an editable layer name.

To migrate `Constants.full` or `Constants.iota`, use the same named builder with `.full(shape, value)` or `.iota(shape, axis, type)`. In a sequence, append the step directly. Models saved by either factory reopen with an editable target shape, including symbolic dimensions.

| Operation | Output contract |
| --- | --- |
| `ModelBuilder.full(shape, value)` | Every element has the exact typed scalar value, in the requested shape. |
| `ModelBuilder.zerosLike()` | Exact reference shape and dtype, all zeros. |
| `ModelBuilder.onesLike()` | Exact reference shape and dtype, all ones, including integral and Boolean representations. |
| `ModelBuilder.iota(shape, axis, type)` | Each element equals its coordinate on the selected axis of `shape`. The output dtype is the requested `INT32` or `INT64`. |

`full`, `zerosLike` and `onesLike` preserve scalar, empty and symbolic descriptors supported by the frontend. `iota` needs an existing output axis, with negative indexing accepted. Neither fill nor iota silently adopts the reference dtype. All four sources are independent of reference **values**, so they do not manufacture a dependency or a gradient contribution to those values. Large host tables belong in model state, not in this fill/coordinate API.

<ApiExample file="ActivationShapeExamples.java" region="constantFull" />
<ApiExample file="ActivationShapeExamples.java" region="constantZerosLike" />
<ApiExample file="ActivationShapeExamples.java" region="constantOnesLike" />
<ApiExample file="ActivationShapeExamples.java" region="constantIota" />

## Executable outcomes

`ActivationShapeExamples.verify()` invokes every fragment above. It additionally performs real XLA CPU execution of large-signed softplus values and gradients (including the derivative at zero), ELU values and gradients without unused-branch overflow, leaky-ReLU gradients, reshape/permutation ordering, copied tile/pad arrays, FLOAT32 values widened to FLOAT64 under mixed BFLOAT16, constant-source values and an F64 slope too precise for F32. Symbolic checks cover scalar low-precision activation descriptors, a symbolic batch flattened without specialization and a zero-length collapsed dimension.

Implementation: [`ModelBuilder.java`](../../../nn/src/main/java/io/github/pho001/synaptik/nn/model/ModelBuilder.java), [`CreationOps.java`](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/CreationOps.java).

Related: [layer overview](layers.md), [model composition](models.md), [normalization and embeddings](normalization-embedding.md).
