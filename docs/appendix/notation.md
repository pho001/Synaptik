<!-- docusaurus
title: Mathematical notation
sidebar_position: 2
-->

# Mathematical notation

Find the convention you need: [shapes and indices](#values-shapes-and-indices), [elementwise operations and contractions](#elementwise-operations-contractions-and-broadcasting), [reductions and statistics](#reductions-and-statistics), [derivatives](#derivatives), [layer equations](#neural-network-equations), [training counters](#training-accumulation-and-run-accounting), or [error comparisons](#numerical-comparisons). Consult the [glossary](glossary.md) for English/Czech terminology.

Read equations for the calculation and the [API contract](../reference/api/index.md) for admissible calls. Mathematical equations often assume real arithmetic and compatible shapes. Synaptik uses explicitly typed finite-precision values, so an algebraic identity is not automatically a bitwise floating-point identity.

Symbols are **local to a formula or section**. In particular, $B$ may denote batch size in a layer equation but batches per epoch in a run-accounting equation; $T$ may mean a sequence length, while a superscript $\top$ means transpose. The defining prose next to an equation is authoritative. Do not infer Java parameter order, dtype, layout or normalization from a familiar mathematical name alone.

## Values, shapes and indices

| Notation | Meaning in context | Example / caution |
| --- | --- | --- |
| $x$, $y$, $z$ | Values or indexed components | A lower-case name does not guarantee rank zero |
| $\mathbf{x}$, $X$, $W$ | Common vector/matrix/tensor notation | Capitalization does not assign Java storage or dtype |
| $\theta$ | Collection of model parameters | Buffers, RNG and optimizer slots are not necessarily in $\theta$ |
| $s$, $S$ | State value or complete state | Distinguish it from a scalar loss and UI presentation state |
| $\operatorname{shape}(X)$ | Ordered axis extents of $X$ | `[2,3]` and `[3,2]` differ even with six elements |
| $\mathbb{R}^{m\times n}$ | Real matrices with $m$ rows and $n$ columns | Actual dtype may be F32/F64/etc.; this is not a storage promise |
| $x_i$, $X_{ij}$ | Element at zero-based API index $i$ or pair $(i,j)$ | Pure math sums may display one-based bounds explicitly |
| $:$ | Entire selected axis in slicing-style notation | Actual API uses its documented index/slice objects |
| $[a,b)$ | Half-open range: include $a$, exclude $b$ | Distinguish it from a two-element shape `[a,b]` in code |
| $\lvert A\rvert$ | Size/cardinality or absolute value depending on $A$ | Defining prose must identify the meaning |

For a fully static shape with rank $r$ and extents $d_0,\ldots,d_{r-1}$, its element count is

$$
N=\prod_{k=0}^{r-1}d_k.
$$

Here $N$ is the total number of lanes, $r$ is the number of axes, $k$ is an axis index and $d_k$ is that axis's nonnegative extent. The rank-zero empty product is one: a [scalar](glossary.md#scalar) has one lane and no axes. A shape containing a zero extent has zero lanes. Symbolic shapes need concrete bindings before a concrete count can be used for storage.

[Shape](glossary.md#shape), [rank](glossary.md#rank), [axis](glossary.md#axis) and [layout](glossary.md#layout) are separate concepts. A Java `Tensor` can describe a symbolic shape; `HostValue` requires a concrete descriptor and owned bytes.

### Flattened row-major offsets

For a rank-two tensor of shape `[m,n]`, its logical row-major lane offset is

$$
o=i n+j,\qquad 0\le i<m,\quad 0\le j<n.
$$

Here $m$ is row count, $n$ column count, $i$ the row index, $j$ the column index and $o$ the flattened **lane** offset. In a `[2,3]` tensor, `(1,2)` has offset five. To get a byte offset, multiply by the dtype's byte width; the public `StateSlice` API already takes lanes, so callers must **not** multiply there. This logical order does not expose a native compiler's tiling or strides.

## Elementwise operations, contractions and broadcasting

For compatible shapes,

$$
Z=X\odot Y
$$

means elementwise multiplication: $Z$ is the result and $X,Y$ are input values after the operation's [broadcasting](glossary.md#broadcasting) rules. The symbol $\odot$ is not matrix multiplication. Example: `[2,3] ⊙ [10,20]` produces `[20,60]` for two equal-length vectors; no reduction occurs.

A rank-two matrix product is

$$
C_{ij}=\sum_{k=0}^{K-1}A_{ik}B_{kj},\qquad
A\in\mathbb{R}^{M\times K},\quad B\in\mathbb{R}^{K\times N}.
$$

Here $A$ and $B$ are input matrices, $C$ is the output of shape `[M,N]`, $M$ is row count, $N$ output-column count, $K$ contracted extent, and $i,j,k$ index those dimensions. $\sum$ adds the $K$ products. `matmul`/general contraction APIs specify any additional batch-axis rules; this formula alone does not define them.

$X^\top$ denotes a two-dimensional transpose, where $X$ is the original matrix and $\top$ the transpose operator, not exponentiation. For higher rank, an explicit axis permutation is needed. Reshaping changes shape/index interpretation while transpose permutes index roles; equal element count does not make them interchangeable.

Broadcast example: for $X$ of shape `[2,3]` and bias $b$ of shape `[3]`, define $Y_{ij}=X_{ij}+b_j$, where $Y$ is the `[2,3]` result, $i$ the row and $j$ the feature index. The bias is logically reused across rows. This does not imply materializing a repeated host array.

## Reductions and statistics

A mean along an axis of length $n$ is

$$
\mu=\frac{1}{n}\sum_{i=0}^{n-1}x_i.
$$

Here $x_i$ is the $i$th contribution, $n$ is the positive number of contributions and $\mu$ is their arithmetic mean. Other axes are held fixed when this describes a tensor reduction. Keeping dimensions retains a size-one axis; dropping dimensions removes that axis. Empty-axis behavior and dtype are operation contracts, not defined by this real-number equation.

Population-style variance is

$$
\sigma^2=\frac{1}{n}\sum_{i=0}^{n-1}(x_i-\mu)^2.
$$

Here $\sigma^2$ is variance, $x_i$ the contributions, $\mu$ their mean and $n$ their positive count. Sample estimators may use $n-1$ instead; use the layer/reduction's documented convention. A normalization equation may include a stability constant $\varepsilon>0$, where $\varepsilon$ is a small positive scalar added to a denominator, not a universal machine epsilon.

A weighted metric mean is

$$
\bar m=\frac{\sum_{b=0}^{Q-1}w_b m_b}{\sum_{b=0}^{Q-1}w_b}.
$$

Here $Q$ is the number of reported batches/contributions, $m_b$ is contribution $b$'s metric mean, $w_b$ its nonnegative weight, and $\bar m$ the aggregate when total weight is positive. Example: two batch means with unequal example counts cannot generally be averaged with equal weight. A raw batch-loss diagnostic is not automatically this weighted quantity.

## Derivatives

Let a differentiable function $f:\mathbb{R}^n\to\mathbb{R}^m$ map input vector $x$ to output vector $y=f(x)$. Here $n$ is input-component count and $m$ is output-component count. Its [Jacobian](glossary.md#jacobian) is

$$
J_{ij}=\frac{\partial f_i}{\partial x_j}.
$$

$J$ has shape `[m,n]`; $i$ selects an output component, $j$ an input component, and $\partial$ denotes a partial derivative. A full Jacobian is usually much larger than the gradient needed for scalar-loss training.

For scalar loss $L(x)$, the [gradient](glossary.md#gradient) is

$$
\nabla_x L=\left[\frac{\partial L}{\partial x_0},\ldots,
\frac{\partial L}{\partial x_{n-1}}\right].
$$

Here $\nabla_x$ denotes differentiation with respect to all $n$ components of $x$, and $L$ is the scalar objective. For an original tensor input, the gradient is represented in its original shape rather than an arbitrarily flattened user-visible matrix.

### VJP orientation

A reverse-mode [VJP](glossary.md#vjp) propagates an output cotangent $\bar y$ through the Jacobian:

$$
\bar x=J^\top\bar y.
$$

Here $\bar y\in\mathbb{R}^m$ weights output differentials, $J\in\mathbb{R}^{m\times n}$ is the Jacobian, and $\bar x\in\mathbb{R}^n$ is the resulting input cotangent. The same operation is often written $\bar y^\top J$ using row-vector orientation. These are two notation conventions, not different derivatives. A scalar objective starts with $\bar y=1$ and yields its gradient.

```mermaid
flowchart LR
    X[Input x] --> F[Forward function f]
    F --> Y[Output y]
    Y --> Seed[Choose output cotangent]
    Seed --> Pullback[Symbolic VJP rules]
    F -. saved residuals / structure .-> Pullback
    Pullback --> G[Input cotangent / requested gradient]
```

Synaptik constructs symbolic derivative expressions and captures requested publications; it does not numerically estimate this matrix with tiny perturbations. Piecewise operations, integer/boolean values, nondifferentiable boundaries and explicit stop-gradient paths have operation-specific rules. A mathematical derivative sketch does not override those rules.

## Neural-network equations

A common affine layer is

$$
Y=XW+b.
$$

Here $X$ is an input matrix `[batch,inputFeatures]`, $W$ a mathematical weight matrix `[inputFeatures,outputFeatures]`, $b$ a broadcast bias `[outputFeatures]`, and $Y$ the output `[batch,outputFeatures]`. This **mathematical orientation is not a declaration of every API's stored weight layout**. Read the layer's documented parameter descriptor and contractions; some conventions store a transpose.

An activation gives $H=\phi(Y)$, where $Y$ is the affine output, $\phi$ the selected elementwise activation and $H$ its result. ReLU uses $\phi(z)=\max(0,z)$, where $z$ is one input lane. The derivative at the nondifferentiable zero boundary follows the frontend contract.

Scaled dot-product attention is commonly summarized as

$$
A=\operatorname{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}+M\right),
\qquad O=AV.
$$

Here $Q$ contains query vectors, $K$ key vectors, $V$ value vectors, $d_k$ is query/key feature width, $M$ is an additive mathematical masking/bias term, $A$ is the normalized attention weight matrix along the key axis, and $O$ is the weighted value result. $\sqrt{d_k}$ is the square-root scale and $\top$ denotes transpose of the contracted matrix axes. Actual APIs may accept boolean masks or other shapes and internally construct the additive effect; this formula does not mean the public mask argument is always a floating matrix. Batch/head layout, causal behavior and dropout remain explicit options.

## Training, accumulation and run accounting

For simple SGD,

$$
\theta_{t+1}=\theta_t-\eta_t g_t,
\qquad g_t=\nabla_{\theta_t}L_t.
$$

Here $\theta_t$ is model parameter state before optimizer update $t$, $L_t$ the scalar objective, $g_t$ its gradient and $\eta_t$ the learning rate. $t+1$ is the next update index, not necessarily the next source batch. Momentum/Adam/decay introduce additional equations and state; this is not their implementation specification.

For SUM accumulation over $a$ microbatches,

$$
G=\sum_{j=0}^{a-1}g_j.
$$

Here $a$ is the positive accumulation-window size, $g_j$ the gradient from microbatch $j$ and $G$ the accumulated gradient used by the selected update mode. There is **no implicit division by $a$**. Loss reduction and desired effective scaling must be chosen intentionally. A partial window is persistent training state for exact Resume.

Runner progress uses a different counting equation:

$$
N=eB+p.
$$

Here $N$ is total committed training batches, $e$ is zero-based source epoch, $B$ is batches per source epoch, and $p$ is committed position within that epoch. Example: $e=1$, $B=5$, $p=2$ means $N=7$. `RunOptions.epochs()` is a total target, not an amount to add to $e$. Validation has separate source/stage progress. See [preflight](../extensions/public-api.md#cold-preflight-is-not-native-qualification).

## Numerical comparisons

A common floating comparison is

$$
|a-b|\le\varepsilon_{\mathrm{abs}}+
\varepsilon_{\mathrm{rel}}\max(|a|,|b|).
$$

Here $a$ and $b$ are two finite scalar results, $\varepsilon_{\mathrm{abs}}$ is an absolute tolerance and $\varepsilon_{\mathrm{rel}}$ a relative tolerance. Absolute tolerance matters near zero; relative tolerance scales with magnitude. Tolerances depend on dtype, operation and purpose. They are not one universal backend accuracy guarantee. Synaptik's execution-transition probe uses explicit dtype-dependent tolerances and exact integer comparison.

A relative L2 error is often written

$$
E_{\mathrm{rel}}=\frac{\|u-v\|_2}{\|v\|_2}.
$$

Here $u$ is a measured vector, $v$ a nonzero reference vector, $\|\cdot\|_2$ the Euclidean norm and $E_{\mathrm{rel}}$ the resulting relative error. The denominator must be nonzero or a separately specified policy is needed. An analytically zero reference is a reason to report absolute error, not to claim infinite practical error or silently replace the denominator without explanation.

`NaN` denotes “not a number”; positive/negative infinity represent nonfinite results. They are not ordinary large finite numbers. Exact raw-bit preservation in a checkpoint is a storage claim; it does not imply every future compiler execution produces bitwise-identical outputs. [Loss scaling](glossary.md#loss-scaling), [autocast](glossary.md#autocast), [promotion](glossary.md#promotion) and [backend](glossary.md#backend) support are separate numerical contracts.

## From equation to an observable result

```mermaid
flowchart TD
    Math[Mathematical equation + local symbol definitions] --> Expr[Typed symbolic Tensor construction]
    Expr --> Capture[Capture / AD publications]
    Capture --> Shapes[Concrete shape specialization]
    Shapes --> Lower[Lowering + provider compilation]
    Lower --> Call[Explicit upload and execution]
    Call --> Host[Explicit readback / detached result]
    Host --> Compare[Compare with appropriate dtype / error criterion]
```

A comment saying “F32 `[2] = [3,3]`” next to symbolic construction describes mathematical values, not measured readback. Documentation examples identify which stage they demonstrate. The [shared example conventions](../development/documentation.md) and [public API guide](../extensions/public-api.md) explain initialization, ownership and verification.

## Related topics

- [Glossary](glossary.md)
- [First computation](../start/first-computation.md) and [first gradient](../start/first-gradient.md)
- [Frontend reference](../reference/frontend/index.md) and [NN reference](../reference/nn/index.md)
- [Execution/public ownership](../extensions/public-api.md) and [backend qualification](../backends/index.md)
