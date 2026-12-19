<!-- docusaurus
title: Optimizers and coefficient representation
-->

# Optimizers and coefficient representation

Import `Optimizer`, `Sgd`, `Adam`, `AdamW`, and `ParameterGroup` from `io.github.pho001.synaptik.training.optimizer`. This changes Java imports only; saved training programs, coefficients, and state paths are unchanged. Choose SGD for a gradient update with optional momentum, Adam for adaptive moments with coupled decay, or AdamW for adaptive moments with decoupled decay. Java constructor validation and dtype-specific graph validation are separate. The `learningRate()` and `weightDecay()` accessors report the original frozen configuration, not the current scheduled base rate. See [training optimization](../../guides/training-optimization.md) and [precision](../../guides/precision.md) for how those choices affect a run.

## Configuration parameters and overloads

| API | Parameters and constraints |
| --- | --- |
| `Sgd(learningRate)` | Finite positive initial rate; momentum, decay, dampening zero; Nesterov false |
| `Sgd(learningRate,momentum,weightDecay)` | Momentum finite in `[0,1)`; coupled nonnegative finite L2 coefficient; dampening zero and Nesterov false |
| `Sgd(learningRate,momentum,weightDecay,dampening,nesterov)` | Dampening in `[0,1]`; Nesterov requires positive momentum and zero dampening |
| `Sgd.dampening(value)` / `.nesterov(value)` | Return a new configuration, retaining the other coefficients and revalidating their combination |
| `Adam(learningRate,beta1,beta2,epsilon,weightDecay)` | Positive finite rate and epsilon; finite betas in `[0,1)`; nonnegative finite coupled decay |
| `AdamW(learningRate,beta1,beta2,epsilon,weightDecay)` | Same scalar ranges, but decoupled rather than gradient-coupled decay |
| `ParameterGroup(paths,optimizer)` | Nonempty immutable list of exact parameter paths, each selected by the request, without duplicates/overlap; frozen optimizer override |

<ApiExample file="TrainingExamples.java" region="optimizerPolicies" />

This constructs frozen policies only; it does not update a parameter or allocate optimizer state. The `model/weight` group path is the scalar parameter constructed in the [first training update](../../guides/training-first-update.md).

Use a representable epsilon for the actual canonical parameter dtype. For example, an F16 epsilon can underflow while the same Java `double` is positive and valid at configuration construction. BF16 can round a beta close to one to exactly one. The graph builder rejects such unusable coefficients instead of silently replacing them. A constructor succeeding is therefore not proof that the optimizer can be captured for every parameter dtype. An optimizer group is validated for the dtypes of parameters it actually owns.

## SGD equations

Let $\theta$ be a working parameter, $g=\partial L/\partial\theta$ its selected gradient (or accumulated SUM), $\lambda$ weight decay, $\eta$ effective learning rate, $\mu$ momentum, and $d$ dampening. Coupled decay first gives $h=g+\lambda\theta$.

Without momentum, $\theta'=\theta-\eta h$. With momentum, the first buffer is initialized from $h$, and subsequent buffers follow $v'=\mu v+(1-d)h$. Ordinary momentum uses direction $v'$; Nesterov uses $h+\mu v'$. Thus dampening does not scale the first buffer. Parameter groups share the accepted-step cadence but have independent configured coefficients and generated slots.

## Adam and AdamW equations

For first and second moments $m,v$, betas $\beta_1,\beta_2$, and accepted update index $t$:

$$
m_t=\beta_1m_{t-1}+(1-\beta_1)h_t,\qquad
v_t=\beta_2v_{t-1}+(1-\beta_2)h_t^2,
$$

$$
\widehat m_t=m_t/(1-\beta_1^t),\quad
\widehat v_t=v_t/(1-\beta_2^t),\quad
D_t=\widehat m_t/(\sqrt{\widehat v_t}+\epsilon).
$$

Adam uses $h_t=g_t+\lambda\theta$ and $\theta'=\theta-\eta D_t$. AdamW uses $h_t=g_t$ and $\theta'=\theta(1-\eta\lambda)-\eta D_t$. Epsilon is **outside** the square root. The stored accepted counter is INT64; moment and bias-correction arithmetic uses the optimizer working dtype, not an unconditional F64 calculation. These equations explain the algorithm, not a fixed floating evaluation order across backends.

```mermaid
flowchart LR
  G[Selected gradient] --> C{Algorithm}
  C -->|SGD / Adam| L[Add lambda times parameter]
  C -->|AdamW| M[Raw-gradient moments]
  L --> U[Momentum or Adam moments]
  U --> P[Subtract rate times direction]
  M --> W[Multiply parameter by 1 - rate times lambda]
  W --> P
```

## Working dtype and rejection

F16/BF16/F32/F64 parameters use their own canonical dtype for optimizer state and updates. FP8 parameters have F32 working/master values, with logical weights cast back for forward use. A mixed precision policy normally supplies F32 canonical parameters and lower compute tensors; it does not need duplicate F32 master storage. Capture occurs outside ambient autocast.

A loss-scaling guard rejects the selected optimizer transaction on nonfinite selected gradients, retaining parameter, moment and counter values; explicit model state updates still execute. Without configured loss scaling there is no universal nonfinite-update guard. See [training state and acknowledgement](../../guides/training-run.md#loss-optimizer-updates-and-source-acknowledgement) for execution admission and post-commit readback failures.

## Related topics

[Training API reference](index.md), [execution sessions](../execution/index.md), [precision](../../guides/precision.md), [schedules and runners](../execution/runners.md), [persistence](../../guides/persistence.md).
