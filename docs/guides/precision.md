<!-- docusaurus
title: Precision policies and operation-level autocast
-->

# Precision policies and operation-level autocast

Start with F32 unless you need F64, lower compute precision with F32 weights, or lower-precision state. Compare those choices before compiling the actual graph on your backend. Read [dtypes](../reference/frontend/index.md), [model state](../reference/nn/models.md), and [initialization](initialization.md) for the value model: logical dtype, canonical parameter dtype, operation compute dtype and private backend accumulation precision are distinct.

## Every PrecisionPolicy

| Policy | Stored parameters (`parameterType()`) | Forward target (`computeType()`) | When to consider it |
|---|---|---|---|
| `FLOAT32` | F32 | F32 | Baseline; autocast disabled |
| `FLOAT64` | F64 | F64 | Higher precision where supported; autocast disabled |
| `FLOAT16` | F16 | F16 | Lower-precision F16 state and compute; autocast disabled |
| `BFLOAT16` | BF16 | BF16 | Lower-precision BF16 state and compute; autocast disabled |
| `MIXED_FLOAT16` | F32 | F16 | Operation-level F16 target while retaining F32 state |
| `MIXED_BFLOAT16` | F32 | BF16 | Operation-level BF16 target while retaining F32 state |

The enum's compute type is a preferred forward target, **not the dtype of every output operation**. Mixed models retain authoritative F32 parameters and insert ordinary casts for eligible operations. There is no second hidden master-weight copy in this policy. Pure low models really have low canonical state; do not describe them as mixed models with F32 optimizer state.

**Host and symbolic excerpt.** Initialize canonical F32 weights, describe a BF16 forward, then explicitly cast before summing to an F32 loss. The gradient expression has the weight's F32 dtype; no device computation runs.

<ApiExample file="NeuralExamples.java" region="precisionPolicies" />

`ModelBuilder.precision(policy)` is global and its final value applies to all recipes. With `input(...)`, pure policies prepare floating inputs in the parameter dtype, integer indices stay integer, and implicit narrowing of F64 is rejected. With `inputExact(descriptor)`, the first step receives the declared dtype under any policy. Mixed precision still applies the rules of each operation. Supplied parameter leaves must already match the final policy parameter dtype. All configured child blocks must retain the enclosing policy.

## Autocast changes operation boundaries

`Autocast.to(FLOAT16/BFLOAT16).call(...)` or `.run(...)` creates a lexical raw tensor scope. `Autocast.disabled()` suspends an enclosing scope. Model forward always binds its own chosen scope: a caller's raw scope cannot override a model policy, and the previous scope is restored afterward.

```mermaid
flowchart LR
  P[Canonical F32 parameter leaf] --> C[Explicit cast at eligible operation]
  X[Activation] --> C
  C --> L[Low-target matmul / selected neural operation]
  L --> W[Explicit F32 widening at sensitive operation]
  W --> N[Normalization / reduction / loss]
  N --> Next[Next operation selects its own rule]
```

Current `AutocastRules` sends matmul, Conv2d/Conv3d, primitive recurrent RNN/GRU/LSTM and scaled-dot-product attention to the low target. Conv1d is composed through the frontend spatial route; inspect that graph rather than assuming every convolution has an independent rule. Sensitive sums, means, log-sum-exp, L1/L2 norms, variance/stddev, masked sums/means, softmax/log-softmax, LayerNorm/RMSNorm/BatchNorm, and implemented MSE/categorical losses widen low operands to F32. Other operations retain their ordinary rules; elementwise add is not a universal forced-low cast. F64 and FP8 operands preserve their original precision instead of being implicitly converted by these scopes. Discrete indices/masks/RNG metadata are unchanged.

Sensitive operation scalar parameters are admitted in their original dtype before widening; an invalid epsilon is not rescued by autocast. Eligible operands are coerced together at operation construction, so a low activation can consume an F32 parameter through an explicit cast without weakening descriptor checks elsewhere.

## Raw Linear differs intentionally from a Model

`new Linear(...,policy)` declares canonical leaves but does not enter a model-owned scope. Outside a raw scope it casts to its explicit compute type; inside an eligible raw scope it follows that target. It accepts parameter/compute input types outside a scope and eligible F32/F16/BF16 types inside one. F64 stays explicit. A pure `Model` instead disables ambient autocast and therefore does not inherit that raw behavior.

## Gradients and optimizer precision

Autograd suspends ambient autocast while constructing reverse graphs, following the already-typed primal graph. It reduces contributions to each target's shape and casts them to the target dtype before accumulation. Thus a mixed F32 parameter receives an F32 gradient even when a forward GEMM produced low output. Casting a low final output to F32 before forming loss controls the loss expression; it cannot restore information already rounded out of the forward.

For a small update $\Delta w$, floating rounding can produce

$$\operatorname{round}(w+\Delta w)=w\quad\text{when }|\Delta w|\text{ is too small relative to the local spacing.}$$

Here $w$ is a stored parameter and `round` is conversion to its canonical format. F32 canonical state helps retain small updates; low pure state trades precision/range for representation size. Loss scaling and finite-gradient acceptance are separate training policies, not enum options. Follow the [training guide](training.md) for optimizer state and scaling. Accumulation inside backend matmul/convolution kernels is backend-owned; the enum does not require universal F32 accumulation or bitwise cross-backend agreement.

## Choosing and persisting a policy

Check support for the actual lowered graph on your backend; a policy does not promise every operation will be available. Match the canonical dtype when restoring a checkpoint. F32/mixed and pure-low state are not interchangeable just because the architecture widths match.

## Pure low, F64 and mixed-F16 examples

**Host and symbolic excerpt.** Inspect detached F16, F64 and F32 parameter snapshots; the corresponding forward expressions have F16, F64 and F16 output descriptors.

<ApiExample file="NeuralExamples.java" region="precisionVariants" />

## Raw lexical scopes and restoration

**Host and symbolic excerpt.** Compare a raw `Linear`, which follows the active lexical target, with an F32 `Model`, which binds its own policy. The excerpt checks the output descriptors and restoration of the previous scope without running the forwards.

<ApiExample file="NeuralExamples.java" region="rawAutocast" />

## Related topics

[Initializers](initialization.md), [NN layers](../reference/nn/layers.md), [attention](../reference/nn/attention.md), [training](training.md), [Java API](../reference/api/index.md). Implementation: `PrecisionPolicy`, `Model`, `Linear`, tensor `precision.AutocastRules` and `autograd.Autograd`.
