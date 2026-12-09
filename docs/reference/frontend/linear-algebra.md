<!-- docusaurus
title: Matrix products and affine maps
-->

# Matrix products and affine maps

Use [`matmul`](#matmul) to contract the inner dimensions of two tensors, or [`linear`](#linear) to apply a weight matrix and optional feature bias. Both accept operands in the same numeric category and promote within it. See [dtype and shape rules](concepts.md).

## Matmul and affine maps

`matmul(right)` contracts the last left dimension with the second-last right dimension, or with the only right dimension for a vector. It rejects rank-zero operands.

| Left and right shapes | Result shape |
| --- | --- |
| `[K]` and `[K]` | Scalar `[]` |
| `[M,K]` and `[K]` | `[M]` |
| `[K]` and `[K,P]` | `[P]` |
| `[...,M,K]` and `[...,K,P]` | Broadcast batch shape followed by `[M,P]` |

**Matching extents:** the contracted inner extents must agree; they do not broadcast. An unresolved batch dimension is accepted only when inference can derive an exact result. Two unrelated symbolic batch extents can be rejected rather than assumed equal.

For matrices $A\in\mathbb R^{M\times K}$ and $B\in\mathbb R^{K\times P}$, $Y_{mp}=\sum_{k=0}^{K-1}A_{mk}B_{kp}$. With output cotangent $G$, input cotangents are $GB^T$ and $A^TG$, followed by batch unbroadcasting. Integral products have no floating gradient and use their integral operation domain.

`linear(weight[,bias])` computes $Y=XW^T+b$. The rank-two `weight` has shape `[outFeatures,inFeatures]`. The input must have rank at least one with last extent `inFeatures`; the result replaces it with `outFeatures`.

**Optional `bias`:** supply exactly `[outFeatures]`, not a broadcast-compatible shape such as `[1,outFeatures]`. That vector is shared across output prefix axes. The no-bias form omits addition.

**Dtype:** all supplied operands must be floating or all signed integral. Same-category promotion applies, subject to active autocast for floating operands. BOOL and mixed integer/float operands are rejected.

<ApiExample file="FrontendExamples.java" region="linearAlgebra" />

## Implementation and precision

See [LinearOps](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/LinearOps.java). FLOAT16 matmul accumulates in FLOAT32 and rounds to FLOAT16 at the result. Other matmul dtypes use native default dot precision. See also [shared backend qualifications](linear-spatial.md#implementation-and-backend-qualifications).

## Operations and overloads

The fluent receiver is the left or input operand; static factories take it explicitly.

### `matmul` {#matmul}

To select which dimensions contract, place them in the inner positions described above.

<ApiExample file="FrontendExamples.java" region="opMatmul" />

**LinearOps**

```java
Tensor matmul(Tensor left, Tensor right)
```

**Tensor**

```java
Tensor matmul(Tensor right)
```


### `linear` {#linear}

Use the no-bias form when you need only the weighted feature transform.

<ApiExample file="FrontendExamples.java" region="opLinear" />

**LinearOps**

```java
Tensor linear(Tensor input, Tensor weight)
Tensor linear(Tensor input, Tensor weight, Tensor bias)
```

**Tensor**

```java
Tensor linear(Tensor weight)
Tensor linear(Tensor weight, Tensor bias)
```

## Source and Java API

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/LinearOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/LinearOps.html)
