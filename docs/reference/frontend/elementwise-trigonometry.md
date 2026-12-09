<!-- docusaurus
title: Trigonometric functions
-->

# Trigonometric functions

[Elementwise index and shared rules](elementwise.md) · [Dtype promotion and broadcasting](concepts.md#promotion)

Both functions take floating angles in radians and preserve shape and dtype. The static `UnaryOps` form takes the input explicitly.

| API | Mathematical output | Local derivative with respect to x |
| --- | --- | --- |
| [`sin`](#sin) | $\sin x$ | $\cos x$ |
| [`cos`](#cos) | $\cos x$ | $-\sin x$ |

## Operations

### `cos` {#cos}

<ApiExample file="FrontendExamples.java" region="opCos" />

**UnaryOps**

```java
Tensor cos(Tensor input)
```

**Tensor**

```java
Tensor cos()
```

### `sin` {#sin}

<ApiExample file="FrontendExamples.java" region="opSin" />

**UnaryOps**

```java
Tensor sin(Tensor input)
```

**Tensor**

```java
Tensor sin()
```

## Source and Java API

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/UnaryOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/UnaryOps.html)
