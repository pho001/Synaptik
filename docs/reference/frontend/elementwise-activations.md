<!-- docusaurus
title: Elementwise activations
-->

# Elementwise activations

[Elementwise index and shared rules](elementwise.md) · [Dtype promotion and broadcasting](concepts.md#promotion)

All six activations take a floating input and preserve its shape and dtype. Use the `Tensor` instance method or pass the input explicitly to `UnaryOps`.

| API | Mathematical output | Local derivative with respect to x |
| --- | --- | --- |
| [`sigmoid`](#sigmoid) | $\sigma(x)=1/(1+e^{-x})$ | $\sigma(x)(1-\sigma(x))$ |
| [`tanh`](#tanh) | $\tanh x$ | $1-y^2$ |
| [`silu`](#silu) | $x\sigma(x)$ | $\sigma(x)[1+x(1-\sigma(x))]$ |
| [`relu`](#relu) | $\max(x,0)$ | Zero for $x\le0$; one otherwise |

**Choose a GELU formula:** [`gelu`](#gelu) uses the normal CDF; [`geluTanhApproximation`](#geluTanhApproximation) uses a separate tanh expression. They are distinct API sites, not two precision modes of one operation.

For the CDF form, $y=x\Phi(x)$ where $\Phi(x)=(1+\operatorname{erf}(x/\sqrt2))/2$; the derivative is $\Phi(x)+x\phi(x)$ with $\phi(x)=e^{-x^2/2}/\sqrt{2\pi}$. The approximation uses $x[1+\tanh(\sqrt{2/\pi}(x+0.044715x^3))]/2$ and differentiates that expression.

## Operations

### `gelu` {#gelu}

Use the normal-CDF expression, not the tanh approximation.

<ApiExample file="FrontendExamples.java" region="opGelu" />

**UnaryOps**

```java
Tensor gelu(Tensor input)
```

**Tensor**

```java
Tensor gelu()
```

### `geluTanhApproximation` {#geluTanhApproximation}

Use this to select the tanh approximation explicitly.

<ApiExample file="FrontendExamples.java" region="opGeluTanhApproximation" />

**UnaryOps**

```java
Tensor geluTanhApproximation(Tensor input)
```

**Tensor**

```java
Tensor geluTanhApproximation()
```

### `relu` {#relu}

Passes positive values through and replaces negative values with zero.

<ApiExample file="FrontendExamples.java" region="opRelu" />

**UnaryOps**

```java
Tensor relu(Tensor input)
```

**Tensor**

```java
Tensor relu()
```

### `sigmoid` {#sigmoid}

Applies the logistic function.

<ApiExample file="FrontendExamples.java" region="opSigmoid" />

**UnaryOps**

```java
Tensor sigmoid(Tensor input)
```

**Tensor**

```java
Tensor sigmoid()
```

### `silu` {#silu}

Multiplies each input by its sigmoid.

<ApiExample file="FrontendExamples.java" region="opSilu" />

**UnaryOps**

```java
Tensor silu(Tensor input)
```

**Tensor**

```java
Tensor silu()
```

### `tanh` {#tanh}

Applies the hyperbolic tangent.

<ApiExample file="FrontendExamples.java" region="opTanh" />

**UnaryOps**

```java
Tensor tanh(Tensor input)
```

**Tensor**

```java
Tensor tanh()
```

## Source and Java API

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/UnaryOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/UnaryOps.html)
