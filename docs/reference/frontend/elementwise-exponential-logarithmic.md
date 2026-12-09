<!-- docusaurus
title: Exponentials, logarithms, powers and special functions
-->

# Exponentials, logarithms, powers and special functions

[Elementwise index and shared rules](elementwise.md) · [Dtype promotion and broadcasting](concepts.md#promotion)

Use the unary methods for same-shape, same-dtype floating results. [`pow`](#pow) also accepts a second tensor or an exact scalar exponent.

| API | Mathematical output | Local derivative with respect to x |
| --- | --- | --- |
| [`exp`](#exp), [`expm1`](#expm1) | $e^x$, $e^x-1$ | $e^x$ |
| [`log`](#log), [`log1p`](#log1p) | $\log x$, $\log(1+x)$ | $1/x$, $1/(1+x)$ |
| [`sqrt`](#sqrt), [`rsqrt`](#rsqrt) | $\sqrt{x}$, $x^{-1/2}$ | $1/(2\sqrt{x})$, $-1/(2x^{3/2})$ |
| [`erf`](#erf) | $\frac{2}{\sqrt\pi}\int_0^x e^{-u^2}du$ | $2e^{-x^2}/\sqrt\pi$ |
| [`pow`](#pow) | $x^z$ | $zx^{z-1}$; exponent derivative $x^z\log x$ |

**Real domains:** construction does not test the values passed to `log` or `pow`. A negative base has no real exponent derivative, even when a particular integral-valued exponent gives a finite forward output. The square-root derivative is singular at zero.

## Operations

### `erf` {#erf}

Applies the error function.

<ApiExample file="FrontendExamples.java" region="opErf" />

**UnaryOps**

```java
Tensor erf(Tensor input)
```

**Tensor**

```java
Tensor erf()
```

### `exp` {#exp}

Returns the natural exponential.

<ApiExample file="FrontendExamples.java" region="opExp" />

**UnaryOps**

```java
Tensor exp(Tensor input)
```

**Tensor**

```java
Tensor exp()
```

### `expm1` {#expm1}

Use for $e^x-1$ rather than subtracting one from an already rounded `exp` result.

<ApiExample file="FrontendExamples.java" region="opExpm1" />

**UnaryOps**

```java
Tensor expm1(Tensor input)
```

**Tensor**

```java
Tensor expm1()
```

### `log` {#log}

Returns the natural logarithm.

<ApiExample file="FrontendExamples.java" region="opLog" />

**UnaryOps**

```java
Tensor log(Tensor input)
```

**Tensor**

```java
Tensor log()
```

### `log1p` {#log1p}

Use for $\log(1+x)$ rather than applying `log` after a separate addition of one.

<ApiExample file="FrontendExamples.java" region="opLog1p" />

**UnaryOps**

```java
Tensor log1p(Tensor input)
```

**Tensor**

```java
Tensor log1p()
```

### `pow` {#pow}

The receiver or `left` is the base; `right` or `value` is the exponent. Two floating tensors promote and broadcast. A `ScalarValue` must match the input dtype exactly; the `double` overload requires FLOAT64 input.

<ApiExample file="FrontendExamples.java" region="opPow" />

**ScalarOps**

```java
Tensor pow(Tensor input, ScalarValue value)
Tensor pow(Tensor input, double value)
```

**BinaryOps**

```java
Tensor pow(Tensor left, Tensor right)
```

**Tensor**

```java
Tensor pow(Tensor right)
Tensor pow(ScalarValue value)
Tensor pow(double value)
```

### `rsqrt` {#rsqrt}

Returns the reciprocal square root.

<ApiExample file="FrontendExamples.java" region="opRsqrt" />

**UnaryOps**

```java
Tensor rsqrt(Tensor input)
```

**Tensor**

```java
Tensor rsqrt()
```

### `sqrt` {#sqrt}

Returns the principal square root.

<ApiExample file="FrontendExamples.java" region="opSqrt" />

**UnaryOps**

```java
Tensor sqrt(Tensor input)
```

**Tensor**

```java
Tensor sqrt()
```

## Source and Java API

| Form | Implementation | Java API and exceptions |
| --- | --- | --- |
| Unary functions | [UnaryOps](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/UnaryOps.java) | [UnaryOps](/api/java/io/github/pho001/synaptik/tensor/ops/UnaryOps.html) |
| Scalar exponent | [ScalarOps](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/ScalarOps.java) | [ScalarOps](/api/java/io/github/pho001/synaptik/tensor/ops/ScalarOps.html) |
| Tensor exponent | [BinaryOps](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/BinaryOps.java) | [BinaryOps](/api/java/io/github/pho001/synaptik/tensor/ops/BinaryOps.html) |
