<!-- docusaurus
title: Elementwise arithmetic, predicates and activations
-->

# Elementwise arithmetic, predicates and activations

Read [dtype/promotion and broadcasting](concepts.md#promotion) first. Unless stated otherwise, floating unary operations preserve shape and dtype, arithmetic tensor pairs use same-category numeric promotion and right-aligned broadcasting, and explicit scalar parameters must match the input dtype. BOOL is not numeric. `abs`, even though mathematically meaningful for integers, is currently floating-only; `neg` also accepts signed integers. Integral add/subtract/multiply/negation use fixed-width modular arithmetic, not checked Java overflow.

Logical `logicalAnd` and `logicalOr` require two BOOL operands and apply right-aligned shape broadcasting without numeric promotion; their result is BOOL. `logicalNot` requires one BOOL operand and preserves its shape. Numeric values are not implicitly converted into truth values.

For real input $x$, second operand $z$, output $y$ and incoming cotangent $g$, reverse mode multiplies $g$ by the local derivative below and reduces any broadcast dimensions back to the input shape. These equations describe the real-valued domain; finite dtype arithmetic can overflow, underflow or produce NaN. Construction does not scan values to reject `log(-1)`, division by zero, or an out-of-domain power.

| API | Mathematical output | Local derivative with respect to x |
| --- | --- | --- |
| add, sub | $x+z$, $x-z$ | $1$, $1$ (right derivative $1,-1$) |
| mul, div | $xz$, $x/z$ | $z$, $1/z$ (right derivative $x,-x/z^2$) |
| neg, reciprocal | $-x$, $1/x$ | $-1$, $-1/x^2$ |
| exp, expm1 | $e^x$, $e^x-1$ | $e^x$ |
| log, log1p | $\log x$, $\log(1+x)$ | $1/x$, $1/(1+x)$ |
| sqrt, rsqrt | $\sqrt{x}$, $x^{-1/2}$ | $1/(2\sqrt{x})$, $-1/(2x^{3/2})$ |
| sin, cos | $\sin x$, $\cos x$ (radians) | $\cos x$, $-\sin x$ |
| erf | $\frac{2}{\sqrt\pi}\int_0^x e^{-u^2}du$ | $2e^{-x^2}/\sqrt\pi$ |
| pow | $x^z$ | $zx^{z-1}$; exponent derivative $x^z\log x$ |
| sigmoid | $\sigma(x)=1/(1+e^{-x})$ | $\sigma(x)(1-\sigma(x))$ |
| tanh | $\tanh x$ | $1-y^2$ |
| silu | $x\sigma(x)$ | $\sigma(x)[1+x(1-\sigma(x))]$ |

GELU is $x\Phi(x)$, where $\Phi(x)=(1+\operatorname{erf}(x/\sqrt2))/2$ is the normal CDF; its derivative is $\Phi(x)+x\phi(x)$ with $\phi(x)=e^{-x^2/2}/\sqrt{2\pi}$. `geluTanhApproximation` instead uses $x[1+\tanh(\sqrt{2/\pi}(x+0.044715x^3))]/2$ and differentiates that expression. These are distinct API sites, not precision flags on one formula.

## Nonsmooth choices and selection

- `abs` chooses derivative zero at zero; `relu` chooses zero for $x\le0$ and one otherwise.
- `minimum`/`maximum` send half the cotangent to each operand at an equality tie. Away from ties only the selected operand receives it. The scalar forms likewise select half at the boundary.
- `clamp(x,l,u)=min(max(x,l),u)`. Its derivative follows both extrema choices: a single endpoint has half weight; coincident lower/upper bounds have successive half weights.
- `floor`, `ceil`, and `sign` return zero symbolic local derivatives; the mathematical functions are discontinuous at their transition points.
- Numeric comparisons (`greaterThan`, `greaterOrEqual`, `lessThan`, `lessOrEqual`, `equalTo`, `notEqualTo`) return broadcast BOOL and do not propagate gradients. They accept numeric categories, not BOOL equality. `logicalAnd`/`logicalOr`/`logicalNot` are the separate BOOL operators.
- `isFinite`/`isNaN`/`isInf` require floating input and return same-shape BOOL; they are not Java-side inspections of a tensor.
- `where(condition,ifTrue,ifFalse)` accepts BOOL condition and floating branches with floating promotion; all three domains broadcast. Gradients route to the selected branch only. This is elementwise selection, not a structured control-flow guarantee that an unselected subgraph is never computed.

<ApiExample file="FrontendExamples.java" region="elementwise" />

## Numerical and implementation qualifications

See [ElementwiseInference](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/operation/ElementwiseInference.java), [UnaryOps](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/UnaryOps.java), [BinaryOps](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/BinaryOps.java), [ScalarOps](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/ScalarOps.java), and [ElementwiseVjpRules](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/autograd/ElementwiseVjpRules.java). NaN comparisons, signed zeros, elementary-function approximations and exceptional arithmetic are backend contracts, not universal Java `Math` equivalence. Negative-base power has no real exponent derivative; do not infer differentiability merely because a particular integral-valued exponent gives a finite forward output.

## Complete operation and overload catalogue
The signatures below include the fluent `Tensor` facade and the equivalent public factory forms. In a fluent signature the receiver is the input (or query/table/base) operand; in a static form that operand is explicit. Family rules above, the operation description below, and each parameter table apply together. Construction errors concern metadata/configuration; runtime value-domain and backend requirements still apply.


### `abs` {#abs}

Describes floating absolute value; autograd chooses derivative zero at zero.

<ApiExample file="FrontendExamples.java" region="opAbs" />

**UnaryOps**

```java
Tensor abs(Tensor input)
```

**Tensor**

```java
Tensor abs()
```

| Parameter | Meaning |
| --- | --- |
| `input` | symbolic data operand; its dtype/shape must meet this operation family contract |

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/UnaryOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/UnaryOps.html)


### `add` {#add}

Describes elementwise addition with same-category numeric promotion and right-aligned broadcasting for tensor operands.

<ApiExample file="FrontendExamples.java" region="opAdd" />

**ScalarOps**

```java
Tensor add(Tensor input, ScalarValue value)
Tensor add(Tensor input, double value)
```

**BinaryOps**

```java
Tensor add(Tensor left, Tensor right)
```

**Tensor**

```java
Tensor add(Tensor right)
Tensor add(ScalarValue value)
Tensor add(double value)
```

| Parameter | Meaning |
| --- | --- |
| `input` | symbolic data operand; its dtype/shape must meet this operation family contract |
| `value` | scalar operand whose dtype must exactly match input; a Java double wraps FLOAT64 and requires FLOAT64 input |
| `left` | ordered left-hand numeric operand; tensor-pair promotion and broadcasting apply where specified |
| `right` | ordered right-hand tensor operand, with dtype and shape compatibility required by this operation |

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/ScalarOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/ScalarOps.html)


### `cast` {#cast}

Inserts an explicit same-shape dtype conversion, including same-dtype requests; only floating-to-floating crossings propagate gradients.

<ApiExample file="FrontendExamples.java" region="opCast" />

**UnaryOps**

```java
Tensor cast(Tensor input, DataType targetDataType)
```

**Tensor**

```java
Tensor cast(DataType targetDataType)
```

| Parameter | Meaning |
| --- | --- |
| `input` | symbolic data operand; its dtype/shape must meet this operation family contract |
| `targetDataType` | non-null logical dtype of each converted element |

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/UnaryOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/UnaryOps.html)


### `ceil` {#ceil}

Rounds floating values toward positive infinity; autograd chooses an identically zero derivative.

<ApiExample file="FrontendExamples.java" region="opCeil" />

**UnaryOps**

```java
Tensor ceil(Tensor input)
```

**Tensor**

```java
Tensor ceil()
```

| Parameter | Meaning |
| --- | --- |
| `input` | symbolic data operand; its dtype/shape must meet this operation family contract |

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/UnaryOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/UnaryOps.html)


### `clamp` {#clamp}

Clips floating values between two bounds; endpoint derivatives follow successive half-tie extrema rules.

<ApiExample file="FrontendExamples.java" region="opClamp" />

**ScalarOps**

```java
Tensor clamp(Tensor input, ScalarValue minValue, ScalarValue maxValue)
Tensor clamp(Tensor input, double minValue, double maxValue)
```

**Tensor**

```java
Tensor clamp(ScalarValue minValue, ScalarValue maxValue)
Tensor clamp(double minValue, double maxValue)
```

| Parameter | Meaning |
| --- | --- |
| `input` | symbolic data operand; its dtype/shape must meet this operation family contract |
| `minValue` | lower clipping bound, exactly matching input dtype; double wraps FLOAT64 and requires FLOAT64 input |
| `maxValue` | upper clipping bound, exactly matching input dtype; double wraps FLOAT64 and requires FLOAT64 input |

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/ScalarOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/ScalarOps.html)


### `clampMax` {#clampMax}

Clips numeric values above a dtype-matching bound; floating autograd chooses derivative one half at the boundary. Explicit ScalarValue also supports signed integral input; the double form requires FLOAT64.

<ApiExample file="FrontendExamples.java" region="opClampMax" />

**ScalarOps**

```java
Tensor clampMax(Tensor input, ScalarValue maxValue)
Tensor clampMax(Tensor input, double maxValue)
```

**Tensor**

```java
Tensor clampMax(ScalarValue maxValue)
Tensor clampMax(double maxValue)
```

| Parameter | Meaning |
| --- | --- |
| `input` | symbolic data operand; its dtype/shape must meet this operation family contract |
| `maxValue` | upper clipping bound, exactly matching input dtype; double wraps FLOAT64 and requires FLOAT64 input |

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/ScalarOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/ScalarOps.html)


### `clampMin` {#clampMin}

Clips numeric values below a dtype-matching bound; floating autograd chooses derivative one half at the boundary. Explicit ScalarValue also supports signed integral input; the double form requires FLOAT64.

<ApiExample file="FrontendExamples.java" region="opClampMin" />

**ScalarOps**

```java
Tensor clampMin(Tensor input, ScalarValue minValue)
Tensor clampMin(Tensor input, double minValue)
```

**Tensor**

```java
Tensor clampMin(ScalarValue minValue)
Tensor clampMin(double minValue)
```

| Parameter | Meaning |
| --- | --- |
| `input` | symbolic data operand; its dtype/shape must meet this operation family contract |
| `minValue` | lower clipping bound, exactly matching input dtype; double wraps FLOAT64 and requires FLOAT64 input |

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/ScalarOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/ScalarOps.html)


### `cos` {#cos}

Describes floating cosine in radians with local derivative negative sine.

<ApiExample file="FrontendExamples.java" region="opCos" />

**UnaryOps**

```java
Tensor cos(Tensor input)
```

**Tensor**

```java
Tensor cos()
```

| Parameter | Meaning |
| --- | --- |
| `input` | symbolic data operand; its dtype/shape must meet this operation family contract |

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/UnaryOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/UnaryOps.html)


### `div` {#div}

Describes floating elementwise division with promoted, broadcast tensor operands; runtime zero denominators are not checked during construction.

<ApiExample file="FrontendExamples.java" region="opDiv" />

**ScalarOps**

```java
Tensor div(Tensor input, ScalarValue value)
Tensor div(Tensor input, double value)
```

**BinaryOps**

```java
Tensor div(Tensor left, Tensor right)
```

**Tensor**

```java
Tensor div(Tensor right)
Tensor div(ScalarValue value)
Tensor div(double value)
```

| Parameter | Meaning |
| --- | --- |
| `input` | symbolic data operand; its dtype/shape must meet this operation family contract |
| `value` | scalar operand whose dtype must exactly match input; a Java double wraps FLOAT64 and requires FLOAT64 input |
| `left` | ordered left-hand numeric operand; tensor-pair promotion and broadcasting apply where specified |
| `right` | ordered right-hand tensor operand, with dtype and shape compatibility required by this operation |

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/ScalarOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/ScalarOps.html)


### `equalTo` {#equalTo}

Describes numeric equality comparison after same-category promotion and broadcasting, returning nondifferentiable BOOL.

<ApiExample file="FrontendExamples.java" region="opEqualTo" />

**ComparisonOps**

```java
Tensor equalTo(Tensor left, Tensor right)
```

**Tensor**

```java
Tensor equalTo(Tensor right)
```

| Parameter | Meaning |
| --- | --- |
| `left` | ordered left-hand numeric operand; tensor-pair promotion and broadcasting apply where specified |
| `right` | ordered right-hand tensor operand, with dtype and shape compatibility required by this operation |

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/ComparisonOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/ComparisonOps.html)


### `erf` {#erf}

Describes floating error function with derivative 2*exp(-x*x)/sqrt(pi).

<ApiExample file="FrontendExamples.java" region="opErf" />

**UnaryOps**

```java
Tensor erf(Tensor input)
```

**Tensor**

```java
Tensor erf()
```

| Parameter | Meaning |
| --- | --- |
| `input` | symbolic data operand; its dtype/shape must meet this operation family contract |

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/UnaryOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/UnaryOps.html)


### `exp` {#exp}

Describes floating natural exponential with derivative exp(x).

<ApiExample file="FrontendExamples.java" region="opExp" />

**UnaryOps**

```java
Tensor exp(Tensor input)
```

**Tensor**

```java
Tensor exp()
```

| Parameter | Meaning |
| --- | --- |
| `input` | symbolic data operand; its dtype/shape must meet this operation family contract |

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/UnaryOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/UnaryOps.html)


### `expm1` {#expm1}

Describes floating exp(x)-1 with derivative exp(x).

<ApiExample file="FrontendExamples.java" region="opExpm1" />

**UnaryOps**

```java
Tensor expm1(Tensor input)
```

**Tensor**

```java
Tensor expm1()
```

| Parameter | Meaning |
| --- | --- |
| `input` | symbolic data operand; its dtype/shape must meet this operation family contract |

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/UnaryOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/UnaryOps.html)


### `floor` {#floor}

Rounds floating values toward negative infinity; autograd chooses an identically zero derivative.

<ApiExample file="FrontendExamples.java" region="opFloor" />

**UnaryOps**

```java
Tensor floor(Tensor input)
```

**Tensor**

```java
Tensor floor()
```

| Parameter | Meaning |
| --- | --- |
| `input` | symbolic data operand; its dtype/shape must meet this operation family contract |

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/UnaryOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/UnaryOps.html)


### `gelu` {#gelu}

Describes Gaussian error linear activation x*(1+erf(x/sqrt(2)))/2, not its tanh approximation.

<ApiExample file="FrontendExamples.java" region="opGelu" />

**UnaryOps**

```java
Tensor gelu(Tensor input)
```

**Tensor**

```java
Tensor gelu()
```

| Parameter | Meaning |
| --- | --- |
| `input` | symbolic data operand; its dtype/shape must meet this operation family contract |

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/UnaryOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/UnaryOps.html)


### `geluTanhApproximation` {#geluTanhApproximation}

Describes GELU using the tanh approximation with cubic coefficient 0.044715; autograd differentiates this approximation.

<ApiExample file="FrontendExamples.java" region="opGeluTanhApproximation" />

**UnaryOps**

```java
Tensor geluTanhApproximation(Tensor input)
```

**Tensor**

```java
Tensor geluTanhApproximation()
```

| Parameter | Meaning |
| --- | --- |
| `input` | symbolic data operand; its dtype/shape must meet this operation family contract |

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/UnaryOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/UnaryOps.html)


### `greaterOrEqual` {#greaterOrEqual}

Describes numeric greater-than-or-equal comparison after same-category promotion and broadcasting, returning nondifferentiable BOOL.

<ApiExample file="FrontendExamples.java" region="opGreaterOrEqual" />

**ComparisonOps**

```java
Tensor greaterOrEqual(Tensor left, Tensor right)
```

**Tensor**

```java
Tensor greaterOrEqual(Tensor right)
```

| Parameter | Meaning |
| --- | --- |
| `left` | ordered left-hand numeric operand; tensor-pair promotion and broadcasting apply where specified |
| `right` | ordered right-hand tensor operand, with dtype and shape compatibility required by this operation |

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/ComparisonOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/ComparisonOps.html)


### `greaterThan` {#greaterThan}

Describes numeric greater-than comparison after same-category promotion and broadcasting, returning nondifferentiable BOOL.

<ApiExample file="FrontendExamples.java" region="opGreaterThan" />

**ComparisonOps**

```java
Tensor greaterThan(Tensor left, Tensor right)
```

**Tensor**

```java
Tensor greaterThan(Tensor right)
```

| Parameter | Meaning |
| --- | --- |
| `left` | ordered left-hand numeric operand; tensor-pair promotion and broadcasting apply where specified |
| `right` | ordered right-hand tensor operand, with dtype and shape compatibility required by this operation |

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/ComparisonOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/ComparisonOps.html)


### `isFinite` {#isFinite}

Tests floating elements for neither NaN nor infinity, returning same-shape BOOL with no gradient through the predicate.

<ApiExample file="FrontendExamples.java" region="opIsFinite" />

**UnaryOps**

```java
Tensor isFinite(Tensor input)
```

**Tensor**

```java
Tensor isFinite()
```

| Parameter | Meaning |
| --- | --- |
| `input` | symbolic data operand; its dtype/shape must meet this operation family contract |

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/UnaryOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/UnaryOps.html)


### `isInf` {#isInf}

Tests floating elements for either signed infinity, returning same-shape BOOL with no gradient through the predicate.

<ApiExample file="FrontendExamples.java" region="opIsInf" />

**UnaryOps**

```java
Tensor isInf(Tensor input)
```

**Tensor**

```java
Tensor isInf()
```

| Parameter | Meaning |
| --- | --- |
| `input` | symbolic data operand; its dtype/shape must meet this operation family contract |

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/UnaryOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/UnaryOps.html)


### `isNaN` {#isNaN}

Tests floating elements for NaN, returning same-shape BOOL with no gradient through the predicate.

<ApiExample file="FrontendExamples.java" region="opIsNaN" />

**UnaryOps**

```java
Tensor isNaN(Tensor input)
```

**Tensor**

```java
Tensor isNaN()
```

| Parameter | Meaning |
| --- | --- |
| `input` | symbolic data operand; its dtype/shape must meet this operation family contract |

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/UnaryOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/UnaryOps.html)


### `lessOrEqual` {#lessOrEqual}

Describes numeric less-than-or-equal comparison after same-category promotion and broadcasting, returning nondifferentiable BOOL.

<ApiExample file="FrontendExamples.java" region="opLessOrEqual" />

**ComparisonOps**

```java
Tensor lessOrEqual(Tensor left, Tensor right)
```

**Tensor**

```java
Tensor lessOrEqual(Tensor right)
```

| Parameter | Meaning |
| --- | --- |
| `left` | ordered left-hand numeric operand; tensor-pair promotion and broadcasting apply where specified |
| `right` | ordered right-hand tensor operand, with dtype and shape compatibility required by this operation |

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/ComparisonOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/ComparisonOps.html)


### `lessThan` {#lessThan}

Describes numeric less-than comparison after same-category promotion and broadcasting, returning nondifferentiable BOOL.

<ApiExample file="FrontendExamples.java" region="opLessThan" />

**ComparisonOps**

```java
Tensor lessThan(Tensor left, Tensor right)
```

**Tensor**

```java
Tensor lessThan(Tensor right)
```

| Parameter | Meaning |
| --- | --- |
| `left` | ordered left-hand numeric operand; tensor-pair promotion and broadcasting apply where specified |
| `right` | ordered right-hand tensor operand, with dtype and shape compatibility required by this operation |

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/ComparisonOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/ComparisonOps.html)


### `log` {#log}

Describes floating natural logarithm with derivative 1/x; runtime domain validity is not checked.

<ApiExample file="FrontendExamples.java" region="opLog" />

**UnaryOps**

```java
Tensor log(Tensor input)
```

**Tensor**

```java
Tensor log()
```

| Parameter | Meaning |
| --- | --- |
| `input` | symbolic data operand; its dtype/shape must meet this operation family contract |

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/UnaryOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/UnaryOps.html)


### `log1p` {#log1p}

Describes floating log(1+x) with derivative 1/(1+x).

<ApiExample file="FrontendExamples.java" region="opLog1p" />

**UnaryOps**

```java
Tensor log1p(Tensor input)
```

**Tensor**

```java
Tensor log1p()
```

| Parameter | Meaning |
| --- | --- |
| `input` | symbolic data operand; its dtype/shape must meet this operation family contract |

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/UnaryOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/UnaryOps.html)


### `logicalAnd` {#logicalAnd}

Describes broadcast BOOL conjunction, which is nondifferentiable.

<ApiExample file="FrontendExamples.java" region="opLogicalAnd" />

**LogicalOps**

```java
Tensor logicalAnd(Tensor left, Tensor right)
```

**Tensor**

```java
Tensor logicalAnd(Tensor right)
```

| Parameter | Meaning |
| --- | --- |
| `left` | left BOOL operand; right-aligned broadcasting applies, without numeric promotion |
| `right` | right BOOL operand, broadcast-compatible with left; output dtype is BOOL |

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/LogicalOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/LogicalOps.html)


### `logicalNot` {#logicalNot}

Describes same-shape BOOL negation, which is nondifferentiable.

<ApiExample file="FrontendExamples.java" region="opLogicalNot" />

**LogicalOps**

```java
Tensor logicalNot(Tensor input)
```

**Tensor**

```java
Tensor logicalNot()
```

| Parameter | Meaning |
| --- | --- |
| `input` | BOOL operand; output preserves its shape and dtype, without numeric promotion |

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/LogicalOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/LogicalOps.html)


### `logicalOr` {#logicalOr}

Describes broadcast BOOL disjunction, which is nondifferentiable.

<ApiExample file="FrontendExamples.java" region="opLogicalOr" />

**LogicalOps**

```java
Tensor logicalOr(Tensor left, Tensor right)
```

**Tensor**

```java
Tensor logicalOr(Tensor right)
```

| Parameter | Meaning |
| --- | --- |
| `left` | left BOOL operand; right-aligned broadcasting applies, without numeric promotion |
| `right` | right BOOL operand, broadcast-compatible with left; output dtype is BOOL |

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/LogicalOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/LogicalOps.html)


### `maximum` {#maximum}

Selects elementwise numeric maxima; floating gradients split equally at equal operands.

<ApiExample file="FrontendExamples.java" region="opMaximum" />

**ScalarOps**

```java
Tensor maximum(Tensor input, ScalarValue value)
Tensor maximum(Tensor input, double value)
```

**BinaryOps**

```java
Tensor maximum(Tensor left, Tensor right)
```

**Tensor**

```java
Tensor maximum(Tensor right)
Tensor maximum(ScalarValue value)
Tensor maximum(double value)
```

| Parameter | Meaning |
| --- | --- |
| `input` | symbolic data operand; its dtype/shape must meet this operation family contract |
| `value` | scalar operand whose dtype must exactly match input; a Java double wraps FLOAT64 and requires FLOAT64 input |
| `left` | ordered left-hand numeric operand; tensor-pair promotion and broadcasting apply where specified |
| `right` | ordered right-hand tensor operand, with dtype and shape compatibility required by this operation |

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/ScalarOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/ScalarOps.html)


### `minimum` {#minimum}

Selects elementwise numeric minima; floating gradients split equally at equal operands.

<ApiExample file="FrontendExamples.java" region="opMinimum" />

**ScalarOps**

```java
Tensor minimum(Tensor input, ScalarValue value)
Tensor minimum(Tensor input, double value)
```

**BinaryOps**

```java
Tensor minimum(Tensor left, Tensor right)
```

**Tensor**

```java
Tensor minimum(Tensor right)
Tensor minimum(ScalarValue value)
Tensor minimum(double value)
```

| Parameter | Meaning |
| --- | --- |
| `input` | symbolic data operand; its dtype/shape must meet this operation family contract |
| `value` | scalar operand whose dtype must exactly match input; a Java double wraps FLOAT64 and requires FLOAT64 input |
| `left` | ordered left-hand numeric operand; tensor-pair promotion and broadcasting apply where specified |
| `right` | ordered right-hand tensor operand, with dtype and shape compatibility required by this operation |

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/ScalarOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/ScalarOps.html)


### `mul` {#mul}

Describes elementwise multiplication with same-category numeric promotion and broadcasting for tensor operands.

<ApiExample file="FrontendExamples.java" region="opMul" />

**ScalarOps**

```java
Tensor mul(Tensor input, ScalarValue value)
Tensor mul(Tensor input, double value)
```

**BinaryOps**

```java
Tensor mul(Tensor left, Tensor right)
```

**Tensor**

```java
Tensor mul(Tensor right)
Tensor mul(ScalarValue value)
Tensor mul(double value)
```

| Parameter | Meaning |
| --- | --- |
| `input` | symbolic data operand; its dtype/shape must meet this operation family contract |
| `value` | scalar operand whose dtype must exactly match input; a Java double wraps FLOAT64 and requires FLOAT64 input |
| `left` | ordered left-hand numeric operand; tensor-pair promotion and broadcasting apply where specified |
| `right` | ordered right-hand tensor operand, with dtype and shape compatibility required by this operation |

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/ScalarOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/ScalarOps.html)


### `neg` {#neg}

Describes floating negation or modular signed-integer negation, preserving dtype and shape; BOOL is rejected.

<ApiExample file="FrontendExamples.java" region="opNeg" />

**UnaryOps**

```java
Tensor neg(Tensor input)
```

**Tensor**

```java
Tensor neg()
```

| Parameter | Meaning |
| --- | --- |
| `input` | symbolic data operand; its dtype/shape must meet this operation family contract |

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/UnaryOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/UnaryOps.html)


### `notEqualTo` {#notEqualTo}

Describes numeric inequality comparison after same-category promotion and broadcasting, returning nondifferentiable BOOL.

<ApiExample file="FrontendExamples.java" region="opNotEqualTo" />

**ComparisonOps**

```java
Tensor notEqualTo(Tensor left, Tensor right)
```

**Tensor**

```java
Tensor notEqualTo(Tensor right)
```

| Parameter | Meaning |
| --- | --- |
| `left` | ordered left-hand numeric operand; tensor-pair promotion and broadcasting apply where specified |
| `right` | ordered right-hand tensor operand, with dtype and shape compatibility required by this operation |

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/ComparisonOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/ComparisonOps.html)


### `pow` {#pow}

Describes floating exponentiation; runtime real-domain validity is not checked and exponent derivatives use log(base).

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

| Parameter | Meaning |
| --- | --- |
| `input` | symbolic data operand; its dtype/shape must meet this operation family contract |
| `value` | scalar operand whose dtype must exactly match input; a Java double wraps FLOAT64 and requires FLOAT64 input |
| `left` | ordered left-hand numeric operand; tensor-pair promotion and broadcasting apply where specified |
| `right` | ordered right-hand tensor operand, with dtype and shape compatibility required by this operation |

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/ScalarOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/ScalarOps.html)


### `reciprocal` {#reciprocal}

Describes floating 1/x with derivative -1/(x*x); runtime zero values are not checked.

<ApiExample file="FrontendExamples.java" region="opReciprocal" />

**UnaryOps**

```java
Tensor reciprocal(Tensor input)
```

**Tensor**

```java
Tensor reciprocal()
```

| Parameter | Meaning |
| --- | --- |
| `input` | symbolic data operand; its dtype/shape must meet this operation family contract |

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/UnaryOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/UnaryOps.html)


### `relu` {#relu}

Describes floating max(x,0), with derivative one only for strictly positive x and zero at zero.

<ApiExample file="FrontendExamples.java" region="opRelu" />

**UnaryOps**

```java
Tensor relu(Tensor input)
```

**Tensor**

```java
Tensor relu()
```

| Parameter | Meaning |
| --- | --- |
| `input` | symbolic data operand; its dtype/shape must meet this operation family contract |

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/UnaryOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/UnaryOps.html)


### `rsqrt` {#rsqrt}

Describes floating reciprocal square root with derivative -1/(2*x*sqrt(x)).

<ApiExample file="FrontendExamples.java" region="opRsqrt" />

**UnaryOps**

```java
Tensor rsqrt(Tensor input)
```

**Tensor**

```java
Tensor rsqrt()
```

| Parameter | Meaning |
| --- | --- |
| `input` | symbolic data operand; its dtype/shape must meet this operation family contract |

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/UnaryOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/UnaryOps.html)


### `sigmoid` {#sigmoid}

Describes floating logistic activation 1/(1+exp(-x)), with derivative y*(1-y).

<ApiExample file="FrontendExamples.java" region="opSigmoid" />

**UnaryOps**

```java
Tensor sigmoid(Tensor input)
```

**Tensor**

```java
Tensor sigmoid()
```

| Parameter | Meaning |
| --- | --- |
| `input` | symbolic data operand; its dtype/shape must meet this operation family contract |

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/UnaryOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/UnaryOps.html)


### `sign` {#sign}

Describes floating sign values; autograd chooses an identically zero derivative.

<ApiExample file="FrontendExamples.java" region="opSign" />

**UnaryOps**

```java
Tensor sign(Tensor input)
```

**Tensor**

```java
Tensor sign()
```

| Parameter | Meaning |
| --- | --- |
| `input` | symbolic data operand; its dtype/shape must meet this operation family contract |

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/UnaryOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/UnaryOps.html)


### `silu` {#silu}

Describes floating x*sigmoid(x), with derivative sigmoid(x)*(1+x*(1-sigmoid(x))).

<ApiExample file="FrontendExamples.java" region="opSilu" />

**UnaryOps**

```java
Tensor silu(Tensor input)
```

**Tensor**

```java
Tensor silu()
```

| Parameter | Meaning |
| --- | --- |
| `input` | symbolic data operand; its dtype/shape must meet this operation family contract |

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/UnaryOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/UnaryOps.html)


### `sin` {#sin}

Describes floating sine in radians with local derivative cosine.

<ApiExample file="FrontendExamples.java" region="opSin" />

**UnaryOps**

```java
Tensor sin(Tensor input)
```

**Tensor**

```java
Tensor sin()
```

| Parameter | Meaning |
| --- | --- |
| `input` | symbolic data operand; its dtype/shape must meet this operation family contract |

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/UnaryOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/UnaryOps.html)


### `sqrt` {#sqrt}

Describes floating principal square root with derivative 1/(2*sqrt(x)), singular at zero.

<ApiExample file="FrontendExamples.java" region="opSqrt" />

**UnaryOps**

```java
Tensor sqrt(Tensor input)
```

**Tensor**

```java
Tensor sqrt()
```

| Parameter | Meaning |
| --- | --- |
| `input` | symbolic data operand; its dtype/shape must meet this operation family contract |

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/UnaryOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/UnaryOps.html)


### `sub` {#sub}

Describes ordered elementwise subtraction with same-category numeric promotion and broadcasting for tensor operands.

<ApiExample file="FrontendExamples.java" region="opSub" />

**ScalarOps**

```java
Tensor sub(Tensor input, ScalarValue value)
Tensor sub(Tensor input, double value)
```

**BinaryOps**

```java
Tensor sub(Tensor left, Tensor right)
```

**Tensor**

```java
Tensor sub(Tensor right)
Tensor sub(ScalarValue value)
Tensor sub(double value)
```

| Parameter | Meaning |
| --- | --- |
| `input` | symbolic data operand; its dtype/shape must meet this operation family contract |
| `value` | scalar operand whose dtype must exactly match input; a Java double wraps FLOAT64 and requires FLOAT64 input |
| `left` | ordered left-hand numeric operand; tensor-pair promotion and broadcasting apply where specified |
| `right` | ordered right-hand tensor operand, with dtype and shape compatibility required by this operation |

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/ScalarOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/ScalarOps.html)


### `tanh` {#tanh}

Describes floating hyperbolic tangent with derivative 1-y*y.

<ApiExample file="FrontendExamples.java" region="opTanh" />

**UnaryOps**

```java
Tensor tanh(Tensor input)
```

**Tensor**

```java
Tensor tanh()
```

| Parameter | Meaning |
| --- | --- |
| `input` | symbolic data operand; its dtype/shape must meet this operation family contract |

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/UnaryOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/UnaryOps.html)


### `where` {#where}

Selects floating branch values under a broadcast BOOL condition; gradients route to the selected branch, never to the condition.

<ApiExample file="FrontendExamples.java" region="opWhere" />

**SelectionOps**

```java
Tensor where(Tensor condition, Tensor ifTrue, Tensor ifFalse)
```

**Tensor**

```java
Tensor where(Tensor condition, Tensor ifTrue, Tensor ifFalse)
```

| Parameter | Meaning |
| --- | --- |
| `condition` | BOOL elementwise keep-selection tensor broadcast with both floating branches |
| `ifTrue` | floating values chosen where the broadcast condition is true |
| `ifFalse` | floating values chosen where the broadcast condition is false |

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/SelectionOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/SelectionOps.html)

## Related topics

- [Frontend index and all operation names](index.md)
- [Dtype, shapes, precision and casting](concepts.md)
- [Supporting public API members](support-api.md)
- [Backend constraints](../../backends/index.md)
