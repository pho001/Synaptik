<!-- docusaurus
title: Arithmetic and clipping
-->

# Arithmetic and clipping

[Elementwise index and shared rules](elementwise.md) · [Dtype promotion and broadcasting](concepts.md#promotion)

| If you need… | Use | Supported input |
| --- | --- | --- |
| Add, subtract, or multiply pointwise | [`add`](#add), [`sub`](#sub), [`mul`](#mul) | Floating or signed integral |
| Divide pointwise or take a reciprocal | [`div`](#div), [`reciprocal`](#reciprocal) | Floating |
| Negate or take absolute values | [`neg`](#neg), [`abs`](#abs) | `neg`: floating or signed integral; `abs`: floating |
| Choose one of two values at each position | [`minimum`](#minimum), [`maximum`](#maximum) | Floating or signed integral |
| Clip to one bound or to an interval | [`clampMin`](#clampMin), [`clampMax`](#clampMax), [`clamp`](#clamp) | One bound: floating or signed integral; both bounds: floating |

**Tensor operands:** `left` (the fluent receiver) and `right` use same-category numeric promotion and right-aligned broadcasting. Use reduction [`min` or `max`](reductions-aggregations.md) for an extremum along an axis instead of comparing two operands pointwise.

**Scalar operands:** `value`, `minValue`, and `maxValue` must match the `input` dtype exactly. A `double` wraps FLOAT64 and requires FLOAT64 input; for FLOAT32, pass an explicit `ScalarValue.float32(...)`.

### Formulas and edge cases

| API | Mathematical output | Local derivative with respect to x |
| --- | --- | --- |
| add, sub | $x+z$, $x-z$ | $1$, $1$ (right derivative $1,-1$) |
| mul, div | $xz$, $x/z$ | $z$, $1/z$ (right derivative $x,-x/z^2$) |
| neg, reciprocal | $-x$, $1/x$ | $-1$, $-1/x^2$ |

- **Absolute value:** `abs` chooses derivative zero at zero.

- **Extremum ties:** `minimum` and `maximum` split the floating cotangent equally at an equality tie; otherwise only the selected operand receives it. A scalar boundary likewise has half weight.
- **Clipping:** `clamp(x,l,u)=min(max(x,l),u)`. One endpoint has half weight; coincident bounds have successive half weights.

<ApiExample file="FrontendExamples.java" region="elementwise" />

## Operations

### `abs` {#abs}

Returns floating absolute values.

<ApiExample file="FrontendExamples.java" region="opAbs" />

**UnaryOps**

```java
Tensor abs(Tensor input)
```

**Tensor**

```java
Tensor abs()
```

### `add` {#add}

Adds the right operand or scalar value to the input.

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

### `clamp` {#clamp}

Pass both a lower bound (`minValue`) and an upper bound (`maxValue`).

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

### `clampMax` {#clampMax}

Pass only `maxValue` to clip values above that bound.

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

### `clampMin` {#clampMin}

Pass only `minValue` to clip values below that bound.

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

### `div` {#div}

Divides the left operand by the right operand or scalar value. Construction does not check for zero denominators.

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

### `maximum` {#maximum}

Selects the larger of two values at each position.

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

### `minimum` {#minimum}

Selects the smaller of two values at each position.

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

### `mul` {#mul}

Multiplies each input value by the corresponding right-hand value or by the scalar.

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

### `neg` {#neg}

Negates each value, preserving shape and dtype. Signed-integer negation is modular; BOOL is rejected.

<ApiExample file="FrontendExamples.java" region="opNeg" />

**UnaryOps**

```java
Tensor neg(Tensor input)
```

**Tensor**

```java
Tensor neg()
```

### `reciprocal` {#reciprocal}

Returns the floating reciprocal. Construction does not check for zero input values.

<ApiExample file="FrontendExamples.java" region="opReciprocal" />

**UnaryOps**

```java
Tensor reciprocal(Tensor input)
```

**Tensor**

```java
Tensor reciprocal()
```

### `sub` {#sub}

Subtracts the right operand or scalar value from the input.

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

## Source and Java API

| Form | Implementation | Java API and exceptions |
| --- | --- | --- |
| Unary | [UnaryOps](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/UnaryOps.java) | [UnaryOps](/api/java/io/github/pho001/synaptik/tensor/ops/UnaryOps.html) |
| Tensor pair | [BinaryOps](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/BinaryOps.java) | [BinaryOps](/api/java/io/github/pho001/synaptik/tensor/ops/BinaryOps.html) |
| Scalar operand | [ScalarOps](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/ScalarOps.java) | [ScalarOps](/api/java/io/github/pho001/synaptik/tensor/ops/ScalarOps.html) |
