<!-- docusaurus
title: Comparisons, predicates and selection
-->

# Comparisons, predicates and selection

[Elementwise index and shared rules](elementwise.md) · [Dtype promotion and broadcasting](concepts.md#promotion)

| If you need… | Use | Output |
| --- | --- | --- |
| Compare two numeric tensors | [`equalTo`](#equalTo), [`notEqualTo`](#notEqualTo), [`lessThan`](#lessThan), [`lessOrEqual`](#lessOrEqual), [`greaterThan`](#greaterThan), [`greaterOrEqual`](#greaterOrEqual) | Nondifferentiable BOOL, after same-category promotion and broadcasting |
| Detect exceptional floating values | [`isFinite`](#isFinite), [`isInf`](#isInf), [`isNaN`](#isNaN) | Same-shape, nondifferentiable BOOL; not Java-side value inspection |
| Combine or invert BOOL tensors | [`logicalAnd`](#logicalAnd), [`logicalOr`](#logicalOr), [`logicalNot`](#logicalNot) | Nondifferentiable BOOL; binary operands broadcast without promotion; `logicalNot` preserves shape |
| Select floating values with a BOOL mask | [`Tensor.where`](#where) | Floating values; branches promote and all three domains broadcast |

Comparisons use ordered `left` and `right` operands and do not accept BOOL, even for equality. Logical operators do not convert numeric values to truth values. In an instance method the receiver is `left` or `input`; `Tensor.where` is static.

**Selection vs. branch execution:** `where` routes gradients only to the selected values, not the condition. It does not promise that an unselected subgraph is never computed; for a single runtime branch use [`If.apply`](random-control.md#if-while).

## Operations

### `equalTo` {#equalTo}

Tests for numeric equality.

<ApiExample file="FrontendExamples.java" region="opEqualTo" />

**ComparisonOps**

```java
Tensor equalTo(Tensor left, Tensor right)
```

**Tensor**

```java
Tensor equalTo(Tensor right)
```

### `greaterOrEqual` {#greaterOrEqual}

Tests for greater than or equal to.

<ApiExample file="FrontendExamples.java" region="opGreaterOrEqual" />

**ComparisonOps**

```java
Tensor greaterOrEqual(Tensor left, Tensor right)
```

**Tensor**

```java
Tensor greaterOrEqual(Tensor right)
```

### `greaterThan` {#greaterThan}

Tests for strictly greater than.

<ApiExample file="FrontendExamples.java" region="opGreaterThan" />

**ComparisonOps**

```java
Tensor greaterThan(Tensor left, Tensor right)
```

**Tensor**

```java
Tensor greaterThan(Tensor right)
```

### `isFinite` {#isFinite}

Tests for neither NaN nor infinity.

<ApiExample file="FrontendExamples.java" region="opIsFinite" />

**UnaryOps**

```java
Tensor isFinite(Tensor input)
```

**Tensor**

```java
Tensor isFinite()
```

### `isInf` {#isInf}

Tests for either signed infinity.

<ApiExample file="FrontendExamples.java" region="opIsInf" />

**UnaryOps**

```java
Tensor isInf(Tensor input)
```

**Tensor**

```java
Tensor isInf()
```

### `isNaN` {#isNaN}

Tests for NaN.

<ApiExample file="FrontendExamples.java" region="opIsNaN" />

**UnaryOps**

```java
Tensor isNaN(Tensor input)
```

**Tensor**

```java
Tensor isNaN()
```

### `lessOrEqual` {#lessOrEqual}

Tests for less than or equal to.

<ApiExample file="FrontendExamples.java" region="opLessOrEqual" />

**ComparisonOps**

```java
Tensor lessOrEqual(Tensor left, Tensor right)
```

**Tensor**

```java
Tensor lessOrEqual(Tensor right)
```

### `lessThan` {#lessThan}

Tests for strictly less than.

<ApiExample file="FrontendExamples.java" region="opLessThan" />

**ComparisonOps**

```java
Tensor lessThan(Tensor left, Tensor right)
```

**Tensor**

```java
Tensor lessThan(Tensor right)
```

### `logicalAnd` {#logicalAnd}

Returns true where both operands are true.

<ApiExample file="FrontendExamples.java" region="opLogicalAnd" />

**LogicalOps**

```java
Tensor logicalAnd(Tensor left, Tensor right)
```

**Tensor**

```java
Tensor logicalAnd(Tensor right)
```

### `logicalNot` {#logicalNot}

Inverts each BOOL value.

<ApiExample file="FrontendExamples.java" region="opLogicalNot" />

**LogicalOps**

```java
Tensor logicalNot(Tensor input)
```

**Tensor**

```java
Tensor logicalNot()
```

### `logicalOr` {#logicalOr}

Returns true where either operand is true.

<ApiExample file="FrontendExamples.java" region="opLogicalOr" />

**LogicalOps**

```java
Tensor logicalOr(Tensor left, Tensor right)
```

**Tensor**

```java
Tensor logicalOr(Tensor right)
```

### `notEqualTo` {#notEqualTo}

Tests for numeric inequality.

<ApiExample file="FrontendExamples.java" region="opNotEqualTo" />

**ComparisonOps**

```java
Tensor notEqualTo(Tensor left, Tensor right)
```

**Tensor**

```java
Tensor notEqualTo(Tensor right)
```

### `where` {#where}

Takes values from `ifTrue` where `condition` is true and from `ifFalse` otherwise.

<ApiExample file="FrontendExamples.java" region="opWhere" />

**SelectionOps**

```java
Tensor where(Tensor condition, Tensor ifTrue, Tensor ifFalse)
```

**Tensor**

```java
Tensor where(Tensor condition, Tensor ifTrue, Tensor ifFalse)
```

## Source and Java API

| Family | Implementation | Java API and exceptions |
| --- | --- | --- |
| Numeric comparison | [ComparisonOps](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/ComparisonOps.java) | [ComparisonOps](/api/java/io/github/pho001/synaptik/tensor/ops/ComparisonOps.html) |
| Floating predicates | [UnaryOps](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/UnaryOps.java) | [UnaryOps](/api/java/io/github/pho001/synaptik/tensor/ops/UnaryOps.html) |
| Boolean logic | [LogicalOps](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/LogicalOps.java) | [LogicalOps](/api/java/io/github/pho001/synaptik/tensor/ops/LogicalOps.html) |
| Selection | [SelectionOps](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/SelectionOps.java) | [SelectionOps](/api/java/io/github/pho001/synaptik/tensor/ops/SelectionOps.html) |
