<!-- docusaurus
title: Rounding and dtype conversion
-->

# Rounding and dtype conversion

[Elementwise index and shared rules](elementwise.md) · [Dtype promotion and broadcasting](concepts.md#promotion)

| If you need… | Use | Output |
| --- | --- | --- |
| An explicit dtype conversion | [`cast`](#cast) | Same shape and order, with the requested dtype |
| Floating values rounded toward negative or positive infinity | [`floor`](#floor), [`ceil`](#ceil) | Same shape and dtype |
| Floating sign values | [`sign`](#sign) | Same shape and dtype |

`floor`, `ceil`, and `sign` choose zero symbolic local derivatives. Their mathematical functions are discontinuous at their transition points. For `cast`, only floating-to-floating conversion propagates gradients.

## Operations

### `cast` {#cast}

Pass a non-null `targetDataType`. Even a same-dtype request creates an explicit symbolic conversion.

<ApiExample file="FrontendExamples.java" region="opCast" />

**UnaryOps**

```java
Tensor cast(Tensor input, DataType targetDataType)
```

**Tensor**

```java
Tensor cast(DataType targetDataType)
```

### `ceil` {#ceil}

Rounds floating values toward positive infinity.

<ApiExample file="FrontendExamples.java" region="opCeil" />

**UnaryOps**

```java
Tensor ceil(Tensor input)
```

**Tensor**

```java
Tensor ceil()
```

### `floor` {#floor}

Rounds floating values toward negative infinity.

<ApiExample file="FrontendExamples.java" region="opFloor" />

**UnaryOps**

```java
Tensor floor(Tensor input)
```

**Tensor**

```java
Tensor floor()
```

### `sign` {#sign}

Returns floating sign values.

<ApiExample file="FrontendExamples.java" region="opSign" />

**UnaryOps**

```java
Tensor sign(Tensor input)
```

**Tensor**

```java
Tensor sign()
```

## Source and Java API

[Factory/source implementation](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/UnaryOps.java) · [Java API and exceptions](/api/java/io/github/pho001/synaptik/tensor/ops/UnaryOps.html)
