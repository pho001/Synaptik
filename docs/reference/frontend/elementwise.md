<!-- docusaurus
title: Elementwise arithmetic, predicates and activations
-->

# Elementwise arithmetic, predicates and activations

Choose the operation by what each position should return: a numeric result, a BOOL test, or a value selected by a mask.

| Family | What to look up |
| --- | --- |
| [Arithmetic and clipping](elementwise-arithmetic.md) | Addition, division, extrema, clipping and related scalar forms |
| [Rounding and dtype conversion](elementwise-rounding-conversion.md) | Cast, floor, ceil and sign |
| [Exponentials, logarithms, powers and special functions](elementwise-exponential-logarithmic.md) | Exp, log, powers, roots and the error function |
| [Trigonometric functions](elementwise-trigonometry.md) | Sine and cosine |
| [Comparisons, predicates and selection](elementwise-comparisons.md) | Numeric comparisons, floating-point predicates, BOOL logic and `where` |
| [Elementwise activations](elementwise-activations.md) | GELU, ReLU, sigmoid, SiLU and tanh |

**Shared rules:** floating unary operations generally preserve shape and dtype. Tensor pairs use [same-category numeric promotion](concepts.md#promotion) and [right-aligned broadcasting](concepts.md#broadcasting); explicit scalars must match the input dtype. BOOL is not numeric. `abs` is floating-only; `neg` also accepts signed integers. Integral add/subtract/multiply/negation use fixed-width modular arithmetic, not checked Java overflow.

For real input $x$, second operand $z$, output $y$ and incoming cotangent $g$, reverse mode multiplies $g$ by the local derivative given in the family reference and reduces any broadcast dimensions back to the input shape. These equations describe the real-valued domain; finite dtype arithmetic can overflow, underflow or produce NaN. Construction does not scan values to reject `log(-1)`, division by zero, or an out-of-domain power.

## Nonsmooth choices and selection

See [arithmetic and clipping](elementwise-arithmetic.md) for nonsmooth extrema, [rounding](elementwise-rounding-conversion.md) for discontinuities, [activations](elementwise-activations.md#relu) for ReLU, and [comparisons and selection](elementwise-comparisons.md) for masks and predicates.

## Numerical and implementation qualifications

See [ElementwiseInference](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/operation/ElementwiseInference.java), [UnaryOps](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/UnaryOps.java), [BinaryOps](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/BinaryOps.java), [ScalarOps](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/ScalarOps.java), and [ElementwiseVjpRules](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/autograd/ElementwiseVjpRules.java). NaN comparisons, signed zeros, elementary-function approximations and exceptional arithmetic are backend contracts, not universal Java `Math` equivalence.

## Complete operation and overload catalogue

Follow an operation for its fluent `Tensor` signatures, public factories, and requirements.

### [`abs`](elementwise-arithmetic.md#abs) {#abs}
### [`add`](elementwise-arithmetic.md#add) {#add}
### [`cast`](elementwise-rounding-conversion.md#cast) {#cast}
### [`ceil`](elementwise-rounding-conversion.md#ceil) {#ceil}
### [`clamp`](elementwise-arithmetic.md#clamp) {#clamp}
### [`clampMax`](elementwise-arithmetic.md#clampMax) {#clampMax}
### [`clampMin`](elementwise-arithmetic.md#clampMin) {#clampMin}
### [`cos`](elementwise-trigonometry.md#cos) {#cos}
### [`div`](elementwise-arithmetic.md#div) {#div}
### [`equalTo`](elementwise-comparisons.md#equalTo) {#equalTo}
### [`erf`](elementwise-exponential-logarithmic.md#erf) {#erf}
### [`exp`](elementwise-exponential-logarithmic.md#exp) {#exp}
### [`expm1`](elementwise-exponential-logarithmic.md#expm1) {#expm1}
### [`floor`](elementwise-rounding-conversion.md#floor) {#floor}
### [`gelu`](elementwise-activations.md#gelu) {#gelu}
### [`geluTanhApproximation`](elementwise-activations.md#geluTanhApproximation) {#geluTanhApproximation}
### [`greaterOrEqual`](elementwise-comparisons.md#greaterOrEqual) {#greaterOrEqual}
### [`greaterThan`](elementwise-comparisons.md#greaterThan) {#greaterThan}
### [`isFinite`](elementwise-comparisons.md#isFinite) {#isFinite}
### [`isInf`](elementwise-comparisons.md#isInf) {#isInf}
### [`isNaN`](elementwise-comparisons.md#isNaN) {#isNaN}
### [`lessOrEqual`](elementwise-comparisons.md#lessOrEqual) {#lessOrEqual}
### [`lessThan`](elementwise-comparisons.md#lessThan) {#lessThan}
### [`log`](elementwise-exponential-logarithmic.md#log) {#log}
### [`log1p`](elementwise-exponential-logarithmic.md#log1p) {#log1p}
### [`logicalAnd`](elementwise-comparisons.md#logicalAnd) {#logicalAnd}
### [`logicalNot`](elementwise-comparisons.md#logicalNot) {#logicalNot}
### [`logicalOr`](elementwise-comparisons.md#logicalOr) {#logicalOr}
### [`maximum`](elementwise-arithmetic.md#maximum) {#maximum}
### [`minimum`](elementwise-arithmetic.md#minimum) {#minimum}
### [`mul`](elementwise-arithmetic.md#mul) {#mul}
### [`neg`](elementwise-arithmetic.md#neg) {#neg}
### [`notEqualTo`](elementwise-comparisons.md#notEqualTo) {#notEqualTo}
### [`pow`](elementwise-exponential-logarithmic.md#pow) {#pow}
### [`reciprocal`](elementwise-arithmetic.md#reciprocal) {#reciprocal}
### [`relu`](elementwise-activations.md#relu) {#relu}
### [`rsqrt`](elementwise-exponential-logarithmic.md#rsqrt) {#rsqrt}
### [`sigmoid`](elementwise-activations.md#sigmoid) {#sigmoid}
### [`sign`](elementwise-rounding-conversion.md#sign) {#sign}
### [`silu`](elementwise-activations.md#silu) {#silu}
### [`sin`](elementwise-trigonometry.md#sin) {#sin}
### [`sqrt`](elementwise-exponential-logarithmic.md#sqrt) {#sqrt}
### [`sub`](elementwise-arithmetic.md#sub) {#sub}
### [`tanh`](elementwise-activations.md#tanh) {#tanh}
### [`where`](elementwise-comparisons.md#where) {#where}

## Related topics

- [Frontend index and all operation names](index.md)
- [Dtype, shapes, precision and casting](concepts.md)
- [Supporting public API members](support-api.md)
- [Backend constraints](../../backends/index.md)
