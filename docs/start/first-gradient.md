<!-- docusaurus
title: Your first gradient
sidebar_position: 4
-->

# Your first gradient

Reuse the sum of squares from [your first computation](./first-computation.md) and read back its derivative `[4, -6, 8]`. A [gradient](../appendix/glossary.md#gradient) tells you how a scalar result, often a training [loss](../appendix/glossary.md#loss), changes with its inputs. It does not update those inputs.

## Derive a small result by hand

For the calculation from [your first computation](./first-computation.md),

$$
L(x)=x_0^2+x_1^2+x_2^2,
$$

the derivative with respect to each coordinate is

$$
\frac{\partial L}{\partial x_i}=2x_i.
$$

The symbol $\partial$ denotes a partial derivative: vary one coordinate while holding the others fixed. For $x=(2,-3,4)$ the gradient is $(4,-6,8)$. The negative middle entry is meaningful: increasing a negative input toward zero decreases its square, whereas increasing a positive input increases its square.

## Ask for publications explicitly

In `CaptureRequest.withGradients`, specify three separate things: the **forward outputs** to return, the **scalar loss** to differentiate, and the **ordered targets** to differentiate with respect to. `withInputs` fixes the external input order. Returning a forward output does not request gradients for every parameter.

**Execution excerpt.** With the [SDK and XLA CPU backend installed](./install-sdk.md) and JVM native access enabled, this excerpt from [GettingStartedExamples.java](../../examples/src/documentation/java/io/github/pho001/synaptik/examples/docs/GettingStartedExamples.java) reads back loss `29` and the FLOAT32 gradient `[4, -6, 8]`. It leaves the input unchanged.

<ApiExample file="GettingStartedExamples.java" region="executeWithGradient" />

`result.gradient(0, 0)` selects the first gradient request and its first requested target. It does not mean the first element of the numerical gradient vector. The returned buffer contains the entire shape-[3] derivative with respect to `x`.

## What autograd constructs

```mermaid
flowchart TD
    X[Input expression x] --> Square[Ordinary expression x times x]
    Square --> Sum[Scalar loss: sum]
    Sum --> Seed[Derivative seed for the scalar loss]
    Seed --> Rules[Reverse traversal and local derivative rules]
    Rules --> DX[Gradient expression with respect to x]
    Sum --> Capture[Capture forward and derivative roots]
    DX --> Capture
    Capture --> Native[Compile and execute together]
```

[Autograd](../appendix/glossary.md#autograd) works on the symbolic computation and composes ordinary operations for the derivatives. It does not require mutable gradient arrays stored on every Tensor. The capture then produces a Tensor-free logical program containing the selected forward and derivative calculations. Numerical values are obtained only when that program is executed with actual inputs.

The local reverse rule is often described as a [VJP](../appendix/glossary.md#vjp): it transfers an incoming output cotangent back to operation inputs without assembling a large explicit Jacobian matrix. Broadcasting and shared inputs require the corresponding contributions to be reduced and accumulated correctly; the [autograd architecture](../architecture/index.md) and [operation catalogue](../reference/frontend/index.md) explain those rules in context.

## From this example to training

A training program also includes named parameter state and optimizer equations. It consumes the old state and a batch, computes selected publications, and produces a checked candidate next state. Updating parameters is therefore a separate concept from merely requesting `dL/dx`. The [training guide](../guides/training.md) shows the complete transition.

## Related topics

- [First model](./first-model.md)
- [Adding an operation and its gradient](../development/adding-operation.md)
- [Precision and autocast](../guides/precision.md)
- [Gradient terminology](../appendix/glossary.md#gradient)
