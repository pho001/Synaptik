<!-- docusaurus
title: Symbolic automatic differentiation
sidebar_position: 5
-->

# Reverse mode constructs ordinary operations

For `loss = x.mul(x).sum()`, `loss.backward().get(x)` builds an expression for `2*x`. It does not evaluate that expression or attach a mutable `.grad` field. [Your first gradient](../start/first-gradient.md) shows the values after execution.

Synaptik's [autograd](../appendix/glossary.md#autograd) works on the typed lazy producer DAG in `tensor`, before capture or native compilation. There is no eager execution tape or backend-specific differentiation engine. See also [typed operations](typed-operations.md).

## The mathematical contract

Let a producer compute outputs $y=f(x_1,\ldots,x_n)$ and let $L$ be a floating scalar loss. A cotangent $\bar y=\partial L/\partial y$ has the output's logical shape. A local [VJP](../appendix/glossary.md#vjp), or vector–Jacobian product, computes input contributions

$$
\bar x_i \mathrel{+}= J_{f,i}(x)^\mathsf{T}\bar y.
$$

Here $x_i$ is input position $i$, $J_{f,i}$ is the Jacobian of the producer output with respect to that input, $\mathsf T$ denotes transpose, and $\mathrel{+}=$ means accumulation from every use. The implementation does **not** construct a dense Jacobian. It composes operations that apply this product directly. A multi-output producer first collects all live output cotangents; joint rules, including recurrence, can then consume them together.

For $L=\sum_{k=1}^m x_k^2$, each multiplication occurrence contributes through both operand positions, even though both refer to the same Tensor. The result is $\bar x_k=2x_k$. Shared identity matters: two distinct input leaves with identical descriptors are not the same differentiation target.

<ApiExample file="GraphExamples.java" region="automaticDifferentiation" />

At `x=[2,-3]`, the first derivative denotes `[4,-6]`. Summing that vector gives a scalar objective whose derivative denotes `[2,2]`. Both remain expressions until explicit execution. Higher differentiation works wherever the generated operations have differentiable rules; it is not a promise of classical smoothness at every piecewise or discrete boundary.

## Traversal and accumulation

`Autograd.backward(output)` validates a floating rank-zero output, validates structured scopes, suspends ambient autocast and seeds the output with an ordinary one expression. An iterative identity-based topological traversal schedules each reachable producer once. Processing the reverse order guarantees all consumer contributions are available before its VJP dispatch.

`Autograd.vjp(output, cotangent)` runs the same traversal with an explicit seed matching the floating output's descriptor, including symbolic dimensions. The traversal follows the output graph; it uses the cotangent as a value without following its producers for differentiation.

```mermaid
flowchart TD
  L[Floating output] --> S[Unit or supplied cotangent]
  S --> T[Reverse producer order]
  T --> C[Collect canonical sibling output cotangents]
  C --> D[VjpDispatcher: typed family / joint rule]
  D --> E[Ordinary Tensor operations]
  E --> N[Normalize positional input contributions]
  N --> A[Identity-based addition at each operand]
  A --> T
  A --> G[Immutable Gradients + explicit primal bindings]
  G --> P[Select a target / capture / differentiate again]
```

The dispatcher routes typed operation families to package-private rule classes. A null/absent contribution means no derivative path, not a tensor full of numerical zeros. This distinction matters for scoped activity: evaluating an inactive singular derivative and then multiplying by zero can produce NaN, while not evaluating that derivative preserves the intended inactive behavior.

For ordinary rules, input contributions are reduced to the operand's shape and cast back to its floating dtype before accumulation. This reverses broadcast expansion. If `a` has shape `[2,1]`, `b` has `[1,3]`, and `L=sum(a*b)`, then

$$
\bar a_{i,0}=\sum_{j=0}^{2} b_{0,j},\qquad
\bar b_{0,j}=\sum_{i=0}^{1} a_{i,0}.
$$

Here $i$ indexes the two rows and $j$ the three columns. Returning a `[2,3]` contribution for either operand would violate its descriptor even though that is the multiplication's forward shape.

## Public results and discrete boundaries

Choose by what you want to reuse:

- **Several targets from one loss:** keep the immutable `Gradients` from `loss.backward()` or `Autograd.backward(loss)` and call `get(target)`. It retains the seed and identity bindings; a disconnected floating target gets a typed zero.
- **A single convenience call:** use `Autograd.grad(loss, target)`. Each call differentiates again.

Separate backward calls do not accumulate state across training steps.

Integral/BOOL operands and conversions across a discrete category boundary carry no gradient. Branch predicates, index choices and loop stopping decisions are treated as discrete decisions, not differentiable floating quantities. Defined subgradients and tie policies belong to each operation's semantic contract; do not infer a universal choice from a finite-difference test exactly at a kink.

Rules may reuse canonical forward outputs. Exp and Sqrt need not recreate their primal computations. Equivalent stable derivative expressions are allowed; the contract is the mathematical derivative/defined subgradient and descriptor, not one private arithmetic graph or exact rounding association.

## Scoped derivatives and shared primals

If builds ordinary selected-branch reverse expressions; While uses count/replay loops; Scan and recurrent operations preserve explicit saved trajectories and lexical activity. [Control-flow architecture](control-flow.md) details their costs and boundaries. No opaque host unrolling or zero-gradient fallback replaces their adjoints.

For a structured loop with supported conditional dropout, the forward can record selected predicates and Boolean masks as private histories. The same-point Jacobian uses the history length as its trip count and consumes a mask only in the arm that produced it. An unbatched structured `Scan` with fixed-shape dropout records mask rows in traversal order, independent of the public output axis and direction. The Jacobian may recompute pure arithmetic, but it does not draw again. A different evaluation point uses a local primal from the original entry cursor; its successor does not replace live RNG state. These native execution paths do not make an ONNX graph with private RNG automatically exportable.

A Gradients result can also carry `PrimalBinding` recipes that relate canonical public primal outputs to working expressions and positional private slots. VjpContext imports and binds those recipes within one request. GraphCapture uses this to coalesce working trajectories from independent derivative publications sharing the exact same primal occurrence. It is explicit identity-based sharing, **not** algebraic CSE, and it never identifies independent equal-looking recurrent calls.

<ApiExample file="GraphExamples.java" region="primalBridge" />

This advanced bridge example deliberately registers an equivalent private square as the recipe for one public square, carries the recipe alongside real derivatives and imports it into a fresh request. Binding changes the selected primal identity while preserving its F64 scalar descriptor and value `9`. Ordinary users should let Autograd/GraphCapture assemble such recipes; arbitrary equal descriptors do not establish mathematical equivalence, and the bridge does not prove it for a caller.

Autocast is suspended for derivative construction. Cast boundaries already in the primal remain meaningful, while an ambient policy cannot insert a new forward precision choice into the VJP. Finite accuracy and native working precision remain [backend-qualified](../backends/index.md).

## Related topics

- [Scoped If/While/Scan and recurrence](control-flow.md)
- [Capture publications and shape specialization](capture-specialization-state.md)
- [Adding a VJP with a new operation](../development/adding-operation.md)
- [Frontend reference](../reference/frontend/index.md) and [Autograd Javadocs](../reference/api/index.md)
