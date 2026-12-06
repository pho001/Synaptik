<!-- docusaurus
title: Scoped control flow and recurrence
sidebar_position: 6
-->

# Scoped If, While, Scan and recurrent IR

Structured control flow keeps runtime decisions inside the program instead of replacing them with Java branching or host unrolling. Read [typed operations](typed-operations.md) and [AD](autograd.md) first. A Java `if` on a configuration flag selects which expression you build; `If.apply` constructs a runtime conditional on a scalar BOOL Tensor.

## Lexical closure, not hidden captures

FunctionBody declares ordered distinct input-leaf formals and ordered output roles. Its dependencies must terminate at those formals or constructed constants: an undeclared outer input leaf is rejected. Explicit operands map outer values to formals positionally. A formal is a lexical value, not a globally unique graph port and not a Tensor with mutable scope ownership.

StructuredScopes validates nested templates collectively. Capture gives each body an independent Graph with local NodeId/ValueId spaces. GraphRegion then distinguishes semantic result roles from saved residual roles. Role lists may alias a physical value; physical graph boundaries remain unique. A child region's `ValueId(0)` cannot be read as its parent's `ValueId(0)`.

Independently constructed templates must own distinct formal and local Tensor identities, including local constant producers. Reusing one formal in both branch templates or leaking a body-local constant into the outer expression violates collective ownership. To share an outer value semantically, pass it as an explicit operand/invariant and create a distinct formal in each body. Reusing the same immutable template object as a template is different from making two templates claim the same local values.

<ApiExample file="GraphExamples.java" region="controlFlow" />

This fragment constructs three real symbolic programs. Their results are F64 scalar `9` for the selected branch, F64 scalar `3` for the pre-test loop, and scan outputs F64 scalar `6` plus vector `[2,4,6]`. Construction itself evaluates none of those values. Constants inside templates are producer dependencies, not undeclared input leaves.

## Conditional regions

`If.apply(predicate, operands, whenTrue, whenFalse)` requires a scalar BOOL predicate and descriptor-identical branch signatures. Only the selected branch executes. Both bodies are present in the logical graph and each branch maps its formal tuple to the explicit operand tuple.

```mermaid
flowchart TD
  O[Explicit outer operands] --> T[True region formals]
  O --> F[False region formals]
  P[Scalar BOOL predicate] --> S{Runtime selection}
  S -->|true| T
  S -->|false| F
  T --> TR[Result roles + true residuals]
  F --> FR[Result roles + false residuals]
  TR --> R[Public result tuple and saved branch blocks]
  FR --> R
```

Canonical outputs include branch residual blocks used by AD. Inactive residuals have typed zero semantics. The reverse rule constructs another ordinary lazy conditional, reconstructing only the selected branch's primal expressions from explicit operands. Saved residual ports describe active/inactive values; they do not promise that higher differentiation never recomputes a primal expression. `FunctionBody.recomputing` supports generated reverse bodies that avoid recursively retaining all preceding derivative intermediates.

## Dynamic pre-test While

A While carries an invariant descriptor tuple $c_t$ and an explicit invariant tuple $u$. Its condition and body are closed over their respective formals. It evaluates the scalar BOOL condition before every body execution:

$$
 c_{t+1}=b(c_t,u)\quad\text{while }p(c_t,u)=\mathrm{true}.
$$

Here $t$ is the iteration index, $c_t$ the carry before that iteration, $u$ the unchanged operand tuple, $b$ the body and $p$ the condition. Dtypes/shapes of carry positions must remain invariant; this is not a dynamically growing Java collection. Zero iterations returns the original carry. No hidden iteration cap is inserted, so a nonterminating condition remains a nonterminating program.

Reverse mode keeps the discrete stopping decisions fixed, counts/replays the primal trajectory and constructs ordinary nested loops. For $T$ forward iterations, the current replay design uses $O(T^2)$ body work with iteration-independent additional tape storage; it is not a linear-time full-tape reverse pass. Further AD operates on those generated loops. This explicit tradeoff is important when choosing between a dynamic While and a fixed-count Scan.

## Fixed-count Scan

ScanBody declares carry formals, per-step sequence formals and invariant formals, in that order. Semantic roots are next-carry and emission roles. Scan receives initial carry, full sequences, invariants, a body and a reverse flag. It iterates over the leading time axis without host unrolling, returns final carry, stacks emissions in **original time order**, and retains positional histories needed for AD.

```mermaid
flowchart LR
  C0[Initial carry] --> B[Closed scan body]
  X[Sequence at time t] --> B
  U[Explicit invariants] --> B
  B --> C[Next carry]
  C -->|next iteration| B
  B --> E[Emission at original time t]
  B --> H[Saved positional histories]
  E --> Y[Stacked output sequences]
  C --> CF[Final carry after last visited step]
  H --> AD[Ordinary reverse / replay expressions]
```

Ordinary Scan admits explicit RNG/dropout, nested Scan/recurrent operations and If/While under its static-or-single-named-batch body geometry. RNG advancement is explicit: carry the returned RNG state to advance between iterations. Reusing the same input RNG state describes reuse, not hidden mutation.

The length-aware overload additionally accepts validLengths, rowCarryCount and sequenceRowAxes. These are semantic row/activity declarations, not optional performance hints. Length-aware bodies must satisfy the ROW/SHARED proofs, control dependency rules and recurrence closure enforced by ScanSemantics. Do not assume every operation admitted by ordinary Scan is admitted there; RNG/nested scans are not implicitly allowed by this stricter mode.

## Cotangent activity is structural

ScanActivity tracks whether derivative channels are present in particular lexical scopes, including merges and accumulators. Capture remaps TensorProducer keys to body-local NodeId keys in GraphScanActivity. This preserves the difference between “no cotangent reaches this operation” and “a cotangent expression numerically equals zero”. Inactive length-aware rows must not enter singular derivative arithmetic simply because a later multiply-by-zero might mask it.

For an unmasked reverse Scan, the StableHLO lowering can fuse a shared F32 weight accumulator with the only contraction that consumes its cotangent history. It preserves recurrence order, accumulates weight gradients per time block, and does not publish the temporary history. Grouping the floating-point sums can change rounding. Masked scans and histories with independent consumers retain their ordinary lowering.

## Built-in recurrence

RNN/GRU/LSTM use typed bodyless structured semantic records and canonical multi-output producers. They remain GraphOperation.Primitive values after capture, unlike Tensor-bearing Scan bodies. Shared lowering implements genuine masked time loops and native dot products rather than exploding time into thousands of frontend nodes. Input projection can be batched before the loop; hidden projection depends on carry.

Their joint VJPs consume all live output cotangents together and use explicit primal recipes/private trajectories. Low-precision storage can use private F32 trajectories, while F64 remains F64; this is an implementation/qualification detail, not license for callers to infer private state dtype from the public result. Consult [NN reference](../reference/nn/index.md) and [backend qualification](../backends/index.md) for supported variants.

## Related topics

- [Graph boundaries and specialization](capture-specialization-state.md)
- [AD and absent cotangents](autograd.md)
- [Adding structured operations](../development/adding-operation.md)
- [Public frontend/Javadocs](../reference/frontend/index.md)
