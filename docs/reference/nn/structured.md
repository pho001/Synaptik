<!-- docusaurus
title: Conditional, repeat, while and scan models
-->

# Conditional, repeat, while and scan models

Prerequisites: [exact model signatures and state identity](models.md), [frontend structured operations](../frontend/index.md). Structured NN APIs close each body over explicit state and thread mode-dependent buffers/RNG without making the model mutable.

## Conditional

`Layers.conditional(name,predicateModel,whenTrue,whenFalse)` requires identical complete branch input/output descriptor lists. The predicate takes the same inputs, returns one scalar BOOL and may not publish updates. The callback overload takes `Function<List<Tensor>,Tensor>` as a read-only predicate instead. Both branches are traced symbolically but only the selected branch executes at runtime. This is not elementwise `where`, which selects tensor elements within one graph.

State is imported under `/predicate`, `/true`, `/false` scopes unless a canonical identity is shared. A branch that does not update a state carries its prior value through the conditional result. No update from the unselected branch is committed. Branches/predicate must use the same precision policy.

<ApiExample file="NeuralExamples.java" region="structuredBlocks" />

## Static repetition

`repeat(name,count,block)` requires the complete output tuple equal its input tuple, shares the same block state on each use, and allows count zero as identity. It is statically unrolled: graph size grows with count. `repeat(name,count,index -> model)` invokes the factory once per index at construction, requires positive count to establish a boundary, and imports the resulting blocks. New factory results normally declare independent parameters; returning the same model explicitly shares them. Every iteration consumes the preceding shared-buffer/RNG updates.

## While loop

`whileLoop(name,carryCount,condition,body)` takes at least one carry input. Body inputs are carry first, followed by read-only invariants; body outputs are **exactly next carry**, descriptor-identical to those input ports. The condition has the same complete input signature and one scalar BOOL output, and cannot publish updates. A predicate-function overload constructs the read-only condition.

Only state actually changed by this mode's body is added to loop carry; untouched parameters/buffers stay invariant. The returned model outputs the final public carry tuple and named final-state updates. There is no implicit maximum-iteration option or termination guard; the caller's condition must terminate. A zero-trip loop preserves initial carry/state.

Structured NN composition imposes a narrower update contract than a standalone custom
`Model`: conditional branches, repeats, while bodies and scan steps may publish BUFFER/RNG
updates, but **must not publish PARAMETER updates**. Such an update throws
`IllegalArgumentException` when that mode's forward is captured, even if its descriptor
matches. Parameters remain read-only loop/branch operands; optimizer updates belong outside
these structured bodies. Predicates/conditions are stricter still: they publish no updates.

## Scan

`Layers.scan(name,step,carryCount,sequences,sequenceAxis,reverse)` declares a static-time scan. `sequences` contains descriptors for **full sequences**, not step slices. Removing `sequenceAxis` from each must exactly match the corresponding step input. Their common time extent must be static, including a possible zero extent where frontend descriptors allow it. A negative axis is normalized per sequence rank.

Step input order is `(carry...,sequenceSlices...,invariants...)`; step output order is `(nextCarry...,emissions...)`. Carry count may be zero. Outputs of the returned model are `(finalCarry...,emittedSequences...)`, and **every emitted sequence is time-major**, even if input time was on another axis. Reverse traversal returns emissions in original-time positions. The scan boundary contains full sequences in place of slice descriptors and unchanged carry/invariant descriptors.

```mermaid
flowchart TD
  C[Initial public carry] --> Loop[Closed step body]
  S[Full sequences, selected time axis] --> Slice[Slice at traversal time]
  Slice --> Loop
  I[Read-only runtime invariants and state] --> Loop
  R[Mutable buffers / RNG carry] --> Loop
  Loop --> NC[Next public carry]
  NC --> Loop
  Loop --> NR[Next buffers / RNG]
  NR --> Loop
  Loop --> E[Emissions stacked on axis zero]
  NC --> F[Final public carry]
  NR --> U[Named final updates]
```

## Fluent overloads and selection

Builder `conditional`, `repeat`, `whileLoop` and `scan` import these blocks with named auxiliary boundaries. The current activation supplies input zero; auxiliary names supply all remaining public inputs in order. Without explicit selection, a control block must have exactly one output. `conditional(...,outputIndex,auxiliaries...)` and `whileLoop(...,outputIndex,auxiliaries...)` select a tuple output. The full builder `scan(name,step,carryCount,sequenceCount,sequenceAxis,reverse,outputIndex,auxiliaries...)` binds carry/full-sequence/invariant ports in the same order, selects one result for the fluent stream, and retains every state update. `scan(name,step,invariants...)` is the convenience for zero carry, one sequence, time axis zero, forward traversal and a single output. Use `Layers.scan` and `Model.forward(List)` for complete tuples.

## VJP paths and saved primals

Conditional reverse mode follows selected branch VJPs; predicates and discrete control have no derivative. Static repeats use ordinary repeated composition and accumulate shared-leaf contributions. While and scan use dedicated joint-cotangent rules over structured operations, with saved/replayed primal values and activity as required. They are not differentiated by naively treating carried state as a constant. See tensor `IfVjpRules`, `StructuredVjpRules`, `WhileVjpRules` and `ScanReplayVjp`; NN itself adds no alternative derivative registry. Higher-order behavior and backend support are those of the generated frontend graph, not an unconditional promise for arbitrary bodies.

Implementation: `NNBranches`, `NNLoops` and `ControlState` are package-private helpers behind supported `Layers` / `ModelBuilder` APIs. Do not depend on those helpers as public extensions.

## Closed loop and reversed map example

<ApiExample file="NeuralExamples.java" region="structuredLoops" />

## Related topics

[Recurrent scans](recurrent.md), [adding a layer](../../development/adding-layer.md), [model state](models.md), [Java API](../api/index.md).
