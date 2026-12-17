<!-- docusaurus
title: Conditional, repeat, while and scan models
-->

# Conditional, repeat, while and scan models

Choose a control-flow model by what determines execution. Each uses an [exact ordered signature](models.md) and threads mode-dependent buffer and RNG expressions without mutating the model.

For standalone models, import `io.github.pho001.synaptik.nn.layers.control.ControlFlow`.
When migrating calls from `Layers`, change the factory owner to `ControlFlow` and recompile.
Use the corresponding methods on `ModelBuilder` to compose these blocks in a sequence.

| Need | Use |
| --- | --- |
| Execute one of two matching branches | `conditional` |
| Apply a block a fixed number of times | `repeat` (unrolled at construction) |
| Carry values until a predicate is false | `whileLoop` |
| Step over a sequence and collect emissions | `scan` |

See also the [frontend structured operations](../frontend/index.md).

## Conditional

`ControlFlow.conditional(name,predicateModel,whenTrue,whenFalse)` requires identical complete branch input/output descriptor lists. The predicate takes the same inputs, returns one scalar BOOL and may not publish updates. The callback overload takes `Function<List<Tensor>,Tensor>` as a read-only predicate instead. Both branches are traced symbolically but only the selected branch executes at runtime. This is not elementwise `where`, which selects tensor elements within one graph.

State is imported under `/predicate`, `/true`, `/false` scopes unless a canonical identity is shared. A branch that does not update a state carries its prior value through the conditional result. No update from the unselected branch is committed. Branches/predicate must use the same precision policy.

A saved authored conditional keeps the two branch graphs in separate regions. An operand can be reconnected to a value in the same branch; a value from the other branch cannot be used even if its descriptor and local number match.

<ApiExample file="NeuralExamples.java" region="structuredBlocks" />

## Static repetition

Both `repeat` overloads are statically unrolled, so graph size grows with count. Each iteration receives preceding shared buffer/RNG updates.

- `ControlFlow.repeat(name,count,block)` requires the full output tuple to match the input tuple and reuses the same block state. Count zero gives identity.
- `ControlFlow.repeat(name,count,index -> model)` calls the factory once per index at construction. Count must be positive to establish a boundary. Fresh factory results normally have independent parameters; returning the same model shares them.

A saved authored repeat retains each iteration as a separate use. Reopening retains the complete ordered result tuple; shared state has one canonical slot, while fresh factory state remains under its own iteration's scope. A fluent repeat still publishes only its selected result, without dropping other results used by the following iteration or dropping state updates.

## While loop

`ControlFlow.whileLoop(name,carryCount,condition,body)` takes at least one carry input. Body inputs are carry first, followed by read-only invariants; body outputs are **exactly next carry**, descriptor-identical to those input ports. The condition has the same complete input signature and one scalar BOOL output, and cannot publish updates. A predicate-function overload constructs the read-only condition.

Only state the body can update is included in the loop’s state carry; inference passes its previous values through. Untouched parameters and buffers remain invariant. The returned model outputs the final public carry tuple and named final-state updates. There is no implicit maximum-iteration option or termination guard; the caller's condition must terminate. A zero-trip loop preserves initial carry/state.

A saved authored loop keeps the condition and body in separate regions. Each region has its own operands; reconnecting a body operand does not change the condition or make a value from the condition available inside the body.

**Updates allowed in any structured body:** conditional branches, repeats, while bodies and scan steps may publish BUFFER/RNG updates, but not PARAMETER updates. A parameter update throws `IllegalArgumentException` when that mode’s forward is captured, even if its descriptor matches. Parameters are read-only operands; apply optimizer updates outside the control-flow model. Predicates and conditions publish no updates at all.

## Scan

A saved authored scan keeps its step graph in a separate region. There, operands are ordered as carries, per-step sequence slices, and invariants. The public sequence ports keep their declared axes; saved emissions are stacked on axis 0 in original time order, including after reverse traversal.

`ControlFlow.scan(name,step,carryCount,sequences,sequenceAxis,reverse)` declares a static-time scan. `sequences` contains descriptors for **full sequences**, not step slices. Removing `sequenceAxis` from each must exactly match the corresponding step input. Their common time extent must be static, including a possible zero extent where frontend descriptors allow it. A negative axis is normalized per sequence rank.

| Boundary | Port order |
| --- | --- |
| Step inputs | `(carry..., sequenceSlices..., invariants...)` |
| Step outputs | `(nextCarry..., emissions...)` |
| Model inputs | `(carry..., fullSequences..., invariants...)` |
| Model outputs | `(finalCarry..., emittedSequences...)` |

Carry count may be zero. Carry and invariant descriptors remain unchanged from the step inputs. Emissions always stack on **axis zero** even if input time is elsewhere. In reverse traversal, emissions still occupy their original time positions.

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

The current activation supplies port zero of builder `conditional`, `repeat`, `whileLoop` and `scan`. Named auxiliary inputs supply the remaining ports in order. Without explicit selection, the block must return one output.

- `conditional(...,outputIndex,auxiliaries...)` and `whileLoop(...,outputIndex,auxiliaries...)` select one tuple output.
- All three `repeat` forms accept an `outputIndex` immediately before the auxiliary input names. Every iteration receives the full tuple from the preceding iteration. The builder selects the zero-based output port after the last iteration and retains all state updates. A shared `repeat` with count zero selects from the initial inputs without constructing or invoking a body or adding state. A saved zero-repeat keeps a separate logical port for each input; after reopening, `ModelRevision.withOperand` reconnects a port and `withOutputSelection` selects a different result of the same repeat.
- `scan(name,step,carryCount,sequenceCount,sequenceAxis,reverse,outputIndex,auxiliaries...)` binds carry, full sequences and invariants in that order. One result enters the fluent stream; every state update is retained.
- `scan(name,step,invariants...)` assumes zero carry, one sequence, time axis zero, forward traversal and one output.

To retain the full scan tuple, use `ControlFlow.scan` and `Model.forward(List)`.

<ApiExample file="NeuralExamples.java" region="repeatOutputPort" />

## VJP paths and saved primals

Conditional reverse mode follows selected branch VJPs; predicates and discrete control have no derivative. Static repeats use ordinary repeated composition and accumulate shared-leaf contributions. While and scan use dedicated joint-cotangent rules over structured operations, with saved/replayed primal values and activity as required. They are not differentiated by naively treating carried state as a constant. See tensor `IfVjpRules`, `StructuredVjpRules`, `WhileVjpRules` and `ScanReplayVjp`; NN itself adds no alternative derivative registry. Higher-order behavior and backend support are those of the generated frontend graph, not an unconditional promise for arbitrary bodies.

## Closed loop and reversed map example

<ApiExample file="NeuralExamples.java" region="structuredLoops" />

## Related topics

[Recurrent scans](recurrent.md), [adding a layer](../../development/adding-layer.md), [model state](models.md), [Java API](../api/index.md).
