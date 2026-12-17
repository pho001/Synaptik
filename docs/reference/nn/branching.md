<!-- docusaurus
title: Forking and merging model branches
-->

# Forking and merging model branches

Use `Merging` when several reusable models should see the same **complete input tuple**. Use a [fluent fork](fluent-composition.md) when they share one current activation. Both merge single branch outputs; unlike a [conditional](structured.md), every branch contributes.

The fork is symbolic: it creates a [model boundary with canonical state](models.md), not a runtime, scheduling option or eager computation.

## A real fork, not a sequential chain

For an identity branch and a branch computing `2*x`, concatenation produces `[x, 2*x]`. The second branch does not receive the first branch's output.

```mermaid
flowchart LR
  X["Common public inputs: x"] --> A["skip: identity(x)"]
  X --> B["twice: 2*x"]
  A --> C["concat(axis=0)"]
  B --> C
  C --> Y["One output: [x, 2*x]"]
```

The public dataflow forks. Mutable **state expressions**, when shared, flow in declaration order as described below. These are different boundaries: the input tuple stays the same even when a shared counter or RNG advances.

## Public factory signatures

Import `io.github.pho001.synaptik.nn.layers.control.Merging` to use the factories and the nested `Merging.Branch` record. When migrating an existing client, update the import and recompile. The fluent `fork` and `branch` methods are in `nn.model`.

| API | Parameters and result |
| --- | --- |
| `new Merging.Branch(String name, Model model)` | A named use of a non-null reusable child. The name must be a valid slash-separated layer/state path, with no empty, `.` or `..` segments, controls or backslashes. Creating the record validates the name/reference; factories validate its boundary against its peers. |
| `Merging.concat(String name, int axis, List<Branch> branches)` | Concatenate along an **existing** output axis. Negative axes count from the end. The branch output dtypes and all dimensions other than the selected axis must match. Returns one model output. |
| `Merging.stack(String name, int axis, List<Branch> branches)` | Insert an axis enumerating branch outputs in list order. Negative axes count from the end of the **result** rank. All branch output descriptors must match. Returns one model output. |
| `Merging.add(String name, List<Branch> branches)` | Left-to-right sum of descriptor-identical branch outputs. **No broadcasting**, even when ordinary tensor addition would permit it. Returns one model output. |
| `Merging.multiply(String name, List<Branch> branches)` | Left-to-right product of descriptor-identical branch outputs. **No broadcasting**. Returns one model output. |

For every factory:

- `name` is a valid layer/state path naming the composite and its import scope.
- `branches` contains at least **two distinctly named** non-null branches. Its order is snapshotted; later list mutations cannot change the model.
- Every child must have exactly **one output**, the same precision policy, and an exactly equal **ordered full input descriptor list**, including input count, dtype and shape at every port. Matching only port zero is not sufficient.
- Each child sees all public inputs at their original positions. State is a separate, explicitly named boundary, not an extra public input port.
- There is no new implicit conversion. Tensor concat/stack perform their usual descriptor inference and axis validation; add/multiply additionally reject broadcasting at the model boundary. Arithmetic dtype support remains that of the frontend operation.
- Construction preserves state identities and cold initialization recipes. It does not initialize, upload, evaluate or mutate child state.

Null arguments/elements throw `NullPointerException`; invalid names, counts, duplicate names, descriptor/policy mismatches and conflicting state declarations/recipes throw `IllegalArgumentException`. Invalid concat/stack axes follow the tensor frontend's axis errors. Multi-output children are rejected rather than silently selecting output zero; explicitly adapt/select their output first.

### Name one reusable branch

<ApiExample file="BranchCompositionExamples.java" region="mergingBranch" />

### Concatenate outputs

For each branch input `F32[2]`, the example has branch outputs `F32[2]` and produces `F32[4]`. Concatenation can also combine different selected-axis lengths; non-concatenated extents must still match.

<ApiExample file="BranchCompositionExamples.java" region="mergingConcat" />

### Stack outputs

The new branch axis is not an existing data axis. Here axis zero changes two `F32[2]` outputs into one `F32[2,2]` output, with one row per branch.

<ApiExample file="BranchCompositionExamples.java" region="mergingStack" />

### Add and share parameters

Reusing `scaled` twice below creates **one parameter identity**, not two independently initialized gain arrays. Its first declaration determines the canonical schema path `added/first/gain`. Both child uses retain references to that canonical entry.

<ApiExample file="BranchCompositionExamples.java" region="mergingAdd" />

### Multiply outputs

The ordinary product rule applies to both paths. For `y = x*(2*x)`, the input derivative of `sum(y)` is `4*x`, not the derivative of just one branch.

<ApiExample file="BranchCompositionExamples.java" region="mergingMultiply" />

### Multiple common public inputs

Reusable factories support multi-input children. For `(a+b)*(a-b)`, both branches see exactly `(a,b)`. The merged model still has two public inputs, not one input per branch. Use `forward(List<Tensor>)` for this boundary.

<ApiExample file="BranchCompositionExamples.java" region="mergingCommonInputs" />

## State identity, initialization and freezing

A child state named `gain` under branch `first` of composite `added` is initially scoped as `added/first/gain`. State sharing is based on the **original tensor-leaf identity**, not model-object identity, shape, name or equal initialized bytes. A second use of the same model, a different inspection/frozen-selection view of that model, or a model binding that same original leaf under another local name resolves to the first canonical declaration. Unrelated same-shaped leaves remain distinct.

The resulting schema, `stateInputs()`, initializers and inspection references use canonical names; no alias state entries or payload copies are created. Incompatible roles/descriptors or conflicting cold recipes for the same canonical identity are rejected, not resolved by silently choosing one. Initializers remain cold until the caller invokes initialization. A shared entry is initialized once per explicit composite initialization, not once per branch use.

Frozen parameter selections are preserved conservatively: if any imported use excludes a canonical parameter from its trainable selection, that parameter remains frozen in the merged model, regardless of branch order. It remains a PARAMETER in the schema, remains feedable and remains mathematically differentiable. Freezing selects optimizer targets; it does not insert a stop-gradient or erase other branches' gradient contributions. The original child selection is unchanged.

## Explicit training updates and RNG order

For each symbolic forward, branches are visited in list order. Before a child runs, every local state name resolves to its canonical name and receives the **latest preceding update**, or the originally supplied state expression if no preceding child changed it. Updates are then rebound to canonical names for the next child. This includes shared BUFFER and RNG entries across different model views.

Consequences:

1. A shared buffer incremented once by each of two branches advances twice, not once. The second branch observes the first increment.
2. Shared random state feeds successive draws; it does not restart the same stream position for every branch. Reordering stateful branches can change both results and final updates.
3. A later child that does not update an entry does not erase an earlier update. A later update becomes the final returned expression for that canonical entry, with preceding expressions already threaded into it.
4. Distinct buffer/RNG identities stay independent, and all distinct updates survive in the returned map.
5. Forward returns expressions, not committed values. Neither the model, original symbolic leaves nor an existing `StateSnapshot` is mutated. The caller executes the outputs/updates with explicit state feeds and chooses how to commit the result, for example through the [training lifecycle](../training/index.md).

Inference must return no state updates under the ordinary `Model` contract. Training behavior is defined by each child; `Merging` does not invent optimizer updates or random sampling. This initialized example uses a scalar BUFFER counter and real graph RNG, shares both through a distinct model view, and returns the final two-step updates explicitly:

<ApiExample file="BranchCompositionExamples.java" region="mergingTrainingState" />

## Gradients through the fork

`Merging` adds no derivative registry or alternate gradient semantics. It composes existing tensor operations and uses normal frontend reverse mode:

- Common input gradients sum contributions from **all branches**.
- A canonical shared parameter receives the sum of contributions from all uses; one state identity means one gradient target.
- Concat/stack route output cotangents back to their respective branch positions, including repeated branch/model uses.
- Add sends a cotangent to every branch; multiply uses each branch's product-rule factor.
- Explicit updated state may become an input to a later branch. Any differentiable path through those expressions remains in the same graph; no hidden detach is inserted.

Discrete state such as an INT64 RNG key/counter is not a trainable floating parameter. Dtype, operation and higher-order derivative restrictions remain those of the tensor frontend/backend; branching does not promise derivatives for nondifferentiable operations.

Terminology: [fork](../../appendix/glossary.md#fork), [merging](../../appendix/glossary.md#merging), [stack](../../appendix/glossary.md#stack), [concatenation](../../appendix/glossary.md#concatenation) and [conditional](../../appendix/glossary.md#conditional). The [fluent catalogue](fluent-families.md) provides initialized examples for both branch overloads and every merge ending.

## Fluent composition

`ModelBuilder.fork(name)` opens a `BranchBuilder`. Add branches using `branch(name, Model)` or `branch(name, Consumer<ModelBuilder>)`, then close the fork with `concat(axis)`, `stack(axis)`, `add()` or `multiply()`. The merge returns the owning sequential builder so the next layer consumes the merged activation.

The fluent fork has one current activation, so existing child models must have one input and one output; use reusable `Merging` directly for a complete multi-input boundary. A callback must append at least one step: use `.identity()` for an explicit pass-through path. Callback branches are built fresh at each outer `build()`, inherit the **final** outer precision/seed/weight/bias defaults, and keep the incoming activation's declared dtype. Existing child models remain reusable and keep their explicit precision and state identities; incompatible boundaries are rejected. A fork must be closed exactly once and must contain at least two distinctly named branches.

## Inspection and executable proofs

`structure()` contains an ordered wrapper for every named branch, each child's rebased hierarchy, and a final merge node. Branch attributes record its name and declaration index; merge attributes record the operation and the axis for concat/stack. The root retains the common public boundary. The merge node's inputs describe branch results, not extra public model ports. `layers()` retains rebased child rows followed by the merge row. Every state reference resolves to the composite's canonical schema, including shared references under different branch scopes. Inspection neither runs the graph nor implies internal edges inside opaque custom leaves.

In a saved authored model, the Concat wires determine operand order. Moving a block on the Workbench canvas leaves that order unchanged. A fluent `residual` publishes a separate Add node whose first operand is the skip input and whose second operand is the imported block's result.

`BranchCompositionExamples.verify()` uses the real pinned XLA CPU runtime with explicit host feeds. It checks numerical concat/stack/multiply values and input gradients, common two-input branch values/gradients, shared-parameter gradient accumulation, and two sequential shared BUFFER/RNG training updates against an explicitly unrolled two-draw reference. It also checks inference publishes no updates and the original initialized snapshot stays unchanged. Focused `MergingTest` cases cover cold initialization and frozen/shared identity behavior across views and differently named local bindings. These are executable proofs, not claims that an example's lazy graph ran merely because it was constructed.

Related: [model lifecycle and state](models.md), [layer families](layers.md), [conditional and loop composition](structured.md), [Java API](../api/index.md).
