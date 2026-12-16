<!-- docusaurus
title: Capture, specialization and named state
sidebar_position: 7
-->

# Capture, specialization and named state

These are three different boundaries: capture removes frontend identity, specialization resolves geometry, and state bindings give stable names to explicit transition ports. None allocates native storage. Prerequisites are [the lifecycle](lifecycle.md) and [scoped control flow](control-flow.md).

## What capture keeps—and discards

CaptureRequest selects ordered forward outputs, gradient requests and optionally declared inputs. Automatic gradient requests identify a floating scalar loss and target list; prepared requests carry an existing Gradients result. The facade differentiates once per exact automatic loss identity, then imports explicit primal recipes into a capture-local VjpContext. It is not a structural equivalence optimizer.

<ApiExample file="GraphExamples.java" region="preparedGradients" />

`fromGradients` selects the already built first derivative without rerunning AD. The explicit `Prepared` records also publish a second derivative assembled from a previous gradient expression; the `Automatic` record separately requests capture-time AD. Gradient publications preserve request and target positions, so consumers can distinguish these roles without interpreting the derivative's private producer structure.

CaptureTraversal performs an iterative identity traversal of all selected roots, visiting canonical producer siblings once per scope. It assigns dense zero-based graph-local IDs. Graph's immutable values/nodes record descriptors, ordered dependencies and typed operations. The temporary correspondence between frontend tensors and IDs never enters CapturedGraph.

Graph validation checks dense identities, definition order, unique definitions, graph boundaries, scoped interfaces and activity references. It does not repeat all operation semantic inference during structural capture. This separation lets callers capture a symbolic program without pretending unresolved dimensions are already concrete.

### Publications are roles, not new nodes

`CapturedGraph` holds a Graph, ordered forward `ValueId`s and ordered `GradientPublication` records. A gradient publication names a request and target position, a target descriptor, an optional primal port and a derivative port.

- **Ordered forward roles.** Two output positions can publish the same tensor. The physical result order is the first occurrence of each value across the forward roles and then the gradients.
- **Distinct derivative targets per request.** A target can appear in several requests. Forward, gradient, and independently scoped result/residual roles can share one physical value without duplicating its producer.

Disconnected floating targets select typed zero expressions. Their primal port is absent unless the target was independently captured; naming the target as metadata does not manufacture a dependency. This is why a result descriptor must be recorded separately from an optional primal ValueId.

### Input declarations determine the ABI

With explicit declarations, input order follows the supplied distinct leaf list, including unused leaves. A required undeclared leaf is rejected. Without declarations, order follows deterministic first encounter by traversal. Use explicit declarations at durable integration boundaries: changing a root's dependency order should not silently reorder a manually bound input list.

The [capture example](lifecycle.md#2-prepare-requested-derivatives) requests both the forward loss and its gradient while declaring one input port. It remains independent of devices or runtime initialization.

### Bind authored aliases and branches before capture

`GraphBinding.bind` replays an authored forward graph on ordered symbolic arguments. An authored `Alias` gives an identity use its own local ID, but binding resolves it to the same `Tensor` instance before differentiation. Binding a literal BOOL predicate executes only the matching residual-free `If` branch with its explicit formals. The authored graph remains unchanged; only the derived computation is captured and compiled.

## Shape specialization

A DynamicDimension names a compile-time symbolic identity. Two occurrences of the same named dimension must resolve consistently. ExpressionDimension can retain exact formulas or identity-bearing constrained unknowns; an unknown is not permission to choose an arbitrary compatible size.

<ApiExample file="GraphExamples.java" region="shapeBindings" />

This binds the symbolic `batch` extent to `3` and obtains a concrete F64 `[3]` result. The source symbolic graph remains reusable. GraphSpecializer preserves NodeId, ValueId and publication role order, resolves semantic target shapes, walks nested regions, and revalidates concrete primitive inference and control interfaces.

For `ShapeBindings.infer`, pass symbolic descriptors, actual descriptors and any fixed bindings:

1. Match the lists by position, with equal counts, dtypes and ranks. Actual shapes must be concrete.
2. Resolve a repeated symbol consistently. Supported single-unknown expressions use bounded nonnegative integer reasoning. For example, an even `2*batch` extent can determine `batch`; floor division may allow several answers.
3. Give explicit bindings for ambiguous equations. Fixed bindings are constraints, not values the next call may replace.

<ApiExample file="GraphExamples.java" region="inferShapeBindings" />

`ShapeValues` establishes a different kind of fact: the entries of a small integer scalar or vector in a symbolic `Tensor` DAG. For example, `RuntimeShapeOps.shape(x)` can carry the declared dimensions of `x` into a closed region without reading a buffer. A narrowing cast can make that fact conditional; consuming a guarded fact requires keeping the original runtime validation. Unknown payloads remain unknown and must use the runtime shape-operand path.

The symbolic and actual lists correspond positionally. In this example the concrete F32 `[3,4]` input determines `batch=3`, while the explicit `features=4` assignment remains fixed. An actual feature extent other than four is a conflict, not permission to replace that assignment.

Specialization can derive identity-based result unknowns from concrete primitive semantics rather than asking callers to bind private inferred dimensions. A contradictory reshape, invalid constraint, overflow, missing dimension or descriptor mismatch is rejected; specialization does not silently change the public tensor shape to satisfy native code.

### Runtime-dependent shapes and reverse replay

- **Length-aware Scan:** writers and lowering share `GraphScanRows` proofs. Each projected step separates semantic results, requested residuals and terminal shared-accumulator contributions. ONNX can still reject a native Scan whose singleton-row program has no wire representation.
- **Length-changing loop:** reverse replay visits only executed positions. Static slots use time-major histories. Variable slots store flattened lanes and dimensions with separate prefix offsets, so storage follows actual lane and rank counts, not the largest row. Zero steps produce empty lanes and dimensions with one zero in each offset vector. Authored histories keep their rectangular contract; unused tape slots are not captured. Packed tape requires `.synmodel` V16.
- **Nested runtime `If`:** retain the executed predicates and live pullback slots. A different evaluation point runs a local forward from its own initial RNG without committing its exit state. Rebuilding dynamic carry prefixes can take `n(n−1)/2` deterministic steps for `n` iterations; these reuse saved effects and do not draw. At `n=0`, both reverse and prefix replay are empty. Standard ONNX can carry supported packed slots as sequences, not expose the erased private RNG cursor as a tensor.
- **Private RNG without a tensor output:** the stage runs in order and commits only with its enclosing transaction. This needs `.synmodel` V17; unchanged programs keep their prior version. Export-only annotation kernels do not execute.
- **Unranked `GridSample`:** with two unranked operands, the executor caches a specialization after seeing concrete descriptors and uses the same ranked sampler. This deferred forward operation requires V18. The first-order pullback reuses the native VJP for the image and coordinates, checks the actual cotangent shape and derives an empty Jacobian shape from the primals without executing a pullback if there are no seed lanes. A graph storing this deferred pullback requires V19.

## Named state around a pure transition

A persistent parameter is not “a Tensor we happened to keep in a field”. StateSchema defines stable names, StateRole values and descriptors. StateCapture requires full explicit input declarations and a name-to-leaf map covering the schema exactly. State leaves must be distinct, explicitly declared and descriptor-identical to their schema entries. Update expressions must have the same descriptor and an existing schema name.

```mermaid
flowchart TD
  S[StateSchema: stable names / roles / descriptors] --> B[StateCapture boundary validation]
  I[Explicit state input leaves + transient leaves] --> B
  U[Named update roots] --> B
  O[Ordinary forward / gradient publications] --> B
  B --> G[StatefulGraph: Tensor-free graph + StateBinding positions]
  G --> L[Stateful lowering: physical ABI mapping]
  OLD[Old device state + transient inputs] --> E[Checked invocation]
  L --> E
  E --> P[Ordinary publications]
  E --> NEW[Accepted next state version]
```

StateBinding.inputIndex indexes the graph's input boundary. Its optional updateIndex indexes forward publication roles, not arbitrary node IDs. StateCapture appends one logical role per present update in schema order, even when it shares a physical value with a user output or another update. StatefulGraph separately records how many forward publications belonged to the caller, so internal updates are not accidentally presented as new user outputs.

<ApiExample file="GraphExamples.java" region="stateCapture" />

The schema name `weight` maps to input boundary position zero. The user-visible square is forward publication zero; StateCapture appends the separate update at publication one and keeps the original output prefix length one. These are boundary positions, not node IDs, and no mutation occurs during capture.

A missing update means carry the old state value forward. A role such as PARAMETER describes policy/metadata; it does not automatically ask AD for that entry. Training chooses parameter names explicitly and constructs update expressions. Runtime execution is a checked pure transition: old state plus transient inputs yields publications and a new state version. Rejection cannot partially mutate the old state. Independent buffer leases can share underlying memory without host readback; resource ownership remains a runtime contract.

## Persistence is a separate concern

Capture does not serialize. Logical artifacts encode validated Tensor-free graphs and metadata using an explicit allowlist and stable wire identities. State checkpoints store canonical named values; neither checkpoint nor artifact restores a frontend object identity or a native pointer. Native executable caching is a third, provider-qualified concern. Follow the [persistence guide](../guides/persistence.md) and [artifact admission reference](../reference/persistence/artifacts.md) rather than treating Java serialization of CapturedGraph as a supported format.

## Related topics

- [Module boundaries](modules.md) and [program lifecycle](lifecycle.md)
- [Training/execution guides](../guides/index.md)
- [Adding an operation: persistence consumers](../development/adding-operation.md#6-extend-allowlisted-persistence-deliberately)
- [Generated graph/state API reference](../reference/api/index.md)
