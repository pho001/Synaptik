<!-- docusaurus
title: Typed operations and inference
sidebar_position: 4
-->

# Typed operations and descriptor inference

A [descriptor](../reference/frontend/index.md) pairs a dtype with a logical shape. It answers “what kind of value does this expression produce?”, not “where is its memory?”. Read [the lifecycle](lifecycle.md) first if this distinction is unfamiliar.

## One operation occurrence, canonical outputs

The sealed `Operation` vocabulary includes core records such as Add, Sum and Full and the ElementwiseOperation, ReductionOperation, IndexOperation, LinearOperation, SpatialOperation, NeuralOperation and StructuredOperation families. Records retain only meaningful semantic parameters: an axis, a target shape, convolution geometry, reduction/tie policy, recurrence direction or a closed structured body. There is no supported public `OperationKind` plus untyped attribute-map registration API.

A factory in `tensor.ops` owns frontend convenience and normalization. TensorProducer snapshots ordered operands, calls OperationInference on their descriptors, and creates exactly one canonical Tensor per output position. A recurrent producer's sequence and final-state outputs therefore belong to one occurrence, not independent reconstructed calls. Capture and AD rely on that identity relationship.

```mermaid
flowchart TD
  T[Tensor fluent method] --> F[Responsibility-based tensor.ops factory]
  D[Direct family factory] --> F
  F --> P[TensorProducer: operation + ordered inputs]
  P --> I[OperationInference.infer]
  V[Descriptor-only validation] --> I
  I --> FI[Family inference / dtype and shape algebra]
  FI --> O[Ordered immutable output descriptors]
  O --> C[Canonical producer outputs]
  C --> AD[AD and structural capture]
```

Descriptor-only inference creates no Tensor, producer, graph identity, storage or device. For example, an Add applied to F32 `[2,1]` and F32 `[1,3]` descriptors infers F32 `[2,3]`; replacing the second descriptor with BOOL is not permission to treat truth values as numeric lanes. The exact family rule determines admitted categories and promotion.

Family-specific inference helpers are public entry points when the operation family is already known. The following fragment checks an actual contraction descriptor: paired axes disappear, and uncontracted left axes precede uncontracted right axes. Neither constructing the record nor calling inference calculates a matrix product.

<ApiExample file="GraphExamples.java" region="contractInference" />

The same separation applies to predicates and reductions. A predicate changes dtype to BOOL while retaining geometry; a keep-dimensions reduction changes geometry while retaining its floating dtype:

<ApiExample file="GraphExamples.java" region="elementwiseInference" />

<ApiExample file="GraphExamples.java" region="reductionInference" />

## Validation belongs at the semantic boundary

Operation records validate immutable attributes where meaningful; inference validates operand arity, category, shape and relationships to those attributes. Shape utilities centralize axis normalization, right-aligned broadcasting, reductions and transformations. Never copy a slightly different broadcasting implementation into a backend or new factory.

“Numeric promotion exists” does not imply every operation admits every numeric dtype. Add/Sub/Mul use numeric promotion; Div/Reciprocal/Exp/Log/Sqrt require floating values. Cast and shape-only transforms have broader admission. A BOOL comparison result is not an automatically differentiable floating tensor. Spatial and neural families add geometry/layout restrictions beyond ordinary broadcasting.

Logical shapes can contain static dimensions, named extents and exact expression dimensions. Inference does not choose arbitrary runtime sizes. Broadcasting rejects compatibility that cannot be proved locally. Some Shape-based reshape/expand/sum-to-shape contracts defer checks until concrete specialization: accepting a symbolic expression does not establish that every future binding is legal. The `-1` reshape notation additionally needs a known element count.

## Semantic attributes are not execution policy

An axis, loss reduction, scatter reduction, arg-extrema tie policy, padding or attention mask meaning changes the mathematical program and belongs in a typed logical value. A compiler profile, autotuning choice, device ordinal or cache path does not; those belong to runtime/provider configuration. Do not serialize a selected kernel into a logical operation to avoid implementing a real backend policy boundary.

For constants, ScalarValue preserves its exact dtype and bits. Host scalar conversion and runtime floating conversion are distinct contracts. For example, constructing a typed Full is exact logical scalar storage; executing a float cast is qualified by the native backend's conversion semantics. Logical equivalence does not promise NaN payload identity through arbitrary arithmetic or cross-provider bitwise equality.

Policy enums are not interchangeable flags. This example passes every loss-reduction member through its actual neural descriptor, showing which policies preserve a sample domain and which publish a scalar:

<ApiExample file="GraphExamples.java" region="lossReductionPolicies" />

Likewise, scatter collision policies change addressed values, not the base/result descriptor. Their initialized example includes replacement, addition, multiplication and both extrema:

<ApiExample file="GraphExamples.java" region="scatterReductionPolicies" />

## Autocast remains a frontend policy

Selected family factories consult `tensor.precision` before constructing a producer and insert ordinary Cast operations. OperationInference sees the resulting actual operand descriptors. TensorProducer, capture and XLA do not secretly reapply the policy. Sensitive normalization scalar parameters retain their own admission rules rather than being widened indiscriminately.

AD suspends an enclosing autocast scope while it builds derivatives. It follows casts already present in the primal and normalizes contributions to the actual input descriptor. This prevents a newly active forward policy from changing the derivative of an existing program.

## Ordinary and structured operations

Most immutable operations can be retained by GraphOperation.Primitive. Tensor-bearing If/While/Scan records cannot: capture converts their bodies into GraphRegion values and records role counts/order. Bodyless RNN/GRU/LSTM semantic records remain logical primitives; shared lowering implements their genuine time recurrence. “Primitive” at this IR boundary means an immutable leaf in the graph-operation vocabulary, not “one hardware instruction”.

At the graph boundary, identifiers address local definitions, not frontend tensors or runtime buffers. The following explicitly builds a square and its derivative, then assigns separate forward, gradient and saved-region roles:

<ApiExample file="GraphExamples.java" region="logicalGraph" />

Structured descriptors must validate closed signatures rather than execute the bodies to discover their results. Each independently closed frontend template owns distinct formal Tensor identities, even when their descriptors are equal:

<ApiExample file="GraphExamples.java" region="ifInference" />

<ApiExample file="GraphExamples.java" region="whileInference" />

The [operation extension guide](../development/adding-operation.md) uses this path end to end, including VJP, semantic serialization, shared lowering and native qualification. Adding a record without those consumers is incomplete.

## Related topics

- [Frontend API families](../reference/frontend/index.md) and [generated Javadocs](../reference/api/index.md)
- [Symbolic AD](autograd.md) and [control-flow IR](control-flow.md)
- [Capture and specialization](capture-specialization-state.md)
- [Backend implementation](../backends/adding-backend.md)
