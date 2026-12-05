<!-- docusaurus
title: Adding a frontend operation
sidebar_position: 2
-->

# Add an operation end to end

This guide is for contributors changing the built-in frontend vocabulary, not application authors registering an arbitrary callback. The operation hierarchy is sealed and persistence is allowlisted. Read [typed operations/inference](../architecture/typed-operations.md), [AD](../architecture/autograd.md), [module dependencies](../architecture/modules.md) and the relevant [frontend family](../reference/frontend/index.md) before editing.

A feature is complete when real consumers can build, differentiate where promised, capture, specialize, persist where supported, lower and execute it with documented semantics. Merely adding a fluent method or making an exhaustive switch compile is insufficient.

## 1. Decide composition versus a new primitive

Prefer composition when existing operations already express the required mathematics, exceptional-value behavior, type rules and shape behavior without an unacceptable program expansion. For example, a sum of squares needs no new primitive:

```java
Tensor x = Tensor.input(DataType.FLOAT64, Shape.of(2)); // symbolic F64 [2]
Tensor squaredNorm = x.mul(x).sum(); // F64 []; at x=[2,-3], denotes 13
Tensor dx = squaredNorm.backward().get(x); // F64 [2], denotes [4,-6]
```

The composition immediately inherits capture, AD, lowering and supported persistence of its existing nodes. It still needs a coherent public factory contract, numerical tests and documentation. It does **not** justify claiming stronger precision or singular-value behavior than the chosen expression actually has.

A primitive is justified when it adds real semantic information: native contraction geometry, stable special-function meaning, a multi-output relationship, indexed reduction policy, explicit randomness/state or scoped control flow. Avoid primitives solely to freeze one temporary evaluation recipe. Conversely, do not implement a genuine structured recurrence as host-unrolled arithmetic merely to avoid extending downstream consumers.

Write the contract first: ordered operands/results; admitted dtype categories and promotion; rank/axis/broadcast rules; scalar/empty/symbolic shapes; exceptional values and ties; derivative/subgradient and discrete operands; value-dependent checked errors. Separate mathematical semantics from backend-qualified finite accuracy and performance.

```mermaid
flowchart TD
  S[Specify semantics and consumer examples] --> Q{Existing operations preserve the contract?}
  Q -->|yes| C[Composition factory]
  Q -->|no| P[Typed primitive + immutable attributes]
  C --> R[Consumer-visible regression and docs]
  P --> I[Pure inference + canonical factory]
  I --> A[Ordinary-op VJP / explicit nondifferentiability]
  A --> G[Capture and specialization]
  G --> W[Allowlisted persistence + compatibility]
  W --> L[Shared lowering + checked status]
  L --> N[Native provider qualification]
  N --> R
```

## 2. Put the semantic decision in one typed place

Choose the existing Operation family according to responsibility, not the backend instruction you intend to emit. Core operations are in `tensor.operation.Operation`; extended records live in ElementwiseOperation, ReductionOperation, IndexOperation, LinearOperation, SpatialOperation, NeuralOperation or StructuredOperation. Add immutable operation-specific records/enums for geometry and policies where needed. Do not recreate a generic kind/string-attribute registry.

Attribute constructors should reject intrinsically invalid metadata and snapshot lists. Descriptor-dependent checks belong in inference, not constructors that would need Tensor objects. An axis, padding, loss reduction or tie rule is semantic; a device ordinal, compiler profile, autotuning choice or native cache path is execution configuration and must not enter a logical operation record.

Define canonical operand/result ordering explicitly. Multi-output producers must create all siblings once. Downstream AD and capture address those output positions, so result ordering is part of the public contract, not a convenient local list order.

## 3. Extend pure inference and canonical factories

Extend the appropriate family inference and its dispatch from OperationInference. Reuse DataTypeRules/DataTypePromotion and shape utilities rather than copying axis/broadcast logic. Descriptor-only inference and Tensor construction must agree exactly. Inference may inspect immutable descriptors/attributes; it must never open a runtime, inspect host element values or ask a provider whether a kernel exists.

Expose a responsibility-based factory in `tensor.ops`, then delegate fluent Tensor convenience methods to it. Follow existing factories: normalize public notation where required, apply the **existing** lexical autocast policy only if the family is eligible, and create a TensorProducer. Let TensorProducer call OperationInference and create canonical outputs. Do not manually instantiate provenance or construct equivalent siblings using separate producers.

Use `Operation.Mul` as a concrete source trail: `BinaryOps.mul` delegates to its canonical binary helper; OperationInference uses numeric same-category promotion and ShapeBroadcast; TensorProducer creates its one output. A descriptor-only consumer can exercise exactly the same semantics:

```java
var left = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 1));
var right = new TensorDescriptor(DataType.FLOAT32, Shape.of(1, 3));
var outputs = OperationInference.infer(new Operation.Mul(), List.of(left, right));
// outputs contains one F32 [2,3] descriptor; no Tensor or storage was allocated.
```

For family-specific consumers, use the corresponding helper rather than bypassing its checks. For example, contraction inference validates paired axes and preserves the public output-axis ordering:

<ApiExample file="GraphExamples.java" region="contractInference" />

Cover valid and invalid arity, category, rank, axes and geometry. Include negative axes where supported, singleton broadcasting, scalar/zero-sized inputs and symbolic dimensions. Keep established error ordering when a factory normalizes metadata after an admission check; moving a check can change which error a consumer receives.

## 4. Implement ordinary-operation VJPs

Route the typed operation through VjpDispatcher and its family rules. The dispatcher receives ordered canonical outputs and their incoming cotangents. Implement a joint rule when outputs share a coupled derivative/trajectory; do not repeatedly reconstruct independent primal occurrences for each sibling.

For multiplication $y=a\odot b$, a cotangent $g=\partial L/\partial y$ contributes $g\odot b$ to $a$ and $g\odot a$ to $b$. Here $\odot$ denotes elementwise multiplication and $L$ is a floating scalar loss. `BinaryVjpRules.mul` composes exactly these ordinary expressions. Dispatcher normalization reduces each contribution to its operand shape and casts back to its floating dtype before accumulation. Repeated input identities still contribute through every operand position.

Reuse canonical forward outputs where mathematically appropriate, as Exp/Sqrt do. Preserve absent cotangents versus present numerical zero expressions; replacing absence with zero can execute inactive singular arithmetic. Do not introduce integral/BOOL gradients or differentiate index/predicate/stopping choices. State the chosen subgradient/tie policy at nondifferentiable boundaries instead of relying on implementation accident.

Autograd suspends ambient autocast. New VJPs should compose the same ordinary factories under that existing rule, not create a private precision policy or backend-specific derivative call. Test higher derivatives when advertised, disconnected targets, shared operands, broadcasting, multiple live output cotangents and a precision scope around a pre-existing typed primal.

Spatial derivative descriptors are useful examples of why operand ordering must be documented independently from forward factories. Convolution input gradients take `[output cotangent, kernel]`, weight gradients take `[primal input, output cotangent]`, and max-pool gather takes an input-space tangent rather than a pooled cotangent. The following calls validate these domains and the window-sum transpose without allocating storage:

<ApiExample file="GraphExamples.java" region="spatialAdjoints2d" />

The corresponding rank-five contracts use depth, height and width in that order:

<ApiExample file="GraphExamples.java" region="spatialAdjoints3d" />

<ApiExample file="GraphExamples.java" region="automaticDifferentiation" />

## 5. Preserve capture and specialization boundaries

A bodyless immutable typed operation can normally cross capture as GraphOperation.Primitive. Its payload must not retain Tensor, TensorProducer, FunctionBody or ScanBody references. If a new semantic form contains bodies, update capture to translate them into independently scoped GraphRegions and extend structural validation; do not smuggle frontend objects into a captured primitive.

Capture must preserve identity, canonical siblings, ordered role aliases and explicit unused inputs. It must not repeat AD or re-infer arbitrary symbolic semantics during traversal. Add tests selecting only a non-first sibling, rejecting duplicate forward requests and within-request duplicate targets, accepting cross-role or cross-request aliases, retaining a disconnected target's metadata and preserving explicit declared input order.

GraphSpecializer must resolve any shape-bearing semantic attributes as well as value descriptors and nested regions. It reuses OperationInference to validate concrete primitive descriptors and derive resolvable result unknowns. A symbolic operation that captures successfully can still have an invalid concrete binding; add that negative case rather than teaching a backend to reinterpret it silently.

For operations admitted inside Scan, inspect ScanSemantics, ScanSpatialSemantics and ControlFlowScanSemantics. Ordinary Scan and length-aware ROW/SHARED admission are different contracts. Declare actual row/contributor/terminal behavior, control dependencies and recurrence closure; never make a catch-all “supported” branch to bypass proofs. Extend activity/scoped VJP handling if the new operation changes derivative control behavior.

Presence channels are lexical participation rules, not tests for numerical zero. This initialized transition demonstrates separate merge-operand scopes and the seeded emission root:

<ApiExample file="GraphExamples.java" region="scanActivity" />

## 6. Extend allowlisted persistence deliberately

`artifact.internal.WireTypes` is the closed logical wire vocabulary. New persisted record/enum/attribute types require deliberate registration with permanent IDs. Append a fresh ID; never renumber or reuse an existing one. Encoding a primitive's wrapper is not enough if its nested attributes are not allowlisted.

Review the wire fingerprint, enum representation, record component layout and historical version handling together with ProgramCodec/ProgramValidation. A new record or layout change may require a format/version compatibility decision; do not automatically bump a number without defining which old files remain readable. Existing historical adapters explicitly decode prior layouts rather than relaxing fingerprints or guessing missing fields. Keep old fixture expectations intact and add the new roundtrip/rejection cases.

Persist only the Tensor-free logical boundary, not Java serialization of the frontend DAG or a native executable. Exercise save/load through public Artifacts APIs and then consume the restored model/program. A codec-only object equality test misses a lost semantic attribute that changes execution. Coordinate format details with the [persistence guide](../guides/persistence.md), [artifact admission](../reference/persistence/artifacts.md) and [wire/version reference](../reference/persistence/formats.md); state checkpoints are a separate value format and do not need an operation tag merely because a new operation exists.

## 7. Lower shared semantics, then qualify native execution

Extend the responsible shared `stablehlo` lowering component rather than duplicating semantics in each provider. Preserve descriptor/result order, checked error status and control-region interfaces. Index operations need actual bounds/replacement/reduction behavior; numerical primitives need correct dtypes, exceptional values and signed-zero/tie behavior where contractual. Avoid fake fallbacks that silently substitute zeros or narrower arithmetic on unsupported targets.

The shared representation is not proof of universal native support. Run actual provider/device tests for each advertised target, covering supported dtypes and precision policies. If a native compiler lacks a capability, surface its supported boundary accurately and document the qualification. Do not weaken frontend mathematical semantics globally to accommodate one target.

Read [adding a backend](../backends/adding-backend.md), [XLA](../backends/xla.md) and [IREE](../backends/iree.md) for compiler/runtime ownership, pinned toolchains and target-specific evidence. Native optimization/kernel selection belongs behind those boundaries, not in operation inference or graph capture.

## 8. Test real consumers and publish the contract

Use focused existing suites as patterns, not as a requirement to copy every file:

| Boundary | Representative source suites | Assert |
|---|---|---|
| Frontend / descriptors | `tensor/.../operation/OperationInferenceTest`, family expression tests | Actual descriptors, category/geometry rejection, canonical siblings and symbolic admission. |
| Derivatives | `tensor/.../autograd/*AutogradTest` and numerical family suites | Expected values/gradients, shared/broadcast operands, discrete boundaries, higher derivatives where promised. |
| Capture / concrete shape | `graph/.../capture/GraphCaptureTest`, `GraphSpecializerTest`, `ShapeInferenceTest` | Tensor-free graph, role order, aliases, nested scopes and invalid bindings. |
| Persistence | `artifact/.../internal/ProgramCodecTest`, `ModelArtifactTest` | Public roundtrip preserves semantics; malformed/unknown/versioned inputs reject safely. |
| Shared lowering | `stablehlo/.../NumericLoweringTest`, `ControlFlowHigherDerivativesTest`, family native tests | Real emitted semantics, checked failures and numerical execution, not only text fragments. |
| Provider consumers | XLA `execution/*RegressionTest`, IREE backend/workflow tests | Real public Execution/model/training program on each qualified provider. |

Choose tolerances from the dtype/operation contract; do not “fix” a failing precision test by broadly increasing tolerance. Finite differences away from singularities complement exact expected derivatives but do not define tie/subgradient semantics. Include a real downstream composition such as a loss, model layer or training update so integration is not established solely by private helper calls.

Document every public overload/parameter, default, output shape/dtype, discrete boundary and relevant exception in Javadocs. Include an initialized short example with values/shapes before and after, a shared snippet region and meaningful numerical verification. Update the frontend family reference, math/notation/glossary if new concepts appear, qualification notes and this architecture if boundaries actually change. Do not advertise unsupported persistence, higher AD or backend/device coverage.

## Related topics

- [Verification workflow](verifying-changes.md) and [documentation workflow](documentation.md)
- [Adding an NN layer](adding-layer.md)
- [Source dependency rules](../architecture/modules.md#rules-when-changing-source)
- [Public API extension design](../extensions/public-api.md)
