<!-- docusaurus
title: StableHLO and semantic lowering
sidebar_position: 2
-->

# StableHLO and semantic lowering

Prerequisites: [compiler/runtime stages](index.md), [tensor descriptors](../reference/frontend/index.md), and [graph architecture](../architecture/index.md). You do not need a native compiler to follow the lowering example. The `stablehlo` module is a Java emitter and metadata layer; it does not load PJRT or IREE merely because a lowering class is referenced.

[StableHLO](https://openxla.org/stablehlo) is an operation set and portability contract built on [MLIR](https://mlir.llvm.org/). It represents tensor computations with explicit element types, dimensions, operations and regions. It is neither a Java array library nor a promise that arbitrary text will compile on every device. Consult the official [StableHLO specification](https://openxla.org/stablehlo/spec) for operation semantics and [compatibility documentation](https://openxla.org/stablehlo/compatibility) for versioned portability. Synaptik currently emits textual MLIR, not a general-purpose StableHLO portable-artifact interchange file.

## Why a shared lowering layer exists

The frontend defines mathematical operations and builds symbolic derivatives. Capture converts the requested values into a Tensor-free immutable graph. The lowering layer then translates those semantics, including structured control flow and runtime checks, into a static compiler program. XLA and IREE consume the same semantic representation while owning their own physical optimizations and native execution.

```mermaid
flowchart TD
    C[CapturedGraph: values, operations, publications] --> S[GraphSpecializer]
    B[ShapeBindings: symbols to concrete sizes] --> S
    S --> G[Specialized graph with static descriptors]
    G --> E[StableHloLowering graph traversal]
    E --> N[Numeric / spatial / indexing / structured emitters]
    N --> M[MlirContext: SSA names, types, regions, checked status]
    M --> H[StableHloModule: text plus Program ABI]
    H --> X[XLA PJRT compile]
    H --> I[IREE compiler to VMFB]
```

A compiler often uses **SSA** (static single assignment): an IR value is defined once and later operations refer to it. This is not Java object mutability. A loop carries values between iterations through region arguments/results rather than mutating a frontend Tensor. A [region](../appendix/glossary.md#ir) is a nested block of computation, for example the true branch of a conditional or a loop body.

## Start with a real detached module

<ApiExample file="BackendExamples.java" region="lowerWithoutRuntime" />

Here the input is FLOAT32 `[2]`, while the reduction produces FLOAT32 `[]`. The exact host numbers do not belong to the module: `[2,3]` will be supplied only at execution. In mathematical notation,

$$
L(x)=\sum_{i=0}^{1}x_i^2,\qquad \nabla_xL=[2x_0,2x_1].
$$

$x$ is the two-element input, $i$ indexes its elements, $L$ is the scalar loss, and $\nabla_xL$ is the vector of partial derivatives with respect to those input elements. The gradient requested during capture is already another symbolic graph value when lowering begins. There is no XLA-specific or IREE-specific second automatic-differentiation pass in Synaptik.

`StableHloLowering.lower(captured)` resolves shapes with `ShapeBindings.empty()` and disables lowering tracing. The overload accepting bindings supplies concrete dimensions for polymorphic graphs. The overload accepting `TraceContext` reports separate SPECIALIZE and LOWER phases, independently of later runtime COMPILE and EXECUTE events. `new StableHloCompiler().lower(...)` is the `ProgramCompiler` adapter used by both native providers. `StatefulLowering.lower(...)` additionally resolves named-state updates through the ordinary publication mapping.

### Direct compiler adapter with shape bindings

The adapter's public method takes all three boundary inputs explicitly. This example initializes a symbolic dimension, concrete bindings and a non-reentrant trace collector, then directly calls `StableHloCompiler.lower` as well as the corresponding static overloads:

<ApiExample file="BackendExamples.java" region="compilerWithBindings" />

The logical `FLOAT32[batch]` signature specializes to `FLOAT32[2]`, but no host `[2,3]` value exists in this IR-building step. If those numbers are supplied later, the square expression would produce `[4,9]`. Trace events describe specialization/lowering; they do not contain device results. A collector shared across Java threads would need synchronization; these examples collect only on the invoking thread.

### Direct stateful lowering

State schemas describe static named values; a transient input can still have symbolic batch size. Resolve that batch through `ShapeBindings` while preserving the state declaration:

<ApiExample file="BackendExamples.java" region="statefulLoweringWithBindings" />

This directly calls both `StatefulLowering.lower` and the stateful `StableHloCompiler.lower` overload. State is scalar FLOAT32, transient data specializes from `[batch]` to `[2]`, and the update is a scalar again. The expected `2 + sum([3,4]) = 9` is a mathematical interpretation, not a readback during lowering.

Already-static graphs need no concrete substitutions. The trace-only overloads and default stateful overload make that distinction explicit:

<ApiExample file="BackendExamples.java" region="loweringWithTrace" />

Passing `ShapeBindings.empty()` does not assign missing symbols: it is sufficient here precisely because every dimension is already static. Omitted state updates produce carry-through bindings, not in-place mutation.

## Specialization is not a dtype rewrite

A symbolic dimension permits a logical program to describe multiple concrete input sizes. Native compilation here requires a static ABI. Specialization substitutes concrete sizes, verifies constraints and records concrete descriptors. A missing/inconsistent shape binding is a specialization error, not a reason to invent a size or infer data from numerical buffers.

For an input descriptor with shape $(B,D)$, bindings $B=8$ and $D=16$ produce shape `(8,16)`. $B$ denotes the batch dimension and $D$ the feature dimension. Its element type is unchanged. This is different from a cast, [promotion](../appendix/glossary.md#promotion), [autocast](../appendix/glossary.md#autocast), or compiler optimization profile selection. Those concepts must not be conflated when comparing native providers.

Lowering can use a wider intermediate work type for specific numerical algorithms. That implementation detail is not blanket permission for a provider to demote the physical program. For example the emitter's numerical helpers use opmath precision for certain lower-precision statistics/approximations and finish at the declared output descriptor. The module's physical input/output dtype remains the contract that uploads, execution and readback must honor.

## What the module contains

`StableHloModule` is an immutable record implementing the neutral `Program` interface. It carries:

| Component | Meaning |
| --- | --- |
| `text` | Complete textual MLIR module with a public `main` entrypoint. |
| `inputs` | Physical arguments in invocation order, with static shapes and exact dtypes. |
| `outputs` | Physical result descriptors, including private checked status if present. |
| `forwardResults` | Requested logical forward-output order mapped into physical result indices. |
| `gradients` | Request/target pairs mapped into physical result slots and target descriptors. |
| `errorResult` | Optional final scalar INT32 status slot. |
| `runtimeChecks` | Ordered messages selected by positive status codes. |

Construction copies lists and validates static shapes, publication slots, gradient descriptor agreement and the checked-status convention. It does not invoke a native MLIR parser or prove that arbitrary manually supplied `text` implements the metadata. Treat manual module construction as a low-level compiler boundary: inconsistent text/signature will fail later or violate an executor's assumptions. Prefer the real lowering entrypoints for frontend computations.

An illustrative physical signature might be `(tensor<2xf32>) -> (tensor<f32>, tensor<2xf32>)`: one vector argument, a scalar forward result and a vector gradient. These are conceptual type examples, not a dump promised to match emitter SSA names or optimized native code. The source example returns the actual text if you need to inspect it.

## Aliases are publications, not repeated work

Logical output roles can share one physical value. Suppose a request publishes an expression directly and also requests a derivative that simplifies structurally to that same graph value. The frontend/capture ABI may assign both roles the same physical slot. The runtime must resolve each role using metadata, not assume that forward outputs are followed by a separately allocated block of gradients.

The same rule matters for state. A state update refers to a physical result slot after lowering. `StatefulLowering` maps the capture-time update publication through `module.forwardResults()`, then creates `StatefulProgram.Binding` records. An absent update is a carry-through of the prior state's value. It is not a zero tensor or a host copy. User forward outputs occupy the original publication prefix; appended state updates stay private to the transition machinery.

## Checked semantics survive compilation

StableHLO's numerical semantics do not automatically implement every frontend precondition. The emitter therefore threads a private first-error status through checked control flow. A check evaluates a Boolean predicate, reduces non-scalar predicates where required, and writes a positive error code only while the incoming status is zero. Branches and loops carry status explicitly; checked loops stop at the first recorded failure. Structured row activity can mask inactive row elements so they do not spuriously reject an otherwise valid invocation.

```mermaid
sequenceDiagram
    participant C as Checked operation
    participant S as Private status
    participant R as DeviceRuntime
    participant U as Caller
    C->>S: Record first failed precondition, preserving prior error
    S-->>R: Final scalar INT32 with physical outputs
    R->>R: Synchronize and inspect status
    alt status == 0
        R-->>U: Publish outputs / new state leases
    else positive known code
        R->>R: Release unpublishable outputs
        R-->>U: Throw corresponding checked argument error
    end
```

An external executor of the module must implement the same rule: **do not publish numerical results or replacement state before checking the private final status**. A failed invocation cannot commit a new state version. It also does not mutate the old state, because inputs are immutable and never donated.

## Lowering is not native optimization

`StableHloLowering` is deterministic semantic translation and concrete specialization. It is not a promise of final fusion boundaries, memory allocation, device instruction count or performance. XLA can rewrite the program into optimized HLO and native code. IREE lowers through its own compiler pipeline to VMFB and HAL executables. Comparing emitted StableHLO operation counts is therefore not a substitute for inspecting or measuring real native execution.

`CompiledFunction.inspect()` asks a provider for an actual optimized structural summary and compiler memory estimates. XLA implements it; IREE currently explicitly rejects inspection. Reprinting StableHLO and calling it optimized native inspection would be incorrect. Compiler memory estimates are also not measured process RSS or guaranteed allocator peaks.

## Versions and interoperability limits

The XLA CPU toolchain metadata pins StableHLO **1.20.1**, commit `b9029ac2228a12e176ea20e56f7d3dcb6bf8a019`, through the selected XLA build. The IREE **3.14.0** compiler has its own pinned dependency closure; its notice lock refers to an IREE StableHLO revision `57f1d925d4ea258fa882c37d02e0124c5d57a5b9`. These are compiler dependency pins, not a claim that every emitted construct is qualified on all targets or that both compilers internally use the same revision. See [XLA provenance](xla.md#pinned-native-inputs) and [IREE provenance](iree.md#pinned-native-inputs).

Portable model/state artifacts store logical programs and detached state, not these native executables or a physical allocation plan. Reopening an artifact on another provider means admitting its semantics and compiling for the selected target, not loading a universally portable VMFB or PJRT executable. Unsupported operations, dtypes or hardware combinations must fail explicitly.

## Production source walkthrough

1. [`StableHloLowering`](../../stablehlo/src/main/java/io/github/pho001/synaptik/stablehlo/StableHloLowering.java) calls `GraphSpecializer`, emits graph values, appends status if checks were generated, and constructs publication-slot mappings.
2. [`MlirContext`](../../stablehlo/src/main/java/io/github/pho001/synaptik/stablehlo/MlirContext.java) is a package-private implementation utility for SSA values, types, broadcasting, reductions, regions and first-error status. It is not a supported user builder API.
3. Numeric, indexing, convolution, pooling, neural-state and scan helpers in the same package implement actual operation semantics. They are deliberately not separate public extension registries.
4. [`StatefulLowering`](../../stablehlo/src/main/java/io/github/pho001/synaptik/stablehlo/StatefulLowering.java) adds physical state binding metadata without a second AD pass.
5. [`StableHloCompiler`](../../stablehlo/src/main/java/io/github/pho001/synaptik/stablehlo/StableHloCompiler.java) adapts these entrypoints to the neutral runtime SPI.

## Related topics

[Compiler/runtime overview](index.md) · [XLA](xla.md) · [IREE](iree.md) · [Adding a backend](adding-backend.md) · [Adding operations](../development/adding-operation.md) · [Java reference](../reference/api/index.md) · [Glossary](../appendix/glossary.md)
