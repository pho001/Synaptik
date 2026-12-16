<!-- docusaurus
title: StableHLO and semantic lowering
sidebar_position: 2
-->

# StableHLO and semantic lowering

**Inspect a captured graph without a native compiler.** The [first lowering example](#start-with-a-real-detached-module) produces the text module and its signature; it does not load PJRT or IREE. See [tensor descriptors](../reference/frontend/concepts.md) for the value contract and [compiler/runtime stages](index.md) for what happens next.

[StableHLO](https://openxla.org/stablehlo) is an operation set and portability contract built on [MLIR](https://mlir.llvm.org/). It represents tensor computations with explicit element types, dimensions, operations and regions. It is neither a Java array library nor a promise that arbitrary text will compile on every device. Consult the official [StableHLO specification](https://openxla.org/stablehlo/spec) for operation semantics and [compatibility documentation](https://openxla.org/stablehlo/compatibility) for versioned portability. Synaptik currently emits textual MLIR, not a general-purpose StableHLO portable-artifact interchange file.

## Why a shared lowering layer exists

The frontend defines mathematical operations and builds symbolic derivatives. Capture converts the requested values into a Tensor-free immutable graph. The lowering layer then translates those semantics, including structured control flow and runtime checks, into a static compiler program. XLA and IREE consume the same semantic representation while owning their own physical optimizations and native execution.

```mermaid
flowchart TD
    C[CapturedGraph: values, operations, publications] --> S[GraphSpecializer]
    B[ShapeBindings: symbols to concrete sizes] --> S
    S --> G[Specialized graph with static descriptors]
    G --> E[StableHloLowering graph traversal]
    T[StableHloTarget: device and profile capabilities] --> E
    E --> N[Numeric / spatial / indexing / structured emitters]
    N --> M[MlirContext: SSA names, types, regions, checked status]
    M --> H[StableHloModule: text, physical ABI and target]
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

| To lower | Use |
| --- | --- |
| A static captured graph | `StableHloLowering.lower(captured)` uses empty bindings, the portable target and disabled tracing. |
| A graph with symbolic extents | Supply `ShapeBindings` to choose concrete sizes. |
| With diagnostics | Pass `TraceContext` for separate SPECIALIZE and LOWER events, independently of native COMPILE and EXECUTE events. |
| A specific compiler/device profile | Pass a `StableHloTarget` together with bindings and trace. |
| A graph with named state | `StableHloLowering.lower(statefulGraph, ...)` returns a `StatefulProgram` with the module and physical state bindings. |

### Lower with shape bindings

This example supplies a symbolic dimension, concrete bindings, the portable target and a non-reentrant trace collector:

<ApiExample file="BackendExamples.java" region="compilerWithBindings" />

The logical `FLOAT32[batch]` signature specializes to `FLOAT32[2]`, but no host `[2,3]` value exists in this IR-building step. If those numbers are supplied later, the square expression would produce `[4,9]`. Trace events describe specialization/lowering; they do not contain device results. A collector shared across Java threads would need synchronization; these examples collect only on the invoking thread.

### Direct stateful lowering

State schemas describe static named values; a transient input can still have symbolic batch size. Resolve that batch through `ShapeBindings` while preserving the state declaration:

<ApiExample file="BackendExamples.java" region="statefulLoweringWithBindings" />

The `StatefulGraph` overload uses the same lowering entry point as an ordinary captured graph. State is scalar FLOAT32, transient data specializes from `[batch]` to `[2]`, and the update is a scalar again. The expected `2 + sum([3,4]) = 9` is a mathematical interpretation, not a readback during lowering.

Already-static graphs need no concrete substitutions. The trace-only overloads and default stateful overload make that distinction explicit:

<ApiExample file="BackendExamples.java" region="loweringWithTrace" />

Passing `ShapeBindings.empty()` does not assign missing symbols: it is sufficient here precisely because every dimension is already static. Omitted state updates produce carry-through bindings, not in-place mutation.

### Choose the lowering target

Without an explicit target, lowering records `StableHloTarget.PORTABLE` and avoids provider-specific capabilities. With a target, it can use capabilities declared for that provider, device family and compilation profile. For example, XLA CPU uses `stablehlo.fft`; IREE CPU expands the same transform into other StableHLO operations.

Read `RuntimeDescriptor.Profile.target()` to specialize for a declared profile without opening a native runtime:

<ApiExample file="BackendExamples.java" region="lowerForCatalogTarget" />

A catalogue profile describes policy, not hardware availability or support for every graph. When lowering for the default device of an opened runtime, call `StableHloLowering.lower(graph, bindings, runtime.device().target(), trace)`. For another destination, pass that device's `target()` and compile on that same device. For static graphs without tracing, pass `ShapeBindings.empty()` and `TraceContext.disabled()`. `DeviceRuntime.compile` accepts a portable module or one with the exact selected device target. A mismatch fails before native compilation; a portable module still needs native qualification on the destination.

## Specialization is not a dtype rewrite

A symbolic dimension permits a logical program to describe multiple concrete input sizes. Native compilation here requires a static ABI. Specialization substitutes concrete sizes, verifies constraints and records concrete descriptors. A missing/inconsistent shape binding is a specialization error, not a reason to invent a size or infer data from numerical buffers.

For an input descriptor with shape $(B,D)$, bindings $B=8$ and $D=16$ produce shape `(8,16)`. $B$ denotes the batch dimension and $D$ the feature dimension. Its element type is unchanged. This is different from a cast, [promotion](../appendix/glossary.md#promotion), [autocast](../appendix/glossary.md#autocast), or compiler optimization profile selection. Those concepts must not be conflated when comparing native providers.

Lowering can use a wider intermediate work type for specific numerical algorithms. That implementation detail is not blanket permission for a provider to demote the physical program. For example the emitter's numerical helpers use opmath precision for certain lower-precision statistics/approximations and finish at the declared output descriptor. The module's physical input/output dtype remains the contract that uploads, execution and readback must honor.

## What the module contains

`StableHloModule` is the immutable input to native compilation. It carries:

| Component | Meaning |
| --- | --- |
| `text` | Complete textual MLIR module with a public `main` entrypoint. |
| `inputs` | Physical arguments in invocation order, with static shapes and exact dtypes. |
| `outputs` | Physical result descriptors, including private checked status if present. |
| `forwardResults` | Requested logical forward-output order mapped into physical result indices. |
| `gradients` | `StableHloModule.GradientResult` records mapping gradient request/target indices to physical result slots and target descriptors. |
| `errorResult` | Optional final scalar INT32 status slot. |
| `runtimeChecks` | Ordered messages selected by positive status codes. |
| `target` | Lowering capabilities used to build this module. |

Construction copies lists and validates static shapes, publication slots, gradient descriptor agreement and the checked-status convention. It does not invoke a native MLIR parser or prove that arbitrary manually supplied `text` implements the metadata. Treat manual module construction as a low-level compiler boundary: inconsistent text/signature will fail later or violate an executor's assumptions. Prefer the real lowering entrypoints for frontend computations.

An illustrative physical signature might be `(tensor<2xf32>) -> (tensor<f32>, tensor<2xf32>)`: one vector argument, a scalar forward result and a vector gradient. These are conceptual type examples, not a dump promised to match emitter SSA names or optimized native code. The source example returns the actual text if you need to inspect it.

## Aliases are publications, not repeated work

Logical output roles can share one physical value. Suppose a request publishes an expression directly and also requests a derivative that simplifies structurally to that same graph value. The frontend/capture ABI may assign both roles the same physical slot. The runtime must resolve each role using metadata, not assume that forward outputs are followed by a separately allocated block of gradients.

The same rule matters for state. `StableHloLowering` maps each capture-time update publication through `module.forwardResults()` to a physical result slot in its `StatefulProgram.Binding`. An absent update carries through the prior state's value. It is not a zero tensor or a host copy. User forward outputs occupy the original publication prefix; appended state updates stay private to the transition machinery.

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

Length-aware scans whose nonempty length vector is known at lowering time to equal the full time extent run without padding masks or a length-bound check. The dense traversal still honors cotangent activity and any checks inside the step. Runtime or shorter lengths continue to use the valid-prefix semantics.

Native RNN, GRU and LSTM lowering also omits its length checks and padding masks when a nonempty `INT64` length vector is a compile-time splat equal to the full time extent, for both traversal directions. Runtime length inputs retain masking and validation even if a particular batch happens to be full.

Native GRU and LSTM cells share a numerically stable sigmoid lowering with their autograd trajectories and ordinary tensor activations. Contiguous FP32 slices of a three- or four-gate projection stay floating-point when every consumer uses them only for arithmetic, including a saved gate read arithmetically by a sibling Scan. Slices whose stored representation can be observed keep the bit-preserving indexing path. This optimization does not select a backend or require a compiler flag.

For a status-free scan without cotangent activity, a read of only the last executed coordinate can use the final carry when both publish the same step value and every row is known to run every step. Other consumers, including backward, still keep any history they read. For reverse traversal the last executed coordinate is index zero.

`CompiledFunction.inspect()` asks a provider for the optimized structure and compiler memory estimates. XLA provides this on supported PJRT paths; external plugins may omit it, and IREE explicitly rejects it. A reprint of StableHLO is not native inspection. Compiler memory estimates are not measured process RSS or guaranteed allocator peaks.

## Versions and interoperability limits

The XLA CPU toolchain metadata pins StableHLO **1.20.1**, commit `b9029ac2228a12e176ea20e56f7d3dcb6bf8a019`, through the selected XLA build. The IREE **3.14.0** compiler has its own pinned dependency closure; its notice lock refers to an IREE StableHLO revision `57f1d925d4ea258fa882c37d02e0124c5d57a5b9`. These are compiler dependency pins, not a claim that every emitted construct is qualified on all targets or that both compilers internally use the same revision. See [XLA provenance](xla.md#pinned-native-inputs) and [IREE provenance](iree.md#pinned-native-inputs).

Portable model/state artifacts store logical programs and detached state, not these native executables or a physical allocation plan. Reopening an artifact on another provider means admitting its semantics and compiling for the selected target, not loading a universally portable VMFB or PJRT executable. Unsupported operations, dtypes or hardware combinations must fail explicitly.

## Production source walkthrough

1. [`StableHloLowering`](../../compilers/stablehlo/src/main/java/io/github/pho001/synaptik/stablehlo/StableHloLowering.java) calls `GraphSpecializer`, emits graph values, appends status if checks were generated, and constructs publication-slot mappings.
2. [`MlirContext`](../../compilers/stablehlo/src/main/java/io/github/pho001/synaptik/stablehlo/MlirContext.java) is a package-private implementation utility for SSA values, types, broadcasting, reductions, regions and first-error status. It is not a supported user builder API.
3. Numeric, indexing, convolution, pooling, neural-state and scan helpers in the same package implement actual operation semantics. They are deliberately not separate public extension registries.
4. [`StatefulProgram`](../../compilers/stablehlo/src/main/java/io/github/pho001/synaptik/stablehlo/StatefulProgram.java) wraps the same lowered module with physical state bindings; no second AD pass is involved.
5. [`StableHloTarget`](../../compilers/stablehlo/src/main/java/io/github/pho001/synaptik/stablehlo/StableHloTarget.java) describes lowering policy and checks compatibility with the module's recorded target.

## Related topics

[Compiler/runtime overview](index.md) · [XLA](xla.md) · [IREE](iree.md) · [Adding a backend](adding-backend.md) · [Adding operations](../development/adding-operation.md) · [Java reference](../reference/api/index.md) · [Glossary](../appendix/glossary.md)
