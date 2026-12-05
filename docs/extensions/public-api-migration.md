<!-- docusaurus
title: Removing extension wrappers
sidebar_position: 5
-->

# Removing extension wrappers

The temporary `execution.ExtensionApi` and `execution.ModelMetadata` wrappers have been removed. Applications use canonical public domain types and the original execution services. The `execution` module remains: sessions, host values, runners, source adapters, exact continuation and measured backend selection keep their existing implementations.

## Java migration map

| Removed entry | Supported replacement |
| --- | --- |
| `ExtensionApi.Artifacts`, model/program handles | `artifact.Artifacts`, `ModelArtifact`, `ModelProgram`, `TrainingProgram`, `EvaluationProgram` |
| Wrapped runtime/configuration/catalog | `runtime.Runtimes`, `RuntimeConfiguration`, `RuntimeDescriptor`, `DeviceRuntime` |
| Wrapped inference | `Execution.on(runtime, trace.context()).load(artifact).compileInference()` |
| Wrapped runners/checkpoints/progress/trace | Original `execution.run` types and `TrainingRunner.create/resume(...)` |
| Wrapped optimization/transition | `execution.RuntimeOptimization`, `RuntimeTransition` |
| Wrapped input validation/state slice/batch files | `execution.ArtifactInputValidation`, `StateSlice`, `execution.run.data.BatchFiles` |
| Copied dtype, dimensions, shape, tensor descriptor | `tensor.dtype`, `tensor.shape`, `tensor.TensorDescriptor` |
| Copied state schema/entry/role | `state.StateSchema`, `StateEntry`, `StateRole` |
| Copied layer hierarchy | `nn.model.LayerInfo`, `ModelStructure` |
| Copied graph/value/node/region/operation | Original `graph.ir` and `graph.capture` types |
| `Values.descriptor(value)` | `HostValue.descriptor()` |
| `Values.inputs(source)`, `Values.signatures(source)` | `BatchSource.inputDescriptors()`, `inputSignatures()` |
| `Values.scalar(...)` | Exact lane decoding through public dtype codecs; UI formatting stays in the application |
| Generic string property views | Typed operation/configuration records; presentation code extracts their displayed properties |

Remove test-only `FixtureViews.view/raw` conversions and compare the original canonical objects. The old tests requiring an execution-only classpath/signature surface no longer express the contract. Preserve their useful persistence, port-role and exact-state checks using public domain types.

## Preserved behavior

Graph identifiers remain local to their region. Stored bindings determine state ports; equal shapes or matching display names do not establish identity. Public outputs remain separate from state updates and gradient publications. Inspection stays cold and does not acquire native resources. Deep hierarchy browsing and shared structures retain their existing semantics.

The numerical owner thread and safe control/export boundaries are unchanged. A save request is not a completed export. Runtime/source ownership, raw scalar bits, optimizer/RNG/schedule/accumulation state, source cursors and overwrite protections retain their existing behavior. Applications close runners/sessions before their borrowed runtimes and sources.

This removes Java source/binary wrapper types and requires client recompilation/import changes; no permanent aliases are provided. It does not change artifact/checkpoint versions or rewrite stored files. See [public API and ownership](./public-api.md) and [the checked contract](../development/public-api.md).
