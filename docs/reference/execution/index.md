<!-- docusaurus
title: Execution API reference
-->

# Execution API reference

Use `Execution` to capture a symbolic graph and run it with explicit inputs on a caller-owned runtime. `Execution` borrows that runtime; it does not put storage back into `Tensor` or discover data from global state.

- Use `compute` or `backward` for one-shot calls returning detached host values.
- Compile an owned function or session for repeated calls. Close it when finished; it does not close the borrowed runtime or caller buffers. Close leased device results before closing the runtime.
- Use a [runner](runners.md) to coordinate training with [batch sources](sources.md). It takes ownership of the session but borrows the runtime and sources.

See the [execution guide](../../guides/execution.md) for examples and the [Java API](../api/index.md) for exact signatures.

## Facade and function calls

`Execution.on(runtime)` disables capture/lowering tracing; `on(runtime,trace)` supplies it explicitly. `runtime()` and `trace()` expose those borrowed dependencies. `function(Tensor...)` and `function(List<Tensor>)` preserve output order. `FunctionBuilder.inputs` accepts varargs or a list of explicit ABI leaves; `gradients(Tensor...)` uses the sole forward output as scalar objective, while `gradients(loss,List<Tensor>)` selects one explicitly. Targets retain their requested order. `shapes(ShapeBindings)` fixes named dimensions. `compile()` returns an owned fixed-shape compiled function; `compilePolymorphic()` and `(maxSpecializations)` create bounded caches with default eight. `PolymorphicFunction` exposes input declarations, maximum and current specialization counts, closed status, device `execute(arguments)`, detached host `run(values)`, and `close()`.

`compute(output,bindings)` returns one detached value; `compute(outputs,bindings)` returns publication order. Bindings map tensor-leaf identities to detached `HostValue`s. `backward(loss,targets,bindings)` returns `BackwardResult(objective,gradients)`, with gradients in target order. Both calls specialize to concrete descriptors and required shape values. Extra explicit leaves stay in the ABI as unused inputs. The calls close temporary code, uploads and result leases before returning.

## Builder configuration families

### InferenceBuilder

`inference(model)` starts from a symbolic model. `initialState(values)` supplies exact model/inference values, `initializeOnDevice()` evaluates missing symbolic initializers once on the device, and `shapes(bindings)` fixes named dimensions. `compile()` returns the owned session, specializing on demand when input descriptors or shape values are needed. `specializationLimit(maximum)` changes the default capacity of eight, without forcing a dynamic compilation mode. Supplied values take precedence over initialization, which does not repeat for every batch.

### TrainingBuilder

`training(model)` supports all the following settings. `training(prebuiltStep)` instead uses its frozen objective/optimizer/scaling/selection/metric/schedule/groups/accumulation configuration; attempting to replace those model-only settings rejects.

| Method | Explicit meaning |
| --- | --- |
| `objective(target,callback)` | Target descriptor; callback `(prediction,target)` returns floating scalar; one-output model required |
| `optimizer(config)` | Default optimizer for selected paths not overridden by groups |
| `parameters(paths)` | Exact ordered trainable selection; defaults to model's trainable parameters |
| `parameterGroups(groups)` / `parameterGroup(group)` | Replace or append disjoint frozen overrides |
| `lossScaling(policy)` | Dynamic selected-gradient finite guard and persisted scale/history |
| `learningRate(schedule)` | Native factor policy with runtime base/factor; not a Java per-batch callback |
| `metric(name,callback)` | Unique nonblank name; callback produces total/count for TRAINING and INFERENCE captures |
| `gradientAccumulation()` | Capture manual SUM controls without configuring a runner |
| `accumulationSteps(steps)` | Positive runner microbatch window, enabling graph support for model path |
| `initialState(modelValues)` | Exact model bytes plus fresh auxiliary slots. For a prebuilt step, supply `artifact.state().project(step.initialModelSchema())` to retain all required values. |
| `resume(fullTrainingValues)` | Exact full-schema bytes, preserving all training state; mutually exclusive with initialState |
| `initializeOnDevice()` | Fresh missing model/auxiliary initializers on device once; supplied/resumed values win |
| `inference(graph)` | Prebuilt-step-only read-only exact-subset inference graph |
| `evaluation(program)` | Prebuilt-step-only frozen read-only scalar metric graph |
| `shapes(bindings)` | Fixed named-dimension bindings |
| `specializationLimit(maximum)` | Positive variant cache capacity (default eight); static compilation is unaffected |
| `batches(source)` | Borrow training source at epoch zero, before first committed batch |
| `validation(source)` | Borrow independent source; explicit evaluation metrics required |
| `epochs(total)` | Positive total epoch target, not additional resume epochs |
| `monitor(policy)` | Completed-validation best/early-stop policy |
| `reduceOnPlateau(policy)` | Independent completed-validation base-rate reduction policy |
| `compile()` | Session with automatic specialization; rejects runner settings instead of ignoring them |
| `compileRunner()` | Capture/compile once and transfer session to its [runner](runners.md) |

<ApiExample file="TrainingExamples.java" region="trainingAndResume" />

Training sessions opened from a model, a prepared step, or a stored artifact choose their compilation strategy from the training graph and any inference and evaluation graphs. With fixed input shapes and no runtime shape operands or dynamic regions, each graph compiles once at session creation. An unresolved input shape, runtime shape operand, or dynamic region enables bounded specialization on the actual inputs. This also applies when two batches have the same descriptors but different reshape sizes. Runners use the same session API.

### ArtifactBuilder

`load(ModelArtifact)` uses detached program and values. `load(Path)` and `load(Path,ArtifactLimits)` deserialize bounded files first; they do not initialize a symbolic model recipe. `shapes(bindings)` changes concrete bindings. `compileInference()` opens the inference-only program/state projection, even from a training artifact. `compileTraining()` requires embedded training metadata and restores its full state. Both choose automatic specialization; `specializationLimit(maximum)` only limits retained variants. An inference-only artifact cannot reconstruct optimizer history.

## Session call families

`InferenceSession` publishes `schema`, `inputDescriptors`, `program`, `isPolymorphic`, and `isClosed`. `infer(List<DeviceBuffer>)` returns an owned leased result; `run(List<HostValue>)` returns detached values. `snapshot`, `restore(values)`, `artifact`, and `save(path[,limits])` explicitly transfer state. Restore requires exact schema. Closing releases session code/state, not runtime or caller buffers.

Structured inference uses `StructuredOps.region(formals, captures, steps, results)` for closed lexical blocks and `ModelProgram.structured(...)` for the root. List only preceding values in a block's visible outer scope. Each tensor expression can use `StructuredOps.kernel` with explicit operands; surrounding sequence, optional and map operations consume the typed ports. The artifact validates blocks again at their actual placement. Execute public composite ports with `runValues(...)`, not with the device-buffer `infer(...)` API.

For dense string and complex ports, `ValueLayoutOps` builds layouts, selection and logical shape queries directly on typed `StructuredGraph.Port` values. Runtime controls can change rank; `ValueLayoutOps.rebind` infers fresh result types from replacement operands. For image data in those port types, `StructuredOps.centerCropPad` accepts explicit axes or all axes and an INT32/INT64 size vector.

`StructuredAdjoints.sequenceAtJacobian` builds a differentiable selection's dense Jacobian rows in the current sequence order, then restores the original member shapes. Each result member starts with the selected tensor's axes, followed by that member's axes. Only the selected member has identity lanes; an empty selected tensor contributes no lanes but keeps its axes.
For a path with inserts and erasures, `SequenceAdjoints.selectEdited` replays only membership, using ordinal IDs even for empty members. Dense values and their pullbacks can stay lazy; selecting one member never requires evaluating the values of an unrelated insertion.

`StructuredAdjoints.sequenceJacobianAt(block, targets, results, fresh)` differentiates a closed typed block with one floating tensor result. Target indices refer to the block's original input order. Dense tensor and tensor-sequence inputs can be targets; optional tensors or tensor sequences are fixed inputs. For stochastic blocks, supply the RNG cursor explicitly. The local forward pass records the executed branches, iterations, and masks for the reverse pass without updating session state.

`StructuredAdjoints.jacobianAt(block, point, targets, results, fresh)` builds a fragment for another evaluation point. It takes one actual port per formal and keeps formal slots independent even if two actual ports name the same value. Read-only tensor state is fixed. For supported map projections, only the packed values of a differentiated map receive cotangents; the result retains the replacement map's keys and member shapes. Fixed fitted operations run at the replacement point. Supported fixed host regions can re-infer result types from replacement captures without executing unselected branches, unvisited iterations or absent rows. The method returns an empty result if it cannot close and lower the typed result cone; it does not interpret a source-format graph.

For selections from edited sequences, the fragment resolves membership at the replacement point using the native index checks. Discrete selectors can read the replacement shape of a differentiated operand without sending it a cotangent through the selector. For a supported deterministic `SequenceMap` feeding an edit, the primal still validates all rows and column lengths; the pullback visits only the selected mapped row or inserted member.

A named cut can replace one publication while retaining independent sibling publications of a pure kernel or supported structured region. A loop or scan keeps the internal state that its history still needs, independently of a replacement final state. In a batched scan, the original carries still participate in batch agreement and only valid prefixes execute. If another needed value consumes a cut inside the same dense kernel, the kernel must expose that dependency as a port before it can be rebound. Dense `ValueLayoutOps.shapeOf` and `size` observe the actual geometry, including for a selected sequence member; they do not propagate a cotangent to tensor lanes.

`StructuredAdjoints.recordedJacobian` takes tensor observations from the same invocation, such as a dropout result and mask. Captured tensor conditionals match saved values by their original branch slots. Fixed host dependencies can supply tensor arguments without being differentiated. The objective can take tensor sequences as inputs; the resulting cotangents retain the actual member ranks and shapes. The method returns an empty result if constructing the adjoint would require a new draw.

`TrainingSession` adds the following to that ownership model:

| Family | Calls and observations |
| --- | --- |
| Metadata | `runtime`, `schema`, `modelSchema`, `inputDescriptors`, `optimizer`, `parameters`, `parameterGroups`, `lossScaling`, `metricNames`, `hasEvaluation`, `hasGradientAccumulation`, `isPolymorphic`, `learningRateSchedule`, `program` |
| Cold admission | `validateInputDescriptors(actual)`, `validateEvaluationInputDescriptors(actual)`; no compilation or mutation |
| Training | `step(deviceInputs)` / `(deviceInputs,mode)` return owned `TrainingResult`; `run(hostValues)` / `(hostValues,mode)` return detached pre-update objective |
| Read-only graphs | `infer(deviceInputs)`, `evaluate(deviceInputs)`, matching descriptor/name queries |
| Runtime controls | `learningRateState`, `setBaseLearningRate(baseRate)`, `accumulationState`, `zeroGrad` require corresponding captured support |
| State inspection | `stateVersion`, `readState(name,offset,count)`, full `snapshot`, model-only `modelSnapshot` |
| Replacement | `restore(fullTrainingValues)` requires full exact schema, uploads replacement before releasing previous values |
| Exports | `artifact`, `inferenceArtifact`, `save(path[,limits])`, `saveInference(path[,limits])` |
| Lifetime | `isClosed`, `close`; runtime and argument buffers remain borrowed |

`TrainingResult.loss()` borrows its original scalar objective buffer; `outputs()` borrows the full ordered publication list: loss, metric total/count pairs, optional schedule factor/accepted count, optional pending-gradient count and accepted count when not already published. `hasLearningRate`, `hasAccumulation`, and `hasOptimizerUpdates` guard optional telemetry accessors `learningRateFactor`, `pendingGradientBatches`, `optimizerUpdates`. These scalars describe committed state and the **next** update factor. They do not download automatically. `close()` releases result publications; their lifetime is independent of session closure but still bounded by the runtime.

## Other supported families

- [Host values and all factories](host-values.md)
- [Runner, checkpoint, metric, controller and validation APIs](runners.md)
- [Data adapters and embeddings](sources.md)
- [Measured optimization and target-transition API](../../guides/execution.md#current-measured-runtime-selection)
- `Execution.validateInputs(program, phase, actual[, namedOverrides])` checks the whole public tensor signature without a runtime. It returns temporary dimension bindings, excludes state and optimizer controls, and reports the phase, reason, and positional input index when known. A structured model with composite ports must use `runValues`.
- `ArtifactBuilder.constrainShapes(bindings)` applies temporary bounds without changing the saved program or its exports. `shapes(bindings)` explicitly replaces the model's saved dimension bindings.
- `ArtifactPaths.sameTarget(first,second)` compares filesystem target aliases for overwrite protection; I/O errors are not interpreted as inequality.
- `StoredDocumentKind.detect(path)` probes magic and returns `MODEL`, `RUN_CHECKPOINT`, or `UNKNOWN`; full validation remains a loader's responsibility.
- `StateSlice(name,descriptor,offset,values,stateVersion)` carries a bounded rank-one detached lane window with original declaration and optional live commit version; `from(snapshot,name,offset,count)` reads saved state without a runtime.
- `RunTrace.context`, `accept(event)`, `snapshot`, and `PhaseStats` aggregate explicit trace events; see [trace interpretation](../../guides/trace.md).

## Related topics

[Training API](../training/index.md), [execution ownership](../../guides/execution.md), [persistence](../../guides/persistence.md), [data](../../guides/data.md), [backend providers](../../backends/index.md), [Studio](../../extensions/studio.md).
