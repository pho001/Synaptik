<!-- docusaurus
title: Runners, metrics, controls, and checkpoints
-->

# Runners, metrics, controls, and checkpoints

Use `TrainingRunner` to drive a training session from a batch source. **The runner owns the session; the caller owns the runtime and sources.** Numerical work, source consumption and state inspection happen synchronously on the thread that calls `run()`. A UI or controller thread may read detached snapshots and send controls; it must not execute native session calls itself.

See [train and validate a run](../../guides/training-run.md) for a working example.

<ApiExample file="TrainingExamples.java" region="runner" />

## Construction families

Use `RunValidation.validate(program, train, validation, options)` for a fresh run or
`RunValidation.validateResume(checkpoint, train, validation)` for a saved run. Both check
the declared signatures and run controls without reading a batch or opening a device.
For a single source, `RunValidation.validateInputs(program, phase, source)` checks every signature.
A `RunValidation.SignatureMismatch` identifies the failing signature and exposes the
phase, port and reason through `mismatch()`. The runner checks the actual session
and restores both cursors only after both sources accept their saved positions.

Pass an independent validation source for evaluation, or `null` for training alone.

- `create(trainingBuilder, source, validation, options)` compiles and owns a new session without changing the builder or exporting and reloading model state. This path closes the new session if attachment fails.
- `create(session, source, validation, options)` transfers the compiled session to the runner on success. If attachment fails, the caller still owns the session.
- `create(execution, modelArtifact, source, validation, options)` compiles a training session from the frozen artifact. The runtime and sources remain borrowed.
- `resume(execution, checkpoint, source, validation)` reopens the session and restores run metadata and source cursors. Supply validation exactly when the checkpoint contains it. The caller opens the runtime. The runner retains launch metadata but does not restore or verify an optimization profile for an already-open runtime.

For a builder backed by a model, the runner requests accumulation support only for a window greater than one and supplies a mutable constant rate for plateau reduction if no schedule was specified. A frozen step, compiled session, or artifact must already support the requested controls. Incompatible controls are rejected before the source advances.

`RunOptions(epochs,monitor,plateau,accumulationSteps)` describes a **total target epoch count**, not additional epochs after resume. Short constructors omit monitor/plateau and use accumulation window one. `epochs(n)`, `monitor(policy)`, `reduceOnPlateau(policy)`, and `accumulationSteps(k)` return immutable options. Epoch count and accumulation window must be positive. Validation requires an independent source and a frozen evaluation program, automatically captured from model metric callbacks. All source signatures are preflighted, including bucketed signatures; a representative descriptor list is not permission to emit undeclared shapes.

## Status and owner-thread control

```mermaid
stateDiagram-v2
  [*] --> READY
  READY --> RUNNING: run once
  RUNNING --> PAUSED: pause admitted at boundary
  PAUSED --> RUNNING: resume request
  RUNNING --> STOPPED: stop request
  PAUSED --> STOPPED: stop request
  RUNNING --> COMPLETED: target epochs
  RUNNING --> EARLY_STOPPED: validation patience
  RUNNING --> FAILED: unhandled execution or best-checkpoint error
  PAUSED --> FAILED: unhandled owner-loop error
  READY --> CLOSED: close
  STOPPED --> CLOSED: close
  COMPLETED --> CLOSED: close
  EARLY_STOPPED --> CLOSED: close
  FAILED --> CLOSED: close
```

`run()` may be entered once. `requestPause()` and `requestStop()` are requests, not interruption of an in-flight native batch; `resume()` clears the pause request and wakes the loop. Terminal runners ignore these control requests. A paused owner still processes queued save/read commands. Stop and join an active run before calling `close()`; closing while running rejects. Closing releases its session, not the runtime or sources.

<ApiExample file="TrainingExamples.java" region="runControls" />

This deterministic control example stops before owner-loop admission: pause/resume requests do not manufacture a PAUSED snapshot, no batch is acknowledged, and the scalar weight remains 2. The exhaustive lifecycle switch also shows how an application can explain every detached status without assuming that failure rolled state back.

`snapshot()` is a volatile detached `RunSnapshot`: phase/options, zero-based source epoch and committed batch position, declared epoch sizes, training progress, optional bounded failure diagnostic, and metrics. Reading it performs no native execution or state download. `RunPhase` is lifecycle status; `RunStage.TRAINING/VALIDATION` is current numerical stage. A paused run may be in either stage.

`saveRun`, `saveModel`, and `saveInference` each accept `path` or `(path,protectedPaths)` and return `CompletableFuture<Path>`. They queue work for a coherent owner-thread boundary. The protected list prevents overwriting source/checkpoint inputs, including recognized aliases; it is not an output directory allowlist. The bounded queue holds at most 32 commands and rejects excess work rather than creating unbounded memory growth. Completion means the save actually ran; enqueueing alone is not successful persistence. Handle exceptional completion. Likewise, `readState(name,offset,count)` returns a future for a bounded [state slice](../../guides/execution.md#exports-detection-and-inspection). Avoid waiting for a queued future on the numerical thread that must service it.

A queued save's I/O or runtime exception completes its future exceptionally without, by itself, failing the run. An unhandled failure when automatically saving the best checkpoint fails the run.

Cold `checkpoint()`, `modelArtifact()`, and `inferenceArtifact()` download coherent current state and require cold numerical access, not an active owner loop. `configuration(map)` attaches a detached reopen recipe before the run starts; all run saves retain it. It does not execute that recipe or serialize arbitrary callbacks.

## Source acknowledgement and failure boundaries

A source has idempotent `peek()`, explicit `advance()`, `nextEpoch()`, detached `snapshot()`, nonmutating `validateRestore(state)`, and `restore(state)`. It declares descriptors/signatures and exact batch/example counts. Training consumes/acknowledges a batch after the session's state commit, before downloading loss. If post-commit cleanup fails, the runner checks `stateVersion()` and still attempts the acknowledgement so the batch is not replayed against already-updated weights. Thus a failed run can have additional committed batches even when its last loss/metrics were not observed. Validation reads metrics before source advancement and commits its detached progress afterwards.

This is carefully ordered state management, not a distributed transaction that can roll back arbitrary source/provider failures. When a source advance fails or provenance becomes unsafe, checkpoint protection may reject saving rather than pretending cursor and weights agree. Never infer “nothing happened” solely from a thrown exception.

## Weighted metrics versus batch loss

A `MetricValue` publishes scalar total and integer count. For batches $b$, metric $M=\sum_b T_b/\sum_b C_b$, with $T_b$ the batch total and $C_b$ its explicit weight/count. This supports example/token weighting and masked objectives. An empty denominator yields no value; it is not silently zero. Training metrics use TRAINING forward outputs; validation metrics use current INFERENCE state and never run optimizer or model updates.

`MetricTotal(name,total,count)` stores a nonblank name, floating total, and nonnegative count; a zero count requires zero total. `value()` returns `OptionalDouble.empty()` for zero count. `MetricProgress(observedBatches,totals)` stores ordered unique metric names and nonnegative observations; `empty()` or `empty(names)` initialize empty accumulators. `EpochMetrics(epoch,training,validation,trainingBatchMean)` combines completed-epoch weighted metrics and the separate unweighted mean of published batch losses. Those quantities coincide only when the objective and weights make them coincide.

`RunProgress(completedBatches,completedExamples,activeNanos,lastLoss,epochLossSum,epochLossCount)` counts committed training batches/examples, active training time, optional last materialized pre-update loss, and the current epoch's batch-loss aggregate. `ValidationProgress(position,batchesPerEpoch,examplesPerEpoch,completedExamples,activeNanos,metrics)` holds the separate validation cursor, totals, and timing. `RunMetrics` contains stage, current training/optional validation progress, optional completed epoch, optional monitor/rate/plateau/accumulation state, and bounded loss history. `trainingOnly()` initializes an empty training view. The canonical constructor snapshots the supplied loss history, bounded by `MAX_LOSS_HISTORY` (4096).

`LossPoint(epoch,training,validation)` represents finite, optional weighted loss values for plotting. `loss(metricProgress)` selects the metric named exactly `loss`; it does not guess another metric or substitute raw batch loss. `from(epochMetrics)` extracts these values. Empty or nonfinite losses do not become fabricated plotted numbers.

<ApiExample file="TrainingExamples.java" region="metricMetadata" />

Here weighted loss is 2 while the separately supplied raw batch objective mean is 7. The chart copies the weighted loss, not the raw diagnostic. The example also calls both metadata preflight methods against an initialized pristine source and checks that its consumed position remains zero.

## Best checkpoints and early stopping

`ValidationMonitor(metric,direction,minDelta,patience,bestCheckpoint)` uses an exact published metric name; `direction` is `MIN` or `MAX`; `minDelta` is a finite nonnegative **absolute** improvement threshold. Patience and best checkpoint path are optional. `minimize(name)` / `maximize(name)` start with zero delta and neither stopping nor saving. `.minDelta(d)`, `.patience(n)`, and `.saveBest(path)` return new policies; patience must be positive.

Improvement is strict: MIN uses $best-value>\delta$, MAX uses $value-best>\delta$, where $\delta$ is `minDelta`. `MonitorState(lastEvaluatedEpoch,bestValue,bestEpoch,badEpochs)` stores detached history; `initial()` uses epoch -1 and no best. `observe(epoch,metric,policy)` requires **consecutive** completed validation epochs and a matching metric. A zero-count observation advances the evaluated epoch but leaves best and bad-epoch count unchanged. A nonempty nonfinite or insufficiently improved observation increments the bad-epoch count. `shouldStop(policy)` compares that count against configured patience. Best saves are full **run checkpoints** at the completed-validation boundary. Early stopping does not restore best weights automatically: live terminal state remains the latest state. Explicitly load a saved best checkpoint when that is your intent.

If the restored monitor has already reached its patience limit, the runner can stop before another batch. Moving a run file does not relocate the saved absolute `saveBest` path; a later improvement still writes there.

## Plateau reduction

`ReduceLROnPlateau(metric,direction,factor,patience,minDelta,minRate)` monitors validation independently. Factor is finite in `(0,1)`, patience positive, delta/minimum finite nonnegative. `minimize/maximize` default to factor .5, patience 2, zero delta/minimum; fluent setters return new policies. The initial minimum must not exceed the optimizer initial rate. Plateau requires runtime learning-rate support, supplied automatically when creating a runner from a model builder or frozen beforehand in a prebuilt step.

`PlateauState(history,reductions)` stores independent `MonitorState` and reduction count. `observe(epoch,metric,policy,baseRate)` returns `Decision(state,baseRate)`. On a nonempty observation exhausting patience, it proposes `min(baseRate, max(minRate, baseRate*factor))` and resets its bad-epoch count, even if the floor prevents an actual reduction. Only a strictly decreased base increments `reductions`; the policy never raises a base already below its minimum. Empty observations do not trigger a reduction. Plateau processing occurs before early-stop/best processing at epoch completion. It changes base rate only; native schedule factor and accepted-step count remain independent. Monitor/plateau history and the actual runtime base must agree on resume.

<ApiExample file="TrainingExamples.java" region="validationControllers" />

## Persistence and validation APIs

`RunCheckpoint(model,options,source,progress,metrics,validationSource,configuration)` contains the full training artifact, immutable plan, authoritative consumed-source states, observed progress, controller histories, and optional reopen recipe. Overloads omit configuration or initialize training-only metrics. `withConfiguration(values)` returns a new checkpoint. `RunFiles.save/load` have default-limits and explicit `RunCheckpointLimits` overloads for resumable `.synmodel` documents. Limits constrain total file bytes, each string's UTF-8 bytes, opaque source payload bytes, and embedded artifact limits. Default limits are 2 GiB total, 4096 bytes/string, 1 MiB/source payload, and default artifact limits. Bounded parsing, versions, checksums, and migration details belong to [persistence](../../guides/persistence.md).

`BatchSourceState(kind,identity,epoch,position,payload)` records a provider/version key, content/batching identity, nonnegative zero-based cursor and defensive-copy opaque bytes. It is not a serialization of an open file handle or prefetch queue. Resume reopens the source and reconstructs pending work from consumed position. `RunValidation.validateProgress(options,cursor,progress,batches,examples)` checks plan/counter arithmetic and declared epoch sizes; `validateMetrics(trainingNames,evaluationNames,trainCursor,validationCursor,train,validation,metrics)` checks ordered metric observations, epoch summaries, and training/validation stage consistency against source cursors without native execution. Checkpoint and runner construction perform additional controller/state consistency checks. These public preflights are useful for clients reviewing a saved run before opening a runtime.

## Related topics

[Execution guide](../../guides/execution.md), [training](../../guides/training.md), [data/prefetch](../../guides/data.md), [persistence](../../guides/persistence.md), [trace](../../guides/trace.md), [Studio](../../extensions/studio.md), [Java API](../api/index.md).
