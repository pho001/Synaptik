<!-- docusaurus
title: Training API reference
-->

# Training API reference

Use the `training` module to construct a frozen stateful graph; use [execution](../execution/index.md) to compile it and manage its live device state. For a worked example, choose [your first training update](../../guides/training-first-update.md), [training and validation](../../guides/training-run.md), or [optimizers and update policies](../../guides/training-optimization.md). For exact Java signatures, use the [generated Java API](../api/index.md).

## TrainingRequest: explicit graph inputs and ownership

`TrainingRequest` is an immutable record. Its complete constructor takes these parameters, in order:

| Parameter | Meaning |
| --- | --- |
| `loss` | Floating scalar objective, evaluated before updates |
| `dataInputs` | Ordered distinct transient input leaves, excluding state and synthetic accumulation control |
| `schema` | Complete model state declarations with concrete static descriptors |
| `stateInputs` | Exact schema-name to distinct input-leaf mapping; descriptors must match |
| `parameters` | Nonempty ordered unique selection of floating static `PARAMETER` entries to optimize |
| `updates` | Explicit next-state expressions for unselected model state; selected parameters cannot be overwritten |
| `lossScaling` | Optional frozen dynamic scale policy |
| `metrics` | Insertion-ordered nonblank names to scalar total/count pairs |
| `learningRate` | Optional frozen native factor policy with runtime base/factor slots |
| `parameterGroups` | Ordered, disjoint optimizer overrides on the selected paths |
| `gradientAccumulation` | Whether to add SUM-gradient slots, pending count, and mode input |

The five-argument constructor takes `loss`, `dataInputs`, `schema`, `stateInputs`, and `parameters`. It defaults the maps and list to empty, the optionals to absent, and accumulation to false. Use the complete constructor to supply explicit model updates or pass a known configuration in one call. All collections are defensive immutable snapshots. Input identity matters: reusing one tensor object for two transient/state leaves rejects. The `optimizer/sgd`, `optimizer/adam`, `optimizer/adamw`, `optimizer/groups`, `training/accumulation`, `training/learning_rate`, and `training/loss_scale` paths and their descendants cannot be model state names.

`withLossScaling`, `withMetrics`, `withLearningRate`, `withParameterGroups`, and `withGradientAccumulation` return new validated requests and preserve unrelated fields. They do not mutate an already captured step.

<ApiExample file="TrainingExamples.java" region="capturedStep" />

## TrainingStep and state initialization

`TrainingStep.capture(request, optimizer)` accepts an `Sgd`, `Adam`, or `AdamW` configuration without tracing. Use `capture(request, optimizer, trace)` to record one `CAPTURE` span for differentiation, update construction, and structural capture. Both overloads validate coefficients and freeze the graph without running a training batch.

- `graph()` exposes the full stateful training graph; `schema()` includes generated auxiliary slots; `modelSchema()` excludes them.
- `optimizer()`, `parameters()`, `parameterGroups()`, `lossScaling()`, `metrics()`, and `learningRate()` expose frozen metadata. Metric names match total/count publication order after the objective.
- `accumulationClear()` is present only when accumulation was captured and contains a state-only clear graph.
- `initialState(modelValues)` requires `initialModelSchema()`, which includes all non-generated state, including retained inference or evaluation buffers. It preserves those bits while initializing generated state. Counters, moments, and pending sums start at zero, except configured scale/base/factor seeds. FP8 masters initialize from logical parameters inside the first successful optimizer step.
- `initialAuxiliaryState()` returns symbolic initial expressions only for generated slots; model parameters are deliberately absent, permitting device initialization without host parameter storage.

Prefer `step.initialState(modelValues)` for a freshly captured step. The lower-level `TrainingState.initialize(complete, modelSchema, modelValues, optimizer, scaling, schedule)` checks supplied values against the separate declaration of all model slots. It rejects missing model values, existing optimizer history, and missing scale or rate policies for slots that require them. Only generated training slots receive initial values; nothing is inferred from which bytes happen to be missing.

Native training artifacts validate the exact generated optimizer, scaling, schedule and accumulation slots against their frozen metadata, even without groups or accumulation. A preparation or load fails if an expected slot or update is missing or mismatched; model buffers outside the reserved namespaces are not optimizer slots. This is a structural check, not a reconstruction of update equations or proof of their coefficients.

New training captures round optimizer constants directly to the parameter's working dtype. A beta that rounds to `1` is invalid, and SGD momentum that rounds to `0` has no buffer. BFLOAT16 coefficients round from binary64 without an intermediate FLOAT32 conversion. For frozen BFLOAT16 SGD, loading also accepts the complete buffer layout produced by the former FLOAT32 intermediate. The wire format does not record how the coefficient was rounded; loading preserves the frozen graph and does not rebuild its equations.

```mermaid
flowchart LR
  R[TrainingRequest] --> S[TrainingStep factory]
  O[Optimizer + groups] --> S
  S --> G[Frozen graph and full schema]
  M[Model StateSnapshot] --> I[initialState]
  G --> I
  I --> T[Full fresh training StateSnapshot]
  T --> E[Execution.training step]
```

## Accumulation and loss scaling types

`GradientMode` has `RESET_AND_STEP` (runtime ID 0), `ACCUMULATE` (1), and `ACCUMULATE_AND_STEP` (2). `runtimeId()` is the graph control encoding; ordinary session callers pass the enum rather than constructing that input manually. `AccumulationState(optimizerUpdates,pendingBatches)` contains nonnegative counters. `from(snapshot,optimizer)` reads the matching optimizer step and pending slots; `gradientState(parameter)` constructs a selected path's generated SUM slot name. `PENDING_STATE` names its pending-batch scalar.

`LossScaling(initialScale,growthInterval,growthFactor,backoffFactor,minScale,maxScale)` requires finite positive bounds with `min <= initial <= max`, positive growth interval, growth factor greater than one, and backoff in `(0,1)`. `dynamic()` supplies the documented defaults. See [training optimization](../../guides/training-optimization.md) for when the scale grows, stays unchanged or backs off.

<ApiExample file="TrainingExamples.java" region="accumulation" />

## Native schedule types

`LearningRateSchedule.constant()` returns `Constant`; constructing `new Constant()` is equivalent. `warmupCosine(warmupSteps,totalSteps)` defaults the floor ratio to zero. The record `WarmupCosine(warmupSteps,totalSteps,minRatio)` and immutable `.minRatio(value)` support an explicit floor. `initialFactor()` seeds the next update's factor: `1/warmupSteps` for nonzero warmup, otherwise 1. See [training optimization](../../guides/training-optimization.md) for equations and indexing.

`LearningRateState(updates,baseRate,factor)` requires a nonnegative accepted-update count, finite nonnegative base rate, and finite factor in `[0,1]`; `rate()` multiplies base by factor. `BASE_STATE` and `FACTOR_STATE` name F64 slots. `stepState(optimizer)` selects the root optimizer's accepted-step slot; `from(snapshot,optimizer)` validates scalar descriptors and reads these slots. This state is not the original immutable optimizer configuration.

## Related topics

[Optimizer constructor/reference](optimizers.md), [sessions and builders](../execution/index.md), [runner orchestration](../execution/runners.md), [precision](../../guides/precision.md), [persistence](../../guides/persistence.md).
