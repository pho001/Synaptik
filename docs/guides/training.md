<!-- docusaurus
title: Training, updates, and continuation
sidebar_position: 6
-->

# Training, updates, and continuation

Training is not a mutable mode on a `Model`. A [model](../appendix/glossary.md#model) describes symbolic forward computations and named state. A `TrainingStep` freezes differentiation and optimizer expressions into a stateful graph; a `TrainingSession` owns the current device values. Begin with [models](../reference/nn/index.md), [gradients](../start/first-gradient.md), and [execution](execution.md). Runtime availability and supported dtypes remain [backend-specific](../backends/index.md).

## A complete small update

The following deliberately uses one F64 scalar parameter and a one-element batch. That makes every number inspectable rather than hiding the update behind a large layer initializer.

<ApiExample file="TrainingExamples.java" region="scalarModel" />

<ApiExample file="TrainingExamples.java" region="trainingAndResume" />

The loss is $L(w)=(wx-y)^2$, where $w$ is the weight, $x$ the input, and $y$ the target. Its derivative is $g=2x(wx-y)$. For $w=2$, $x=1$, $y=0$, and learning rate $\eta=1/8$, SGD gives $w'=w-\eta g=1.5$. The returned loss is **4, before the update**, not the loss of the new weights. Inference on the same session reads the current committed weights.

The simple `objective(targetDescriptor, callback)` requires a single-output model. The callback receives prediction first and target second; its result must be a floating rank-zero tensor. Model inputs come first in transient argument order, followed by the target. The callback and metric callbacks run outside ambient autocast. Explicitly cast the loss when its arithmetic needs a wider dtype; loss scaling does not silently choose a numerically safe objective for you. See [precision](precision.md).

## State and optimizer acceptance are different transactions

```mermaid
flowchart TD
  A[Validate input ABI and ownership] --> B[Execute forward and selected gradients]
  B --> C{Loss scaling enabled and gradients nonfinite?}
  C -->|No| D{Accumulation-only microbatch?}
  D -->|No| E[Candidate optimizer update and accepted counter]
  D -->|Yes| F[Store SUM gradients and pending count]
  C -->|Yes| G[Keep parameters, optimizer, pending gradients; back off scale]
  E --> H[Commit complete next DeviceState]
  F --> H
  G --> H
  H --> I[Publish pre-update loss and telemetry]
```

A successful stateful execution yields a complete next state. The session claims that state, increments `stateVersion()`, then releases the previous version. Input rejection or failure before that claim does not commit a replacement. A cleanup or host-download failure **after** the claim does not undo it. `stateVersion()` is a process-local diagnostic commit sequence, not a persisted optimizer counter.

With dynamic loss scaling, a rejected optimizer update is still a successful **session state transition**. Explicit model updates, including declared RNG or running-statistics updates, are not skipped. The finite guard covers selected scaled gradients, unscaled/cast gradients, and accumulated sums where configured. It does not establish a universal finite-loss or finite-candidate-parameter guarantee. Without scaling, there is no corresponding universal finite-gradient rejection policy. Do not equate `run()` returning normally with every floating result being finite.

## Optimizers and parameter groups

Choose `Sgd`, `Adam`, or `AdamW`; see the complete [optimizer reference](../reference/training/optimizers.md). SGD and Adam use coupled L2 decay, while AdamW uses decoupled decay. `parameters(paths)` limits differentiation/update ownership to selected model parameter paths. Unselected parameters remain available to forward computation but are not optimized. Groups are disjoint overrides over that selected set; every ungrouped selected parameter uses the default optimizer. Groups may use different supported optimizer algorithms. Group order is frozen and determines auxiliary slot naming, so it matters for raw-state continuation.

Coefficients are first checked as Java configuration numbers, then rounded and checked in the optimizer's working dtype during step construction. This second check matters: an apparently positive epsilon can round to zero, or a beta smaller than one can round to one. Such configurations are rejected, not repaired by an epsilon floor or a substituted beta. F16/BF16/F32/F64 use their canonical parameter dtype for optimizer arithmetic; FP8 parameters use F32 working/master state. Mixed policies already have F32 canonical weights: they do not add a second master copy. This describes graph construction, not bitwise agreement of floating arithmetic across compilers.

## Dynamic loss scaling

For scale $s$, differentiation uses $sL$ and divides selected gradients by $s$ before optimization. The published loss remains the original $L$. `LossScaling(initialScale, growthInterval, growthFactor, backoffFactor, minScale, maxScale)` makes the policy explicit; `dynamic()` uses 65536, 2000, 2, 0.5, 1, and 16777216 respectively. Scale and finite-step count are persisted slots. A finite applying step increments the counter and grows the scale at its interval, bounded by the maximum. Nonfinite selected gradients back off the scale, bounded by the minimum, and reset that counter. A finite accumulation-only microbatch does not advance growth history. Scaling cannot repair an overflow that already occurred in forward arithmetic.

## SUM accumulation, not implicit averaging

<ApiExample file="TrainingExamples.java" region="accumulation" />

For microbatch gradients $g_1,\ldots,g_k$, the accumulated gradient is $G=\sum_i g_i$. Synaptik does not divide by $k$ or by the number of examples. Choose loss normalization explicitly, especially when microbatch sizes differ. Coupled decay is added by the optimizer at application, rather than being added once per accumulated microbatch.

| Control | Pending sum | Optimizer application |
| --- | --- | --- |
| `RESET_AND_STEP` | Discard old pending values; use current gradient | Apply immediately; clear pending state |
| `ACCUMULATE` | Add current gradient | None |
| `ACCUMULATE_AND_STEP` | Add current gradient | Apply sum; clear pending state |
| `zeroGrad()` | Clear without forward execution | None |

Call `gradientAccumulation()` for manual controls. `accumulationSteps(k)` configures a runner window and enables the graph support on a model builder even for $k=1$. A prebuilt step must already contain that support. Runners apply a short final window at the epoch tail. Accumulation slots and pending count belong in checkpoints; discarding them changes the next update. With loss scaling, a nonfinite microbatch preserves the previous pending sum/count while backing off the scale.

## Native learning-rate schedules

A configured schedule stores F64 base rate $b$ and factor $f$, with effective rate $\eta=bf$ cast to each optimizer's working dtype. `constant()` keeps $f=1$. `warmupCosine(warmupSteps,totalSteps).minRatio(r)` uses accepted optimizer updates, not source batches, and has a terminal floor $r\in[0,1]$. Warmup requires $0\leq W<T$ and $T\geq2$. For one-based next-update index $j=u+1$, where $u$ is the number of accepted updates:

- during warmup, $f_j=j/W$;
- with $W=0$, cosine phase is $q=(j-1)/(T-1)$;
- after nonzero warmup, phase is $q=(j-W)/(T-W)$;
- cosine factor is $r+(1-r)(1+\cos(\pi\,\operatorname{clamp}(q,0,1)))/2$, clamped to $[r,1]$, and the floor is used at/after the final update.

`learningRateState()` explicitly downloads the accepted-update count and two scalars. `setBaseLearningRate(b)` replaces only the base scalar without recompiling; it accepts finite nonnegative values, including zero. Group rates preserve their initial ratio to the default rate under this shared base/factor. `ReduceLROnPlateau` changes the base, independently of the native factor and early-stopping history.

## Runners, validation, and exact continuation

<ApiExample file="TrainingExamples.java" region="runner" />

The [runner reference](../reference/execution/runners.md) explains owner-thread controls, metrics, validation, best checkpoints, plateau reduction, and all statuses. A model artifact contains a frozen program plus state, but not a source cursor. A run checkpoint also contains the source state, validation cursor, run plan, progress, metric accumulators, controllers, and configuration. See [persistence](persistence.md) and [data](data.md).

`initialState(modelValues)` means a new optimization history: exactly model-schema values seed fresh auxiliary slots. `resume(fullTrainingValues)` instead requires the exact full training schema and keeps every supplied bit. These are mutually exclusive. Raw snapshots do not prove that the rebuilt objective, optimizer/group configuration, selected paths, loss scaling, schedule, data order, or graph matches. You must preserve those invariants yourself; equal schema alone is insufficient. Loading a full training artifact recovers its frozen program, while a run checkpoint additionally restores authoritative consumed-data position. Exact raw-state restoration is not a promise that different backend/device floating computations remain bitwise identical.

## Related topics

- [Execution and ownership](execution.md), [trace interpretation](trace.md)
- [Training API families](../reference/training/index.md), [optimizer equations](../reference/training/optimizers.md)
- [Persistence](persistence.md), [data pipelines](data.md), [precision](precision.md)
- [Studio](../extensions/studio.md), [backend selection](../backends/index.md)
