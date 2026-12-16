<!-- docusaurus
id: training-optimization
title: Choose an optimization and precision policy
-->

# Choose an optimization and precision policy

Get a correct [single update](training-first-update.md) at a constant rate and a supported baseline dtype before combining a schedule, accumulation, and mixed precision. These choices change what counts as an update and which state you must save.

## Pick an optimizer and parameter set

| Optimizer | Choose it for | Weight decay |
|---|---|---|
| `Sgd` | A simple fixed-rate baseline or explicit momentum controls | Coupled L2 |
| `Adam` | Adaptive first and second moments with L2 decay | Coupled L2 |
| `AdamW` | Adaptive first and second moments with decoupled decay | Decoupled |

See the [optimizer reference](../reference/training/optimizers.md) for constructor ranges, state and equations.

- To freeze part of a model, pass the exact paths to **update** via `parameters(paths)`. Unselected parameters remain available to forward computation. Use disjoint `ParameterGroup`s for selected paths that need different rates or optimizer algorithms; the default optimizer covers the remaining selected paths. Keep group order for raw-state resume: it determines auxiliary slot names.
- Java configuration validation is only the first check. Capture rounds coefficients to each working dtype and rejects values that no longer satisfy the constraints (for example, an epsilon that becomes zero or a beta that becomes one). It does not repair the coefficients. F16/BF16/F32/F64 use their canonical parameter dtype for optimizer arithmetic, whereas FP8 parameters use F32 working/master state. These are graph rules, not a promise of bitwise agreement across backends.

## Native learning-rate schedules

Use `.learningRate(LearningRateSchedule.constant())` for an editable base rate with factor `1`, or `.learningRate(LearningRateSchedule.warmupCosine(warmupSteps, totalSteps).minRatio(r))` for linear warmup and cosine decay to a floor. Budget `totalSteps` in **accepted optimizer updates**, not batches: accumulation changes how many batches feed one update, and nonfinite-gradient skips do not advance the schedule.

A schedule stores F64 base $b$ and factor $f$; the effective rate $\eta=bf$ is cast to each optimizer's working dtype. Group rates preserve their initial ratio to the default rate under the shared base/factor. For warmup length $W$, horizon $T$ and floor $r$, require $0\le W<T$, $T\ge2$ and $0\le r\le1$. For next-update index $j=u+1$ after $u$ accepted updates:

- During warmup ($1\le j\le W$), $f_j=j/W$.
- With no warmup ($W=0$), the cosine phase is $q=(j-1)/(T-1)$; after nonzero warmup it is $q=(j-W)/(T-W)$.
- In the cosine phase, the factor is $r+(1-r)(1+\cos(\pi\,\operatorname{clamp}(q,0,1)))/2$, clamped to $[r,1]$. At and after update $T$ the factor is $r$.

`learningRateState()` downloads the accepted-update count, base, and **next** factor when rate support is configured. `setBaseLearningRate(b)` replaces only the base without recompilation; it accepts finite nonnegative values, including zero. For validation-driven reductions, `ReduceLROnPlateau` changes the base, not the native factor or early-stopping history. See [schedule API types](../reference/training/index.md#native-schedule-types) and [plateau policy](../reference/execution/runners.md#plateau-reduction).

## SUM accumulation, not implicit averaging

Set a runner's microbatch window with `RunOptions.epochs(n).accumulationSteps(k)`. For `k > 1`, `TrainingRunner.create` enables graph support when building from a model and requires existing support when using a frozen step. The default window of one needs no accumulation support. Use `gradientAccumulation()` on a model builder for explicit session controls.

For microbatch gradients $g_1,\ldots,g_k$, the optimizer receives $G=\sum_i g_i$. There is **no** division by $k$ or by the example count. Choose objective normalization explicitly: if a window should represent a mean over its examples, each microbatch must contribute its sum divided by the intended window-wide denominator, not its own mean. Account for uneven sizes and short windows rather than assuming every window has the same denominator. Coupled decay is added once at application, not once per microbatch.

| Control | Effect on pending state | Optimizer application |
| --- | --- | --- |
| `RESET_AND_STEP` | Discard old pending values; use the current gradient | Apply immediately and clear pending state |
| `ACCUMULATE` | Add the current gradient | None |
| `ACCUMULATE_AND_STEP` | Add the current gradient | Apply the sum and clear pending state |
| `zeroGrad()` | Clear without a forward pass | None |

An applying mode requests an update; it does not override the finite-gradient guard. The runner requests a step at the end of the epoch even for a short window. If that last microbatch is nonfinite under loss scaling, previously pending SUM/count survive and the next epoch can continue the window. Save pending accumulation state when you intend to resume: dropping it changes the next update.

**Execution excerpt.** With the [SDK and XLA CPU backend installed](../start/install-sdk.md), two gradients of `4` sum to `8` before the weight moves from `2` to `1` at rate `0.125`. Find `accumulation()` in [TrainingExamples.java](../../examples/src/documentation/java/io/github/pho001/synaptik/examples/docs/TrainingExamples.java).

<ApiExample file="TrainingExamples.java" region="accumulation" />

## Choose mixed precision deliberately

Start with F32 or use F64 when needed and supported. Try `MIXED_FLOAT16` or `MIXED_BFLOAT16` when the selected backend supports the resulting graph and you want lower compute precision with canonical F32 weights. Mixed policies autocast eligible operations rather than making every tensor low precision. They do not add another F32 master copy. Pure F16/BF16 retain low-precision parameters and optimizer state, so small updates can round away. See [precision policies and operation-level rules](precision.md).

Objective and metric callbacks execute outside ambient autocast. Cast low predictions (and targets as needed) to an appropriate wider dtype **before** sensitive loss arithmetic. Widening cannot recover precision already lost in forward calculation; loss scaling does not choose the loss dtype for you.

## Dynamic loss scaling

Consider `.lossScaling(LossScaling.dynamic())` when low-precision gradients risk underflow. For scale $s$, differentiate $sL$, then divide selected gradients by $s$ before optimization. The reported objective is the original $L$. `LossScaling(initialScale, growthInterval, growthFactor, backoffFactor, minScale, maxScale)` defaults via `dynamic()` to `65536`, `2000`, `2`, `0.5`, `1`, and `16777216`, respectively.

- The scale and finite-step counter are persisted. An accepted finite applying step increments the counter and, at the interval, grows the scale up to the maximum. A finite accumulation-only batch does not advance growth history.
- The guard checks selected scaled gradients, unscaled/cast gradients, and accumulated sums when configured. On a nonfinite result it backs off the scale down to the minimum and resets the growth counter, keeping parameters, optimizer state and earlier pending gradients. Explicit model updates still execute. See [what the runner acknowledges](training-run.md#loss-optimizer-updates-and-source-acknowledgement).
- Scaling cannot fix overflow in the forward pass and does not guarantee finite loss or finite candidate parameters. Without scaling there is no corresponding universal nonfinite-gradient rejection policy.

See the [training API reference](../reference/training/index.md) for frozen graph configuration and telemetry types, and [save and resume](training-resume.md) for retaining optimizer, schedule, scaler and pending-gradient state together.
