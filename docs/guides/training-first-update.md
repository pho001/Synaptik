<!-- docusaurus
id: training-first-update
title: Run your first optimizer update
-->

# Run your first optimizer update

Run one plain SGD update and check that a FLOAT64 scalar weight moves from `2` to `1.5` while the reported loss is `4`. Start here before a [dataset-driven run](training-run.md). The excerpts use an [installed SDK and XLA CPU backend](../start/install-sdk.md); the model declaration itself does not need a runtime.

## Define the model and the batch

**Symbolic model excerpt.** Declare `model/weight` with initial value `2` and multiply the input by that weight. The declaration does not execute the forward expression or allocate device state.

<ApiExample file="TrainingExamples.java" region="scalarModel" />

Bind input `x=[1]` followed by target `y=[0]`, both F64 host values of shape `[1]`. In this single-output model, `objective(targetDescriptor, callback)` passes `(prediction, target)` to the callback. Return a floating rank-zero loss: square the error and call `.sum()`. Objective and metric callbacks do not inherit ambient autocast; explicitly widen their operands when needed.

## Compile, update, and check the result

**Execution excerpt.** Compile on XLA CPU with `new Sgd(0.125)`. The first batch reports loss `4` and commits weight `1.5`; reopening the session and supplying that batch again reports `2.25` and commits `1.125`. The compile requirements request a mutable base rate so the example can inspect the accepted-update count via `learningRateState()`. The session owns compiled code and device state but borrows the runtime; close the session first.

<ApiExample file="TrainingExamples.java" region="trainingAndResume" />

With weight $w$, input $x$ and target $y$, the objective is $L(w)=(wx-y)^2$ and the gradient is $g=2x(wx-y)$. SGD uses $w'=w-\eta g$ with rate $\eta=1/8$.

| Call | Starting weight | Returned loss | Gradient | Committed weight | Accepted updates |
| --- | ---: | ---: | ---: | ---: | ---: |
| First `run(batch)` | 2 | 4 | 4 | 1.5 | 1 |
| Same batch after loading the saved session | 1.5 | 2.25 | 3 | 1.125 | 2 |

**`run` reports the loss before the update.** To inspect the current weight instead, `session.readState("model/weight", 0, 1).values().toDoubleArray()[0]` reads a bounded state slice. Inference on the same session uses the committed weight: for `x=[1]` after the first step, its prediction is `[1.5]`. The source asserts the reported losses and counts, checks the reopened session's final weight, and compares its full state with an uninterrupted second update. The `.synmodel` file in this example restores the session, not a cursor; the caller explicitly supplies the same batch again.

When differentiation needs saved forward intermediates, the loss, metrics, and model-state updates reuse that same forward computation. In particular, a recurrent training step does not run the forward recurrence separately to report loss. Previously saved training programs retain their captured graphs; recapture the training program to apply this optimization.

The complete [TrainingExamples.java](../../examples/src/documentation/java/io/github/pho001/synaptik/examples/docs/TrainingExamples.java) is readable directly in the repository. Look for `model()` and `trainingAndResume()`. With the [source build prerequisites](../development/build-from-source.md) and XLA CPU runtime installed, `./gradlew :examples:verifyDocumentationExamples --args="training"` runs the shared training examples without the docs server. See [runtime setup](../start/install-sdk.md) and [backend support](../backends/index.md) if runtime selection or compilation fails.

Next: [train and validate a run](training-run.md), [choose an optimization policy](training-optimization.md), or [save, resume, or start a new phase](training-resume.md).
