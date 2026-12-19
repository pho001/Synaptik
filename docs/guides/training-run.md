<!-- docusaurus
id: training-run
title: Train and validate a run
-->

# Train and validate a run

Use `TrainingRunner` to run multiple epochs, validate updated weights and save a checkpoint with the source position. Start with a [trainable model](training-first-update.md), an open runtime and separately prepared training and validation data.

## Prepare training and validation data

1. **Split before batching.** Keep validation samples out of training. Fit preprocessing on the training split, reuse it for validation and leave out training-only random augmentation. See `pipelineAndSplit()` in [TrainingExamples.java](../../examples/src/documentation/java/io/github/pho001/synaptik/examples/docs/TrainingExamples.java) for physical splits.
2. **Open two sources.** Use separate training and validation `BatchSource`s, both at epoch `0`, position `0` for a new run. Use `BatchSources.from(dataset)` for eager collation or `BatchSources.lazy(dataset)` with declared sample descriptors and stable identity. See [data preparation](data.md#from-samples-to-execution-batches).
3. **Inspect a batch without consuming it.** Call `peek()`, not `advance()`. List model inputs in declaration order, then the target. An unbatched sample descriptor does not include the leading batch axis.
4. **Check both signatures and epoch sizes.** Match dtypes, shapes and every bucket to the corresponding training or evaluation program. Check the batch size and the declared batch and example counts. `REQUIRE_FULL` rejects a remainder; `DROP` can omit validation examples.

> **Preflight checks declarations.** A lazy source can still fail if a later batch has an undeclared signature or the source emits the wrong batch or example count.

## Compile and validate

1. **Define the objective and a named metric.** The builder captures the training and inference-mode metric expressions. If you load a prebuilt step or artifact instead, validation needs a compatible frozen evaluation program.
2. **Create a runner.** Pass the training builder, both sources, and immutable `RunOptions` to `TrainingRunner.create(...)`. Epochs are a **total**, not an increment after resume.
3. **Run once and inspect the snapshot.** Call `run()` on the numerical owner thread. `snapshot()` gives detached progress and metrics; it does not download the full state.

With an initialized `model`, open `runtime` and prepared `batches` and `validation`, the core of the [complete Java example](../../examples/src/documentation/java/io/github/pho001/synaptik/examples/docs/TrainingExamples.java) (`runner()`) is:

```java
var training = Execution.on(runtime).training(model)
        .objective(model.outputDescriptors().getFirst(), (p, t) -> p.sub(t).mul(p.sub(t)).sum())
        .metric("loss", (p, t) -> MetricValue.mean(p.sub(t).mul(p.sub(t))))
        .optimizer(new Sgd(.125));
var options = RunOptions.epochs(2)
        .monitor(ValidationMonitor.minimize("loss").patience(3))
        .reduceOnPlateau(ReduceLROnPlateau.minimize("loss").patience(1));
try (var runner = TrainingRunner.create(training, batches, validation, options)) {
    runner.run();
    var snapshot = runner.snapshot();
    System.out.println(snapshot.phase());
}
```

For training without validation, use `TrainingRunner.create(training, batches, null, RunOptions.epochs(2))`. To sum gradients over multiple microbatches, pass options such as `RunOptions.epochs(2).accumulationSteps(4)`; see [SUM accumulation](training-optimization.md#sum-accumulation-not-implicit-averaging).

In the complete example, two independent cursors read the **same one-sample dataset** so the numbers can be checked by hand. Use held-out validation data for a real experiment.

| Epoch | Training loss before update | Validation loss after update |
| --- | ---: | ---: |
| 1 | `4.0` | `2.25` |
| 2 | `2.25` | `1.265625` |

The final snapshot is `COMPLETED`, the weight is `1.125`, and both validation results improve, so the complete example makes no plateau reduction.

**How metrics are combined:** Have the callback return a `MetricValue` total and count for the unit you want to weight: examples, tokens or valid elements. An epoch metric is the sum of totals divided by the sum of counts; it is absent when the count is zero. The unweighted mean of raw batch objectives is a separate diagnostic. Validation reads the current inference state without updating model or optimizer state.

## Monitor progress and save

Another thread can read `snapshot()` or request pause and stop. Neither request interrupts a batch in flight. Stop and join before closing an active runner. The runner closes its session; you close the borrowed sources and runtime.

### Choose what to save

| When | Action |
| --- | --- |
| **The run is active or paused** | Queue `runner.saveRun(latestPath)`. Check its `CompletableFuture<Path>` from a different thread; enqueueing alone does not save the file. The owner thread must not wait on itself. |
| **`run()` has returned** | While the runner is open, call `var saved = RunFiles.save(latestPath, runner.checkpoint())`. Retain the returned checkpoint when replacing the opened document again so the next save checks the new version. |
| **Validation reaches a new best** | Attach `saveBest(bestPath)` to the monitor policy to save a resumable `.synmodel` at the completed-validation boundary. |

If a best-file write fails, the previous file remains usable. Retry just the write with `runner.retryBestSave()`, or save the current run elsewhere and resume from that file; the runner retries the pending publication before consuming a batch. Neither operation repeats the validation decision. A latest save also remembers the exact version of the last successful best write, so restarting cannot overwrite a best file advanced by another writer.

**Set up the monitor.** For a metric named exactly `loss`, call `.monitor(ValidationMonitor.minimize("loss").patience(3))` on your `RunOptions` and pass the returned options to the runner. Use `maximize` for metrics where a larger result is better. Keep the best and latest destinations distinct from each other and from inputs. The parent directory must exist and support atomic replacement.

> **Early stopping does not restore best weights.** Load the best file explicitly to use it. A failure writing the automatic best checkpoint fails the run.

`saveModel` and `saveInference` omit source progress. See [which file to keep and how to reopen it](training-resume.md).

## Loss, optimizer updates, and source acknowledgement

| What you see | What it means |
| --- | --- |
| Reported training loss | The objective for that batch evaluated **before** its update. The latest materialized loss can lag committed progress if a host read fails. |
| Accepted optimizer update | One application of the optimizer, not necessarily a change in parameter bits. Accumulation-only batches and nonfinite-gradient skips under dynamic loss scaling do not increment the accepted-update count. Use `snapshot().metrics().learningRate()` or `.accumulation()` when the corresponding support is configured; do not infer updates from the batch count. |
| Acknowledged training batch | The runner advanced the source after the session committed, **before** loss readback. This includes accumulation-only batches and loss-scale skips that successfully commit device state. |

**On commit**, the session claims the next state, increments `stateVersion()` and releases the previous state. `stateVersion()` is a local commit sequence, not a persisted update counter.

**If something fails**, rejection before the claim leaves state unchanged. Cleanup or readback failure after the claim cannot undo it. If cleanup failed before acknowledgement, the runner checks the version and still attempts to advance the source. If that advancement fails, the runner can reject export rather than save a mismatched model and cursor.

**Validation uses a different order:** read metrics, advance its source, then commit detached progress.

A loss-scaling skip still commits eligible model updates (for example RNG or running statistics) and scaler backoff while leaving parameters, optimizer state and pending gradients unchanged. It is not a general finite-loss or finite-parameter guarantee; see the [loss-scaling policy](training-optimization.md#dynamic-loss-scaling).

For exact lifecycle statuses, metric fields and controller behavior, see the [runner reference](../reference/execution/runners.md). For interactive terminal and CLI operations, see [Studio training](../extensions/studio-training.md).
