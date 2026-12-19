<!-- docusaurus
id: training-resume
title: Save, resume, or start a new training phase
-->

# Save, resume, or start a new training phase

Saving the current model is not the same as saving your place in a run. Decide whether you need the next unacknowledged batch, the same optimization state with caller-supplied data, or model values for a fresh phase.

## Choose the file for the next operation

| Goal | Save or open | Expected outcome |
| --- | --- | --- |
| Resume an interrupted runner | `.synmodel` with continuation from `saveRun` or `RunFiles.save(path, runner.checkpoint())` | Frozen program, exact model and generated training state, both saved source cursors where applicable, epoch target, progress, partial metrics and controller histories. |
| Reopen a manually driven training session | Training `.synmodel` from `session.save(path)` or the runner's model export | Frozen program and exact full training state, but no batch position. The caller supplies the next batch. |
| Move values into a separately constructed program | `Checkpoint.save(path, snapshot)` with a model-only or full `StateSnapshot` | Exact named values only; no graph/configuration or source position. The receiving schema must match exactly. |
| Deploy for inference | Inference-only `.synmodel` from an inference export | Inference program and its required state; no training/evaluation program or optimizer history. This does not open as a training session. |

A best checkpoint is a resumable `.synmodel` from a selected completed-validation boundary, not a pointer to current weights. Keep it separate from the latest full run save. Use `RunFiles.load` to verify that a V23 document has a valid continuation; a header match alone is insufficient. Convert a V22 continuation to a new file with `RunMigration.migrateModel(oldPath, newPath)` first. A V23 continuation saved with the previous properties-pipeline identity needs `RunMigration.migratePipeline(oldPath, newPath)` instead. See [persistence boundaries](persistence.md#choose-the-correct-persistence-boundary).

## Reopen the exact saved run

1. **Load the full run.** Call `RunFiles.load(path)` to validate the file. For a live run use the save receipt, not just the requested filename; see [queuing and checking saves](training-run.md#monitor-progress-and-save).
2. **Recreate the data providers.** Match training and, if saved, validation membership/order policy, preprocessing and vocabulary, sample/batch signatures and epoch geometry. Files can move if ordered contents and decoder policy are unchanged. Recreate callback code and assets yourself; the file does not contain them or a prefetch queue. See [data determinism](data.md#determinism-prefetch-and-resume).
3. **Open a compatible runtime and restore cursors.** Call `TrainingRunner.resume(runtime, checkpoint, training, null, trace)` (or `TrainingRunner.resume(runtime, checkpoint, training, validation, trace)` when validation was saved) with a `RunTrace`. The runner borrows the runtime and providers. The call restores their saved source state; do not skip batches manually. This API does not restore or verify the already-open runtime's optimization profile; see [runtime selection](execution.md#current-measured-runtime-selection).
4. **Call `run()` once.** The new runner resumes the saved training or validation stage at the next unacknowledged position. A completed epoch target or satisfied early-stop condition can mean there is no further work. The saved target is a **total**, not an extra epoch count. Exact restoration describes state and data position, not bitwise agreement of future arithmetic across backends or devices.

To continue a **paused live** runner without a file, call its instance `resume()`; that clears the pause request on the same owner loop, not a second `run()`. For changing the total target in Studio or its CLI, see [Studio resume and continuation](../extensions/studio-training.md#exact-resume-versus-continuation-versus-fine-tuning).

## Continue with a new data plan or fine-tune

- **Same frozen program and optimizer history, different source or plan:** load a training `ModelArtifact` with `Artifacts.load(path)`, or extract `checkpoint.model()` from a run checkpoint. Use `TrainingRunner.create(runtime, artifact, training, validation, options, trace)` (pass `null` for training alone) and pristine sources. Run progress, cursors and runner controller history start fresh; the artifact keeps model state and generated optimizer/scaler/schedule/accumulation slots. Inspect any pending gradient window before changing data: preserving it can mix old gradients into the first new update. This is not exact run resume.
- **Same frozen program, fresh optimization history:** use `artifact.resetTrainingState()` before creating the runner. It keeps exact model values, including declared buffers and RNG, but resets generated optimizer, scale, rate and accumulation state to captured seeds. It needs a training program and does not change any frozen policy. Studio's explicit fine-tune path allows reset or preserve; preserve there rejects a partial accumulation window.
- **Different objective, selected paths or optimizer policy:** rebuild the program with compatible model declarations. Pass `initialState(modelValues)` on the training builder; `session.modelSnapshot()` can supply that exact model schema from an existing session. Start fresh with the new policy and sources. A full training snapshot is not the model-only input to `initialState`.
- **Only raw full state and a matching rebuilt program:** `resume(fullTrainingValues)` on the builder keeps every supplied bit and requires the exact full training schema. It is mutually exclusive with `initialState`. Schema equality does not prove that the rebuilt objective, parameter selection, group order, schedule, loss scaling or data order matches. Preserve those invariants yourself; prefer the frozen artifact or full run checkpoint when available.

For the numbers in the [scalar session example](training-first-update.md#compile-update-and-check-the-result), `Execution.on(runtime).load(saved).compileTraining()` reopens the weight `1.5` and accepted-update count `1`. Repeating the caller-provided batch reports `2.25`, commits `1.125`, and advances the count to `2`. A fresh phase starting with the same model values has no prior optimizer updates, even if a simple stateless SGD configuration happens to produce the same next weight.

## Diagnose a failed reopen

| Symptom | Check first |
| --- | --- |
| Wrong kind, unsupported version, malformed file or checksum error | Use the reader for the actual format and a supported SDK; recover an intact save. Renaming a file does not convert it. |
| Missing training program | An inference-only export cannot restore training. Use a full training artifact or reconstruct a new training graph and supply compatible model values. |
| Schema or signature mismatch | Check exact names, state roles, canonical dtype and shape; check input slot order, target descriptor, tail policy and bucket signatures. Raw state load does not cast, reshape or drop extra slots. |
| Source or cursor rejected | Provide exactly the saved validation-source configuration and restore equivalent provider identity, ordered data and batching. Path equality or a matching number of samples alone is not enough. |
| Run opens but does not train a new batch | Inspect saved total target and monitor history. A terminal save is not an instruction to start a new phase or silently add epochs. |

For format versions, bounded parsing, atomic publication and the source-restore failure boundary, see [persistence](persistence.md) and the [run checkpoint reference](../reference/persistence/runs.md).
