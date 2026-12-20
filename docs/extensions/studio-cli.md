<!-- docusaurus
title: Studio command-line reference
-->

# Studio command-line reference

Use Studio's launcher to inspect files, check a training plan, train or resume, and run batch predictions from a script.

## Launch and choose interactive versus headless

[Download and extract the Studio release ZIP](../start/install-apps.md). It includes Java and `./bin/synaptik`, so neither a JDK nor a source checkout is needed. If you are building from a checkout instead, use JDK 27 and run:

```sh
repo="$PWD/build/app-dependencies"
./gradlew -PsdkRepository="$repo" stageSdkLibraries stageSdkBackends
./gradlew -p extensions/model-catalog -PsdkRepository="$repo" check publish
(cd extensions/studio && ./gradlew -PsdkRepository="$repo" installDist)
extensions/studio/build/install/synaptik/bin/synaptik
```

The examples use `synaptik` on your `PATH`; you can also substitute the path to the launcher. Run `synaptik --help` (or `synaptik help`) for the installed version's options. With no arguments, Studio opens interactively and shows the Neurotik splash for about 3.2 seconds; the artwork follows terminal size and any key skips it. `inspect`, `preview`, `check`, `train` and `resume` open interactive screens unless you pass `--headless`. Direct `predict` is always headless; use the [Predict workspace](studio-prediction.md) for interactive prediction.

### Inspect files and check a plan without compiling

Use your own saved model and [prepared batches](studio-model-data.md#configure-and-preview-data). Studio does not create these inputs or infer missing training data.

```sh
synaptik inspect --model model.synmodel --headless
synaptik preview --data training.synbatches --limit 8 --headless
synaptik check --model model.synmodel --data training.synbatches --headless
```

- `inspect` prints the artifact summary, a page of state entries and the captured IR regions.
- `preview` prints a bounded preview from a separate data source reader.
- `check` prints the admitted sources, input checks and training plan under `Preflight complete (no native runtime opened)`. This checks compatibility before execution, not whether a backend can compile or run the graph.

All three commands are **cold**: they can read and validate files and build detached host previews, but do not open a native runtime or compile the model. They reject runtime and tuning flags. If `check` rejects a source, compare its shape and dtype with the model's training or evaluation signature. Training requires a captured training program, not an inference-only export.

### Train and save a checkpoint

This example uses prepared fixed batches, a trainable model with a captured evaluation program for the optional validation batches, and XLA on CPU. Unlike `check`, headless `train` opens the native runtime and compiles after preflight, without waiting for confirmation.

```sh
synaptik train --model model.synmodel --data training.synbatches --epochs 6 \
  --validation-data validation.synbatches --checkpoint final.synmodel \
  --runtime xla --backend cpu --headless
```

On success, the final run report includes training progress and `Saved run: final.synmodel` for this standalone run. The checkpoint contains run continuation; a model-only export with the same extension cannot resume the run exactly.

### Resume a checkpoint

Continue the previous run to a total of nine epochs. Use a new checkpoint destination so the input remains untouched:

```sh
synaptik resume --run final.synmodel --epochs 9 --checkpoint resumed.synmodel --headless
```

Resume restores the saved progress, sampler, accumulation and policy state, and reopens the saved training source and any saved validation source. The checkpoint does not replace those input files or a pipeline's dependencies. If you have moved the fixed batches, or the checkpoint has no saved source paths, supply compatible copies explicitly:

```sh
synaptik resume --run final.synmodel --data /new/path/training.synbatches \
  --validation-data /new/path/validation.synbatches --epochs 9 \
  --checkpoint resumed.synmodel --headless
```

Use `--pipeline` or `--validation-pipeline` instead for the corresponding pipeline source. Supply validation inputs if the run used validation; you cannot add validation to a run saved without it. To diagnose a source mismatch without native execution, use `check --run final.synmodel --headless` with the same source flags.

`--epochs` is a total, not a count of extra epochs. It cannot be lower than the saved target; omit it to keep that target. Headless Resume compiles and runs natively using the saved execution settings unless [explicitly overridden](#resume-execution-overrides). The final report includes the restored progress and, on success in this example, `Saved run: resumed.synmodel`. If Studio reports an unavailable or incompatible saved profile after a move, explicitly choose a compatible target or retune; it does not silently switch targets.

### Predict and check the output

Pass a saved model or a full checkpoint through `--model`. Prepare `inputs.synbatches` with only the required positional inference inputs, in model order: no labels, pipeline configuration or named overrides for saved defaults. Check Model I/O or `inspect` if you are unsure which inputs the model expects.

```sh
synaptik predict --model resumed.synmodel --data inputs.synbatches \
  --output predictions.synbatches --runtime xla --backend cpu
```

Direct `predict` compiles and runs inference natively without acquiring a terminal. Look for `Prediction complete` and `Saved predictions: predictions.synbatches` before opening the output. A failed or partial run is not a completed publication. Use a distinct output path; a hard link, symlink or differently cased path may still resolve to a protected input.

### CLI configuration reference

Use explicit `--name VALUE` options and switch flags. Unknown or duplicate options and missing values are rejected. Headless commands do not acquire a terminal. Exit codes: `0` for success, `2` for parse or admission errors, `1` for operational failures, and `130` for interactive interruption.

#### Inputs, outputs and inspection

| Option | Availability / meaning |
| --- | --- |
| `--model FILE` / `--run FILE` | Use `--model` for train and predict (predict also accepts a full snapshot through this flag). Resume requires `--run` with a `.synmodel` containing valid run continuation. Inspect and check require exactly one of the two flags; preview may omit artifact comparison. |
| `--data FILE` / `--pipeline FILE` | Alternative source types for train, resume, check and preview. Run-based check and resume can reopen saved sources. Predict requires `--data` with positional inference inputs in a `.synbatches` file and accepts no named default overrides. |
| `--validation-data FILE` / `--validation-pipeline FILE` | Alternative evaluation sources for train, resume and check. On resume, match the saved run's evaluation inputs if it used validation. |
| `--validation` | Preview against the evaluation signature; requires `--model` or `--run`. |
| `--epochs N` | Positive total target; required for train, optional for check with a model and for resume. On resume it cannot be lower than the saved target. |
| `--seed N`, `--shuffle` | Fixed-batch sampling for train, preview and check with a model; cannot accompany a pipeline or override a saved sampler. |
| `--checkpoint FILE` | Optional automatic full-run destination (`.synmodel`) for train or resume. |
| `--save-model FILE`, `--save-inference FILE` | Optional automatic model and inference destinations (`.synmodel`) for train or resume, distinct from full-run state. |
| `--output FILE` | Required prediction `.synbatches` output. |

Inspect accepts `--filter TEXT`, `--dtype TYPE`, `--role ROLE`, `--state NAME`, `--index i,j` or `--offset N`, `--limit N`, `--region PATH` and `--node N`. State selection and region/node selection are mutually exclusive. `--index` requires `--state` and cannot accompany `--offset`. Limit defaults to 64 lanes (one with an index tuple) and must be 1–256. Preview also accepts `--limit 1..256`. These flags control presentation and reads, not runtime settings.

#### Validation monitor and early stopping

Set these during `train`; Resume restores the saved policy rather than accepting a new one. The monitor needs a validation source and a matching metric. Use the metric's stored name, not a display label from another framework. All modifiers in this table require `--monitor`.

| Option | Meaning |
| --- | --- |
| `--monitor METRIC` | Named validation metric to monitor; default direction is minimize. |
| `--monitor-mode min\|max` | Whether strictly lower or higher values improve. |
| `--min-delta NUMBER` | Finite nonnegative absolute improvement threshold, default zero; equality at the threshold does not improve. |
| `--patience N` | Positive count of completed non-improving validations before early stop; omitted means no patience-based stop. |
| `--best-checkpoint FILE` | Save full state on strict monitor improvement; does not automatically restore best weights. |

#### Reduce learning rate on plateau

Set these during `train`; Resume restores the saved policy. Plateau is independent of early stopping. It needs a validation source, a matching named metric and an artifact captured with runtime learning rate support. All modifiers in this table require `--plateau`.

| Option | Meaning |
| --- | --- |
| `--plateau METRIC` | Named validation metric controlling the runtime base learning rate. |
| `--plateau-mode min\|max` | Plateau improvement direction, default minimize. |
| `--plateau-factor NUMBER` | Finite multiplier strictly between zero and one, default 0.5. |
| `--plateau-patience N` | Positive count of completed non-improving validations, default 2. |
| `--plateau-min-delta NUMBER` | Finite nonnegative absolute improvement threshold, default zero. |
| `--plateau-min-rate NUMBER` | Finite nonnegative rate floor, default zero. |

#### Execution and headless operation

Runtime and tuning flags are available only for `train`, `resume` and `predict`. New training and prediction default to `auto/auto/0`; Resume restores saved settings by default.

| Option | Availability / meaning |
| --- | --- |
| `--runtime auto\|xla\|iree` | Selects the compiler; `auto` considers installed providers. |
| `--backend auto\|cpu\|gpu\|metal` | Selects the device type. Metal is an experimental, legacy explicit GPU target with no CPU fallback. |
| `--device N` | Nonnegative 32-bit device ordinal, default 0. Metal supports only ordinal 0. |
| `--allocator platform\|bfc` | XLA Metal only, default `platform`; select `--backend metal` (or XLA `gpu`). IREE accepts no allocator options. |
| `--memory-fraction NUMBER`, `--preallocate` | XLA Metal with `--allocator bfc` only. Fraction is finite in `(0,1]`, default 1; preallocation defaults to false. The fraction is allocator policy, not a general RAM cap. |
| `--autotune auto\|on\|off` | Profile policy; `auto` reuses a valid profile, `on` also tries supported extra profiles, `off` disables those extra searches. Automatic target selection can still benchmark default candidates. |
| `--tuning-budget SECONDS` | 1–3600 seconds, default 30; limits when extra profile searches may start, not total compilation time. |
| `--retune` | Refresh execution selection rather than reusing a profile. |
| `--accumulation-steps N` | Train-only positive 32-bit window, default 1; above one requires captured accumulation and uses SUM. Resume restores the saved window. |
| `--start-paused` | Interactive train or resume only; cannot combine with `--headless`. |
| `--headless` | Skip terminal acquisition; direct predict is headless regardless. |

## Resume execution overrides

With no runtime or tuning flags, Resume uses both groups from the saved launch settings. A flag replaces its **whole group**, not just one field within the saved group. The other group still uses its saved settings unless explicitly overridden.

| Override group | What happens when you supply any flag in the group |
| --- | --- |
| Target: `--runtime`, `--backend`, `--device`, `--allocator`, `--memory-fraction`, `--preallocate` | Unspecified target fields default to compiler `auto`, device type `auto`, ordinal 0 and no explicit allocator options. XLA allocator flags without `--runtime` select XLA. For example, `--device 1` alone requests `auto/auto/1`, not device 1 on the saved compiler/type pair. |
| Tuning: `--autotune`, `--tuning-budget`, `--retune` | Unspecified policy and budget default to `auto` and 30 seconds. For example, `--retune` alone requests a fresh selection with `auto` and 30 seconds, not with the saved policy/budget. |

To pin a target while overriding it, pass `--runtime`, `--backend` and `--device` together, adding applicable allocator flags explicitly. To pin tuning while retuning, pass both `--autotune` and `--tuning-budget` with `--retune`. See [compiler and tuning settings](studio-training.md#compiler-device-and-autotuning) for measurement, profile reuse and failure behavior.

## Related topics

- [Studio user guide](studio.md)
- [Studio training and resume](studio-training.md)
- [Studio prediction](studio-prediction.md)
