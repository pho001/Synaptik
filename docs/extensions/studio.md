<!-- docusaurus
title: Studio user guide
sidebar_position: 3
-->

# Studio user guide

Studio is Synaptik's optional terminal application. Choose a starting point for the result you want:

| I want to… | Start here | Check the result |
| --- | --- | --- |
| Inspect a model | **Open…** (F2), then [**Model → I/O**](studio-model-data.md#open-and-inspect-model-files-and-training-snapshots) | Read the saved port names, types and order without opening a device |
| Train a model | Open a trainable `.synmodel`, choose a source in **Data**, then open [**Training / Plan**](studio-training.md#configure-training--plan) | Review the source schema, total target epochs and cold preflight before starting |
| Resume a run | Open a `.synmodel` with saved continuation, then [**Review & resume…**](studio-training.md#exact-resume-versus-continuation-versus-fine-tuning) | Confirm the saved progress, sources and execution profile |
| Run predictions | Open [**Predict**](studio-prediction.md#predict-and-verify-publication) and choose a model, compatible `.synbatches` input and an output path | Check the publication receipt before opening the output |

Need a model first? [Build an NN definition](studio-model-data.md#build-or-edit-a-model) or [import an ONNX file](onnx.md#import-predict-and-export-in-studio). Builder uses Synaptik's layer constructors, state initialization and graph capture; its diagram and inspector work without a compute device. To prepare inputs, see [Data sources and previews](studio-model-data.md#configure-and-preview-data).

## Launch and choose interactive versus headless

[Download and extract the Studio ZIP](../start/install-apps.md), then start `./bin/synaptik` from the extracted directory. If you are building from a checkout instead, see [Build from source](../development/build-from-source.md).

Run the launcher without arguments to open Studio. For scripts, use [`synaptik --help` and the command-line reference](studio-cli.md). Direct `predict` is always headless; use **Predict** in Studio for interactive prediction.

## Understand the workspace

**Overview** shows the active artifact and its next action. Use **Open…** (F2) to switch artifacts; selecting an `.onnx` file opens the [import workflow](onnx.md#import-predict-and-export-in-studio).

Overview's primary action follows the active artifact: a captured inference-only graph opens **Predict**, a trainable model opens **Data** or the training plan, and a snapshot opens the resume plan. A live or pending run takes priority. **Training** contains its plan, progress and reports; re-entering it opens the current execution instead of replacing it with a draft.

After training, review the result in **Training**. Select **Use result in experiment** to make it active. Saving a copy alone does not change the active artifact.

### Global controls and layout

| Key | Meaning |
| --- | --- |
| `F1` | Context help, including shortcuts hidden by a narrow footer |
| `F2` | Open an artifact/file browser, or browse the currently selected path field |
| `F4` | Global destinations plus context-specific actions |
| `Left` | Focus navigation from the content's left boundary; preserve text editing, diagram selection and horizontal scrolling until their boundary |
| `Right` in Navigation | Return focus to the current content without opening the highlighted destination; Enter opens it |
| `F6` / `Shift-F6` | Cycle Navigation, Content and Details focus |
| `F7` | Appearance/theme picker |
| `Tab` / `Shift-Tab` | Local tabs or form sections, not global panel focus |
| `Esc` / context `q` | Return/cancel according to the current screen; not an unconditional stop |

Wide terminals show navigation, content and details. **Context help** stays at the top of the right panel and follows the central view while the details below it scroll. When a side panel does not fit, focusing it with F6 brings it into the central area. In a text field, Left first moves the caret; another Left at the start focuses navigation. Diagram arrows first select neighboring nodes; Left from a node with no neighbor to its left focuses navigation. Expanded document sections collapse before another Left leaves the content. Choices use Space. The footer offers **Left navigation** only when the selected item can yield focus. Modal text prompts and file browsers keep their own arrow behavior.

In Details, Left first collapses the current section; another Left returns to Content. F6/Shift-F6 remain available from any item. Resizing recomputes the layout from terminal cells; font size and terminal function-key mappings remain terminal settings.

Structured pages use Up/Down to select sections/items, Enter/Space to fold headings and Enter to activate labelled actions. Page Up/Down scrolls documents, but in configuration forms it changes form sections. Search, folds and viewport position are retained in the current view. Properties wrap; narrow tables become labelled rows. None of these presentation changes is a model-state download or numerical operation.

## Open and inspect model files and training snapshots

See [opening model files and checkpoints](studio-model-data.md#open-and-inspect-model-files-and-training-snapshots) for file types, browser behavior and Model views.

### Bounded values and live inspection

See [state reads and inspection](studio-model-data.md#bounded-values-and-live-inspection).

### Model exports

See [Studio model exports](studio-model-data.md#model-exports) for native model and snapshot publication.

### ONNX import and export

Follow [ONNX import and export](onnx.md) for Studio and Java workflows, or see [ONNX compatibility](onnx-compatibility.md) for formats, operators and backend evidence.

## Build or edit a model

See [building or editing a model](studio-model-data.md#build-or-edit-a-model), including the layer catalog, shape preflight and training-program capture.

## Configure and preview Data

See [Data sources and previews](studio-model-data.md#configure-and-preview-data).

### Prepare text sequences

See [preparing text sequences and vocabularies](studio-model-data.md#prepare-text-sequences).

### Create physical training/validation files

See [creating physical dataset splits](studio-model-data.md#create-physical-trainingvalidation-files).

## Configure Training / Plan

See [configuring the training plan](studio-training.md#configure-training--plan) for preflight, epoch targets and accumulation.

### Validation and checkpoint settings

See [validation, monitoring and output settings](studio-training.md#validation-and-checkpoint-settings).

### CLI configuration reference

See the [Studio command-line reference](studio-cli.md#cli-configuration-reference).

## Compiler, device and autotuning

See [compiler and device selection](studio-training.md#compiler-device-and-autotuning) or [CLI Resume override groups](studio-cli.md#resume-execution-overrides).

### What is measured and saved

See [profile measurement, caching and reuse](studio-training.md#what-is-measured-and-saved).

### Resume and changing execution settings

See [changing execution settings on Resume](studio-training.md#resume-and-changing-execution-settings).

### Provider-specific limits

See [provider-specific limits](studio-training.md#provider-specific-limits).

## Start, monitor and control a run

See [training controls and save receipts](studio-training.md#start-monitor-and-control-a-run).

## Results: save, adopt, defer or discard

See [reviewing training results](studio-training.md#results-save-adopt-defer-or-discard).

## Exact resume versus continuation versus fine-tuning

See [exact Resume, continuation and fine-tuning](studio-training.md#exact-resume-versus-continuation-versus-fine-tuning).

## Portable experiment directories

See [portable experiment directories](studio-model-data.md#portable-experiment-directories) for data versions, snapshot history and moving an experiment.

## Predict and verify publication

See [Studio batch prediction](studio-prediction.md#predict-and-verify-publication).

### Generate text

See [generating text from a next-character model](studio-prediction.md#generate-text).

### Camera prediction

See [camera capture and prediction](studio-prediction.md#camera-prediction).

## Appearance and practical troubleshooting

F7 previews **Midnight**, **Graphite**, **Paper** and **Contrast**. Theme preference lives at `$XDG_CONFIG_HOME/synaptik/tui.properties` when the environment path is absolute, otherwise `~/.config/synaptik/tui.properties`. `SYNAPTIK_THEME` overrides the saved preference. Appearance is presentation only; it does not select a compiler or change tensors.

The file browser remembers the last directory visited across dialogs and launches. Typed file dialogs start in the directory from the current path when available.

| Observation | What to do |
| --- | --- |
| A shortcut is missing in a narrow footer | Open F1; use F6 to focus hidden Details/Navigation |
| An edit did not start training | Commit the field, select the pinned action, review preflight, then confirm native start |
| Device/profile settings are read-only on Resume | Select **Change execution settings...** explicitly |
| Saved profile is incompatible after moving machines | Choose a new target/retune explicitly; do not expect silent fallback |
| Retune seems longer than the budget | An active compilation/baseline probe is allowed to finish; cancellation waits for cleanup |
| Input shape/dtype is rejected | Compare Data schema to Model I/O/training/evaluation signatures; do not rename a file to fix its contents |
| Training is unavailable | Load an artifact that actually contains a training program, not an inference-only export |
| A read/save remains pending | Let the owner reach a safe boundary; inspect the eventual receipt before claiming success |
| A tensor has no NN hierarchy/leaf diagram | The file/callback may not contain supported descriptive metadata; use captured IR instead |
| The latest run differs from the active artifact | Review/adopt the result explicitly; saving alone does not change the active pointer |
| A path that looks different is rejected | It may alias a protected input through hard links/symlinks or filesystem case rules |

## Related topics

- [Public API and worker ownership](public-api.md#supported-surface-for-applications) documents the canonical types and execution services Studio uses, and the build checks that enforce its boundary.
- [Build another application using Studio's boundary](adding-extension.md)
- [Training/data/persistence guides](../guides/index.md)
- [Compiler providers](../backends/index.md)
- [Glossary](../appendix/glossary.md) and [notation](../appendix/notation.md)
