<!-- docusaurus
title: Studio models and data
-->

# Studio models and data

Open and inspect artifacts, edit a model definition, and prepare training and validation sources. Data previews and stored-model inspection do not compile a graph.

## Open and inspect model files and training snapshots

Choose **Open…** or press F2 in Overview to browse experiment directories, model files, training snapshots and ONNX files. Selecting an ONNX file starts the import. F4 also offers **Open model file...**, **Open training snapshot...** and **Import ONNX...** to browse by type. Model files are blue, training snapshots are amber, and training or validation data is green. Directories carry the `[dir]` marker. **File details** identifies the selected file. Batch and pipeline fields browse their corresponding file types. The text preparation browser also identifies text and TSV sources.

- **Model file (.synmodel)** stores the model structure and its initialized or saved weights. It can carry a training program for a new run. **Inference export (.synmodel)** keeps the inference graph and its state and reports any removed training or evaluation phases after saving.
- **Resumable model (.synmodel)** also stores acknowledged source cursors, training progress and launch configuration. Open it to inspect, predict or resume without making a second model file.

The browser keeps directories ahead of files and supports `/` name filtering and an exact-path action. Studio checks the filename extension and validates the file before opening it. It accepts V24 `.synmodel` documents. Convert a V1–V22 model with `ArtifactMigration.migrate`, a V22 model with a saved continuation with `RunMigration.migrateModel`, or a legacy `.synrun` with `RunMigration.migrate` before opening it. You can correct a failed selection in the browser. If data, training or prediction settings have unsaved changes, Studio asks before replacing them with a different model's settings.

Model offers **Structure**, **I/O**, **State**, **Summary** and **Graphs** views. Use Tab/Shift-Tab or the displayed number keys to select them. The authored source supplies the NN hierarchy; for a captured computation without an authored source, inspect its stored IR instead.

- **Structure** shows model containment/control scopes. Arrows select cards; Shift-Arrows pans the diagram. Tab returns to Structure when navigating the model workspace. In a tree, Space/`+`/`-` folds nodes and `/` finds nested metadata while retaining visible ancestors.
- **I/O** shows public inference ports in order, including their names, types and shapes. Models without saved names display `input_0`, `output_0` and so on. Bound state is listed in **State**.
- **State** filters by name, dtype and semantic role. Selecting an entry does not read its values. Enter, or a linked state action, explicitly requests a bounded saved/live read.
- **Summary** describes frozen optimizer/loss-scaling/learning-rate/accumulation metadata, optional evaluation, and saved run configuration when present. It is not an editor for those captured graphs.
- **Graphs** exposes captured logical regions and Mermaid views, including nested control-flow regions where present.

`g`, when offered for a selected block, opens declared children or a supported built-in logical decomposition. Unknown callbacks stay opaque. `d` changes diagram orientation; `q`/Esc restores the parent selection/viewport. The wire legend distinguishes a crossing (`⌒`, no connection) from a branch (`●`, same value). Feedback is labelled `next step` and declared references `ref`. Equations/options/weight links explain logical layers; they are not a native kernel or buffer-allocation diagram.

### Bounded values and live inspection

Value reads are limited to 256 lanes. Offsets index flattened row-major elements, not byte positions; an index tuple selects a location in the original logical shape. Preserve dtype when interpreting values, especially integer counters/RNG state and low-precision floats. Saved values are detached bytes. Live state requests are executed by the numerical owner at a coherent batch boundary and can take time; opening an inspector does not pause training.

Headless equivalents include:

```sh
synaptik inspect --model model.synmodel --filter encoder --role PARAMETER --headless
synaptik inspect --run snapshot.synmodel --state encoder/weight --offset 0 --limit 16 --headless
synaptik inspect --model model.synmodel --region inference --headless
```

The state name in the second command must be an actual schema entry from your artifact. `--dtype TYPE` further filters entries. `--index i,j` and `--offset N` are alternative starting positions, not simultaneous filters. `--region PATH` and optional `--node N` select stored IR metadata, not a new execution request.

### Model exports

Use **F4 → Save or export active file...** to choose the format before choosing a destination. Studio suggests a new filename and asks before replacing an existing file. You can replace the current model. A save that removes the run also removes Resume from its inspector. Training data and managed experiment files have separate write restrictions. Full snapshot save-as is available for a loaded training snapshot, and inference export removes training and evaluation graphs and projects the state for prediction. These actions copy or project the state saved in the active artifact; they do not capture a live prediction session’s RNG cursor. See [ONNX import and export](onnx.md) for graph interchange and [saving Java inference state](onnx.md#save-state-or-export-onnx) for RNG continuation.


## Build or edit a model

1. **Start a definition.** Choose **New Model...** in Overview or F4 and set the input dtype and shape. To edit the current file, use **F4 → Edit model...** or press **e** in **Model / Diagram** to open Builder with the selected layer. The builder opens the saved definition and retains compatible learned weights. A captured program without editable blocks can supply the input signature for a fresh model.
2. **Set inputs and connect layers.** Select an input and use **Edit input … shape** or **Edit input … data type** in its inspector. The shape editor opens with the current dimensions and retains invalid text so you can correct it. Press **a** to append a layer or **x** to remove the selection. On a block, press Enter to open actions or **F6** to focus its inspector, then use Up/Down and Enter to edit options and connect ports. In wired scopes, check that each input comes from a model input or an output of a preceding block. Use **u** and **Shift-U** to undo and redo.
3. **Check and save.** Press **v** to rerun preflight and fix any missing connections or incompatible shapes it reports. A verified model can be saved before selecting data. New layers use their configured initializers.

When Builder shows **w Save changes**, press **w** to update the current file. With **F4 → Edit as New Model...**, **w** opens **Save As**. **Shift-W** always lets you choose a destination. Confirm replacement to reuse an existing path. Studio checks the version of an open model when saving it. If another writer changed it, reopen the model or save a copy.

Renaming a layer can preserve the optimizer and the next training batch. Replacing the head or changing trainable parameters retires incompatible run state. Choose **Configure training** to prepare a new training program or **Save for inference** to save without that program. Experiment baselines are editable in place only before training snapshots exist.

The layer catalog shows families such as **Activation**, **Convolution**, **Pooling**, **Recurrent** and **Arithmetic**. A family with one member, such as **Linear**, appears as a direct action. **Enter** opens a family and **Esc** returns to the catalog. Use **/** at either level to find a layer by name across all families. **Subtract** and **Divide** take exactly two ordered inputs. Connect **Left** and **Right** for subtraction, or **Numerator** and **Denominator** for division.

Select a block and choose **Insert layer before…** or **Insert layer after…**. When a block has several eligible ports or branches, choose the connection to edit. Inserting after the last layer on a published connection updates that model output. For example, insert a **Linear** before a **Repeat** to project the incoming features to the width used inside the group.

Switch workspaces and return to **Model** to continue the same draft during the session. When opening another artifact from an edited draft, choose **Keep editing** to keep the draft and its active artifact, or **Discard draft** to complete the switch.

Press **Shift-R** to wrap a selected layer in a Repeat block. Its inspector offers **Count** and **Share weights**. Use **g** to enter its body and Backspace to return. The same count and sharing options apply to imported Repeat blocks. Sequential imports with a single input and output on each block also support explicit rewiring. The inspector shows declared ports on other compositions.

In Builder, hold **Shift** and use the arrows to extend or shrink a selection of consecutive layers. Press **R** or choose **Repeat group** in the inspector. Select a connected, single-input, single-output chain with no intermediate values used by other layers. The output of the chain must match its input descriptor for another repetition. **g** opens the group's template, and edits to that template apply to each repetition. Independent weights are the default. **Esc** clears the group selection. Use **h/j/k/l** to pan or **PgUp/PgDn** to scroll by a page.

**To resume instead of rebuilding**, choose **Resume training**. It opens the original full snapshot with its saved optimizer state and progress.

Select the model input or output and open **Initialization** to set the model's default weight initializer, bias initializer and seed. Select a layer to override its defaults. These settings are saved in the model and apply when Builder initializes its weights. For **Embedding**, connect `INT32` or `INT64` IDs. Its weight initializer fills the floating-point table, with one row per vocabulary ID.

**To capture a training program**, choose **Configure training program…** from **Training / Plan** or press **t** in Builder. Choose a prediction output, loss, optimizer and learning rate. Use **Edit training program…** to review the settings and expected target for a program created in Studio. If an imported model has no editable settings, choose **Use this NN definition for new training** explicitly. Builder captures a new program and initializes optimizer state; save it with **w**. If you opened Builder from Plan, saving or closing it returns you there.

Studio imports a declared NN hierarchy when it reproduces the stored inference graph. Older artifacts and unsupported custom definitions open as a captured inference block. For a stateless capture, the inspector can publish a value from the stored graph. A capture with saved state can serve as the starting point for a fresh NN definition with the same input signature.

## Configure and preview Data

1. **Choose the training and validation sources.** In **Data**, select **Batch file** or **Pipeline configuration** for each source you need; validation also offers **None**. Prediction has an independent source. Each type retains its own draft path, but only the selected type is used. Check that the selected path is filled in; Studio rejects an empty path rather than using a hidden old source.
2. **Preview each source.** Choose **Preview training data**, **Preview validation data**, or F3 where offered. **Source**, **Schema**, **Values** and **Pipeline** separate raw manifest examples from transformed tensor lanes. Use F5 to refresh; filtering and scrolling do not reread the source. If refresh fails or is cancelled, the last successful preview remains. Preview uses an independent source and does not advance an active run's cursor.
3. **Compare the schema to the right signature.** Without a model, preview shows the source itself. With a training-capable artifact, training comparison checks the training ABI including targets; validation comparison uses the evaluation signature. Inference inputs are not automatically a labelled training signature. Fixed batches may have anonymous slots; pipelines can declare names. For text pipelines or prepared character batches with their matching `.vocabulary.tsv`, check **Source → Vocabulary size** for the embedding row count (including PAD and UNK), and **Schema** for model incompatibilities.

| Source | What it controls |
| --- | --- |
| **Batch file** | Fixed tensor dtypes, shapes and batch structure. For a new run, seed and shuffle are launch settings. |
| **Pipeline configuration** | The Properties file defines the reader, transforms/tokenizer, batch and tail behavior, and sampler. Studio does not choose a batch size or edit the tokenizer; the CLI rejects `--seed` or `--shuffle` alongside a pipeline. |

**On Resume**, Studio restores saved sampler settings instead of accepting new ones.

```sh
synaptik preview --pipeline images.properties --limit 12 --headless
synaptik preview --data validation.synbatches --model model.synmodel --validation --headless
```

### Prepare text sequences

In **Data**, select **Prepare text sequences...** and open a UTF-8 text or TSV file. Choose a one-based **Word column** and set **Header row**, **Context length** and **Batch size**. Each word starts with an empty context. At length 8, `okno` yields `........ → o`, `.......o → k`, `......ok → n` and `.....okn → o`. Characters use NFC normalization and are assigned IDs in Unicode code-point order, with PAD at 0 and UNK at 1.

Check the preview and choose **Create and attach training data**. Studio creates `training.synbatches` and `training.vocabulary.tsv` in a new directory and selects the batches as the training source. The preview reports examples dropped to keep full batches. Use an `INT32 [batch, context]` model input, one output logit per vocabulary entry, and **Cross entropy with INT32 class indices**. The vocabulary file records the mapping for prediction and is copied with these batches into an experiment. To use a validation set, prepare it from separate words using the training vocabulary.

Set **Validation by word (%)** to create both sets from a single file. A normalized word always goes to the same set, including when it appears more than once. The review shows actual counts and the files use a shared training vocabulary. Use **Prepare text validation with training vocabulary…** when the validation words are already in a separate file.

### Create physical training/validation files

Choose **Create training / validation files...** to write a split, not change a sampler toggle. Set the validation percentage, split seed, a **new** output directory, random or ordered membership, and sample axes if needed for fixed batches. Check the proposed counts, paths and source byte totals before confirming creation.

Random mode splits independent samples before batching/augmentation. Ordered mode reserves the final segment for validation. Neither mode infers grouping, temporal leakage rules or stratification: prepare grouped sets externally when your examples are correlated. Fixed-batch outputs retain exact typed lanes and full batch constraints, including non-leading sample axes; pipeline outputs copy raw sources/manifests/vocabulary/frozen recipe. Validation does not retain random horizontal training-image flips.

Creation publishes the train/validation pair together from staging. Cancellation cleans incomplete output; a completed atomic publication wins a late cancel and is reported by its receipt. Originals remain unchanged and an existing destination is rejected. Resume reopens these physical outputs and authoritative saved sampler state; it never splits the original dataset again.


## Portable experiment directories

For a standalone artifact, Overview/F4 offers **Create experiment directory / copy prepared data...**. This is an explicit import/copy: originals stay intact. Review source byte counts/new paths, confirm copying and watch progress. Open the resulting `experiment.properties` (or use the artifact-opening API with the directory) to restore its last accepted artifact.

**Open experiment snapshot...** lists saved snapshots. Choose **Open for this session** to inspect or work from a different snapshot temporarily, or **Make active in this experiment** to select it for the next time you open the experiment.

```text
my-experiment/
  experiment.properties
  model.synmodel
  data/v001/
    dataset.properties
    training.synbatches
    validation.synbatches
  snapshots/initial-training/
    phase.properties
    2026-11-24_09-15-32.481Z_training-snapshot_epoch-0005.synmodel
  optimization-profiles/
```

Data/version and phase directories are created when needed; a baseline model alone does not require all paths immediately. Pipeline versions also copy manifests, raw samples, vocabulary and frozen properties. Data versions are immutable and may be shared by checkpoints of a phase. In-place source/recipe changes are rejected. UTC snapshot names include milliseconds and actual completed epochs; managed saves append new files rather than overwrite experiment history. Publishing a new snapshot or model version requires a destination filesystem that supports hard links.

Saved project-relative data references plus checkpoint-relative project anchors allow the directory to move. Exported snapshot copies rebase that anchor. The artifact/checkpoint wire formats remain the framework formats; Studio's project metadata travels in ordinary files/configuration fields.

## Related topics

- [Studio user guide](studio.md)
- [Studio training and resume](studio-training.md)
- [Studio prediction](studio-prediction.md)
- [ONNX import and export](onnx.md)
