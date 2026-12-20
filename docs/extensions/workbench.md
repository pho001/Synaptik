<!-- docusaurus
title: Workbench
sidebar_position: 4
-->

# Workbench: run a Java notebook

Use Workbench to run Java cells and inspect inline plots or model diagrams. Its standalone ZIP includes XLA, plus IREE on supported macOS and Linux hosts. [Install the app](../start/install-apps.md), then start `./bin/synaptik-workbench` from the extracted directory.

Open **Help → Workbench Help** for the offline guides and block reference. Search for a block, port or parameter and use **Back** to return to the previous page. Press **F1** on a selected workflow block to open its reference.

The files in `examples/` use the same notebook, workflow and model readers as user documents. Keep a sample’s data, model wiring and any one-time format conversion beside that sample. A reusable block takes its inputs and settings from the document.

## Open, run and save

1. **Open or create.** Use **File → Open…** for a Java `.ipynb` or **File → New Notebook** to start with an empty notebook.
2. **Check one cell.** In an empty code cell, enter `System.out.println(2 + 3);`. Use **Notebook → Run Cell** (`Shift+Enter`). The output should show `5`.
3. **Save the notebook.** Use **File → Save**, or **Save As…** to leave the original unchanged. The file keeps the cell sources and outputs, not live Java variables.

**Check that it runs from scratch:** use **Notebook → Restart & Run All**. Each tab has its own Java session; this command starts a fresh session for that notebook and runs its cells in order. It exposes dependencies on variables left over from earlier interactive runs.

When recording or exporting a workflow WAV under a new name, choose a volume that supports hard links. Workbench publishes the completed recording in one step. If another export takes the same name first, its recording is preserved.

## Open and save a model

Open an `.onnx` or `.synmodel` file in **File → Open**. Check **Keep ONNX batch dynamic** only when a fixed intermediate dimension conflicts with a dynamic batch. Review the reported dimensions before editing. A workflow uses the batch option of its model block.

Choose **Save** for a native `.synmodel`. After an import, choose a destination and confirm replacement if it already exists. The native document holds its own weights. It can reopen in either application after you remove the ONNX file and its external data.

Use **File → Export ONNX…** for the current valid edit, even before saving it. Reconnect any unfinished wires first. Standard ONNX with portable phases is the default. Choose the Synaptik domain and inference-only projection independently. Check the list of omitted phases when projecting. You can replace the imported file without changing the open document, its undo history or its save location. The workflow's **Save Model → ONNX inference** always selects the inference projection.

Models with an authored definition support layer editing. Captured programs open as read-only diagrams. For structured programs, the inspector lists named inputs and outputs in order, including sequence, optional, and map types. **Save As…** creates a runnable copy in either read-only view. For predictions with composite inputs or outputs, use [Java `runValues`](onnx.md#execute-in-java).

## Workflow training data and closing a run

Workflow training saves the dataset's class-label order and word dictionary in the model and training checkpoint. Validation and evaluation reject a different class-label order or set. To validate a subset of classes, load the data together and use **Dataset Split**, which preserves the original label mapping.

For **Dataset Input → Text**, validation and prediction reuse the training word IDs even when words appear in a different order in the input file. Words absent from the training dictionary use ID `0`, also used for padding. **Dataset Batch** carries this dictionary with its feature tensors into **Inference**. Older text models and checkpoints without a saved dictionary must be trained again before these text inputs can be used safely.

Closing a workflow cancels its queued work and requests that active training stop at the next safe batch boundary. A native operation already in progress finishes before resources are released; closing does not interrupt that operation. **Stop Training** still stops at an epoch boundary when you keep the workflow open.

## File format and trust

- **Before running an existing notebook:** make sure you trust its code. Cells execute through JShell in the Workbench JVM with the application's privileges, not in an isolated kernel.
- **Opening is not execution.** On launch, Workbench restores the saved documents that were open at the last normal exit and returns to the selected tab. It opens a blank notebook if there's nothing to restore. Notebook cells and workflows run only on request. Open `examples/Examples.ipynb` from **File → Open…** to try the sample.
- **Companion files.** Use `notebookDirectory().resolve("data.csv")` to read data alongside a saved notebook. An unsaved notebook uses the working directory.
- **Accepted files:** Jupyter **nbformat 4**, at most **32 MiB** on read or write. Workbench rejects notebooks that declare a language other than Java.
