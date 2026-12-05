<!-- docusaurus
title: Studio user guide
sidebar_position: 3
-->

# Studio user guide

Studio is Synaptik's optional terminal application. It opens saved models and runs, previews data, configures training, manages an active numerical worker and runs prediction. It is a **consumer of the public API**, not a second training implementation. Before starting, read [installation](../start/installation.md), understand the difference between [model](../appendix/glossary.md#model), [artifact](../appendix/glossary.md#artifact) and [full checkpoint](../appendix/glossary.md#checkpoint), and prepare a compatible artifact/data source using the [guides](../guides/index.md).

Studio also builds and edits NN definitions. The builder uses the framework's layer constructors, state initialization and graph capture. Its diagram and inspector work without opening a compute device.

Studio uses canonical public domain types for tensor shapes, state entries, NN hierarchy and graph regions, and existing execution services for numerical work. The build checks internal/provider boundaries and the supported public signatures. See [the application API contract](public-api.md#supported-surface-for-applications) for extension development.

## Launch and choose interactive versus headless

Install the optional application distribution from the checkout:

```sh
./gradlew :extensions:studio:installDist
extensions/studio/build/install/synaptik/bin/synaptik
```

Use `synaptik --help` (or `synaptik help`) for the installed version's authoritative command options. With no arguments, the launcher opens Studio. Interactive startup shows a short Neurotik splash (about 3.2 seconds). The artwork follows the terminal size, and any key skips it. A command such as `inspect`, `preview`, `check`, `train` or `resume` opens the corresponding interactive workflow unless `--headless` is supplied. Direct `predict` is always headless, even without that flag; use the **Predict** section for the interactive prediction workflow.

The examples below assume `synaptik` is on your `PATH`. They refer to files you have actually prepared; the launcher does not create a sample model or infer missing training data.

```sh
synaptik inspect --model model.synmodel --headless
synaptik preview --data training.synbatches --limit 8 --headless
synaptik check --model model.synmodel --data training.synbatches --headless
```

These three commands are **cold**: they can read/validate files and create detached host previews, but do not open a native runtime or compile the model. Runtime/tuning flags are accepted only for train/resume/predict, not silently ignored on cold commands. For automated runs, `--headless` avoids terminal acquisition; parse/admission errors return code 2, operational failures return code 1, and successful completion returns 0. Interactive interruption has its own 130 exit path.

## Understand the workspace

The active experiment flow is **Overview → Model → Data → Training → Predict**. Earlier “Runs workspace” descriptions in archived design notes describe an old navigation scheme. In the current application, training progress and reports are destinations within **Training**, alongside the explicit **Plan** view. Re-entering Training opens the current execution rather than silently discarding it for a draft.

```mermaid
flowchart LR
    Overview[Overview: active artifact + primary action] --> Model[Model: stored/live inspection]
    Model --> Data[Data: shared train/validation sources]
    Data --> Plan[Training / Plan: review configuration]
    Plan --> Check[Cold preflight]
    Check --> Confirm[Explicit start confirmation]
    Confirm --> Progress[Training / Progress]
    Progress --> Result[Review result and choose active snapshot]
    Result --> Overview
    Overview --> Predict[Predict: separate source + output]
    Progress -. navigate without pausing .-> Model
    Progress -. independent preview .-> Data
```

Overview shows the active model and the latest execution. Its primary action follows the model and run state. An inference-only captured graph opens **Predict**. A trainable model opens **Data** or the training plan, and a training snapshot opens the resume plan. A live or pending run takes priority with its preflight, progress or result.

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

Choose **Open…** or press F2 in Overview to browse experiment directories, model files, training snapshots and ONNX files. Selecting an ONNX file starts the import. F4 also offers **Open model file...**, **Open training snapshot...** and **Import ONNX...** to browse by type. Model files are blue, training snapshots are amber, and training or validation data is green. Directories carry the `[dir]` marker. **File details** identifies the selected file. Batch and pipeline fields browse their corresponding file types. The text preparation browser also identifies text and TSV sources.

- **Model file (.synmodel)** stores the model structure and its initialized or saved weights. It can carry a training program for a new run. **Inference export (.synmodel)** keeps the inference graph and its state and reports any removed training or evaluation phases after saving.
- **Training snapshot (.synrun)** stores the model, optimizer state, training progress and saved run configuration. Open one to resume its run.

The browser keeps directories ahead of files and supports `/` name filtering and an exact-path action. Studio checks the filename extension and validates the file before opening it. It accepts V5–V19 model files and compatible training snapshots. You can correct a failed selection in the browser. If data, training or prediction settings have unsaved changes, Studio asks before replacing them with a different model's settings.

Model offers **Structure**, **I/O**, **State**, **Summary** and **Graphs** views. Use Tab/Shift-Tab or the displayed number keys to select them. The stored NN hierarchy is descriptive metadata; if a file lacks it, Structure remains unavailable while its captured IR can still be inspected.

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
synaptik inspect --run snapshot.synrun --state encoder/weight --offset 0 --limit 16 --headless
synaptik inspect --model model.synmodel --region inference --headless
```

The state name in the second command must be an actual schema entry from your artifact. `--dtype TYPE` further filters entries. `--index i,j` and `--offset N` are alternative starting positions, not simultaneous filters. `--region PATH` and optional `--node N` select stored IR metadata, not a new execution request.

### Model exports

Use **F4 → Save or export active file...** to choose the format before choosing a destination. Studio suggests a new filename and asks before replacing an existing file. Paths that alias protected inputs, including hard links or symlinks, are rejected. Managed experiment files are immutable. Full snapshot save-as is available for a loaded training snapshot, and inference export removes training and evaluation graphs and projects the state for prediction.

### ONNX import and export

On startup, choose **Import ONNX...** in Overview or F4, or select an ONNX file via **Open…**. In the import dialog, F2 lists `.onnx` files and directories. Save the imported model as a new `.synmodel`. Studio opens the resulting native inference graph for inspection and prediction. If Studio cannot lay out the diagram, it opens **Captured IR** so the model remains available to browse. **I/O** shows the original input and output names in order. For a captured graph with saved state, **Edit as New Model...** offers **Start a fresh NN definition from these inputs** and asks before opening the empty definition. To export the graph and saved weights of an open `.synmodel` or `.synrun`, choose **F4 → Save or export active file... → Export ONNX**.

If reading or saving fails, the dialog keeps the path for correction. Esc returns to the view that opened the dialog.

Import reads ONNX IR versions 1–14 and default-domain opsets 1–28 within the supported subset. IR 1 and 2 use implicit opset 1; in IR 1 the adapter infers the attribute type from the encoded payload. Initializers listed among the inputs are saved weights through IR 3 and may be caller-overridable defaults from IR 4. Dense tensors support `FLOAT16`, `BFLOAT16`, `FLOAT32`, `FLOAT64`, `BOOL`, signed 2-, 4-, 8-, 16-, 32- and 64-bit integers, their unsigned counterparts, and ONNX FP4, FP6, FP8 and E8M0 formats according to each operator's schema. Encoded floats and narrow integers use `INT32` lanes; `UINT32` and `UINT64` use `INT64` lanes. The logical type and exact wire encoding are retained for embedded and external ONNX weights. Every direct tensor or sparse tensor port of the main graph must declare its rank, including string and complex tensors. This applies to every export profile; its extents can still be dynamic. Region ports, intermediates, and sequence or optional members can have unknown rank. A `.synmodel` can also have unranked public ports. Batch-file prediction binds shapes from each batch.

The supported operator families include `Gemm`, `MatMul`, `Conv`, `Transpose`, `Identity`, `Add`, `Sub`, `Mul`, `Div`, `Abs`, `Neg`, `Exp`, `Log`, `Sqrt`, `Floor`, `Ceil`, `Sin`, `Cos`, `Relu`, `Sigmoid`, `Tanh`, `Softmax`, `LogSoftmax`, `Equal`, `Less`, `Greater`, `And`, `Or`, `Not`, `Where`, `Clip`, `Min` and `Max`. Broadcasting follows the declared opset and must be compatible with Synaptik's symbolic shape rules. Before opset 13 the softmax operators normalize across the flattened suffix starting at the declared axis. From opset 13 they normalize along a single axis. Integral `Gemm` supports `alpha=1` and `beta=0` or `1`.

Elementwise import also supports inverse and hyperbolic trigonometry, ties-to-even `Round`, `IsNaN` and both sign filters on `IsInf`, `GreaterOrEqual`, `LessOrEqual`, boolean `Xor`, and signed `INT32`/`INT64` bitwise operations. It supports `Elu`, `Selu`, `Celu`, `LeakyRelu`, `PRelu`, `HardSigmoid`, `HardSwish`, `Softplus`, `Softsign`, `ThresholdedRelu`, `Mish`, `Shrink`, `Gelu` and `Swish` at their schema-specific opsets and dtypes. Export selects a newer opset when needed, for example 18 for bitwise operations, 22 for `BFLOAT16` `Round`, or 24 for `Swish`.

Signed `Div` truncates toward zero. `Pow` preserves the base dtype and supports mixed numeric operands from opset 12 where the schema admits their types. `Mod` distinguishes floor and truncating remainders, including floating-point floor remainders from opset 28. Variadic `Mean` uses the opset's broadcasting rules. `BitCast` (opset 26) reinterprets supported equal-width dtypes without a numeric conversion. Signed `BitShift` (opset 28) uses arithmetic right shift and sign extension for out-of-range counts.

`Conv` accepts one to three spatial axes, grouped kernels, bias, stride, dilation, and explicit or automatic padding. Symbolic batch and supported spatial extents are preserved. Strided `SAME_UPPER` and `SAME_LOWER` convolution derive the output extent and padding from each concrete input descriptor. Floating-point `MaxPool` and `AveragePool` support one to three symbolic spatial axes, explicit asymmetric padding, `VALID`, `SAME_UPPER`, `SAME_LOWER`, and `ceil_mode`. From opset 8, `MaxPool` can also return `INT64` indices. Padding does not compete with real samples, and ties select the first sample visited; `storage_order` changes spatial flattening, not tie order. `AveragePool` honors `count_include_pad`; implicit extension of a partial trailing window is not counted as declared padding. `Pad`, `Squeeze` and `Unsqueeze` accept constant shape parameters. `Reshape` accepts constant targets and supported expressions derived from input dimensions. With `allowzero=0`, a zero copies the corresponding input extent. A single `-1` is inferred by exact division by a fixed or descriptor-derived factor; a zero divisor or nonintegral quotient fails at specialization. `Flatten` maps to native reshape and `Concat` to native concatenation. `Slice` with constant or descriptor-derived bounds and fixed axes and steps specializes before inference, including clipped, reversed and empty ranges. `Split` produces one native slice per output and preserves empty parts. A top-level split can use runtime lengths or derive chunks from the input extent. `Shape` and `Size` use the specialized descriptors, not the contents of input tensors.

The adapter supports `Cast` and `CastLike` among the supported tensor dtypes. Broadcasting defers compatibility of independent symbolic axes until the extents are known; expanding a singleton to extent zero produces an empty axis. Independent anonymous axes stay anonymous on export. Fixed extents and shared symbols in top-level annotations constrain descriptor-derived axes, including distinct expressions. Integer `Range` accepts runtime bounds and nonzero steps; equal bounds or a step pointing away from the limit produce an empty range. `NonZero`, `Compress` and `Unique` publish their actual selected extents, including empty selections. `Gather` supports negative indices. `TopK` preserves values and `INT64` indices; it accepts the legacy `k` attribute or, from opset 10, a `K` input, which may vary at runtime.

The adapter also supports `Sign`, floating-point `Pow` with matching operand types, variadic floating-point `Sum`, `Erf`, `Reciprocal`, and global average and maximum pooling. Boolean `ReduceMin` and `ReduceMax` require opset 20 or above.

`QuantizeLinear` and `DequantizeLinear` support scalar, per-axis and blocked scales for integer and low floating-point data where the imported opset permits them. E8M0 is an exponent-only scale format from opset 24; FP6 quantization uses opset 28. `DynamicQuantizeLinear` returns the quantized values, scale and zero point. `MatMulInteger`, `ConvInteger`, `QLinearMatMul` and `QLinearConv` use signed or unsigned 8-bit integer operands with `INT32` accumulator semantics. `QLinearMatMul` also accepts FP8 operands where the schema permits them. Quantized convolution supports channel scales and zero points, explicit or automatic padding, and grouped and dilated kernels with a statically bounded contraction.

In natively authored graphs, `QuantizationOps` accepts E8M0 as an explicit scale for integer and low-float quantization, including a partially filled last block. Scale codes decode to FLOAT32; E8M0 is not an output quantization format. ONNX opset constraints still govern which scale and output dtypes can appear on the wire.

`GatherElements`, `GatherND`, `ScatterElements`, `ScatterND`, and historical `Scatter` support negative indices counted from the end of their indexed axes. Element indexing may address smaller nonselected extents. ND indexing accepts a constant tuple width or checks it against a known rank: the result rank for `GatherND`, the updates rank for `ScatterND`. `GatherND` supports batch dimensions from opset 12; `ScatterND` also accepts empty tuples, which address the entire tensor. Scatter reductions preserve the base value and combine colliding updates according to the declared opset. `DepthToSpace` and `SpaceToDepth` support NCHW rearrangement and exact block divisibility; `CRD` is available from opsets 11 and 28, respectively. `EyeLike` follows the input's shape and can select a diagonal and output dtype. `OneHot` supports runtime off/on values, version-specific negative indices, and a runtime depth at graph top level.

Native graphs can opt into the same one-time signed-coordinate normalization with `IndexOps.normalizeNegativeIndices` or `IndexOps.normalizeNegativeTuples`; the indexing operation still rejects an out-of-bounds coordinate. `RuntimeShapeOps.extent` reads the selected extent even when rank is known only during execution.

`ReverseSequence` reverses a separate prefix for each batch item from opset 10. `Pad` crops negative widths before padding and supports constant, edge, reflect, and (from opset 19) wrap modes, including a runtime scalar fill and axes from opset 18. `Tile` accepts runtime repeats, including zero counts, and the historical scalar controls. At graph top level, `Squeeze` and `Unsqueeze` accept runtime axes when the result rank is known; `Squeeze` without axes removes every singleton from the input descriptor.

`ArgMin` and `ArgMax` return `INT64` indices and support first- or last-index tie breaking. `Hardmax` uses the historical suffix flattening before opset 13. `CumSum` and `CumProd` accept scalar axes, including runtime values at graph top level, and honor `exclusive` and `reverse`. Native `Sort`, `Argsort` and `TopK` export stable ties and preserve the original value bits at selected indices.

`Dropout` accepts runtime `ratio` and `training_mode` from opset 12. Inference or a zero ratio returns the input and an all-ones mask, when requested, without consuming random samples. Before opset 7, the inference mask is undefined and cannot be consumed. Successful stochastic calls advance a private RNG stream that can be resumed from a saved `.synmodel`. ONNX export preserves `seed` and uses a standard `Dropout` node; it does not transfer live RNG state or promise bit-for-bit samples from other runtimes.

The native fixed-probability `dropout(x, 0, state)` still consumes random lanes. Export refuses it when a downstream draw uses the advanced state: standard ONNX `Dropout` at zero ratio cannot represent that dependency. `dropoutWithMode` at zero ratio does not advance the state. A fork that shares the exact same key/counter across draws is also not portable.

`RandomUniform`, `RandomNormal`, their `Like` forms, `Bernoulli` and `Multinomial` use the same saved RNG state. Like operators take shape, not values, from their template. Export preserves the configured seed and distribution, not the native key/counter; use `.synmodel` to resume the exact stream. Even when an export preserves the underlying samples, floating-point scaling can round differently if the backend fuses multiplication and addition.

`BatchNormalization` supports inference and explicit training-mode calculations, including optional running statistics and the historical saved mean and population variance. Training-mode calculations return the updated statistics without modifying the input tensors.

`Reshape`, `Expand` and `ConstantOfShape` accept runtime INT64 shape vectors of up to 32 entries; the number of entries may vary. `Squeeze` without axes can remove a different number of singleton axes on each call. Runtime reduction axes may change the result rank. If `noop_with_empty_axes=1`, an empty list skips axis reduction but still applies elementwise steps such as the square in `ReduceSumSquare`. Integral `ReduceMean` truncates toward zero without overflowing the sum or rounding through a floating-point type. `Slice` from opset 10 accepts runtime INT32 or INT64 controls and supports reverse and empty slices. A stage uses concrete device-buffer descriptors, specializes rank-aware operators from those descriptors and reuses variants. Unknown rank is supported by shape operations, broadcast and elementwise arithmetic, transposition, reductions and supported indexing primitives; operators that need a fixed spatial or feature layout still require a ranked input.

When `ConstantOfShape` can derive its extents from input descriptors, including anonymous input axes, shape arithmetic is checked before allocation.

`Det` computes a floating determinant per square trailing matrix, including batches and empty matrices. `Einsum` handles repeated labels, ellipses and variadic contractions. `Trilu` masks a trailing matrix with an optional runtime INT64 offset. `Gemm` preserves the bias and broadcast rules of the imported opset. Native matrix multiplication and contractions with promoted inputs export with explicit casts; general contractions export as `Einsum`.

`Conv` and `ConvTranspose` accept channel-first tensors with symbolic spatial and kernel extents. `DeformConv` supports runtime offsets, independent offset groups and optional masks. `MaxPool` returns values and flattened indices; `LpPool` and `GlobalLpPool` also accept the fractional exponent used by opset 1. At graph top level, `MaxUnpool` can take an explicit INT64 output shape at runtime.

`LayerNormalization` can return its mean and inverse standard deviation independently. `GroupNormalization` uses per-group affine inputs in opset 18 and per-channel inputs from opset 21. `RMSNormalization` honors the stash type and the scale/output dtype. Native batch normalization exports its own population normalization and unbiased running-variance update as separate calculations when a fused ONNX node would change the result.

Image imports support `Resize` and historical `Upsample`, normalized `GridSample` and `AffineGrid`, `CenterCropPad`, `RoiAlign`, and `MaxRoiPool`. Resize preserves coordinate modes, nearest rounding, aspect ratios and antialiasing; center cropping and zero padding put the extra pixel on the trailing side for an odd difference. Runtime output extents are supported at the graph root. `ImageDecoder` accepts an encoded UINT8 vector containing BMP, JPEG, JPEG 2000, PNG, PNM, TIFF or WebP and returns an H×W×C UINT8 tensor in the selected RGB, BGR or grayscale layout. Invalid input produces an empty image.

`DFT` and `STFT` encode real and imaginary components on a trailing axis, independently of native complex dtypes. DFT accepts full spectra and one-sided real/complex transforms, including padding or truncating to a requested length. STFT uses complete frames, with optional window coefficients. `HannWindow`, `HammingWindow`, `BlackmanWindow` and `MelWeightMatrix` can supply coefficients directly in the graph. Value-dependent transform or window extents use top-level shape specialization.

The standard ONNX round trip may add shape-specialization steps for checked index bounds even when the transform length comes from an input descriptor.

`NonMaxSuppression` (opsets 10 and 11) supports corner and center box formats, optional runtime thresholds and per-class limits. At graph top level its returned `INT64` tensor has exactly one `[batch, class, box]` row per detection, or shape `[0, 3]` if none remain. Consumers such as `GatherND` see that same concrete shape.

`If` executes only the selected branch. Branches can capture enclosing values, contain nested conditionals and return multiple dense tensors. Corresponding results must have the same dtype; their extents and ranks may differ.

Imported `Loop` and `Scan` bodies can capture enclosing values. Dense `Loop` supports multiple carries and histories, including zero iterations. With only a trip count the body condition does not stop the loop; with only a condition it controls termination. A loop with runtime shapes or a stochastic body and runtime-sized history can execute one step at a time without replaying the body. A carry may change both extents and rank if the corresponding body formal is unranked. History records must have a consistent concrete descriptor within one invocation, and the element shape must be resolvable for zero iterations.

From opset 9, `Scan` supports independent axes and directions for each sequence and history. Opset 8 uses batch axis 0, time axis 1 and optional INT64 lengths per batch row. Reverse streams traverse the valid prefix; inactive steps preserve the current state, emit zero padding and do not execute the body or consume its random samples. Both forms support dynamic intermediates using native runtime regions. Dense carry and emission layouts must still support stacking and, for masked `Scan@8`, padding. Export normalizes the older operator to modern `Scan` for fixed bodies or standard `Loop` and `If` for runtime-directed bodies.

`Scan` rejects known rank changes in its carried state even when body intermediates are dynamic. Legacy `Scan@8` retains its history time extent for an empty batch, including after export and re-import.

`RNN`, `GRU` and `LSTM` lower to native `Scan` and tensor operations. They support all three directions, batch-major layout from opset 14, the specified activations and their parameters, bias, initial states, clipping, both GRU reset modes, and LSTM peepholes and coupled gates. Optional `sequence_lens` is INT32 and selects the valid prefix of each row. Reverse histories are aligned to the input time axis; padding and final states for empty prefixes are zero. Output slots retain their ONNX meanings when earlier outputs are omitted. Export writes the normalized scan graph rather than recreating the recurrent node.

A variable-length `Slice` inside a runtime loop may feed ordinary tensor operators, not only `Shape`, `Size` and reductions. Runtime axes and any valid nonzero step are supported for these slices.

ONNX sequences and optional values can be public ports and can pass through `If` and `Loop` regions. A sequence can contain tensors of different shapes or ranks; an absent optional is distinct from an optional containing an empty sequence. Synaptik stores these graphs in `.synmodel` V10, without embedding the source ONNX model. It runs collection and control operations in Synaptik and compiles the dense tensor operations on the selected backend.

In Java, use `InferenceSession.runValues(...)` and the ordered `inputTypes()` and `outputTypes()`. Construct arguments with `SequenceValue.of(elementType, values)`, `OptionalValue.empty(elementType)` or `OptionalValue.of(elementType, value)`. Studio shows the types on **I/O** and can import and export the model. Studio batch-file prediction can run a structured graph with dense tensor public ports; use Java `runValues` for composite ports. The device-buffer `infer(...)` API does not run structured graphs.

Model-local ONNX functions are inlined before import. Each authored operator uses its own scope's opset, including operators inside graph attributes. Calls can select an overload and supply or default attributes. Cyclic definitions are rejected. Export writes the resulting standard operators, not the original function definitions.

Explicitly typed sparse ports and literals support numeric, UTF‑8 string, `COMPLEX64` and `COMPLEX128` elements. They preserve explicit entries and sorted flat `INT64` indices without allocating the dense shape; import also accepts coordinate indices. In Java, `SparseTensorValue.storedValues()` returns the typed value vector. `toDenseValue()` opts into materialization, using empty strings or numeric zeros for missing entries; `dense()` is the numeric-only convenience. Sparse initializers used as ordinary dense tensors still expand their missing entries. In external ONNX storage, sparse indices and numeric or complex buffers can go in the sidecar; strings stay inline.

Java also supports `MapValue` with typed integral or string keys, `StringTensorValue` for UTF-8 text, and `ComplexTensorValue` for `COMPLEX64` and `COMPLEX128`. Pass them through `InferenceSession.runValues(...)`. Complex layout and selection operators preserve the real and imaginary bits, including signed zero and NaN payloads.

Native string and complex layout support includes `Slice`, `GatherElements`, `GatherND`, `Tile`, `Compress`, `ReverseSequence`, `DepthToSpace`, `SpaceToDepth`, `CenterCropPad`, `Split`, `Pad`, `ScatterElements`, `ScatterND`, `TensorScatter`, `Trilu` and `OneHot` (opset 11+). `Loop` can stack string and complex emissions. `BitCast` handles equal-width complex conversions without changing bits; ONNX `Cast` and `CastLike` handle string conversions. `ArrayFeatureExtractor` and `TfIdfVectorizer` also accept string tensors.

For `ScatterElements` and `ScatterND`, string addition concatenates in input order. String extrema compare Unicode code points; complex extrema compare real parts first and retain the exact bits of the chosen value. Complex addition and multiplication are supported; string multiplication is not defined. Integer reductions wrap to the element width and unsigned extrema use unsigned ordering. `TensorScatter` preserves the exact representation of FP8, FP4 and 4-bit integer elements, including through circular writes.

`Scan` accepts string and complex carries and streams, including axes and directions. Legacy `Scan@8` respects per-row sequence lengths and exports to nested modern scans. `Unique` supports flattening or an axis, both result orderings, and optional indices, inverse indices and counts. `Resize` preserves the selected text or complex value with nearest sampling; linear and cubic interpolation are supported for complex components, not strings. Numeric ROI extrapolation is not defined for strings.

`GridSample` supports nearest, linear and cubic sampling of complex values. Nearest sampling preserves `STRING` labels and supports border and reflection padding. A sample that actually needs zero padding is rejected for strings, because that mode does not define a string value.

Dense `GridSample` and its first-order derivatives with respect to the image and grid can specialize when both operand ranks are known only at execution. The sampler validates the actual ranks, batch and coordinate width, including for empty grids; the pullback also checks the cotangent shape. If public tensor ports declare their ranks, the forward sampler exports to standard `GridSample`, and the deferred pullback exports as standard ONNX operations (opset 26 or newer), not as a preview `Gradient` node. The same exported graph handles different internal ranks. The deferred native pullback itself is stored in `.synmodel` V19.

`Dropout@22` supports the E4M3FN, E4M3FNUZ, E5M2 and E5M2FNUZ FP8 formats for data and ratio independently. Disabled training and a zero ratio preserve the data bits and do not advance the saved RNG. `Bernoulli`, `MelWeightMatrix` and `Einsum` preserve the logical element type for 8- and 16-bit integers and `UINT32`/`UINT64`.

The tensor operators `Binarizer`, `Scaler`, `Normalizer`, `ArrayFeatureExtractor`, `FeatureVectorizer`, `Imputer` and `LinearRegressor` from `ai.onnx.ml` lower to native tensor operations. `ai.onnx.preview.training` operators `Adagrad`, `Adam` and `Momentum` (including Nesterov mode) produce explicit updated parameter and accumulator tensors. `Adagrad` and `Adam` default to `epsilon = 1e-6`. These operators do not update saved state unless an ONNX training graph binds their outputs.

`ZipMap`, `DictVectorizer` and `CastMap` convert between numeric or string maps and tensors as defined by their schemas. `CategoryMapper`, `LabelEncoder` and ML `OneHotEncoder` support string categories. `StringConcat`, `StringSplit`, `Equal`, `RegexFullMatch` (RE2 syntax) and `StringNormalizer` operate on string tensors. `StringNormalizer` uses Java locale rules. `LinearClassifier`, `SVMClassifier` and historical `TreeEnsembleClassifier` also accept UTF-8 class labels and return numerical scores.

The `ml` module's `FittedSvm` distinguishes a linear one-label classifier from the novelty/sign prediction of a one-class `SVMRegressor`. A one-label `SVMClassifier` that supplies support vectors has no pairwise score and is rejected: the [pinned ONNX reference](https://github.com/onnx/onnx/blob/v1.23.2/onnx/reference/ops/aionnxml/op_svm_classifier.py) does not define that zero-margin case either.

Numeric `TreeEnsemble` from ML opset 5 supports ordinary and set-membership branches, explicit missing-value routes, multiple targets and aggregation. Historical `TreeEnsembleRegressor` and `TreeEnsembleClassifier` use their layouts from schemas 1 and 3 (ML opsets 1–4), including tensor-valued attributes from schema 3. The legacy regressor requires `n_targets`. Legacy classifiers require at least two labels and either explicit score slots or the compact binary layout using slot zero.

`SVMRegressor` and `SVMClassifier` support linear, polynomial, RBF and sigmoid kernels. Classifiers support pairwise scores and libsvm-style probability coupling; the pinned Python evaluator differs for multiclass coupling.

`FlexAttention` lowers grouped-query attention, `score_mod` and `prob_mod` to native tensor operations, preserving the modifier graph scopes and softmax dtype. Query and KV head counts may vary between runs; a nonintegral group ratio is rejected.

`Gradient` in `ai.onnx.preview.training` uses native autodiff for floating targets with supported derivatives. Graphs with runtime rank can compose elementwise operations, multiple `MatMul` nodes, sums and means, and supported reshape and indexing operations. The reverse pass combines contributions through shared intermediates and repeated indices. For nonscalar targets, the Jacobian has the target axes followed by the differentiated input axes; a scalar target uses one seed. Replacement values must have matching element types and compatible shapes; a ranked replacement may supply the rank missing from the original value. Neither `Gradient` nor `FlexAttention` creates a stateful training algorithm.

In structured models, `Gradient` evaluates fixed dependencies at the replacement point. Fixed `zs` may be dense tensors, including string and complex tensors, maps, sequences, or optional sequences. Numerical values can carry derivatives through supported `Loop` and `Scan` recurrences. Import rejects recomputations that would require another RNG draw.

For dense graphs, a stochastic gradient at the original point uses the original forward mask. At a different point, Synaptik replays from the recorded starting RNG key and counter without committing the replay's successor. This also works when deterministic control flow changes the data rank before the draw. A draw *inside* a runtime-shaped region still requires retained region residuals and is rejected on that path. Standard ONNX export rejects a fork of the private RNG stream when it cannot preserve the correlation.

`Gradient.xs` can name a sequence of floating-point tensors whose length, member extents and member ranks are only known at runtime. The result preserves the replacement sequence's length and order, including empty sequences. Each gradient member has the target's axes followed by that member's axes; for a scalar target its shape is just the original member's shape. Positions, lengths and edit decisions are not differentiated. Exported sequence adjoints use `SequencePack`, `SequenceLayout`, `SequenceAddresses` and `SequenceUnpackGradient` from `io.github.pho001.synaptik` opset 1.

`SequenceAt` and `ConcatFromSequence` route gradients through runtime `SequenceInsert`, `SequenceErase` and `SplitToSequence`. `ConcatFromSequence` can concatenate or stack every output row of a deterministic `SequenceMap` with a runtime row count, subject to the usual shape compatibility. In `If` and `Loop`, dense tensor sequences are represented by flat values, member offsets and shapes; optional sequences carry a separate presence bit, distinguishing absence from an empty sequence. A `Loop` can change the sequence length, member extents or ranks, and carry ordinary tensors that depend on the sequence and vice versa. Only the selected `If` branch and executed loop iterations contribute. Adjoint replay can take quadratic work in the number of iterations. This path does not differentiate compound sequence members or stochastic bodies.

For a tensor input differentiated through a sequence-carrying `Loop`, supported stochastic bodies can use the typed graph at the original or replacement point even when the source has no public dropout mask. If no forward recording covers the objective, the native adjoint evaluates from the cursor before the loop and retains the required branch results and masks locally. Only the original execution advances the session's stream. A graph that needs to expose this private cursor to compute the derivative is rejected by standard ONNX export; the natively saved artifact preserves it.

`Gradient.xs` can name a map of scalar `FLOAT32` or `FLOAT64` values keyed by `STRING` or `INT64`, used through `DictVectorizer` or floating `CastMap`. The result has exactly the replacement map's keys, including an empty key set; each value is a scalar gradient or, for a nonscalar target, a Jacobian slice with the target's shape. Keys, vocabulary positions and missing slots are not differentiated. A selected `ZipMap` row also carries derivatives back to its tensor through these projections; selection from a sequence of maps is a Synaptik extension. Exported map adjoints use `MapPack`, `MapProjectionIndices` and `MapUnpackGradient` from the Synaptik domain `io.github.pho001.synaptik` (opset 1), not standard ONNX operators.

For supported deterministic, numerical `Loop` bodies, the reverse pass can follow a carried tensor whose extent or rank changes between iterations. It replays forward prefixes instead of stacking differently shaped states; for long loops this can require a quadratic number of body evaluations. Standard ONNX export still requires a known rank for every public output, even when the loop changes its internal rank.

Masked reverse `Scan` respects each row's valid length and does not propagate gradients from padding. Standard export of length-masked scans supports row-local computations, terminal row sums for isolated additive shared state, and deterministic nested `If` and `While` regions with shared scalar conditions and row-preserving results and carries. `While` exports as standard `Loop`, including when the initial condition is false. The reverse pass through a row-local `While` follows only executed iterations; on zero trips it passes the incoming cotangent straight to the initial state. Padding and unselected branches are not evaluated. This does not cover arbitrary computations mixing rows.

If an inner `While` reads a shared floating-point parameter, the adjoint makes the row mask explicit before differentiating the temporal `Scan`. It sums parameter gradients over active rows only, including for a broadcast parameter vector. The inner loop's stopping decision is not differentiated. Synaptik preserves the execution boundaries for the forward tape and the adjoint; export uses standard ONNX control flow.

For masked random sampling, `Scan.applyBatchedRuntime` accepts an explicit `INT64[2]` cursor. The standard export threads it through rows and the traversal of each valid prefix, including through a nested loop that draws more than once. A zero-trip loop or padded step consumes no draws. This preserves the explicit successor, not an implicit private RNG checkpoint.

The ONNX model and root graph descriptions, producer, source version and key/value properties survive a `.synmodel` round trip. Annotations are retained for supported structured regions and training phases, and sharding can continue to address a named operand removed from the executable graph by normalization. Export remaps the original tensor names. Device, pipeline, replica-group and axis-sharding hints are advisory: execution still uses the chosen single device.
An otherwise unused numeric node retained only for an export annotation does not publish an executable result.

Inlining a model-local function preserves the call's name, description and advisory placement on its original input and result edges; it does not preserve the call as an executable node.

Lowering the `FlexAttention` score and probability modifiers retains their descriptions and supported node placements on the expanded computation, including sharding references to captured values. The exported graph does not require a preview operator.

Graph inputs with explicit dense or sparse initializer defaults retain their names and input order on export. For tensor inference use `session.run(requiredInputs, overrides)`. For structured models use `session.runValues(requiredInputs, overrides)`, also for text, complex and sparse defaults. Each replacement must match the original default's logical type and concrete shape. Overrides apply only to that call.

Export serializes the currently selected Synaptik inference graph and state, including changes saved after import. It starts with IR 8 / opset 17 and selects a newer opset and IR when required. For example, 2-bit integers need IR 13 / opset 25, and FP6 needs IR 14 / opset 28. Native conditionals export as ONNX `If`, native `Scan` as `Scan`, and native `While` as `Loop`. Export preserves named symbolic extents and expresses affine computations with `MatMul`, `Add` and the required transposes or scalings.

ONNX IR 7+ `TrainingInfoProto` is stored as graph-defined training in `.synmodel`, alongside current buffers and reset values. Tensor-only phases use V11, structured phases use V12, and variable-length host state or structured RNG updates use V13. `Execution.on(runtime).statefulTraining(artifact)` opens the session at the saved state. `initialize()` restores the defaults and runs initialization graphs in declaration order. Use `step(index, inputs)` for tensor phases and `stepValues(index, inputs, overrides)` for structured ports or per-call named overrides. Use `predict(inputs)` or `predictValues(inputs)` to read the resulting state, and `artifact()` to save or export it. Studio shows typed signatures and names and types of saved host values separately from editable NN definitions.

For an ONNX algorithm, pass only the required inputs positionally. A guarded initializer declared as a graph input can be replaced by name for that call. If the algorithm binds a result to that initializer, the binding commits normally. STRING and sparse initializers can be updated alongside fixed-shape dense numeric and complex tensors. A sparse update must publish a sparse value with the original logical dtype and shape; it may change the indices and number of stored elements, and explicit zeros or empty strings are retained.

V14 retains declared tensor shape constraints within individual training phases, including constraints on inherited values and tensors not used by the phase outputs. A failed phase does not commit state or RNG updates.

Structured inference, initialization, and update graphs each have a private RNG stream. Native tensor partitions and visited regions within the same graph advance that stream. A failed call does not publish changes to saved values or RNG. `.synmodel` preserves the cursor for exact continuation; ONNX export preserves supported random operations, not their current cursor.

ONNX export defaults to **standard ONNX with preserved phases**. It includes portable graph-defined training and the current initializer values. If the export needs the Synaptik domain or would drop training/evaluation phases, it refuses before writing the destination. In Studio, **Export ONNX** offers two independent choices: allow the Synaptik domain, and export inference only. Inference projection reports the omitted phases. ONNX does not carry the `.synrun` data-source cursor, sampler state, metrics or launch options, and does not promise exact private RNG continuation. Keep `.synrun` for resuming an experiment or `.synmodel` for exact graph-defined session state.

The opt-in Synaptik-domain profile can use `ValueIdentity@1` to preserve a renamed sparse or map-valued port. Standard ONNX `Identity` has no such type binding. A sparse initializer that is published directly under its own name needs no alias.
The same opt-in is required for `Optional`, `OptionalHasElement` and `OptionalGetElement` in the Synaptik domain when their members are outside ONNX's tensor and sequence-of-tensors type constraints (for example a map). This preserves the actual optional value, not a sentinel tensor.
Sequence construction, edits, selection and length use the Synaptik domain as well when standard ONNX does not admit the sequence's member type. The strict profile never writes those nodes under a standard name.

The `.onnx` protobuf is limited to 16 MiB. Studio exports a standalone `.onnx` if its weights fit, or a graph and a generated `.bin` beside it otherwise. **Keep both files together** when copying a model. Replacing the graph leaves the previous data file intact so a reader that already opened the old graph can finish. Delete an obsolete file only after no remaining graph or reader uses it. A saved `.synmodel` is self-contained.

Import resolves external `location` paths relative to the model directory. It checks `offset`, `length`, and the whole-file SHA-1 if supplied. Absolute paths, `.` and `..` components, symlinks within the external path, and `basepath` overrides are rejected. The filesystem must support secure directory-relative opens for external inputs. The decoded weight limits are 256 MiB per tensor and 1 GiB in total, including the expansion of packed integers to native lanes. SHA-1 verification scans at most 1 GiB per import, counting unchanged files only once. For `.synmodel` the 1 GiB default applies to the entire file including metadata and checksums; storing an artifact also requires sufficient JVM heap. Host inference values and device allocations have separate limits.

Add `implementation(project(":extensions:onnx"))` to a Java module in this Gradle build to use the same converter.

```java
import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.extensions.onnx.Onnx;
import java.nio.file.Path;

var model = Onnx.read(Path.of("model.onnx"));
Artifacts.save(Path.of("model.synmodel"), model);
Onnx.write(Path.of("model-export.onnx"), model);
```

Pass `Onnx.WeightStorage.EMBEDDED` or `Onnx.WeightStorage.EXTERNAL` to choose the storage policy explicitly. `Onnx.writeNew` fails rather than replacing an existing graph.

To opt into a different scope or dialect from Java, pass `new Onnx.ExportOptions(allowSynaptikDomain, inferenceOnly)` as the fourth argument to `Onnx.write` or `Onnx.writeNew`, after the weight storage policy. Inspect the returned `omittedPhases()` when requesting inference-only projection. The default is `false` for both flags.

To author a model without ONNX, use native `StructuredOps`, `Fourier`/`Signal`, `Resize`/`Image`, and `FittedModels`. Graph-defined training can be authored with `StatefulTraining.builder` and `ValuePhaseBuilder`. The same `Onnx.write` profile applies to artifacts built natively and to imported artifacts.

Quantization annotations retain scoped references to their parameter tensors across renaming and `.synmodel` persistence (V15 when needed). These annotations describe the graph; they do not insert quantize/dequantize operators.

The adapter uses the [ONNX v1.23.2 Protobuf schema](https://github.com/onnx/onnx/blob/v1.23.2/onnx/onnx.proto). Its Java bindings validate UTF-8 strings. Conversion carries public port names and the supported computation into Synaptik. The resulting artifact and a subsequent ONNX export represent that native inference graph.

The verification tools use the pinned ONNX Python distribution as an independent checker and evaluator. Python is not required by the Java adapter or by Studio. From the repository root:

```sh
onnx_build=extensions/onnx/build
python3.15 -m venv "$onnx_build/parity-venv"
onnx_python="$onnx_build/parity-venv/bin/python"
"$onnx_python" -m pip install -r extensions/onnx/tools/requirements.txt
"$onnx_python" -B extensions/onnx/tools/catalog.py corpus --output "$onnx_build/onnx-corpus"
./gradlew :extensions:onnx:onnxParityToolTest :extensions:onnx:onnxConformanceXla \
  :extensions:onnx:onnxConformanceIree :extensions:onnx:onnxParityReport \
  -PonnxPython="$onnx_python"
```

The corpus command prepares a new directory without overwriting an existing corpus. Its `manifest.json` records ONNX source identity, licensing and file digests. Pass `-PonnxCorpus=/path/to/data` to test separate local fixtures laid out as `<fixture>/model.onnx` and `<fixture>/test_data_set_0/{input,output}_N.pb`. Use `-PonnxFixture='^node/test_(abs|add)$'` for a small check and `-PonnxRequirePass` to make any nonpassing fixture fail the task. `-PonnxReportDir=/path/to/reports` keeps these results separate from the full corpus. To run one engine, use its task or `:extensions:onnx:onnxConformance -PonnxRuntime=xla` (replace `xla` with `iree` for IREE).

For native-first evidence, run the ONNX integration tests with `-PonnxNativeOracle` and pass their Gradle JUnit result directory to `onnxParityReport` with `-PonnxNativeEvidence=extensions/onnx/build/test-results/test`. Run the report before replacing those test results. The report separates those witnesses from import-origin results: each witness names the independently checked configuration and records graph and oracle digests. On a clean checkout pass `-PonnxSynaptikRevision=<full-commit>` to both runs to identify the source revision; omit it for working-tree experiments.

For authored IR 1/2 import evidence, run `:extensions:onnx:test --tests '*OnnxEarlyIrTest'` with `-PonnxNativeOracle`, then pass that JUnit directory to `onnxParityReport` as `-PonnxIrEvidence=extensions/onnx/build/test-results/test`. It records original and exported graph digests in `early_ir_evidence`, separately from pinned-corpus fixtures and native-first exports. The oracle checks IR 1's omitted attribute type before normalizing the in-memory copy for the modern checker. Neither original file nor native import uses that normalized copy.

Under `extensions/onnx/build/reports/`, each `onnx-conformance-<provider>.tsv` records fixture loading, import, native save/reload and inference, export, independent `onnx.checker` and reference execution, reimport and repeated native inference. `onnx-schema-catalog.json` contains schema history and IR metadata. `onnx-parity.json` and `onnx-parity.tsv` map evidence to schema versions on XLA CPU and IREE CPU, including rows with no test. A passing fixture covers its observed configuration, not all legal types, shapes or attributes of the schema.

For exports built without an original ONNX model, `-PonnxNativeOracle` enables the pinned checker and numerical oracle in the targeted native-first Java tests. Those cases check independently declared names, order, dtypes, shapes and sample results, not a second copy of the emitted graph. Example: `./gradlew :extensions:onnx:test --tests '*OnnxNativeMlPipelineTest' -PonnxNativeOracle -PonnxPython="$onnx_python"`.

`onnx-types.tsv` in the same directory audits each backend, schema version, formal input or output port, and dtype, with the validated fixture names. `missing-test` is not an implementation failure. Passing rows do not establish support for all combinations of port types. To generate representative dtype probes in a separate manifest-backed corpus, run `"$onnx_python" -B extensions/onnx/tools/type_probes.py --output "$onnx_build/onnx-type-probes"` and use that corpus and a separate report directory with the same Gradle tasks.

The JSON report's `wire_configuration` records the combined opset, ordered port types and attributes for each passing node. `null` is an omitted slot; `?` is a present port whose type was not found. Large attributes are identified by digest. An `ir_field_matrix` row marked `observed` is evidence of wire presence in the source model or dataset, not of field retention across export. The catalog also inventories the native export surface from `api/public-api.txt`: `unclassified` is different from a known missing writer or an unsupported standard representation.

Correlated passing evidence requires the matching corpus manifest and file digests; local or legacy TSV results without that identity remain visible but do not count as verified schema support. A standalone ONNX Light file that exactly matches its materialized `real/` model is listed as an alias, not as an extra run. Pull requests and pushes to `rewrite/synaptik2` run focused Linux checks on both CPU backends. Scheduled and manual runs additionally measure the full corpus and report SqueezeNet and the two Inception variants separately.
The Linux checks are grouped into independent authoring, graph, tensor, specialized-operator and type jobs so a failure in one group does not hide the results of the others.

When running `catalog.py report` directly, pass the full reports as `--result BACKEND=TSV`. Repeat `--overlay BACKEND=TSV` for targeted reruns in chronological order. An overlay may replace only an existing row for the same backend, model digest and pinned corpus digest. The JSON report retains the replaced report paths; it does not imply that all rows were measured at the same source revision.

`-PonnxFixture='^synaptik/test_symbolic_'` selects the descriptor-derived regression models, each with multiple valid input shapes. Prepare a fresh corpus directory to include these locally generated fixtures; the manifest distinguishes them from the pinned upstream corpus.

The two pinned inverse DFT fixtures retain their upstream inputs. Corpus preparation evaluates their expected outputs in FLOAT64 before rounding to the declared FLOAT32 result to avoid host-dependent cancellation error in the original fixture generator. The manifest records the replacement and the original output digest; comparison tolerances are unchanged.

## Build or edit a model

Choose **New Model...** in Overview or the F4 menu and set the input dtype and shape. To work from a saved model or checkpoint, open it and choose **F4 → Edit as New Model...**.

Editing the architecture of a trained snapshot starts a separate model with freshly initialized weights. Studio asks before opening the Builder and defaults to **Back**. The original snapshot remains available for exact Resume. Use **Save or export active file...** to copy the saved weights.

From **Model / Diagram**, press **e** for **Edit model**. Studio keeps the selected layer when it opens the Builder. Press **w** to save a verified untrained model in place, including an experiment baseline with prepared data and no saved training snapshots. Training snapshots use **Save As**. **Shift-W** always saves a separate version. If an edit affects a model with a training program, choose **Configure training** when saving to generate a program for the edited definition. The attached data and training plan follow an in-place save.

Select an input in the Builder diagram and use **Edit input … shape** or **Edit input … data type** in its inspector. The shape editor opens with the current dimensions and keeps the text available for correction after an invalid entry.

Select a block in the diagram. **F6** focuses the block inspector, where Up/Down and Enter edit options and connect ports. Enter on a diagram block also opens its actions. Press **a** to append a layer and **x** to remove the selection. In a wired scope, a port can use a model input or an output of a preceding block. Use **u** and **Shift-U** to undo and redo an edit.

The layer catalog shows families such as **Activation**, **Convolution**, **Pooling**, **Recurrent** and **Arithmetic**. A family with one member, such as **Linear**, appears as a direct action. **Enter** opens a family and **Esc** returns to the catalog. Use **/** at either level to find a layer by name across all families. **Subtract** and **Divide** take exactly two ordered inputs. Connect **Left** and **Right** for subtraction, or **Numerator** and **Denominator** for division.

Select a block and choose **Insert layer before…** or **Insert layer after…**. When a block has several eligible ports or branches, choose the connection to edit. Inserting after the last layer on a published connection updates that model output. For example, insert a **Linear** before a **Repeat** to project the incoming features to the width used inside the group.

Switch workspaces and return to **Model** to continue the same draft during the session. When opening another artifact from an edited draft, choose **Keep editing** to keep the draft and its active artifact, or **Discard draft** to complete the switch.

Press **Shift-R** to wrap a selected layer in a Repeat block. Its inspector offers **Count** and **Share weights**. Use **g** to enter its body and Backspace to return. The same count and sharing options apply to imported Repeat blocks. Sequential imports with a single input and output on each block also support explicit rewiring. The inspector shows declared ports on other compositions.

In Builder, hold **Shift** and use the arrows to extend or shrink a selection of consecutive layers. Press **R** or choose **Repeat group** in the inspector. Select a connected, single-input, single-output chain with no intermediate values used by other layers. The output of the chain must match its input descriptor for another repetition. **g** opens the group's template, and edits to that template apply to each repetition. Independent weights are the default. **Esc** clears the group selection. Use **h/j/k/l** to pan or **PgUp/PgDn** to scroll by a page.

Preflight reports incompatible shapes and missing connections. Press **v** to check again. A model that passes preflight can be saved before you select data. Builder initializes weights from the edited definition. A verified untrained `.synmodel` can be saved in place with **w**. Editing from a training snapshot or a model with learned weights saves a new `.synmodel` with fresh weights. **Resume training** opens the original snapshot with its saved optimizer and progress.

Select the model input or output and open **Initialization** to set the model's default weight initializer, bias initializer and seed. Select a layer to override its defaults. These settings are saved in the model and apply when Builder initializes its weights. For **Embedding**, connect `INT32` or `INT64` IDs. Its weight initializer fills the floating-point table, with one row per vocabulary ID.

Use **Configure training program…** from **Training / Plan**, or press **t** in the Builder. Choose a prediction output, loss, optimizer and learning rate. Reopen a program created in Studio with **Edit training program…** to see its current settings and expected target. For an imported model without editable settings, explicitly choose **Use this NN definition for new training**. The builder captures a new training program and initializes optimizer state. Save it with **w**. When opened from Plan, saving or closing the Builder returns to Plan. **Resume training** opens the original full checkpoint with its existing optimizer state and progress.

Studio imports a declared NN hierarchy when it reproduces the stored inference graph. Older artifacts and unsupported custom definitions open as a captured inference block. For a stateless capture, the inspector can publish a value from the stored graph. A capture with saved state can serve as the starting point for a fresh NN definition with the same input signature.

## Configure and preview Data

Data owns shared **training and validation** drafts. Prediction has an independent source. Select **Batch file** or **Pipeline configuration** explicitly; validation additionally supports **None**. Each type retains its own path draft, but only the selected type participates in admission. An empty selected path is an error, not permission to use a hidden old source.

A batch file contains fixed tensor dtypes/shapes and batch structure. A pipeline Properties file owns its reader, transforms/tokenizer, batch/tail behavior and sampler configuration. Studio does not silently choose a batch size or edit a tokenizer. For a new fixed-batch run, seed/shuffle are launch settings; pipelines own them and reject simultaneous CLI `--seed`/`--shuffle`. Resume restores saved sampler settings instead of taking new ones.

Use **Preview training data**, **Preview validation data**, or F3 where offered. Previews open an **independent source**, so no active training cursor advances. Source/Schema/Values/Pipeline views separate raw manifest examples from transformed tensor lanes. Fixed batches may have anonymous input slots; pipelines can supply declared names. F5 refreshes a preview explicitly; filtering and scrolling do not reread the source. If refresh fails/cancels, the last successful preview remains.

The **Source** tab reports **Vocabulary size** for text pipelines and for prepared character batches with their matching `.vocabulary.tsv` file. This count includes PAD and UNK and gives the row count for the embedding table. For these text sources, Studio shows model incompatibilities in **Schema** so you can inspect the vocabulary while setting up the model.

Without model comparison, preview shows the source itself. With a training-capable artifact, comparison checks the training ABI including targets; validation comparison uses the evaluation signature. A model's inference inputs are not automatically a labelled training signature.

```sh
synaptik preview --pipeline images.properties --limit 12 --headless
synaptik preview --data validation.synbatches --model model.synmodel --validation --headless
```

### Prepare text sequences

In **Data**, select **Prepare text sequences...** and open a UTF-8 text or TSV file. Choose a one-based **Word column** and set **Header row**, **Context length** and **Batch size**. Each word starts with an empty context. At length 8, `okno` yields `........ → o`, `.......o → k`, `......ok → n` and `.....okn → o`. Characters use NFC normalization and are assigned IDs in Unicode code-point order, with PAD at 0 and UNK at 1.

Check the preview and choose **Create and attach training data**. Studio creates `training.synbatches` and `training.vocabulary.tsv` in a new directory and selects the batches as the training source. The preview reports examples dropped to keep full batches. Use an `INT32 [batch, context]` model input, one output logit per vocabulary entry, and **Cross entropy with INT32 class indices**. The vocabulary file records the mapping for prediction and is copied with these batches into an experiment. To use a validation set, prepare it from separate words using the training vocabulary.

Set **Validation by word (%)** to create both sets from a single file. A normalized word always goes to the same set, including when it appears more than once. The review shows actual counts and the files use a shared training vocabulary. Use **Prepare text validation with training vocabulary…** when the validation words are already in a separate file.

### Create physical training/validation files

The **Create training / validation files...** action is an explicit data operation, not a sampler toggle. Choose validation percentage, split seed, a **new** output directory, random versus ordered membership, and (for fixed batches when needed) sample axes. Review the proposed counts/paths/source bytes, then explicitly confirm creation.

Random mode splits independent samples before batching/augmentation. Ordered mode reserves the final segment for validation. Neither mode infers grouping, temporal leakage rules or stratification: prepare grouped sets externally when your examples are correlated. Fixed-batch outputs retain exact typed lanes and full batch constraints, including non-leading sample axes; pipeline outputs copy raw sources/manifests/vocabulary/frozen recipe. Validation does not retain random horizontal training-image flips.

Creation publishes the train/validation pair together from staging. Cancellation cleans incomplete output; a completed atomic publication wins a late cancel and is reported by its receipt. Originals remain unchanged and an existing destination is rejected. Resume reopens these physical outputs and authoritative saved sampler state; it never splits the original dataset again.

## Configure Training / Plan

Training Plan has **Plan**, **Outputs**, **Validation** and **Device** sections. Data source links return to the shared Data configuration. In forms:

- Tab/Shift-Tab or Page Up/Down changes section; Up/Down selects a heading, field or action.
- Space cycles choices/toggles; Enter/Space folds selected headings.
- F2 browses a selected path; Ctrl-U clears it; Left/Right/Home/End edit text.
- Enter commits a field locally. Select a labelled action to submit.
- F5 / **Check plan** performs cold preflight without native compilation.

The pinned **Review & start…**, **Review & resume…** or **Review fine-tuning plan…** action stays above scrolling and folded settings. Enter in **Target epochs** commits it and selects that action. Another Enter checks the plan and opens preflight in Progress. Native compilation requires confirmation there.

With an unsaved training model, Plan shows **Save model & review training...**. If the model still needs a training program, **Configure, save & review training...** opens the loss and optimizer settings from the plan. Studio asks for a destination when it needs to save a new `.synmodel` file and then opens Progress for preflight. The training and validation sources and target epochs stay in the plan.

**Target epochs is a total.** If six epochs are already committed, target nine means three more, not nine more. Resume can retain the saved target by leaving the CLI option absent. A target that does not permit valid continuation is rejected rather than resetting counters.

Optimizer hyperparameters/graph and compiled learning-rate schedule are frozen in the artifact. Studio cannot replace SGD with Adam or add cosine warmup after loading a frozen training program. Configure such behavior through the [training API](../guides/index.md) before capture. Accumulation is a positive microbatch window; values above one require captured accumulation capability and use **SUM**, not an implicit mean.

### Validation and checkpoint settings

Training may use an optional evaluation source/program. Monitoring can minimize or maximize a named metric with min-delta/patience and optional best-checkpoint path. Reduce-on-plateau likewise selects metric/mode/factor/patience/min-delta/minimum rate, requires validation, and requires an artifact with runtime learning-rate capability. These policies are not substitutes for a missing evaluation graph.

**Outputs** configures optional automatic destinations for a training snapshot, model file and inference export. Prediction output is required. Before the run, Studio asks if an existing standalone destination may be replaced. **Saves** shows what was actually saved. Best-checkpoint policy output is labelled separately and reserved for actual improvements. Inputs and conflicting output identities are validated before execution.

Editing a field while an unstarted preflight waits for confirmation invalidates that preflight. Review the updated plan before starting. A running or paused execution cannot be replaced from Plan. Draft edits then apply to the **next** execution. The current worker retains its admitted inputs and settings.

### CLI configuration reference

The CLI uses explicit `--name VALUE` options and switch flags; unknown, duplicate or missing-value options are rejected. This table supplements `synaptik --help` with the meaning of the training fields. Resume restores saved policy/accumulation settings rather than accepting new train-only policy definitions.

| Option | Availability / meaning |
| --- | --- |
| `--model FILE` | Required for train/predict; inspect/check choose exactly one of model/run; preview may omit comparison |
| `--run FILE` | Required for resume; a full checkpoint, not a model with a renamed suffix |
| `--data FILE` / `--pipeline FILE` | Alternative source types for training/check/preview; predict takes native input batches through `--data` |
| `--validation-data FILE` / `--validation-pipeline FILE` | Alternative optional evaluation sources for train/resume/check |
| `--epochs N` | Positive total target; required for train, optional saved-target override for resume |
| `--seed N`, `--shuffle` | Fixed-batch new-run sampling; cannot accompany a pipeline or override a saved sampler |
| `--start-paused` | Interactive train/resume only; cannot combine with `--headless` |
| `--checkpoint FILE` | Optional automatic full-run destination |
| `--save-model FILE`, `--save-inference FILE` | Optional automatic model/inference destinations, distinct from full-run state |
| `--monitor METRIC` | Train-only named validation metric to monitor; default direction is minimize |
| `--monitor-mode min\|max` | Whether strictly lower/higher values improve; requires monitor |
| `--min-delta NUMBER` | Finite nonnegative absolute improvement threshold, default zero; equality at the threshold does not improve |
| `--patience N` | Positive count of completed non-improving validations before early stop; omitted means no patience-based stop |
| `--best-checkpoint FILE` | Save full state on strict monitor improvement; does not automatically restore best weights |
| `--plateau METRIC` | Train-only validation metric controlling runtime base learning rate; requires captured rate capability |
| `--plateau-mode min\|max` | Plateau improvement direction, default minimize |
| `--plateau-factor NUMBER` | Finite multiplier strictly between zero and one, default 0.5 |
| `--plateau-patience N` | Positive completed non-improving validation count, default 2 |
| `--plateau-min-delta NUMBER` | Finite nonnegative absolute improvement threshold, default zero |
| `--plateau-min-rate NUMBER` | Finite nonnegative rate floor, default zero |
| `--accumulation-steps N` | Train-only positive 32-bit window, default 1; above one requires captured accumulation and uses SUM |
| `--headless` | No terminal acquisition; direct predict is headless regardless |

Monitor-related modifiers require `--monitor`, and plateau modifiers require `--plateau`. Both controllers require validation data and the matching named metric; plateau is independent of early stopping. Configure a metric by its stored name, not by a display label guessed from another framework. Optional automatic save paths are not required just to execute, but an unsaved model result alone does not provide durable exact Resume.

For an initial headless run with a model and prepared fixed batches:

```sh
synaptik train --model model.synmodel --data training.synbatches --epochs 6 \
  --validation-data validation.synbatches --checkpoint final.synrun \
  --runtime xla --backend cpu --headless
```

Inspection selection adds `--filter`, `--dtype`, `--role`, `--state`, `--index`/`--offset`, `--limit`, `--region` and `--node`. State selection and region/node selection are mutually exclusive; `--index` requires `--state` and cannot accompany `--offset`. Limit defaults to 64 lanes, or one with an index tuple, and must be 1–256. These flags are presentation/read requests, not runtime settings.

## Compiler, device and autotuning

Studio calls the provider selector **Compiler**, even though the CLI flag is named `--runtime`. Device kind is **Device type**, CLI `--backend`. This naming separates XLA/IREE compilation from CPU/GPU hardware.

| Studio field | CLI option | Meaning |
| --- | --- | --- |
| Compiler | `--runtime auto|xla|iree` | Auto compares installed providers; explicit ID restricts candidates |
| Device type | `--backend auto|cpu|gpu|metal` | Auto considers CPU/GPU; GPU restricts to compatible GPU targets; `metal` is the legacy explicit technology |
| Device ordinal | `--device N` | Nonnegative provider ordinal, not a compiler identifier |
| Autotuning | `--autotune auto|on|off` | Profile reuse/default comparison/additional profile policy |
| Tuning budget (s) | `--tuning-budget 1..3600` | Time allowed for starting extra profile searches, default 30 seconds |
| Rebenchmark / retune | `--retune` | Explicitly refresh selection rather than reusing a profile |

**Defaults:** Both Studio and the CLI select the compiler and device automatically for new training and prediction (`--runtime auto --backend auto --device 0`). Resume restores its saved execution profile unless explicitly overridden. Pin both flags, for example `--runtime xla --backend cpu`, to use a fixed target without selection benchmarks. Catalog discovery is cold; benchmarking and compilation start only when execution is confirmed (immediately in headless mode) or on an explicit **Rebenchmark / retune...** action.

- **Auto** reuses a valid profile. When selection is needed, it compares compiler defaults for allowed targets.
- **On** additionally tries supported provider-declared optimization profiles. A target with no extra supported profiles cannot promise an arbitrary tuning search and may reject On.
- **Off** disables extra optimization-profile searches. It does **not** mean “never benchmark”: Auto compiler/device still requires choosing among default candidates. A completely concrete explicit target can keep the direct compilation path without measurement.

An explicit GPU request fails when no compatible GPU candidate completes; it does not silently become CPU. An explicit provider request does not become another provider. Auto selection may choose among its allowed candidates and reports unsuccessful candidates in the comparison. No field silently rewrites the graph's dtype or precision policy.

### What is measured and saved

Selection compiles disposable sessions from detached current state and independently sampled representative batches, including validation signatures where required. Warmups precede a median of measured samples. The user's model/optimizer state and run cursors are unchanged. The selected profile reports compiler, actual device/technology, options, measured batch time and preparation/warmup duration. A concrete unmeasured target is labelled as such, not assigned a fabricated timing.

The budget controls **extra profile searches**, not a hard total deadline. Baseline candidates, compatibility probes and an active compilation can exceed it. Escape requests cancellation and waits for active compiler cleanup; it does not instantly kill every phase. A cancelled optimization does not start training or replace the prior selected profile.

Use **View selected profile / comparison...** to read cached selection/candidate results without compilation or training. **Rebenchmark / retune...** measures now and saves a profile, but does not start training. Both actions live in Device. Active execution must finish/stop before retuning, so unrelated numerical work does not distort the comparison.

Profiles contain configuration/timing metadata, **not native executables**. A standalone artifact uses a sibling `.synaptik/optimization-profiles/` cache; an experiment uses `optimization-profiles/` inside its root. Saved run configuration carries its selection. Reuse is fingerprinted by logical program, requested target/options, tuning policy/budget, training/accumulation mode, source/signatures, installed provider versions/profiles and host identity. A profile from another machine/configuration can therefore be rejected.

When Resume verifies an older profile against its original fingerprint, it carries forward the same target with the current fingerprint. If verification fails, **Rebenchmark / retune...** creates a new profile for the loaded snapshot.

### Resume and changing execution settings

Resume normally keeps its saved profile without a new search. Compiler/device/tuning fields are locked until **Change execution settings...** is selected. If the saved profile is unavailable or incompatible, the application reports that decision; it does not quietly retarget the run. Explicit CLI runtime/tuning overrides or `--retune` likewise authorize a new selection.

When the selected concrete execution target/options change, Studio checks exact restored state on a private session and probes private training updates/losses/final state against the previous backend with dtype-specific tolerances. Target failures/mismatches abort. If the previous runtime cannot be opened/compiled, that unavailability is explicitly reported. Original checkpoint, optimizer slots and data cursors remain unchanged. This bounded compatibility probe does not guarantee bitwise-identical future training across compilers.

### Provider-specific limits

XLA Metal supports `--allocator platform|bfc`; BFC additionally accepts finite `--memory-fraction` in `(0,1]` and `--preallocate` (false by default). Fraction is allocator policy, **not** a universal host/GPU RAM cap. These options are not sent to IREE. IREE's own declared compiler profiles are separate from these XLA allocator controls. Use actual device details and provider diagnostics: catalog support is not universal operation/dtype support.

Metal remains experimental and host/package-specific; there is no CPU fallback. IREE does not expose executable inspection or a physical FLOAT8 buffer ABI. Imported ONNX low-precision types instead use portable integer carriers and numeric conversions shared by both CPU providers. A mapped dtype is not a guarantee that all operations execute on all targets; do not assume GPU/F64 availability. See [XLA](../backends/xla.md) and [IREE](../backends/iree.md) for precise provider qualification.

## Start, monitor and control a run

After successful cold preflight, Progress shows **Enter starts native compilation**. Confirm only after reviewing the admitted model, sources, total target, protected inputs and destinations. Native optimization/compilation then runs on the owner, followed by training. No field edit or inspector selection starts it implicitly.

Training offers **Progress**, **Metrics**, **Trace**, **Checkpoints**, **Execution plan** and **Result**. Use Tab/Shift-Tab or the displayed number keys to switch views. Progress shows available actions, including **Open training plan** and **Save checkpoint & stop…**. **Execution plan** shows the worker's admitted configuration. **Result** shows the source model or checkpoint, completed epochs and actions for the result.

| Control | Meaning |
| --- | --- |
| `p` | Request pause at a coherent owner boundary |
| `r` | Continue this paused in-memory run |
| `s` | Request cooperative stop |
| `w` | Request full run checkpoint export |
| `m` / `i` | Request model/state or inference-only export |
| `t` | Inspect the stored model / explicitly read live committed state |
| `b` / `B` | Independently preview training / validation source |
| `e` in managed Progress | Open the next plan/continuation configuration |
| `F4` | Discover state-dependent actions, including operations unavailable as current shortcuts |

Pause/stop are requests, not cancellation of an in-flight native kernel. Wait for the displayed phase/receipt. A full command queue, terminal runner, invalid destination or reserved best-checkpoint target can reject a request. Opening help, Details, model inspection or an action menu does **not** pause training. In managed Studio navigation, returning to another section keeps the existing worker; quitting the application requests stop and waits for cleanup.

**Saves** distinguishes configured destinations from actual `PENDING`, `SAVED` and `FAILED` receipts. Manual requests do not change automatic end targets. If an end export succeeds and a later export fails, the earlier success remains a real saved file. Do not treat a pending model export as an exact-resume checkpoint. After completion, `w` copies the latest confirmed full snapshot from that execution; it is not a new native run. If no snapshot was saved, the page says so rather than relabelling the original restore input as a new result.

## Results: save, adopt, defer or discard

On successful completion or early stop, Studio retains a detached final checkpoint after native cleanup. Open **Review training result / choose active snapshot** from Overview or Training. **Use result in experiment** saves the snapshot if needed and updates the active model and the experiment's active pointer. **Save result** persists it for later use and **Export copy…** publishes a separate file. You can also decide later or discard the unapplied result. Saving, exporting, deferring or discarding leaves the previously active model in place.

Discarding an unapplied result does not delete already saved files or telemetry. Saving during training does not adopt that snapshot. Accepting the result does not erase the run's charts/report. You can revisit results from Training/Overview during this application session without reopening a native owner. There is no new persistent experiment telemetry database: session reports are in memory.

## Exact resume versus continuation versus fine-tuning

These actions are deliberately different:

| Action | State/data behavior |
| --- | --- |
| Continue paused run (`r`) | Same in-memory owner, same state, no restore |
| Resume full checkpoint | Restore model, auxiliary state, sampler/progress/controllers; reopen compatible sources |
| Increase target epochs | Continue toward a larger total, not reset completed counts |
| Start/resume from loaded checkpoint | Configure from that original loaded full checkpoint; do not substitute an unrelated later export |
| Fine-tune with new data | New phase and fresh epoch/data counters; explicit auxiliary-state choice |
| Load model artifact | Has no authoritative run/source cursor; not exact Resume |

CLI Resume normally needs only the checkpoint if its saved launch recipe is available:

```sh
synaptik resume --run snapshot.synrun --epochs 9 --headless
synaptik resume --run snapshot.synrun --epochs 9 --runtime iree --backend cpu --retune --headless
```

The second command explicitly authorizes a target/profile change and its private compatibility probe. Older checkpoints lacking source paths require explicit source configuration. Runtime/output overrides replace saved launch defaults, not frozen optimizer graph semantics. Resume never invents new dataset membership or resets the saved RNG to a new seed.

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
    2026-11-24_09-15-32.481Z_training-snapshot_epoch-0005.synrun
  optimization-profiles/
```

Data/version and phase directories are created when needed; a baseline model alone does not require all paths immediately. Pipeline versions also copy manifests, raw samples, vocabulary and frozen properties. Data versions are immutable and may be shared by checkpoints of a phase. In-place source/recipe changes are rejected. UTC snapshot names include milliseconds and actual completed epochs; managed saves append new files rather than overwrite experiment history. Publishing a new snapshot or model version requires a destination filesystem that supports hard links.

Saved project-relative data references plus checkpoint-relative project anchors allow the directory to move. Exported snapshot copies rebase that anchor. The artifact/checkpoint wire formats remain the framework formats; Studio's project metadata travels in ordinary files/configuration fields.

For a loaded full snapshot, **Fine-tune with new data...** starts a separate plan. Studio asks before discarding edits to the current Resume plan. Choose whether to reset or preserve optimizer, scaler, schedule and accumulation state. Reset retains exact model parameters, persistent buffers and RNG bits while initializing captured auxiliary slots. Preserve rejects a partial gradient-accumulation window. Text vocabulary mappings must agree.

## Predict and verify publication

Predict has a separate model, input and output draft and its own Device settings. Batch prediction takes native input batches compatible with the inference ports and requires a batch-file output. A structured graph can use this mode if its public input and output ports are dense tensors. Use **Generate text...** or **Camera prediction...** under **Other prediction modes** for those inputs. A full training snapshot can be used directly as the source model, with its saved model state.

For polymorphic inference, Studio writes the actual output descriptors with every batch in a version-2 `.synbatches` file. Different batches may have different ranks and extents, including zero. Both the fixed-signature version 1 and the variable-signature version 2 can be opened by Studio and `BatchFiles.open` in Java.

Interactive prediction offers **Overview**, **Trace**, **Output** and **Setup**, cooperative stop and source-model inspection. It has no training-only pause/checkpoint controls. Successful completion of the entire output writer confirms publication; independent saved-output preview additionally waits for owner cleanup. A partial or failed run must not be advertised as a completed prediction file.

```sh
synaptik predict --model model.synmodel --data inputs.synbatches --output predictions.synbatches \
  --runtime xla --backend cpu
```

Direct CLI prediction is headless. To run it interactively, open Studio and use Predict / **Run prediction**. Returning to its last detached report performs no new compilation or numerical work.

### Generate text

Open **Predict → Generate text...** with a next-character model or checkpoint. Choose the `.vocabulary.tsv` file created when you prepared its training data. Studio uses the saved training vocabulary when it can find it. Enter an optional prefix, the number of samples, and the maximum number of new characters. **Greedy** always picks the highest-scoring character. **Sample** uses temperature and a seed.

The model takes one `INT32` or `INT64` input of shape `[batch, context]`, and its first output contains floating-point logits of shape `[batch, vocabulary size]`. Before compiling, Studio checks that the output class count matches the selected vocabulary, including special IDs. To let the model learn when to end a word, enable **End-of-word token** when preparing a new vocabulary and train with the resulting data. Count the additional `<EOS>` token in both the embedding vocabulary and output width. With an existing vocabulary without `<EOS>`, generation stops at the character limit.

### Camera prediction

Open **Predict → Camera prediction...**, select a camera index, and choose **Capture and predict** to classify one frame. Studio uses the built-in AVFoundation API on macOS and V4L2 on 64-bit x86 or ARM Linux. On macOS, Studio turns off horizontal mirroring on the capture connection when supported. No extra camera software is required. If macOS asks for camera access, grant it to the terminal running Studio. On Linux, the camera index refers to `/dev/videoN`.

The model takes one floating-point image input with a fixed shape `[batch, channels, height, width]` or `[batch, height, width, channels]` and one or three channels. Match the layout, pixel scale, and offset used to train the model. Studio resizes the frame to the model's input size and reuses it across the batch. For a classification output, Studio displays the highest-scoring classes from the first batch row. An optional UTF-8 labels file maps each line to a class, starting at class 0.

In **Camera result**, use **Save captured images...** to save the same capture and the first image supplied to the model. Studio writes `camera.png` and `model-input.png` into a new directory. The input PNG displays tensor values from 0 to 1 as pixel intensities.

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

- [Public API and worker ownership](public-api.md)
- [Build another application using Studio's boundary](adding-extension.md)
- [Training/data/persistence guides](../guides/index.md)
- [Compiler providers](../backends/index.md)
- [Glossary](../appendix/glossary.md) and [notation](../appendix/notation.md)
