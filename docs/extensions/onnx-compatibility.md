<!-- docusaurus
title: ONNX compatibility
-->

# ONNX compatibility

Check [import coverage](#import-coverage), [standard export](#standard-export), and [actual backend support](#actual-backend-support) separately. Operator coverage below describes supported behaviors, not all legal ONNX configurations. Start with the [import and export guide](onnx.md) for a workflow, or see [advanced ONNX graphs](onnx-advanced.md) for graph-defined training and derivatives.

To look up a specific operator, search this page for its ONNX name (for example, `GatherND`). For a variant, check the notes under that name for the opset, dtype or runtime inputs you need.

- Shape controls, indexing, ties and ordering: [Shapes, indexing and ordering](#shapes-indexing-and-ordering).
- Numeric operators and dtype variants: [Arithmetic and reductions](#arithmetic-broadcasting-and-reductions), [spatial and image operators](#convolution-pooling-normalization-and-image-operations), [Fourier transforms](#fourier-transforms-and-window-functions), or [quantization](#quantization-and-encoded-numeric-types).
- Graph and value variants: [Randomness and Dropout](#random-operators-and-dropout), [control flow and recurrence](#control-flow-recurrence-and-attention), [structured values, strings and complex types](#sequences-optionals-sparse-text-and-complex-values), or [ML and text operators](#machine-learning-and-text-operators).

## Import coverage

### Wire versions, tensor types and external weights

- **IR and opsets.** Import reads ONNX IR 1–14 and default-domain opsets 1–28 within the supported subset. IR 1 and 2 use implicit opset 1. In IR 1 the adapter infers the attribute type from the encoded payload. Initializers listed among the inputs are saved weights through IR 3 and may be caller-overridable defaults from IR 4.
- **Dense dtypes.** `FLOAT16`, `BFLOAT16`, `FLOAT32`, `FLOAT64`, `BOOL`, signed 2-, 4-, 8-, 16-, 32- and 64-bit integers, their unsigned counterparts, and ONNX FP4, FP6, FP8 and E8M0 formats are supported according to each operator's schema.
- **Storage lanes.** Encoded floats and narrow integers use `INT32` lanes; `UINT32` and `UINT64` use `INT64` lanes. Embedded and external ONNX weights retain their logical type and exact wire encoding.
- **Rank and extents.** Every direct tensor or sparse tensor port of the main graph must declare its rank, including string and complex tensors. Extents can still be dynamic. Region ports, intermediates, and sequence or optional members can have unknown rank. A `.synmodel` can also have unranked public ports. Batch-file prediction binds shapes from each batch.

The adapter uses the [ONNX v1.23.2 Protobuf schema](https://github.com/onnx/onnx/blob/v1.23.2/onnx/onnx.proto). Its Java bindings validate UTF-8 strings.

- **External file checks.** Import resolves `location` relative to the model directory and checks `offset`, `length`, and the whole-file SHA-1 if supplied. It rejects absolute paths, `.` and `..` components, symlinks within the external path, and `basepath` overrides. The filesystem must support secure directory-relative opens.
- **Weight and scan limits.** Decoded weights are limited to 256 MiB per tensor and 1 GiB in total, including expansion of packed integers to native lanes. SHA-1 verification scans at most 1 GiB per import, counting unchanged files only once.
- **Artifact and execution limits.** For `.synmodel`, the 1 GiB default applies to the whole file, including metadata and checksums; storing an artifact also requires sufficient JVM heap. Host inference values and device allocations have separate limits.

### Default inputs and model-local functions

Graph inputs with explicit dense or sparse initializer defaults retain their names and input order on export. Java supports per-call overrides; Studio uses the saved defaults. See [execute in Java](onnx.md#execute-in-java).

Model-local ONNX functions are inlined before import. Each authored operator uses its own scope's opset, including operators inside graph attributes. Calls can select an overload and supply or default attributes. Cyclic definitions are rejected.

### Arithmetic, broadcasting and reductions

- **Matrix, convolution and layout.** `Gemm`, `MatMul`, `Conv`, `Transpose` and `Identity` are supported. Integral `Gemm` supports `alpha=1` and `beta=0` or `1`.
- **Elementwise arithmetic.** Supported operators include `Add`, `Sub`, `Mul`, `Div`, `Abs`, `Neg`, `Sign`, `Exp`, `Log`, `Sqrt`, `Floor`, `Ceil`, `Erf`, `Reciprocal` and ties-to-even `Round`. Signed `Div` truncates toward zero.
- **`Pow`, `Mod` and `Mean`.** `Pow` supports matching floating-point operands, preserves the base dtype and supports mixed numeric operands from opset 12 where the schema admits them. `Mod` distinguishes floor and truncating remainders, including floating-point floor remainders from opset 28. Variadic `Mean` uses the declared opset's broadcasting rules.
- **Trigonometry and activations.** Import supports `Sin`, `Cos`, inverse and hyperbolic trigonometry, and `Relu`, `Sigmoid` and `Tanh`. It also supports `Elu`, `Selu`, `Celu`, `LeakyRelu`, `PRelu`, `HardSigmoid`, `HardSwish`, `Softplus`, `Softsign`, `ThresholdedRelu`, `Mish`, `Shrink`, `Gelu` and `Swish` at their schema-specific opsets and dtypes.
- **SELU with non-finite coefficients.** If `alpha` or `gamma` is non-finite after conversion to the input dtype, import evaluates `gamma * (alpha * exp(x) - alpha)` in that dtype on the exponential branch. The function bodies used by opsets 6–28 select this branch for `x < 0`. The opset 1 schema used by opsets 1–5 specifies `x <= 0`. For `x = -1`, `alpha = +∞` and `gamma = 2`, the result is NaN because the subtraction is `∞ - ∞`. The ONNX 1.23.2 Python evaluator returns `-∞` for this input. [ONNX SELU schema](https://github.com/onnx/onnx/blob/v1.23.2/onnx/defs/math/defs.cc)
- **`Softmax` and `LogSoftmax`.** Before opset 13, normalization uses the flattened suffix starting at the declared axis. From opset 13 it uses a single axis.
- **Comparisons, predicates and selection.** Import supports `Equal`, `Less`, `Greater`, `GreaterOrEqual`, `LessOrEqual`, `IsNaN`, `IsInf` with both sign filters, `And`, `Or`, `Not`, boolean `Xor`, `Where`, `Clip`, `Min` and `Max`.
- **Bitwise operators and casts.** Bitwise operations support signed `INT32` and `INT64`. Signed `BitShift` (opset 28) uses arithmetic right shift and sign extension for out-of-range counts. `BitCast` (opset 26) reinterprets supported equal-width dtypes without converting their numeric values. `Cast` and `CastLike` convert among supported tensor dtypes.
- **Reductions and global pooling.** Variadic floating-point `Sum` and global average and maximum pooling are supported. Boolean `ReduceMin` and `ReduceMax` require opset 20 or above. Integral `ReduceMean` truncates toward zero without overflowing the sum or rounding through a floating-point type.
- **Runtime reduction axes.** The axes may change the result rank. With `noop_with_empty_axes=1`, an empty list skips axis reduction but still applies elementwise steps such as the square in `ReduceSumSquare`.
- **Broadcasting.** It follows the declared opset and must satisfy Synaptik's symbolic shape rules. Compatibility of independent symbolic axes is deferred until the extents are known. Expanding a singleton to extent zero produces an empty axis. Fixed extents and shared symbols in top-level annotations constrain descriptor-derived axes, including distinct expressions.

### Shapes, indexing and ordering

**Shape controls and layout**

- **`Reshape`.** Targets may be constant or use supported expressions derived from input dimensions. With `allowzero=0`, a zero copies the corresponding input extent. A single `-1` is inferred by exact division by a fixed or descriptor-derived factor. A zero divisor or nonintegral quotient fails at specialization.
- **Runtime shape vectors.** `Reshape`, `Expand` and `ConstantOfShape` accept runtime `INT64` vectors of up to 32 entries, and the number of entries may vary. For `ConstantOfShape` extents derived from input descriptors, including anonymous axes, shape arithmetic is checked before allocation.
- **`Squeeze` and `Unsqueeze`.** Both accept constant parameters. At graph top level they accept runtime axes when the result rank is known. Without axes, `Squeeze` removes every singleton in the input descriptor; the number removed may vary by call.
- **`Pad`.** It accepts constant shape parameters and crops negative widths before padding. Modes are constant, edge, reflect and, from opset 19, wrap. It supports a runtime scalar fill and, from opset 18, axes.
- **`Flatten`, `Concat`, `Shape` and `Size`.** `Flatten` maps to native reshape and `Concat` to native concatenation. `Shape` and `Size` use the specialized descriptors, not tensor contents.
- **`Slice`.** Constant or descriptor-derived bounds with fixed axes and steps specialize before inference, including clipped, reversed and empty ranges. From opset 10, runtime `INT32` or `INT64` controls also support reversed and empty slices. For slices inside loops, see [Control flow, recurrence and attention](#control-flow-recurrence-and-attention).
- **`Split`.** Each output is a native slice, including empty parts. At graph top level, split lengths can be supplied at runtime or chunks can be derived from the input extent.
- **`Tile` and `ReverseSequence`.** `Tile` accepts runtime repeats, including zero counts, and the historical scalar controls. From opset 10, `ReverseSequence` reverses a separate prefix for each batch item.
- **`DepthToSpace` and `SpaceToDepth`.** Both support NCHW rearrangement and require exact block divisibility. `CRD` is available for `DepthToSpace` from opset 11 and for `SpaceToDepth` from opset 28.
- **`EyeLike` and `OneHot`.** `EyeLike` follows the input shape and can select a diagonal and output dtype. `OneHot` supports runtime off/on values, version-specific negative indexing and runtime depth at graph top level.

**Indexing and selection**

- **Negative indices.** `Gather`, `GatherElements`, `GatherND`, `ScatterElements`, `ScatterND` and historical `Scatter` support negative indices counted from the end of the indexed axes. Element indexing may address smaller nonselected extents.
- **ND tuple widths.** `GatherND` and `ScatterND` accept a constant tuple width or check it against a known rank: result rank for `GatherND`, updates rank for `ScatterND`. `GatherND` supports batch dimensions from opset 12. `ScatterND` accepts empty tuples that address the entire tensor.
- **Scatter reductions.** Reductions preserve the base value and combine colliding updates according to the declared opset.
- **Native indexing helpers.** `IndexOps.normalizeNegativeIndices` and `IndexOps.normalizeNegativeTuples` opt into the same one-time signed-coordinate normalization. Indexing still rejects out-of-bounds coordinates. `RuntimeShapeOps.extent` reads the selected extent even when rank is only known at execution.
- **`Range`.** Integer ranges accept runtime bounds and nonzero steps. Equal bounds or a step pointing away from the limit produce an empty range.
- **`NonZero`, `Compress` and `Unique`.** They publish the actual selected extents, including empty selections.

**Ordering and cumulative operations**

- **`TopK`.** It preserves values and `INT64` indices. It accepts a legacy `k` attribute or, from opset 10, a `K` input that may vary at runtime.
- **`ArgMin` and `ArgMax`.** Both return `INT64` indices and support first- or last-index tie breaking.
- **`Hardmax`.** Before opset 13 it uses historical suffix flattening.
- **`CumSum` and `CumProd`.** Both accept scalar axes, including runtime values at graph top level, and honor `exclusive` and `reverse`.

**Unknown rank.** A stage uses concrete device-buffer descriptors to specialize rank-aware operators and reuse variants. Shape operations, broadcasting and elementwise arithmetic, transposition, reductions and supported indexing primitives can handle unknown rank. Operators that need a fixed spatial or feature layout still require ranked input.

### Convolution, pooling, normalization and image operations

**Convolution and matrix operations**

- **`Conv`.** It accepts one to three spatial axes, grouped kernels, bias, stride, dilation and explicit or automatic padding. Symbolic batch and supported spatial extents are preserved. Strided `SAME_UPPER` and `SAME_LOWER` derive the output extent and padding from each concrete input descriptor.
- **`ConvTranspose` and `DeformConv`.** `Conv` and `ConvTranspose` accept channel-first tensors with symbolic spatial and kernel extents. `DeformConv` supports runtime offsets, independent offset groups and optional masks.
- **`Det`, `Einsum`, `Trilu` and `Gemm`.** `Det` computes a floating determinant per square trailing matrix, including batches and empty matrices. `Einsum` handles repeated labels, ellipses and variadic contractions. `Trilu` masks a trailing matrix with an optional runtime `INT64` offset. `Gemm` preserves the imported opset's bias and broadcast rules.

**Pooling**

- **`MaxPool` and `AveragePool`.** Floating-point pooling supports one to three symbolic spatial axes, explicit asymmetric padding, `VALID`, `SAME_UPPER`, `SAME_LOWER` and `ceil_mode`.
- **`MaxPool` indices.** From opset 8, `MaxPool` can return flattened `INT64` indices alongside values. Padding does not compete with real samples; ties select the first sample visited. `storage_order` changes spatial flattening, not tie order.
- **`AveragePool` padding.** It honors `count_include_pad`; implicit extension of a partial trailing window does not count as declared padding.
- **`LpPool`, `GlobalLpPool` and `MaxUnpool`.** The Lp operators also accept the fractional exponent used by opset 1. At graph top level, `MaxUnpool` can take an explicit runtime `INT64` output shape.

**Normalization**

- **`LayerNormalization`.** It can return its mean and inverse standard deviation independently.
- **`GroupNormalization`.** It uses per-group affine inputs in opset 18 and per-channel inputs from opset 21.
- **`RMSNormalization`.** It honors the stash type and the scale/output dtype.
- **`BatchNormalization`.** It supports inference and explicit training-mode calculations, including optional running statistics and the historical saved mean and population variance. Training mode returns updated statistics without modifying the input tensors.

**Image operations**

- **`Resize` and historical `Upsample`.** Resize preserves coordinate modes, nearest rounding, aspect ratios and antialiasing.
- **Sampling, cropping and regions.** Import supports normalized `GridSample` and `AffineGrid`, `CenterCropPad`, `RoiAlign` and `MaxRoiPool`. Center cropping and zero padding put the extra pixel on the trailing side for an odd difference. Runtime output extents are supported at the graph root.
- **`ImageDecoder`.** From opset 20, it accepts an encoded `UINT8` vector containing BMP, JPEG, JPEG 2000, PNG, PNM, TIFF or WebP. It returns an H×W×C `UINT8` tensor in the selected RGB, BGR or grayscale layout. Invalid data and valid images over 16,777,216 pixels return shape `[0, 0, C]`, where `C` is 3 for RGB/BGR or 1 for grayscale.
- **`NonMaxSuppression`.** Opsets 10 and 11 support corner and center box formats, optional runtime thresholds and per-class limits. At graph top level, the result is an `INT64` tensor with one `[batch, class, box]` row per detection, or shape `[0, 3]` if none remain. Consumers such as `GatherND` see the same concrete shape.

### Fourier transforms and window functions

`DFT` and `STFT` encode real and imaginary components on a trailing axis, independently of native complex dtypes.

- **`DFT`.** It accepts full spectra and one-sided real/complex transforms, including padding or truncating to a requested length.
- **`STFT`.** It uses complete frames with optional window coefficients.
- **Graph-produced coefficients.** `HannWindow`, `HammingWindow`, `BlackmanWindow` and `MelWeightMatrix` can supply coefficients directly in the graph.

Value-dependent transform or window extents use top-level shape specialization.

### Quantization and encoded numeric types

- **`QuantizeLinear` and `DequantizeLinear`.** They support scalar, per-axis and blocked scales for integer and low floating-point data where the imported opset permits them. E8M0 is an exponent-only scale format from opset 24; FP6 quantization uses opset 28.
- **`DynamicQuantizeLinear`.** It returns quantized values, scale and zero point.
- **`MatMulInteger`, `ConvInteger`, `QLinearMatMul` and `QLinearConv`.** They use signed or unsigned 8-bit operands with `INT32` accumulator semantics. `QLinearMatMul` also accepts FP8 operands where the schema permits them. Quantized convolution supports channel scales and zero points, explicit or automatic padding, and grouped and dilated kernels with a statically bounded contraction.
- **Native E8M0 scales.** `QuantizationOps` accepts E8M0 as an explicit scale for integer and low-float quantization, including a partially filled last block. Scale codes decode to `FLOAT32`; E8M0 is not an output quantization format. ONNX opset constraints still govern the scale and output dtypes on the wire.

`Bernoulli`, `MelWeightMatrix` and `Einsum` preserve the logical element type for 8- and 16-bit integers and `UINT32`/`UINT64`.

### Random operators and Dropout

- **`Dropout` controls and mask.** From opset 12, `ratio` and `training_mode` may be supplied at runtime. Inference or a zero ratio returns the input and an all-ones mask, when requested, without consuming random samples. Before opset 7, the inference mask is undefined and cannot be consumed.
- **`Dropout@22` FP8.** Data and ratio independently support E4M3FN, E4M3FNUZ, E5M2 and E5M2FNUZ. Disabled training and a zero ratio preserve the data bits without advancing the saved RNG.
- **Other random operators.** `RandomUniform`, `RandomNormal`, their `Like` forms, `Bernoulli` and `Multinomial` use the same saved RNG state. Like operators take shape, not values, from their template.

Successful stochastic calls advance a private RNG stream that can be resumed from a `.synmodel` saved from the live Java inference session.

### Control flow, recurrence and attention

- **`If`.** Only the selected branch executes. Branches may capture enclosing values, contain nested conditionals and return multiple dense tensors. Corresponding results must have the same dtype; ranks and extents may differ.
- **`Loop`.** The body may capture enclosing values. Dense loops support multiple carries and histories, including zero iterations.
  - **Termination.** With only a trip count the body condition does not stop the loop; with only a condition it controls termination.
  - **Runtime shapes and history.** A loop with runtime shapes or a stochastic body and runtime-sized history can execute one step at a time without replaying the body. A carry may change extents and rank if its body formal is unranked. History records must share a concrete descriptor within an invocation, and the element shape must be resolvable for zero iterations.
  - **Runtime `Slice`.** A variable-length slice in a runtime loop may feed ordinary tensor operators, not only `Shape`, `Size` and reductions. Runtime axes and any valid nonzero step are supported.
- **`Scan`.** The body may capture enclosing values. Both forms support dynamic intermediates through native runtime regions, but reject known rank changes in carried state. Dense carry and emission layouts must allow stacking and, for masked `Scan@8`, padding.
  - **Opset 9 and later.** Each sequence and history can have independent axes and directions.
  - **Opset 8.** Batch uses axis 0, time uses axis 1, and per-row `INT64` lengths are optional. Reverse streams traverse the valid prefix. Inactive steps preserve state, emit zero padding and neither execute the body nor consume its random samples. Empty batches retain the history time extent, including after export and re-import.
- **`RNN`, `GRU` and `LSTM`.** They lower to native `Scan` and tensor operations.
  - **Configuration.** All three directions, batch-major layout from opset 14, the specified activations and their parameters, bias, initial states, clipping, both GRU reset modes, and LSTM peepholes and coupled gates are supported.
  - **Lengths and outputs.** Optional `INT32` `sequence_lens` selects each row's valid prefix. Reverse histories align to the input time axis; padding and final states for empty prefixes are zero. Omitting earlier outputs does not change the meaning of later slots.
- **`FlexAttention`.** Grouped-query attention, `score_mod` and `prob_mod` lower to native tensor operations, preserving modifier graph scopes and softmax dtype. Query and KV head counts may vary between runs; a nonintegral group ratio is rejected.

### Sequences, optionals, sparse, text and complex values

- **Sequences and optionals.** They can be public ports and pass through `If` and `Loop`. Sequence tensors may have different shapes or ranks. An absent optional is distinct from an optional containing an empty sequence.
- **Structured inference.** Composite values require `.synmodel` V10 or newer; other features may raise the minimum for the program. The artifact does not embed the source ONNX model. Synaptik runs collection and control operations and compiles dense tensor operations on the selected backend.

Use [Java `runValues`](onnx.md#execute-in-java) for composite public ports; Studio can run a structured graph in batch mode if its public ports are dense tensors.

- **Sparse ports and literals.** Explicitly typed sparse values support numeric, UTF-8 string, `COMPLEX64` and `COMPLEX128` elements. They preserve explicit entries and sorted flat `INT64` indices without allocating the dense shape; import also accepts coordinate indices.
  - **Materialization in Java.** `SparseTensorValue.storedValues()` returns the typed value vector. `toDenseValue()` opts into materialization, using empty strings or numeric zeros for missing entries. `dense()` is the numeric-only convenience. Sparse initializers used as ordinary dense tensors still expand their missing entries.
- **Java maps, strings and complex values.** Use `InferenceSession.runValues(...)` with `MapValue` (typed integral or string keys), `StringTensorValue` (UTF-8) or `ComplexTensorValue` (`COMPLEX64` or `COMPLEX128`). Complex layout and selection preserve real and imaginary bits, including signed zero and NaN payloads.
- **String and complex layout.** Native support includes `Slice`, `GatherElements`, `GatherND`, `Tile`, `Compress`, `ReverseSequence`, `DepthToSpace`, `SpaceToDepth`, `CenterCropPad`, `Split`, `Pad`, `ScatterElements`, `ScatterND`, `TensorScatter`, `Trilu` and `OneHot` (opset 11+). `BitCast` preserves bits in equal-width complex conversions; ONNX `Cast` and `CastLike` handle string conversions. `ArrayFeatureExtractor` and `TfIdfVectorizer` also accept string tensors.
- **`ScatterElements` and `ScatterND` reductions.** String addition concatenates in input order. String extrema compare Unicode code points; complex extrema compare real parts first and retain the chosen value's exact bits. Complex addition and multiplication are supported; string multiplication is undefined. Integer reductions wrap to the element width and unsigned extrema use unsigned ordering.
- **`TensorScatter`.** It preserves the exact representation of FP8, FP4 and 4-bit integers, including for circular writes.
- **`Loop`, `Scan` and `Unique`.** `Loop` can stack string and complex emissions. `Scan` supports string and complex carries and streams with axes and directions, including per-row lengths in `Scan@8`. `Unique` supports flattening or an axis, both result orderings, and optional indices, inverse indices and counts.
- **`Resize`.** Nearest sampling preserves the selected string or complex value. Linear and cubic interpolation are supported for complex components, not strings. Numeric ROI extrapolation is undefined for strings.
- **`GridSample`.** Complex values support nearest, linear and cubic sampling. Nearest sampling preserves `STRING` labels and supports border and reflection padding. A sample that actually needs zero padding is rejected for strings, since that mode does not define a string value.

### Machine learning and text operators

- **Native tensor lowerings.** `Binarizer`, `Scaler`, `Normalizer`, `ArrayFeatureExtractor`, `FeatureVectorizer`, `Imputer` and `LinearRegressor` from `ai.onnx.ml` lower to native tensor operations.
- **Maps and categories.** `ZipMap`, `DictVectorizer` and `CastMap` convert between numeric or string maps and tensors as defined by their schemas. `CategoryMapper`, `LabelEncoder` and ML `OneHotEncoder` support string categories.
- **String operators.** `StringConcat`, `StringSplit`, `Equal`, `RegexFullMatch` (RE2 syntax) and `StringNormalizer` operate on string tensors. `StringNormalizer` uses Java locale rules. `LinearClassifier`, `SVMClassifier` and historical `TreeEnsembleClassifier` accept UTF-8 class labels and return numerical scores.
- **`TreeEnsemble`.** The numeric operator from ML opset 5 supports ordinary and set-membership branches, explicit missing-value routes, multiple targets and aggregation.
- **Legacy tree ensembles.** `TreeEnsembleRegressor` and `TreeEnsembleClassifier` use schema 1 and 3 layouts (ML opsets 1–4), with tensor-valued attributes from schema 3. The regressor requires `n_targets`. Classifiers require at least two labels and either explicit score slots or a compact binary layout using slot zero.
- **SVM kernels and scores.** `SVMRegressor` and `SVMClassifier` support linear, polynomial, RBF and sigmoid kernels. Classifiers support pairwise scores and libsvm-style probability coupling; the pinned Python evaluator differs for multiclass coupling.
- **One-label SVM vs. one-class regression.** The `ml` module's `FittedSvm` distinguishes a linear one-label classifier from the novelty/sign prediction of a one-class `SVMRegressor`. A one-label `SVMClassifier` with support vectors has no pairwise score and is rejected. The [pinned ONNX reference](https://github.com/onnx/onnx/blob/v1.23.2/onnx/reference/ops/aionnxml/op_svm_classifier.py) does not define that zero-margin case either.

For the `ai.onnx.preview.training` domain, see [advanced ONNX graphs](onnx-advanced.md).

## Standard export

### Encoder versions and native lowerings

Export serializes the selected Synaptik inference graph and state, including changes saved after import.

- **Version selection.** Export starts at IR 8 / opset 17 and selects newer versions when required: 2-bit integers need IR 13 / opset 25; FP6 needs IR 14 / opset 28. Other examples are opset 18 for bitwise operations, 20 for `ImageDecoder`, 22 for `BFLOAT16` `Round`, and 24 for `Swish`.
- **Public shapes.** Top-level tensor and sparse tensor ports must declare ranks in every export profile; dynamic extents are allowed. Export preserves named symbolic extents and keeps independent anonymous axes anonymous.
- **Control flow and functions.** Native conditionals export as ONNX `If`, native `Scan` as `Scan`, and native `While` as `Loop`. Model-local functions export as inlined standard operators, not their original definitions.
- **Legacy and recurrent scans.** Numeric `Scan@8` exports to modern `Scan` for fixed bodies or standard `Loop` and `If` for runtime-directed bodies. Legacy string and complex scans export to nested modern scans. `RNN`, `GRU` and `LSTM` export the normalized scan graph rather than the original recurrent node.
- **Ordering and bounds.** Native `Sort`, `Argsort` and `TopK` export stable ties and preserve original value bits at selected indices. A standard round trip may add shape-specialization steps for checked index bounds even if transform length comes from an input descriptor.
- **Matrix and affine computations.** Export expresses affine computations with `MatMul`, `Add` and the required transposes or scalings. Native matrix multiplication and contractions with promoted inputs export with explicit casts. General contractions export as `Einsum`.
- **Batch normalization.** When a fused node would change the result, native batch normalization exports population normalization and its unbiased running-variance update as separate calculations.
- **Deferred dense `GridSample`.** The sampler and its first-order image and grid derivatives can specialize when both operand ranks are known only at execution. The sampler validates the actual ranks, batch and coordinate width, including for empty grids; the pullback also checks the cotangent shape.
  - **Standard export.** If public tensor ports declare their ranks, the sampler exports to standard `GridSample` and the deferred pullback to standard ONNX operations (opset 26 or newer), not a preview `Gradient` node. The same exported graph handles different internal ranks.
  - **Native artifact.** The deferred native pullback requires `.synmodel` V19 or newer.

### Private randomness and explicit RNG cursors

- **Imported `Dropout`.** It exports to standard `Dropout`, retaining `seed` when set. Export preserves the configured seed and distribution, not the native key/counter. Use [a live session save](onnx.md#save-state-or-export-onnx) to resume the exact stream. Even when samples are preserved, floating-point scaling can round differently if the backend fuses multiplication and addition.
- **Private cursor restrictions.** Native fixed-probability `dropout(x, 0, state)` still consumes random lanes. Export refuses if the RNG is private and the successor is used: standard ONNX `Dropout` cannot encode a cursor advance at zero ratio. Export also refuses correlated draws from a forked private cursor.
- **Explicit cursor tensor.** Neither private cursor restriction applies. Export lowers fixed-probability dropout to standard tensor operations and preserves its mask, output and successor when used, including the zero-ratio advance. `dropoutWithMode` at zero ratio does not advance either kind of cursor.
- **Masked sampling.** `Scan.applyBatchedRuntime` accepts an explicit `INT64[2]` cursor. Standard export threads it through rows and each valid prefix, including through a nested loop that draws more than once. A zero-trip loop or padded step consumes no draws. This preserves the explicit successor, not an implicit private RNG checkpoint.

### Metadata and weight publication

- **Metadata and placement.** The ONNX model and root graph descriptions, producer, source version and key/value properties survive a `.synmodel` round trip. Supported structured regions and training phases retain annotations. Sharding can still address a named operand removed by normalization, and export remaps original tensor names. Device, pipeline, replica-group and axis-sharding hints are advisory: execution still uses the chosen single device. An unused numeric node kept only for an export annotation does not publish an executable result.
- **Function and modifier metadata.** Inlining preserves a function call's name, description and advisory placement on its original input and result edges, not the call as an executable node. Lowering `FlexAttention` modifiers preserves descriptions and supported node placements on the expanded computation, including sharding references to captured values. Export does not require a preview operator.
- **Quantization annotations.** They retain scoped references to parameter tensors across renaming and `.synmodel` persistence (V15 when needed). They describe the graph without inserting quantize/dequantize operators.
- **Exported files.** The `.onnx` protobuf is limited to 16 MiB. Studio exports a standalone `.onnx` if its weights fit, or a graph with a generated `.bin` beside it. Sparse indices and numeric or complex buffers can go in the sidecar; strings stay inline. A saved `.synmodel` is self-contained.
- **Sidecar lifetime.** **Keep both files together** when copying a model. Replacing the graph leaves the previous data file intact so a reader that already opened the old graph can finish. Delete an obsolete file only after no remaining graph or reader uses it.

### When standard export is not enough

ONNX export defaults to **standard ONNX with preserved phases**. It includes portable graph-defined training and the current initializer values. If the export needs the Synaptik domain or would drop training/evaluation phases, it refuses before writing the destination. Inference-only export explicitly reports omitted phases. See the [Java and Studio export options](onnx.md#save-state-or-export-onnx).

The opt-in Synaptik-domain profile can preserve some values that lack a standard representation:

- **Renamed sparse or map ports.** `ValueIdentity@1` can preserve the port. Standard ONNX `Identity` has no such type binding. A sparse initializer published directly under its own name needs no alias.
- **Optionals with other member types.** `Optional`, `OptionalHasElement` and `OptionalGetElement` need the opt-in profile when their members fall outside ONNX's tensor and sequence-of-tensors constraints (for example, a map). They preserve the actual optional value, not a sentinel tensor.
- **Sequences with other member types.** Construction, edits, selection and length use the Synaptik domain when the standard does not admit the member type. The strict profile never writes these nodes under standard names.
- **Map and sequence adjoints.** They may also require the opt-in profile; see [Gradient](onnx-advanced.md#gradient). Results that require a private RNG fork or an unrepresentable type or shape can still be refused.

## Actual backend support

Import tells you the adapter can represent a graph; export tells you it can write a given dialect and scope. Neither guarantees execution on a particular compiler and device for the graph's shapes and dtypes. Start with the [conformance reports](#read-the-reports) and identify the stage of a failure before treating it as an import problem.

### Read the reports

Look under `extensions/onnx/build/reports/`. A passing fixture covers only the observed configuration, not every legal type, shape or attribute of the schema. A failed or untested configuration is not the same as a failed import.

- **Find the stage.** `onnx-conformance-<provider>.tsv` records fixture loading, import, native save/reload and inference, export, independent `onnx.checker` and reference execution, reimport and repeated native inference.
- **Find the backend and schema version.** `onnx-parity.json` and `onnx-parity.tsv` map evidence to schema versions on XLA CPU and IREE CPU, including rows with no test. `onnx-schema-catalog.json` describes schema history and IR metadata.
- **Check the dtypes and ports.** `onnx-types.tsv` audits each backend, schema version, formal input or output port, and dtype, with the validated fixture names. `missing-test` is not an implementation failure. Passing rows do not establish support for all combinations of port types.
- **Check the full combination.** In JSON, `wire_configuration` records the combined opset, ordered port types and attributes for each passing node. `null` means an omitted slot; `?` means the port was present but its type was not found. Large attributes are identified by digest.
- **Distinguish presence from retention.** An `ir_field_matrix` row marked `observed` demonstrates wire presence in the source model or dataset, not retention across export. The catalog also inventories the native export surface from `api/public-api.txt`: `unclassified` differs from a known missing writer or an unsupported standard representation.
- **Check fixture identity.** Correlated passing evidence requires matching corpus manifest and file digests. Local or legacy TSV results without that identity remain visible but do not count as verified schema support. A standalone ONNX Light file that exactly matches its materialized `real/` model is an alias, not an extra run.
- **Check the evidence origin.** Native-first witnesses name the independently checked configuration and record graph and oracle digests, separately from import-origin results. Early IR evidence records original and exported graph digests in `early_ir_evidence`, separately from pinned-corpus fixtures and native-first exports.

**Backend limits.** Structured host operations run in Synaptik, while dense partitions compile on the selected backend. Shape specialization uses concrete device-buffer descriptors and reuses variants. Low-precision ONNX types can use integer carriers and conversions on XLA CPU and IREE CPU without a physical FLOAT8 buffer ABI. Do not infer the same support for GPU, Metal or F64; consult [XLA](../backends/xla.md) and [IREE](../backends/iree.md).

**CI scope.** Pull requests and pushes to `rewrite/synaptik2` run focused Linux checks on both CPU backends. Independent authoring, graph, tensor, specialized-operator and type jobs keep failures in one group from hiding other results. Scheduled and manual runs additionally measure the full corpus and report SqueezeNet and the two Inception variants separately.

### Generate compatibility evidence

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

The corpus command prepares a new directory without overwriting an existing corpus. Its `manifest.json` records ONNX source identity, licensing and file digests.

- **Local fixtures.** Pass `-PonnxCorpus=/path/to/data` for separate fixtures laid out as `<fixture>/model.onnx` and `<fixture>/test_data_set_0/{input,output}_N.pb`. Use `-PonnxReportDir=/path/to/reports` to keep these results separate from the full corpus.
- **Focused runs.** Use `-PonnxFixture='^node/test_(abs|add)$'` for a small check and `-PonnxRequirePass` to fail the task on any nonpassing fixture. To run one engine, use its task or `:extensions:onnx:onnxConformance -PonnxRuntime=xla` (replace `xla` with `iree` for IREE).
- **Descriptor-derived models.** `-PonnxFixture='^synaptik/test_symbolic_'` selects regression models with multiple valid input shapes. Prepare a fresh corpus directory to include these locally generated fixtures; the manifest distinguishes them from the pinned upstream corpus.
- **Dtype probes.** Run `"$onnx_python" -B extensions/onnx/tools/type_probes.py --output "$onnx_build/onnx-type-probes"` to generate a separate, manifest-backed corpus of representative probes. Use that corpus and a separate report directory with the same Gradle tasks.
- **Pinned inverse DFT fixtures.** Both retain their upstream inputs. Corpus preparation evaluates expected outputs in `FLOAT64` before rounding to the declared `FLOAT32` result to avoid host-dependent cancellation error in the original fixture generator. The manifest records the replacement and original output digest; tolerances are unchanged.

**Native-first exports.** For graphs built without an original ONNX model, run the targeted Java integration tests with `-PonnxNativeOracle`. The pinned checker and numerical oracle check independently declared names, order, dtypes, shapes and sample results, not a second copy of the emitted graph. For example:

```sh
./gradlew :extensions:onnx:test --tests '*OnnxNativeMlPipelineTest' \
  -PonnxNativeOracle -PonnxPython="$onnx_python"
```

Pass the JUnit results to `onnxParityReport` with `-PonnxNativeEvidence=extensions/onnx/build/test-results/test` before replacing them. On a clean checkout, pass `-PonnxSynaptikRevision=<full-commit>` to both runs to identify the source revision; omit it for working-tree experiments.

**Authored IR 1/2 imports.** Run `:extensions:onnx:test --tests '*OnnxEarlyIrTest'` with `-PonnxNativeOracle`, then pass the JUnit directory to `onnxParityReport` as `-PonnxIrEvidence=extensions/onnx/build/test-results/test`. The oracle checks IR 1's omitted attribute type before normalizing an in-memory copy for the modern checker. Neither the original file nor native import uses that copy.

**Targeted report overlays.** When running `catalog.py report` directly, pass full reports as `--result BACKEND=TSV`. Repeat `--overlay BACKEND=TSV` for targeted reruns in chronological order. An overlay can replace only an existing row for the same backend, model digest and pinned corpus digest. JSON retains the replaced report paths; it does not imply that every row was measured at the same source revision.

## Related topics

- [ONNX import and export](onnx.md)
- [Advanced ONNX graphs](onnx-advanced.md)
- [Compiler and device selection](studio-training.md#compiler-device-and-autotuning)
