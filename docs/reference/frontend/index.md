<!-- docusaurus
title: Frontend reference
sidebar_position: 1
-->

# Frontend reference

The frontend constructs immutable symbolic tensor programs. It does not own element storage, choose a physical layout, or run a native computation merely because Java calls `sum()` or `backward()`. Begin with [lazy tensors, dtype, shape and precision](concepts.md), then choose an operation family. [First computation](../../start/first-computation.md) shows the separate execution/readback boundary.

## Catalogue by purpose

| Family | What it explains |
| --- | --- |
| [Concepts](concepts.md) | lazy/evaluated values, dtype categories, exact scalar parameters, promotion, casting, dimensions, axes, broadcasting and autocast |
| [Creation](creation.md) | input leaves, exact scalar/full fills, iota, seeded symbolic initialization, zerosLike and onesLike |
| [Elementwise](elementwise.md) | arithmetic, scalar overloads, activations, elementary functions, Boolean logic, comparisons and selection |
| [Reductions](reductions.md) | every axis/keep-dim overload, masks, statistics/correction, norms, cumulative scans and ordering/index results |
| [Transforms](transforms.md) | reshape/expand, permutation, slices, functional region updates, padding, tiling and tensor composition |
| [Indexing](indexing.md) | select/gather/embedding/one-hot and every scatter collision policy |
| [Linear and spatial](linear-spatial.md) | vector/matrix/batch products, affine maps, 1D/2D/3D convolution/pooling, unfold and overlap-add |
| [Neural primitives](neural.md) | normalization, regression/categorical losses, ignore indices and masked scaled dot-product attention |
| [RNG and control](random-control.md) | explicit RNG state, dropout, closed If/While/Scan and length-aware RNN/GRU/LSTM |
| [Supporting API](support-api.md) | all public root value/result/body types and dtype, shape, precision, initialization and metric members |

Every operation section has a stable explicit anchor, all fluent/static overload signatures, parameter meanings, source and Javadoc links. Equations define real-valued mathematics separately from floating implementation and backend qualifications. Unless stated otherwise, `Tensor` instance methods use the receiver as the first operand; the corresponding `ops` method takes it explicitly. The catalogue intentionally includes low-level public producer forms as well as the fluent API.

```mermaid
flowchart TD
  Q["What does the reader need?"] --> C["Understand dtype / shape / lazy value"]
  C --> K["Concepts"]
  Q --> N["Find a method by name"]
  N --> I["Alphabetical operation index below"]
  Q --> V["Understand constructor / record / helper"]
  V --> S["Supporting API catalogue"]
  I --> F["Family mathematics + all overloads"]
  F --> J["Generated Javadocs + source implementation"]
```

## Operation names A–Z

| API name | Description |
| --- | --- |
| [`abs`](elementwise.md#abs) | Describes floating absolute value; autograd chooses derivative zero at zero. |
| [`add`](elementwise.md#add) | Describes elementwise addition with same-category numeric promotion and right-aligned broadcasting for tensor operands. |
| [`addSlice`](transforms.md#addSlice) | Adds an update into a region of a new expression, accumulating rather than replacing existing values. |
| [`all`](reductions.md#all) | Reduces BOOL conjunction with empty-domain identity true; the operation is nondifferentiable. |
| [`any`](reductions.md#any) | Reduces BOOL disjunction with empty-domain identity false; the operation is nondifferentiable. |
| [`argMax`](reductions.md#argMax) | Returns INT64 maximum indices along one numeric axis; tie policy defaults to FIRST_INDEX and indices are nondifferentiable. |
| [`argMin`](reductions.md#argMin) | Returns INT64 minimum indices along one numeric axis; tie policy defaults to FIRST_INDEX and indices are nondifferentiable. |
| [`argsort`](reductions.md#argsort) | Returns INT64 ordering indices along one axis, ascending by default; descriptor inference also accepts BOOL and indices are nondifferentiable. |
| [`averagePool1d`](linear-spatial.md#averagePool1d) | Averages floating values in 1D channel-first spatial windows using the fixed kernel element count, including padded positions. |
| [`averagePool2d`](linear-spatial.md#averagePool2d) | Averages floating values in 2D channel-first spatial windows using the fixed kernel element count, including padded positions. |
| [`averagePool3d`](linear-spatial.md#averagePool3d) | Averages floating values in 3D channel-first spatial windows using the fixed kernel element count, including padded positions. |
| [`backward`](creation.md#backward) | Constructs symbolic reverse-mode gradients of this floating scalar; it does not execute a numerical backward pass. |
| [`batchNormInference`](neural.md#batchNormInference) | Normalizes using explicit per-channel running statistics, scale and bias, without mutating state. |
| [`batchNormTraining`](neural.md#batchNormTraining) | Normalizes using current batch statistics and returns symbolic updated running mean/variance alongside output. |
| [`cast`](elementwise.md#cast) | Inserts an explicit same-shape dtype conversion, including same-dtype requests; only floating-to-floating crossings propagate gradients. |
| [`categoricalCrossEntropyWithLogits`](neural.md#categoricalCrossEntropyWithLogits) | Computes stable categorical cross entropy along classAxis; floating targets are dense weights and integral targets are class IDs. |
| [`ceil`](elementwise.md#ceil) | Rounds floating values toward positive infinity; autograd chooses an identically zero derivative. |
| [`clamp`](elementwise.md#clamp) | Clips floating values between two bounds; endpoint derivatives follow successive half-tie extrema rules. |
| [`clampMax`](elementwise.md#clampMax) | Clips numeric values above a matching bound; floating boundary derivative is one half. The double form requires FLOAT64. |
| [`clampMin`](elementwise.md#clampMin) | Clips numeric values below a matching bound; floating boundary derivative is one half. The double form requires FLOAT64. |
| [`concat`](transforms.md#concat) | Joins nonempty same-dtype inputs along an existing axis, requiring all other dimensions to match. |
| [`contiguous`](transforms.md#contiguous) | Creates a logical contiguous marker without allocation or a physical runtime-layout guarantee. |
| [`conv1d`](linear-spatial.md#conv1d) | Describes 1D channel-first grouped floating cross-correlation with optional per-output-channel bias. |
| [`conv2d`](linear-spatial.md#conv2d) | Describes 2D channel-first grouped floating cross-correlation with optional per-output-channel bias. |
| [`conv3d`](linear-spatial.md#conv3d) | Describes 3D channel-first grouped floating cross-correlation with optional per-output-channel bias. |
| [`cos`](elementwise.md#cos) | Describes floating cosine in radians with local derivative negative sine. |
| [`cropToShape`](transforms.md#cropToShape) | Extracts an exact shape starting at the per-axis offsets in prefixShape. |
| [`cumProd`](reductions.md#cumProd) | Describes a same-shape cumulative numeric product; default order is inclusive and forward. |
| [`cumSum`](reductions.md#cumSum) | Describes a same-shape cumulative numeric sum; default order is inclusive and forward. |
| [`descriptor`](creation.md#descriptor) | Inspects logical dtype and shape without evaluation or download. |
| [`div`](elementwise.md#div) | Describes floating elementwise division with promoted, broadcast tensor operands; runtime zero denominators are not checked during construction. |
| [`dropout`](random-control.md#dropout) | Applies inverted floating dropout using explicit graph RNG state and returns both output and continuation state. |
| [`dropoutProducer`](random-control.md#dropoutProducer) | Constructs dropout with canonical output, saved BOOL mask and next-state ports. |
| [`embedding`](indexing.md#embedding) | Gathers rows from this rank-two floating table using integral IDs; output shape is indices.shape followed by embedding width. |
| [`equalTo`](elementwise.md#equalTo) | Describes numeric equality comparison after same-category promotion and broadcasting, returning nondifferentiable BOOL. |
| [`erf`](elementwise.md#erf) | Describes floating error function with derivative 2*exp(-x*x)/sqrt(pi). |
| [`exp`](elementwise.md#exp) | Describes floating natural exponential with derivative exp(x). |
| [`expand`](transforms.md#expand) | Broadcasts singleton or leading axes directionally to an exact shape; reverse mode sums duplicated contributions. |
| [`expandDims`](transforms.md#expandDims) | Inserts one statically singleton axis while preserving dtype and logical values. |
| [`expm1`](elementwise.md#expm1) | Describes floating exp(x)-1 with derivative exp(x). |
| [`flip`](transforms.md#flip) | Reverses selected statically sized axes through canonical strided slices. |
| [`floor`](elementwise.md#floor) | Rounds floating values toward negative infinity; autograd chooses an identically zero derivative. |
| [`fold2d`](linear-spatial.md#fold2d) | Sums overlapping 2D window columns into an exact output shape; this is an adjoint, not an overlap-normalized inverse. |
| [`fold3d`](linear-spatial.md#fold3d) | Sums overlapping 3D window columns into an exact output shape; this is an adjoint, not an overlap-normalized inverse. |
| [`foldAxis`](linear-spatial.md#foldAxis) | Sums windows back into one axis of an explicit output extent, accumulating overlaps. |
| [`full`](creation.md#full) | Describes an exact constant fill whose scalar determines the element dtype. |
| [`gather`](indexing.md#gather) | Replaces one data axis by the complete integral-index tensor shape; repeated indices accumulate data gradients. |
| [`gatherElements`](indexing.md#gatherElements) | Gathers elements along one axis; integral indices have the data rank and no larger nonselected extents. |
| [`gatherNd`](indexing.md#gatherNd) | Gathers integral coordinate tuples with statically known last-axis tuple depth; batchDimensions defaults to zero. |
| [`gelu`](elementwise.md#gelu) | Describes Gaussian error linear activation x*(1+erf(x/sqrt(2)))/2, not its tanh approximation. |
| [`geluTanhApproximation`](elementwise.md#geluTanhApproximation) | Describes GELU using the tanh approximation with cubic coefficient 0.044715; autograd differentiates this approximation. |
| [`greaterOrEqual`](elementwise.md#greaterOrEqual) | Describes numeric greater-than-or-equal comparison after same-category promotion and broadcasting, returning nondifferentiable BOOL. |
| [`greaterThan`](elementwise.md#greaterThan) | Describes numeric greater-than comparison after same-category promotion and broadcasting, returning nondifferentiable BOOL. |
| [`gru`](random-control.md#gru) | Constructs the fixed reset/update/candidate GRU producer with explicit lengths and initial hidden state. |
| [`IfOps.apply`](random-control.md#IfOps-apply) | Binds actual operands to a closed structured branch, loop or scan body; the owning class selects its semantics. |
| [`initialized`](creation.md#initialized) | Invokes a seeded symbolic initializer and requires the requested dtype and shape; no storage is allocated. |
| [`initialState`](random-control.md#initialState) | Constructs the raw INT64 [2] key/counter graph value without sampling. |
| [`input`](creation.md#input) | Declares an unbound symbolic leaf, identified by object identity rather than by its descriptor. |
| [`iota`](creation.md#iota) | Describes zero-based INT32 or INT64 coordinates along one axis, repeated on the other axes. |
| [`isFinite`](elementwise.md#isFinite) | Tests floating elements for neither NaN nor infinity, returning same-shape BOOL with no gradient through the predicate. |
| [`isInf`](elementwise.md#isInf) | Tests floating elements for either signed infinity, returning same-shape BOOL with no gradient through the predicate. |
| [`isNaN`](elementwise.md#isNaN) | Tests floating elements for NaN, returning same-shape BOOL with no gradient through the predicate. |
| [`l1Norm`](reductions.md#l1Norm) | Sums floating absolute values over selected axes; the chosen derivative at zero is zero. |
| [`l2Norm`](reductions.md#l2Norm) | Describes floating sqrt(sum(x*x)) over selected axes; zero norm is a singular point mathematically. |
| [`layerNorm`](neural.md#layerNorm) | Normalizes exact trailing normalizedShape by population mean/variance with optional scale and bias. |
| [`lessOrEqual`](elementwise.md#lessOrEqual) | Describes numeric less-than-or-equal comparison after same-category promotion and broadcasting, returning nondifferentiable BOOL. |
| [`lessThan`](elementwise.md#lessThan) | Describes numeric less-than comparison after same-category promotion and broadcasting, returning nondifferentiable BOOL. |
| [`linear`](linear-spatial.md#linear) | Applies input.matmul(weight.transpose()) with optional exact rank-one [outFeatures] bias; weight is [outFeatures,inFeatures], and operands share a floating or signed integral category. |
| [`log`](elementwise.md#log) | Describes floating natural logarithm with derivative 1/x; runtime domain validity is not checked. |
| [`log1p`](elementwise.md#log1p) | Describes floating log(1+x) with derivative 1/(1+x). |
| [`logicalAnd`](elementwise.md#logicalAnd) | Describes broadcast BOOL conjunction, which is nondifferentiable. |
| [`logicalNot`](elementwise.md#logicalNot) | Describes same-shape BOOL negation, which is nondifferentiable. |
| [`logicalOr`](elementwise.md#logicalOr) | Describes broadcast BOOL disjunction, which is nondifferentiable. |
| [`logSoftmax`](neural.md#logSoftmax) | Describes stable floating log probabilities directly, rather than logging an already rounded softmax. |
| [`logSumExp`](reductions.md#logSumExp) | Describes stable floating log(sum(exp(x))) over explicit axes using a maximum shift. |
| [`lstm`](random-control.md#lstm) | Constructs the fixed input/forget/candidate/output LSTM producer with explicit initial hidden/cell states. |
| [`matmul`](linear-spatial.md#matmul) | Contracts vector/matrix inner dimensions and broadcasts leading batch axes; scalar operands are rejected. |
| [`max`](reductions.md#max) | Reduces numeric maxima over selected axes; floating reverse mode distributes cotangents across tied extrema. |
| [`maximum`](elementwise.md#maximum) | Selects elementwise numeric maxima; floating gradients split equally at equal operands. |
| [`maxPool1d`](linear-spatial.md#maxPool1d) | Selects floating maxima in 1D channel-first spatial windows, preserving batch/channel axes. |
| [`maxPool2d`](linear-spatial.md#maxPool2d) | Selects floating maxima in 2D channel-first spatial windows, preserving batch/channel axes. |
| [`maxPool3d`](linear-spatial.md#maxPool3d) | Selects floating maxima in 3D channel-first spatial windows, preserving batch/channel axes. |
| [`mean`](reductions.md#mean) | Averages floating values over selected axes; reverse mode divides the broadcast cotangent by the reduced count. |
| [`meanSquaredError`](neural.md#meanSquaredError) | Computes squared prediction error under an explicit NONE, SUM or MEAN loss reduction. |
| [`min`](reductions.md#min) | Reduces numeric minima over selected axes; floating reverse mode distributes cotangents across tied extrema. |
| [`minimum`](elementwise.md#minimum) | Selects elementwise numeric minima; floating gradients split equally at equal operands. |
| [`mul`](elementwise.md#mul) | Describes elementwise multiplication with same-category numeric promotion and broadcasting for tensor operands. |
| [`neg`](elementwise.md#neg) | Describes floating negation or modular signed-integer negation, preserving dtype and shape; BOOL is rejected. |
| [`normal`](random-control.md#normal) | Describes standard-normal floating samples and an explicit continuation state. |
| [`notEqualTo`](elementwise.md#notEqualTo) | Describes numeric inequality comparison after same-category promotion and broadcasting, returning nondifferentiable BOOL. |
| [`oneHot`](indexing.md#oneHot) | Appends a positive-depth BOOL indicator axis to integral indices; the result is nondifferentiable. |
| [`onesLike`](creation.md#onesLike) | Creates a typed one constant matching only the reference descriptor; no value dependency remains. |
| [`pad`](transforms.md#pad) | Pads each axis by nonnegative before/after counts using an exactly dtype-matching scalar constant. |
| [`permute`](transforms.md#permute) | Reorders every logical axis using a complete duplicate-free permutation; reverse mode applies its inverse. |
| [`pow`](elementwise.md#pow) | Describes floating exponentiation; runtime real-domain validity is not checked and exponent derivatives use log(base). |
| [`prod`](reductions.md#prod) | Multiplies numeric values over selected axes, preserving dtype; the empty-domain identity is typed one. |
| [`provenance`](creation.md#provenance) | Inspects the canonical producer and output position; unbound inputs have no producer. |
| [`reciprocal`](elementwise.md#reciprocal) | Describes floating 1/x with derivative -1/(x*x); runtime zero values are not checked. |
| [`relu`](elementwise.md#relu) | Describes floating max(x,0), with derivative one only for strictly positive x and zero at zero. |
| [`reshape`](transforms.md#reshape) | Changes logical shape without changing logical element order; known element counts must agree and no physical layout is prescribed. |
| [`rmsNorm`](neural.md#rmsNorm) | Normalizes exact trailing normalizedShape by root mean square plus epsilon, without mean subtraction and with optional scale. |
| [`rnn`](random-control.md#rnn) | Constructs the fixed tanh recurrent producer with explicit lengths, initial hidden state and weights. |
| [`rsqrt`](elementwise.md#rsqrt) | Describes floating reciprocal square root with derivative -1/(2*x*sqrt(x)). |
| [`scalar`](creation.md#scalar) | Describes one exact rank-zero constant with one logical element. |
| [`scaledDotProductAttention`](neural.md#scaledDotProductAttention) | Describes softmax(scale*query*key^T)*value with optional BOOL keep-mask and causal restriction; default scale is inverse square root of query depth. |
| [`scaledDotProductAttentionWithWeights`](neural.md#scaledDotProductAttentionWithWeights) | Returns attention output and canonical normalized probability weights from one producer. |
| [`ScanOps.apply`](random-control.md#ScanOps-apply) | Binds actual operands to a closed structured branch, loop or scan body; the owning class selects its semantics. |
| [`scatterAdd`](indexing.md#scatterAdd) | Adds gather-shaped updates at integral-indexed destinations, accumulating repeats without mutating the base. |
| [`scatterElements`](indexing.md#scatterElements) | Updates integral-indexed elements along one axis; index/update shapes match and reduction defaults to NONE. |
| [`scatterNd`](indexing.md#scatterNd) | Updates coordinate-tuple destinations in a new tensor; updates have the corresponding gatherNd shape and base dtype. |
| [`select`](indexing.md#select) | Selects a coordinate and removes its axis; a negative index requires a static extent for normalization. |
| [`sigmoid`](elementwise.md#sigmoid) | Describes floating logistic activation 1/(1+exp(-x)), with derivative y*(1-y). |
| [`sign`](elementwise.md#sign) | Describes floating sign values; autograd chooses an identically zero derivative. |
| [`silu`](elementwise.md#silu) | Describes floating x*sigmoid(x), with derivative sigmoid(x)*(1+x*(1-sigmoid(x))). |
| [`sin`](elementwise.md#sin) | Describes floating sine in radians with local derivative cosine. |
| [`slice`](transforms.md#slice) | Selects end-exclusive strided slices; selected axes require static extents for end normalization. |
| [`sliceAxis`](transforms.md#sliceAxis) | Selects one end-exclusive strided axis slice; the default step is one. |
| [`sliceByLength`](transforms.md#sliceByLength) | Selects explicit-length strided slices, retaining deferred upper-bound checks for symbolic extents. |
| [`sliceUpdate`](transforms.md#sliceUpdate) | Replaces a region in a new expression with matching-dtype, matching-rank updates; no tensor is mutated. |
| [`softmax`](neural.md#softmax) | Normalizes floating values along one axis using a maximum shift, preserving shape. |
| [`sort`](reductions.md#sort) | Orders values along one axis, ascending by default; descriptor inference also accepts BOOL, and floating value gradients follow the selected permutation. |
| [`sqrt`](elementwise.md#sqrt) | Describes floating principal square root with derivative 1/(2*sqrt(x)), singular at zero. |
| [`squeeze`](transforms.md#squeeze) | Removes one statically known singleton axis while preserving dtype and logical values. |
| [`stack`](transforms.md#stack) | Inserts an axis enumerating nonempty same-dtype, identical-shape inputs. |
| [`standardDeviation`](reductions.md#standardDeviation) | Describes square root of floating variance, with correction defaulting to zero; zero variance is a singular point mathematically. |
| [`sub`](elementwise.md#sub) | Describes ordered elementwise subtraction with same-category numeric promotion and broadcasting for tensor operands. |
| [`sum`](reductions.md#sum) | Sums numeric values over selected axes, preserving dtype; the empty-domain identity is typed zero. |
| [`sumToShape`](reductions.md#sumToShape) | Sums leading and aligned broadcast axes to an exact target shape, preserving the numeric dtype. |
| [`tanh`](elementwise.md#tanh) | Describes floating hyperbolic tangent with derivative 1-y*y. |
| [`tile`](transforms.md#tile) | Repeats logical values by one positive repeat count per axis; reverse mode sums repeated contributions. |
| [`topK`](reductions.md#topK) | Selects values and INT64 source indices; defaults to the largest values in sorted order. |
| [`transpose`](transforms.md#transpose) | Swaps the two axes of a rank-two tensor; use permute for other ranks. |
| [`unfold`](linear-spatial.md#unfold) | Extracts fixed-size windows along a static axis, replacing it by window count and appending the window-size axis. |
| [`unfold2d`](linear-spatial.md#unfold2d) | Extracts 2D spatial windows as [batch,channel-times-kernel,window-count] columns; default padding is typed zero. |
| [`unfold3d`](linear-spatial.md#unfold3d) | Extracts 3D spatial windows as [batch,channel-times-kernel,window-count] columns; default padding is typed zero. |
| [`uniform`](random-control.md#uniform) | Describes unit-uniform floating samples and an explicit continuation state. |
| [`unstack`](transforms.md#unstack) | Returns ordered selections along a statically known axis, removing it from each output. |
| [`variance`](reductions.md#variance) | Describes floating sum((x-mean(x))^2)/(N-correction), with correction defaulting to zero. |
| [`where`](elementwise.md#where) | Selects floating branch values under a broadcast BOOL condition; gradients route to the selected branch, never to the condition. |
| [`WhileOps.apply`](random-control.md#WhileOps-apply) | Binds actual operands to a closed structured branch, loop or scan body; the owning class selects its semantics. |
| [`zerosLike`](creation.md#zerosLike) | Creates a typed zero constant matching only the reference descriptor; no value dependency remains. |

## Supporting type names A–Z

[BatchNormTrainingResult](support-api.md#batchnormtrainingresult) · [DropoutResult](support-api.md#dropoutresult) · [FunctionBody](support-api.md#functionbody) · [Gradients](support-api.md#gradients) · [GraphRngState](support-api.md#graphrngstate) · [If](support-api.md#if) · [LstmRecurrentScanResult](support-api.md#lstmrecurrentscanresult) · [RandomResult](support-api.md#randomresult) · [RecurrentScan](support-api.md#recurrentscan) · [RecurrentScanResult](support-api.md#recurrentscanresult) · [ScaledDotProductAttentionResult](support-api.md#scaleddotproductattentionresult) · [Scan](support-api.md#scan) · [ScanBody](support-api.md#scanbody) · [ScanResult](support-api.md#scanresult) · [StructuredScopes](support-api.md#structuredscopes) · [TensorDescriptor](support-api.md#tensordescriptor) · [TensorExpressions](support-api.md#tensorexpressions) · [TensorProducer](support-api.md#tensorproducer) · [TensorProvenance](support-api.md#tensorprovenance) · [TopKResult](support-api.md#topkresult) · [While](support-api.md#while) · [BFloat16Bits](support-api.md#bfloat16bits) · [CastValueConversions](support-api.md#castvalueconversions) · [DataType](support-api.md#datatype) · [DataTypePromotion](support-api.md#datatypepromotion) · [DataTypeRules](support-api.md#datatyperules) · [Float16Bits](support-api.md#float16bits) · [Float8E4M3Bits](support-api.md#float8e4m3bits) · [Float8E5M2Bits](support-api.md#float8e5m2bits) · [ScalarValue](support-api.md#scalarvalue) · [TensorInitializer](support-api.md#tensorinitializer) · [MetricValue](support-api.md#metricvalue) · [Autocast](support-api.md#autocast) · [AutocastRules](support-api.md#autocastrules) · [Dimension](support-api.md#dimension) · [DimensionExpression](support-api.md#dimensionexpression) · [DimensionExpressions](support-api.md#dimensionexpressions) · [DynamicDimension](support-api.md#dynamicdimension) · [ExpressionDimension](support-api.md#expressiondimension) · [Shape](support-api.md#shape) · [ShapeBroadcast](support-api.md#shapebroadcast) · [ShapeReduction](support-api.md#shapereduction) · [ShapeTransforms](support-api.md#shapetransforms) · [StaticDimension](support-api.md#staticdimension)


## Shared examples and real execution

The canonical fragments are in [FrontendExamples.java](../../../examples/src/documentation/java/io/github/pho001/synaptik/examples/docs/FrontendExamples.java). Each snippet initializes its local operands and states dtype/shape/mathematical values before and after. Unless explicitly evaluating through Execution, comments describe **symbolic mathematical values**, not an implicit readback. The shared `verify()` method opens a real CPU XLA runtime and compares numerical outputs and independently derived gradients, including broadcast-bias summation and repeated embedding IDs. Documentation builds integrate that method into the shared smoke run; a snippet existing on this page is not a claim that it has already executed in the reader's environment.

## Related topics

- [NN layers and models](../nn/index.md)
- [Public Java API](../api/index.md)
- [Graph and autograd architecture](../../architecture/index.md)
- [Backend capabilities and limitations](../../backends/index.md)
- [Glossary](../../appendix/glossary.md) and [mathematical notation](../../appendix/notation.md)
