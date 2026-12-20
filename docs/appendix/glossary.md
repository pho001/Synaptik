<!-- docusaurus
title: Glossary
sidebar_position: 1
-->

# Glossary

Look up a term by letter, browse the thematic index, or search this page for an English or Czech name. The names are reading aids, not alternative Java identifiers. Follow [notation](notation.md) for equations and [the API reference](../reference/api/index.md) for actual signatures.

**By letter:** [A](#a) · [B](#b) · [C](#c) · [D](#d) · [E](#e) · [F](#f) · [G](#g) · [H](#h) · [I](#i) · [J](#j) · [K](#k) · [L](#l) · [M](#m) · [N](#n) · [O](#o) · [P](#p) · [Q](#q) · [R](#r) · [S](#s) · [T](#t) · [V](#v) · [W](#w) · [X](#x)

## Thematic index

- **Tensor language:** [tensor](#tensor), [scalar](#scalar), [vector](#vector), [shape](#shape), [rank](#rank), [axis](#axis), [dtype](#dtype), [descriptor](#descriptor), [layout](#layout), [broadcasting](#broadcasting), [promotion](#promotion), [reduction](#reduction), [gather](#gather), [matmul](#matmul), [transpose](#transpose), [stride](#stride), [padding](#padding).
- **Numerics:** [precision](#precision), [numerics](#numerics), [FLOAT16](#float16), [BF16](#bf16), [FLOAT8](#float8), [mixed precision](#mixed-precision), [autocast](#autocast), [loss scaling](#loss-scaling), [overflow](#overflow), [RNG](#rng), [seed](#seed).
- **Differentiation and graphs:** [AD](#ad), [autograd](#autograd), [gradient](#gradient), [cotangent](#cotangent), [VJP](#vjp), [Jacobian](#jacobian), [DAG](#dag), [graph](#graph), [capture](#capture), [IR](#ir), [specialization](#specialization), [lowering](#lowering), [publication](#publication), [stop-gradient](#stop-gradient), [scan](#scan).
- **Networks:** [model](#model), [layer](#layer), [parameter](#parameter), [initialization](#initialization), [fan-in](#fan-in), [fan-out](#fan-out), [activation](#activation), [ReLU](#relu), [GELU](#gelu), [sigmoid](#sigmoid), [softmax](#softmax), [logits](#logits), [convolution](#convolution), [pooling](#pooling), [embedding](#embedding), [normalization](#normalization), [dropout](#dropout), [attention](#attention), [mask](#mask), [residual](#residual), [transformer](#transformer), [decoder](#decoder).
- **Training:** [training](#training), [inference](#inference), [loss](#loss), [optimizer](#optimizer), [SGD](#sgd), [Adam](#adam), [momentum](#momentum), [weight decay](#weight-decay), [learning rate](#learning-rate), [warmup](#warmup), [accumulation](#accumulation), [microbatch](#microbatch), [batch](#batch), [epoch](#epoch), [step](#step), [metric](#metric), [validation](#validation), [hyperparameter](#hyperparameter).
- **Data and persistence:** [dataset](#dataset), [pipeline](#pipeline), [sampler](#sampler), [vocabulary](#vocabulary), [data leakage](#data-leakage), [schema](#schema), [state](#state), [artifact](#artifact), [checkpoint](#checkpoint), [resume](#resume), [phase](#phase), [checksum](#checksum), [fingerprint](#fingerprint), [metadata](#metadata).
- **Execution/native compilation:** [backend](#backend), [compiler](#compiler), [runtime](#runtime), [device](#device), [host](#host), [buffer](#buffer), [lease](#lease), [donation](#donation), [fence](#fence), [readback](#readback), [ABI](#abi), [kernel](#kernel), [fusion](#fusion), [executable](#executable), [StableHLO](#stablehlo), [XLA](#xla), [IREE](#iree), [PJRT](#pjrt), [HAL](#hal), [VMFB](#vmfb), [FFM](#ffm), [native](#native), [target](#target), [profile](#profile), [autotuning](#autotuning), [preflight](#preflight), [safe boundary](#safe-boundary), [trace](#trace).
- **Applications/development:** [API](#api), [SPI](#spi), [extension](#extension), [module](#module), [operation](#operation), [ServiceLoader](#service-loader), [Javadoc](#javadoc), [ONNX](#onnx).

- **Additional shape/control vocabulary:** [boolean](#boolean), [concatenation](#concatenation), [conditional](#conditional), [dilation](#dilation), [execution](#execution), [GRU](#gru), [LSTM](#lstm), [MLIR](#mlir), [position encoding](#position-encoding), [quantization](#quantization), [reshape](#reshape), [scatter](#scatter), [schedule](#schedule), [symbolic dimension](#symbolic-dimension).

### How the vocabularies connect

```mermaid
flowchart TB
    Tensor[Tensor: symbolic expression] --> Capture[Capture: selected publications]
    Capture --> IR[IR: detached logical program]
    IR --> Artifact[Artifact: program + exact state]
    IR --> Compiler[Specialization / lowering / compiler]
    Compiler --> Runtime[Runtime: device and executable ownership]
    Runtime --> Buffer[Buffers and leases]
    Data[Dataset / sampler] --> Runner[Training runner]
    Runtime --> Runner
    Runner --> Checkpoint[Checkpoint: state + committed progress]
    Checkpoint --> Resume[Resume compatible source and program]
```

This map connects distinct contracts, not interchangeable names. For example, an artifact can be inspected without opening a runtime, while a full run checkpoint adds the sampler/progress information needed for Resume.

## A

### ABI — application binary interface {#abi}

An ABI specifies how compiled code and a caller exchange typed values and results. In Synaptik, `StableHloModule` describes the physical signature and checked publications; providers bridge it to their native calling conventions.

**Aliases:** binary calling contract; CZ *binární rozhraní aplikace*.

**Example:** ordered user inputs, state and a private error status must agree across compilation and execution. **Not the same as:** a Java method signature alone, or an assumption that every provider must consume StableHLO. **Related:** [API](#api), [publication](#publication), [runtime](#runtime).

### Accumulation {#accumulation}

Accumulation combines gradients from multiple microbatches before an optimizer update. Synaptik's captured accumulation capability maintains explicit pending-gradient state and uses **SUM** semantics.

**Aliases:** gradient accumulation; CZ *akumulace gradientů*.

**Example:** four microbatches may produce one update after a four-batch window; saving mid-window must preserve pending gradients for exact continuation. **Not the same as:** automatically averaging four losses or making the physical input batch four times larger. **Related:** [microbatch](#microbatch), [step](#step), [checkpoint](#checkpoint).

### Activation {#activation}

An activation is a nonlinear function that transforms a layer’s response, or the value produced by that function. In Synaptik, activations are symbolic tensor operations and/or NN layer compositions with captured derivatives.

**Aliases:** activation function/value; CZ *aktivační funkce, aktivace*.

**Example:** ReLU maps `[-2,3]` to `[0,3]`. **Not the same as:** starting a runtime or marking a Studio result active. **Related:** [ReLU](#relu), [GELU](#gelu), [layer](#layer).

### AD — automatic differentiation {#ad}

AD constructs derivatives by applying differentiation rules to a program, rather than estimating finite differences. Synaptik has one symbolic tensor differentiation path; capture/lowering do not introduce an unrelated backend autodiff.

**Aliases:** autodiff; CZ *automatická diferenciace*.

**Example:** the derivative of `sum(x*x)` with respect to `x` is symbolically `2*x`. **Not the same as:** numerical difference quotients or symbolic algebra that promises a simplified closed form. **Related:** [autograd](#autograd), [gradient](#gradient), [VJP](#vjp).

### Adam {#adam}

Adam updates parameters using running first/second gradient moments and step-dependent corrections. A captured Synaptik training program includes the chosen optimizer equations and auxiliary slots; loading an artifact does not choose a new optimizer.

**Aliases:** adaptive moment estimation; CZ *optimalizátor Adam*.

**Example:** first/second moments must accompany weights for exact continuation. **Not the same as:** momentum SGD, or a UI profile that changes compiler settings. **Related:** [optimizer](#optimizer), [state](#state), [resume](#resume).

### API — application programming interface {#api}

An API is the supported contract a consumer calls. In Synaptik, public tensor/model/artifact/execution/run types let a separate application work without importing `.internal`.

**Aliases:** public interface; CZ *aplikační programové rozhraní, veřejné API*.

**Example:** Studio calls `Artifacts.load` instead of decoding private format internals. **Not the same as:** every class visible in source or the provider-facing SPI. **Related:** [public boundary guide](../extensions/public-api.md), [SPI](#spi), [Javadoc](#javadoc).

### Artifact {#artifact}

An artifact is a stored/detached product. `ModelArtifact` pairs a Tensor-free logical `ModelProgram` with exact current raw state; training/evaluation graphs and descriptive NN metadata may be present.

**Aliases:** model artifact; CZ *modelový artefakt*.

**Example:** `.synmodel` can be loaded and inspected without a native runtime. **Not the same as:** a full run checkpoint, a native executable cache or serialized Java callbacks. **Related:** [checkpoint](#checkpoint), [state](#state), [IR](#ir).

### Attention {#attention}

Attention weights values according to query/key compatibility. Synaptik layers build symbolic projection, score, mask, softmax and value-combination operations with declared shape/options.

**Forms:** scaled dot-product attention, multi-head attention; CZ *mechanismus pozornosti*.

**Example:** a causal mask prevents a token attending to later positions. **Not the same as:** a guarantee of a particular fused native attention kernel. **Related:** [mask](#mask), [softmax](#softmax), [transformer](#transformer).

### Autocast {#autocast}

Autocast applies an explicit policy to selected operation computation dtypes while respecting the policy's exclusions/results. In Synaptik it is a frontend numerical choice reflected in the graph, not a compiler's permission to silently demote arbitrary F64 state.

**Aliases:** automatic precision casting; CZ *automatické přetypování přesnosti*.

**Example:** eligible matrix work can use lower precision while sensitive reductions remain wider under the chosen policy. **Not the same as:** dtype promotion or loss scaling. **Related:** [precision](#precision), [mixed precision](#mixed-precision), [promotion](#promotion).

### Autograd {#autograd}

Autograd is the user-facing machinery for requesting derivatives through tensor provenance. Synaptik constructs symbolic gradients which can be captured and compiled with forward values.

**Aliases:** automatic-gradient subsystem; CZ *automatický výpočet gradientů*.

**Example:** select a scalar loss and parameter targets, then publish their gradients in target order. **Not the same as:** an eager tape secretly executing every Tensor operation, or a second differentiation engine inside XLA/IREE. **Related:** [AD](#ad), [VJP](#vjp), [capture](#capture).

### Autotuning {#autotuning}

Autotuning measures candidate compiler settings for a workload. Synaptik's `RuntimeOptimization` uses private detached state and provider-declared profiles; Studio distinguishes Auto default-target comparison from On's additional-profile search.

**Aliases:** measured compiler-profile search; CZ *automatické ladění*.

**Example:** select the smallest measured median batch time among compatible candidates, then save the selection metadata. **Not the same as:** changing model hyperparameters, training user weights during a benchmark, or an unlimited arbitrary flag search. **Related:** [profile](#profile), [target](#target), [Studio](../extensions/studio.md#compiler-device-and-autotuning).

### Axis {#axis}

An axis identifies one position in an ordered shape. Synaptik operations interpret axis parameters according to their documented rank/range rules.

**Aliases:** dimension index; CZ *osa*.

**Example:** reducing axis 1 of `[2,3]` combines the three columns in each row; keeping dimensions yields `[2,1]`. **Not the same as:** the extent `3`, a named symbolic dimension, or a byte stride. **Related:** [shape](#shape), [rank](#rank), [reduction](#reduction).

## B

### Backend {#backend}

A backend connects logical execution to a concrete compiler and native runtime. Synaptik currently has XLA and IREE providers behind neutral runtime contracts. Studio's legacy CLI `--backend` names a **device type**, while `--runtime` selects the provider/compiler.

**Aliases:** compiler/runtime provider; CZ *backend, výpočetní zázemí*.

**Example:** IREE on CPU and XLA on CPU use the same device class but different providers. **Not the same as:** GPU hardware, or a UI extension registry. **Related:** [compiler](#compiler), [device](#device), [SPI](#spi).

### Batch {#batch}

A batch groups examples for one source delivery. Synaptik's `TrainingBatch` holds ordered typed host inputs and an example count; batch files fix signatures, while pipelines declare batching/tail rules.

**Aliases:** minibatch; CZ *dávka*.

**Example:** inputs `[32,16]` and targets `[32]` may represent 32 examples. **Not the same as:** an epoch or necessarily one optimizer update when accumulation is enabled. **Related:** [microbatch](#microbatch), [epoch](#epoch), [sampler](#sampler).

### BF16 — bfloat16 {#bf16}

BF16 is a 16-bit floating representation with different exponent/significand allocation from IEEE FLOAT16. Synaptik preserves its explicit dtype/bits and uses its conversion semantics.

**Aliases:** brain floating point; CZ *formát bfloat16*.

**Example:** two nearby F32 values may round to the same BF16 value. **Not the same as:** INT16 storage interpreted numerically, or FLOAT16 with a different name. **Related:** [dtype](#dtype), [FLOAT16](#float16), [precision](#precision).

### BFC allocator {#bfc}

BFC is a memory-pool allocation strategy. In Studio it is an XLA Metal-specific allocator choice with optional fraction/preallocation controls.

**Aliases:** best-fit with coalescing; CZ *alokátor s nejlepším umístěním a slučováním*.

**Example:** `--allocator bfc --memory-fraction 0.5` configures that provider's pool policy. **Not the same as:** a universal process RAM limit or an IREE compiler profile. **Related:** [buffer](#buffer), [backend](#backend), [lease](#lease).

### Boolean {#boolean}

A boolean records true/false rather than a numerical score. Synaptik has an explicit BOOL dtype, used by comparisons, masks and control predicates; logical host/state BOOL lanes occupy one byte.

**Aliases:** predicate, BOOL; CZ *pravdivostní hodnota, predikát*.

**Example:** comparing a vector with zero produces a predicate tensor, while a conditional requires its documented scalar predicate. **Not the same as:** INT8 arithmetic, a probability or every nonzero floating value being an implicit mask. **Related:** [dtype](#dtype), [mask](#mask), [conditional](#conditional).

### Broadcasting {#broadcasting}

Broadcasting aligns compatible shapes and logically repeats singleton/missing leading axes. Synaptik's symbolic shape checks determine when an operation can broadcast; no user-side materialized repeat is implied.

**Aliases:** singleton expansion; CZ *rozšíření rozměrů, broadcasting*.

**Example:** `[2,3] + [3]` adds one three-lane vector to each row. **Not the same as:** arbitrary reshaping, matching only element counts, or concatenation. **Related:** [shape](#shape), [axis](#axis), [promotion](#promotion).

### Buffer {#buffer}

A buffer generally stores bytes. Synaptik has two distinct uses: `DeviceBuffer` is an owned/leased native value, while `StateRole.BUFFER` is persistent logical state such as running normalization statistics.

**Aliases:** storage buffer, persistent buffer; CZ *paměťový buffer, netrénovatelný stav*.

**Example:** a running mean is a model buffer that may currently reside in a device allocation. **Not the same as:** a trainable parameter or a Java Tensor expression. **Related:** [state](#state), [device](#device), [lease](#lease).

## C

### Capture {#capture}

Capture freezes selected symbolic tensor publications into Tensor-free logical IR, with explicit input/state bindings. Synaptik's `CaptureRequest` selects forward/gradient results; it does not evaluate their numerical values.

**Aliases:** graph capture; CZ *zachycení grafu*.

**Example:** capture a scalar loss and derivatives for two parameters in declared order. **Not the same as:** native compilation, recording a screenshot or tracing elapsed runtime events. **Related:** [graph](#graph), [IR](#ir), [trace](#trace).

### Checkpoint {#checkpoint}

A checkpoint preserves state at a coherent point. Synaptik distinguishes raw state persistence, model artifacts, and `RunCheckpoint`, which also preserves run options, source cursors, progress, metrics/controllers and configuration.

**Search terms:** snapshot, state checkpoint, full run checkpoint; CZ *kontrolní bod, snímek*.

**Example:** a `.synmodel` with continuation resumes momentum and the next data batch, not just weights. **Not the same as:** a model-only export, a pending save request or an executable cache. **Related:** [artifact](#artifact), [resume](#resume), [safe boundary](#safe-boundary).

### Checksum {#checksum}

A checksum detects unexpected byte changes. Synaptik's persisted formats use SHA-256 integrity checks and validate complete payloads/EOF before publication.

**Aliases:** integrity digest; CZ *kontrolní součet*.

**Example:** a truncated or modified model is rejected by its loader. **Not the same as:** authentication, signing or protection against someone who replaces content and recomputes the digest. **Related:** [artifact](#artifact), [fingerprint](#fingerprint), [schema](#schema).

### Compiler {#compiler}

A compiler transforms a program into executable code for a target. Synaptik captures/specializes/lowers before provider-native compilation; XLA and IREE have different native pipelines.

**Aliases:** native compiler; CZ *překladač*.

**Example:** IREE compiles StableHLO-derived input to VMFB. **Not the same as:** choosing a dtype, opening a UI or executing one batch. **Related:** [lowering](#lowering), [backend](#backend), [executable](#executable).

### Concatenation {#concatenation}

Concatenation joins values along an existing axis with compatible other dimensions. Synaptik distinguishes it from stacking, which introduces an axis under its own contract.

**Aliases:** concat, joining tensors; CZ *zřetězení tenzorů*.

**Example:** joining `[2,3]` and `[4,3]` along axis zero yields `[6,3]`. **Not the same as:** elementwise addition, broadcasting or reshaping one value without adding lanes. **Related:** [axis](#axis), [shape](#shape), [reshape](#reshape).

### Conditional {#conditional}

A conditional selects a compatible branch under a predicate. Synaptik represents structured control with explicit regions/boundaries and corresponding derivative rules rather than executing arbitrary Java control flow on the device.

**Aliases:** structured if/branch; CZ *podmíněná větev*.

**Example:** two branches can compute different formulas but must satisfy the operation's result contract. **Not the same as:** Java `if` inspecting a symbolic Tensor, or an elementwise select always skipping evaluation of unselected work. **Related:** [boolean](#boolean), [graph](#graph), [scan](#scan).

### Constant {#constant}

A constant expression supplies fixed values or a value-independent recipe such as a fill or coordinate grid. A constant source in `ModelBuilder` has an explicit input port. `full` and `iota` take the output shape and dtype from their arguments. `zerosLike` and `onesLike` take both from the input descriptor.

**Aliases:** graph literal, constant source; CZ *konstanta*.

**Example:** replacing `[2,3]` data with matching zeros does not preserve a numerical dependency on the original data. **Not the same as:** a trainable parameter, a cold parameter initializer or a large externally loaded state table. **Related:** [constant factories](../reference/nn/activation-transforms.md), [parameter](#parameter), [buffer](#buffer), [initialization](#initialization).

### Convolution {#convolution}

A convolution-like NN operation applies a shared spatial filter. Synaptik's convolution families declare spatial dimensionality, channels/groups, stride/dilation/padding and layout conventions in their APIs.

**Aliases:** convolutional layer, cross-correlation convention; CZ *konvoluce*.

**Example:** a 2D image filter maps local pixel neighborhoods to output channels. **Not the same as:** matrix multiplication with arbitrary same-sized shapes, or an implicit promise about filter reversal conventions. **Related:** [kernel](#kernel), [padding](#padding), [layout](#layout).

### Cotangent {#cotangent}

A cotangent weights an output's differential in reverse-mode AD. Synaptik's VJP rules propagate such values through tensor operations.

**Aliases:** adjoint, upstream derivative; CZ *kotangenta, zpětný gradient*.

**Example:** a scalar loss starts with output cotangent one; `y=x*x` propagates `2*x` times its incoming cotangent. **Not the same as:** the forward output or a tangent-direction JVP. **Related:** [VJP](#vjp), [gradient](#gradient), [Jacobian](#jacobian).

## D

### DAG — directed acyclic graph {#dag}

A DAG has directed edges without dependency cycles. Tensor provenance/captured region-local dependencies form DAGs; structured loops are represented by regions and explicit carried values rather than Java object cycles in straight-line dependencies.

**Aliases:** dependency DAG; CZ *orientovaný acyklický graf*.

**Example:** two outputs can share one multiplication node. **Not the same as:** a tree that duplicates every shared expression, or a ban on represented loops. **Related:** [graph](#graph), [scan](#scan), [capture](#capture).

### Data leakage {#data-leakage}

Leakage occurs when evaluation indirectly uses information unavailable at prediction time or shared with training. Studio's random physical split assumes independent examples and does not infer group/temporal boundaries.

**Aliases:** train/validation contamination; CZ *únik informací mezi daty*.

**Example:** images from the same subject in both sets can invalidate an apparent validation gain. **Not the same as:** a native memory leak or a failed checksum. **Related:** [dataset](#dataset), [validation](#validation), [sampler](#sampler).

### Dataset {#dataset}

A dataset is the collection of examples/labels and its interpretation. Synaptik sources give it concrete tensor signatures, identity and sampler behavior; Studio's managed versions freeze prepared files/recipes.

**Aliases:** data set; CZ *datová sada*.

**Example:** images, labels, vocabulary and preprocessing recipe jointly determine a training source's meaning. **Not the same as:** merely a path string or one batch. **Related:** [pipeline](#pipeline), [sampler](#sampler), [schema](#schema).

### Decoder {#decoder}

A decoder converts a representation into another. Synaptik uses the word in separate contexts: a data reader decodes raw samples, while transformer decoder layers combine attention/feed-forward components.

**Aliases:** data decoder, transformer decoder; CZ *dekodér*.

**Example:** decoding an image file produces input lanes; a transformer decoder predicts representations under a causal/cross-attention contract. **Not the same as:** an artifact codec or a universal text generator. **Related:** [pipeline](#pipeline), [transformer](#transformer), [vocabulary](#vocabulary).

### Descriptor {#descriptor}

A descriptor records a value's logical dtype and shape. `TensorDescriptor` does not contain its numerical bytes or device allocation.

**Aliases:** tensor descriptor; CZ *popisovač tenzoru*.

**Example:** F32 `[2,3]` describes six floating lanes without saying what they contain. **Not the same as:** a `HostValue`, a Tensor expression or a native physical layout plan. **Related:** [dtype](#dtype), [shape](#shape), [layout](#layout).

### Device {#device}

A device is a concrete native execution target owned by a runtime. Synaptik checks runtime/device association of buffers and executable calls.

**Aliases:** execution device; CZ *výpočetní zařízení*.

**Example:** CPU ordinal zero in one runtime is not automatically interchangeable with ordinal zero in another. **Not the same as:** a provider ID, compiler profile or logical tensor axis. **Related:** [runtime](#runtime), [target](#target), [host](#host).

### Dilation {#dilation}

Dilation spaces filter samples over a wider input region without simply enlarging the learned filter. Synaptik convolution contracts distinguish it from window stride and padding.

**Aliases:** dilated convolution spacing; CZ *dilatace, rozestup prvků filtru*.

**Example:** a three-position filter with dilation two spans five input positions along that axis. **Not the same as:** moving each output window by two, changing channel count or materializing inserted learned zeros. **Related:** [convolution](#convolution), [stride](#stride), [padding](#padding).

### Donation {#donation}

Donation lets a callee consume/reuse caller input storage under an explicit ownership contract. Synaptik's current synchronous public runtime calls **do not donate inputs**.

**Aliases:** input-buffer donation; CZ *předání vlastnictví vstupního bufferu*.

**Example:** a caller retains its input buffer lease after an ordinary execute call; output aliasing does not imply input invalidation. **Not the same as:** closing a result, sharing immutable state or reference-counted leases. **Related:** [buffer](#buffer), [lease](#lease), [ABI](#abi).

### Dropout {#dropout}

Dropout randomly suppresses/scales activations under a training contract. Synaptik makes training/inference behavior and RNG state explicit in captured model programs.

**Aliases:** stochastic activation masking; CZ *náhodné vynechávání aktivací*.

**Example:** training consumes a mask while inference follows the layer's deterministic inference path. **Not the same as:** deleting parameters, data-source shuffle or an arbitrary runtime flag applied to a frozen graph. **Related:** [RNG](#rng), [training](#training), [inference](#inference).

### Dtype {#dtype}

A dtype defines lane representation and numerical/boolean interpretation. Synaptik supports explicit boolean/integer/floating families and preserves physical dtype through host/state/runtime boundaries.

**Aliases:** data type, element type; CZ *datový typ prvku*.

**Example:** INT64 counters should not be formatted by first rounding them to F32. **Not the same as:** tensor shape, semantic units or a guarantee that every backend supports every operation on that dtype. **Related:** [promotion](#promotion), [precision](#precision), [descriptor](#descriptor).

## E

### ELU {#elu}

ELU returns $x$ for nonnegative $x$ and $\alpha(\exp(x)-1)$ for negative $x$, with explicit coefficient $\alpha$. The NN composition caps the unused exponential argument before evaluation so large positive inputs do not create an overflowing negative branch.

**Aliases:** exponential linear unit; CZ *exponenciální lineární jednotka*.

**Example:** at $\alpha=1$, zero maps to zero; this API chooses derivative one at zero. **Not the same as:** LeakyReLU's linear negative branch or GELU. **Related:** [activation factories](../reference/nn/activation-transforms.md), [activation](#activation), [leaky-relu](#leaky-relu).

### Embedding {#embedding}

An embedding maps discrete indices to learned vector rows. Synaptik provides embedding/model initialization paths, including pretrained sources, with explicit vocabulary/index interpretation.

**Aliases:** embedding table; CZ *vektorová reprezentace, embedding*.

**Example:** token ID 7 selects row 7 of a `[vocabulary,features]` table. **Not the same as:** tokenization itself or automatic compatibility between different vocabulary mappings. **Related:** [vocabulary](#vocabulary), [gather](#gather), [initialization](#initialization).

### Epoch {#epoch}

An epoch is one configured source pass. Synaptik tracks committed source epoch/position; run options specify the **total target epochs**, including already completed work on Resume.

**Aliases:** dataset pass; CZ *epocha*.

**Example:** increasing target six to nine adds three epochs. **Not the same as:** one batch or necessarily the same number of optimizer steps across different batch/accumulation settings. **Related:** [batch](#batch), [step](#step), [resume](#resume).

### Executable {#executable}

An executable is target-ready compiled code. Synaptik's compiled function/session owns code leases tied to a runtime/device; logical artifacts do not store native executables.

**Aliases:** compiled function/code; CZ *přeložený spustitelný program*.

**Example:** loading one portable artifact on another provider compiles its stored logical graph again. **Not the same as:** a Tensor expression, a `.synmodel` or an optimization profile. **Related:** [compiler](#compiler), [lease](#lease), [VMFB](#vmfb).

### Execution {#execution}

Execution turns an admitted compiled program and explicit concrete inputs into checked results/state. Synaptik's `Execution` facade borrows a runtime and constructs one-shot calls or reusable builders; it does not own a worker or discover data automatically.

**Aliases:** evaluated invocation, execution facade; CZ *vykonání, spuštění výpočtu*.

**Example:** a Tensor expression becomes an observed host value only after an explicit compute/readback path. **Not the same as:** graph capture, opening a file inspector or simply constructing a configuration. **Related:** [public Execution guide](../extensions/public-api.md#the-execution-facade-borrows-it-does-not-own), [runtime](#runtime), [publication](#publication).

### Extension {#extension}

An extension adds a use case by consuming supported public APIs. Studio is a separate optional application module, not dynamically injected screens in a generic host.

**Aliases:** client application/module; CZ *rozšíření, klientská aplikace*.

**Example:** a service can load artifacts, launch a runner and serialize detached telemetry. **Not the same as:** `RuntimeProvider`, a sandboxed JAR, hot reload or extending sealed tensor operation kinds at runtime. **Related:** [extension guide](../extensions/adding-extension.md), [API](#api), [SPI](#spi).

## F

### Fan-in {#fan-in}

Fan-in counts input contributions to an initialized output unit under a layer's layout/connectivity convention. Synaptik initializers use it to scale distributions appropriately; convolutional connectivity also depends on spatial extent/groups.

**Aliases:** input connectivity; CZ *počet vstupních spojení*.

**Example:** a dense unit receiving 128 features has fan-in 128. **Not the same as:** physical batch size or always the first raw weight dimension. **Related:** [initialization](#initialization), [fan-out](#fan-out), [layout](#layout).

### Fan-out {#fan-out}

Fan-out measures how many output contributions an input unit feeds, as defined by layer layout/connectivity. It is used by variance-aware initialization policies.

**Aliases:** output connectivity; CZ *počet výstupních spojení*.

**Example:** a fully connected mapping from 128 inputs to 64 outputs has dense fan-out 64. **Not the same as:** the number of published runtime outputs or every convolution's raw axis size. **Related:** [fan-in](#fan-in), [initialization](#initialization), [variance](#variance).

### Fence {#fence}

A fence marks ordering or completion of asynchronous native work. Provider internals must honor completion before exposing safe readback or releasing storage. Synaptik's current public call contract is synchronous, not a user-facing asynchronous fence scheduler.

**Aliases:** completion/synchronization fence; CZ *synchronizační bariéra, fence*.

**Example:** a native transfer cannot be treated as readable host bytes before completion. **Not the same as:** a training pause request, Java memory visibility alone or a public promise of overlapping calls. **Related:** [runtime](#runtime), [readback](#readback), [safe boundary](#safe-boundary).

### FFM — Foreign Function & Memory API {#ffm}

FFM is Java's typed mechanism for native calls and memory segments/arenas. Synaptik providers use it at the Java/native boundary, while detached host/state values own bytes independently of caller arenas.

**Aliases:** Java foreign-memory/native-call API; CZ *API pro cizí funkce a paměť*.

**Example:** `MemorySegment.ofArray(float[])` can supply bytes to a copying snapshot factory. **Not the same as:** a tensor computation backend, or permission to retain a confined arena across threads. **Related:** [native](#native), [host](#host), [lease](#lease).

### Fingerprint {#fingerprint}

A fingerprint identifies relevant content/configuration. Synaptik uses program/source identity and optimization fingerprints to decide compatibility; profiles include requested settings, signatures, providers and host details.

**Aliases:** compatibility/content identity; CZ *otisk*.

**Example:** changing a pipeline recipe can invalidate a saved optimization profile. **Not the same as:** an authentication signature or merely a display name/file path. **Related:** [checksum](#checksum), [profile](#profile), [sampler](#sampler).

### FLOAT16 {#float16}

FLOAT16 is a 16-bit floating format with limited range/significand precision. Synaptik distinguishes its raw-bit conversions and dtype from BF16.

**Aliases:** FP16, IEEE binary16; CZ *poloviční plovoucí přesnost*.

**Example:** a finite F32 value can overflow when explicitly converted to FLOAT16. **Not the same as:** BF16 or “all numerical operations run in 16 bits” merely because one input is FP16. **Related:** [BF16](#bf16), [autocast](#autocast), [loss scaling](#loss-scaling).

### FLOAT8 {#float8}

FLOAT8 denotes low-precision floating encodings with format-specific range/rounding behavior. Synaptik represents supported formats explicitly, but backend support is qualified; IREE currently rejects FLOAT8.

**Aliases:** FP8, E4M3/E5M2 families; CZ *osmibitový plovoucí formát*.

**Example:** inspect its exact stored bits using the matching codec rather than treating each byte as INT8. **Not the same as:** quantized INT8 arithmetic or a guarantee of universal GPU support. **Related:** [dtype](#dtype), [precision](#precision), [backend](#backend).

### Fork {#fork}

A fork gives the same activation to several NN branches and combines their outputs through an explicit merge. Fluent `fork/branch` recipes become ordinary immutable Models at build time; branch-local automatic parameters are fresh unless an existing child is explicitly reused.

**Aliases:** parallel dataflow branches; CZ *rozvětvení výpočtu*.

**Example:** two projections `[B,32]` and `[B,16]` concatenate to `[B,48]`. **Not the same as:** a scalar conditional, an operating-system process fork or a command to create Java threads. Shared next-state is threaded in declaration order. **Related:** [fluent forks](../reference/nn/fluent-families.md), [merging](#merging), [conditional](#conditional), [state](#state).

### Forward {#forward}

A forward pass evaluates original program outputs before considering reverse derivatives. Synaptik separates forward publications from gradient/state publications in captured/runtime contracts.

**Aliases:** forward evaluation/pass; CZ *dopředný průchod*.

**Example:** a training function can publish scalar loss and parameter gradients from one compiled invocation. **Not the same as:** inference mode: a training-mode forward can consume RNG/update buffers. **Related:** [publication](#publication), [training](#training), [VJP](#vjp).

### Fusion {#fusion}

Fusion combines work to reduce intermediate traffic or launch overhead. Synaptik leaves target-specific physical optimization to providers after shared logical lowering.

**Aliases:** operation/kernel fusion; CZ *slučování operací*.

**Example:** an elementwise chain may become one kernel, but a logical layer is not guaranteed to do so. **Not the same as:** AD graph simplification or an unconditional speed/correctness improvement for every aggressive compiler flag. **Related:** [kernel](#kernel), [compiler](#compiler), [IR](#ir).

## G

### Gather {#gather}

Gather selects lanes/slices using integer indices along a declared axis/contract. Synaptik uses it for embedding-like work and bounded compiled state reads.

**Aliases:** indexed selection; CZ *výběr podle indexů*.

**Example:** gathering indices `[2,0]` from `[10,20,30]` produces `[30,10]`. **Not the same as:** slicing only contiguous ranges, scatter updates or arbitrary host indexing of a symbolic Tensor. **Related:** [embedding](#embedding), [axis](#axis), [readback](#readback).

### GELU {#gelu}

GELU smoothly weights an input according to a Gaussian cumulative-probability idea; exact/approximate equations must follow the selected API. Synaptik exposes it as numerical/model building work.

**Aliases:** Gaussian error linear unit; CZ *Gaussovská chybová lineární jednotka*.

**Example:** a transformer feed-forward block can apply GELU between projections. **Not the same as:** ReLU or a universally identical compiler approximation. **Related:** [activation](#activation), [transformer](#transformer), [numerics](#numerics).

### Global pooling {#global-pooling}

Global spatial pooling reduces every spatial axis while retaining batch and channels. Synaptik uses channel-first `[B,C,spatial...]` and returns `[B,C]`; the average divides by the complete spatial element count.

**Aliases:** global average/max pooling; CZ *globální sdružování*.

**Example:** global average pooling maps `[32,64,7,7]` to `[32,64]`. **Not the same as:** reducing batch/channels, adaptive pooling to an arbitrary output grid, or excluding padding automatically. **Related:** [global pooling](../reference/nn/reduction-selection.md#global-spatial-pooling), [pooling](#pooling), [reduction](#reduction), [layout](#layout).

### Gradient {#gradient}

For a scalar objective, a gradient collects derivatives with respect to a value's lanes and has that value's shape. Synaptik builds requested gradients symbolically and publishes them in explicit target order.

**Aliases:** derivative with respect to parameters/inputs; CZ *gradient*.

**Example:** for $L=x_1^2+x_2^2$, with scalar loss $L$ and components $x_1,x_2$, the gradient is `[2*x1,2*x2]`. **Not the same as:** an optimizer update or the complete Jacobian of a vector output. **Related:** [AD](#ad), [VJP](#vjp), [optimizer](#optimizer).

### Graph {#graph}

A graph records values and operations with dependency edges. Synaptik distinguishes frontend Tensor provenance, Tensor-free captured logical IR, descriptive NN containment and native compiler IR.

**Aliases:** computation graph; CZ *výpočetní graf*.

**Example:** Studio's layer diagram can show logical Q/K/V paths while Graphs shows captured operations. **Not the same as:** all of these representations being interchangeable or a native execution timeline. **Related:** [capture](#capture), [IR](#ir), [model](#model).

### Group {#group}

A group partitions related items under a specific contract. Synaptik parameter groups assign captured optimizer treatment; convolution groups partition channel connectivity; dataset groups must be kept together when preparing leakage-safe splits.

**Aliases:** parameter group, convolution group, sample group; CZ *skupina*.

**Example:** distinct weight-decay treatment can be captured for selected parameters. **Not the same as:** every use of “group” sharing one API or GroupNorm being dataset splitting. **Related:** [optimizer](#optimizer), [convolution](#convolution), [data leakage](#data-leakage).

### GRU {#gru}

A GRU updates a recurrent hidden state using learned gates. Synaptik's cell/sequence models expose explicit state, direction and shape contracts and capture recurrence into logical operations/regions.

**Aliases:** gated recurrent unit; CZ *hradlovaná rekurentní jednotka*.

**Example:** a sequence output and its final hidden state serve different consumers. **Not the same as:** an LSTM with a separately carried cell state, or universal native support for every recurrent lowering on every GPU. **Related:** [LSTM](#lstm), [scan](#scan), [layer](#layer).

## H

### HAL — hardware abstraction layer {#hal}

IREE HAL mediates devices, buffers and executable dispatch independently of a particular accelerator API. Synaptik's IREE provider bridges its neutral runtime contract to IREE VM/HAL resources.

**Aliases:** IREE HAL; CZ *vrstva hardwarové abstrakce*.

**Example:** CPU `local-task` and Metal use different concrete target/runtime paths. **Not the same as:** Synaptik's frontend tensor API or a guarantee that every IREE HAL driver is packaged. **Related:** [IREE](#iree), [VMFB](#vmfb), [device](#device).

### Host {#host}

Host means the Java-side process/memory side of the execution boundary. Synaptik's `HostValue` and `StateSnapshot` contain detached typed/declared bytes, not native device leases.

**Aliases:** host CPU/process memory; CZ *hostitel, hostitelská paměť*.

**Example:** download a device result to host before serializing its exact values. **Not the same as:** always a different physical chip: CPU runtime buffers still have explicit ownership boundaries. **Related:** [device](#device), [readback](#readback), [buffer](#buffer).

### Hyperparameter {#hyperparameter}

A hyperparameter configures learning rather than being learned as model weights. Synaptik captures optimizer/schedule choices into training programs; supported runtime learning-rate control is an explicit capability.

**Aliases:** training configuration parameter; CZ *hyperparametr*.

**Example:** SGD momentum coefficient is not a trainable Tensor parameter. **Not the same as:** compiler profile options, current optimizer moments or a model `PARAMETER` state entry. **Related:** [parameter](#parameter), [optimizer](#optimizer), [learning rate](#learning-rate).

## I

### Inference {#inference}

Inference applies a model's declared inference computation to user inputs. Synaptik's inference graph is read-only with respect to bound state, and inference-only exports omit training/evaluation graphs.

**Aliases:** prediction, eval-mode prediction; CZ *inference, predikce*.

**Example:** load a full checkpoint for prediction using its saved model bits without advancing its training sampler. **Not the same as:** validation-loss evaluation or continuing training without gradients. **Related:** [training](#training), [validation](#validation), [artifact](#artifact).

### Initialization {#initialization}

Initialization assigns starting values under a declared distribution/policy. Synaptik distinguishes symbolic initialization recipes, concrete host initialization and device-side initialization/restore; exact saved state overrides a fresh random start.

**Aliases:** parameter/state initialization; CZ *inicializace*.

**Example:** a variance-scaled dense weight initializer uses fan-in/out and a seed. **Not the same as:** recapturing a frozen optimizer on load or resetting RNG during Resume. **Related:** [fan-in](#fan-in), [fan-out](#fan-out), [seed](#seed).

### IR — intermediate representation {#ir}

IR is a structured program form between source-level construction and execution. Synaptik's captured immutable IR is Tensor-free; provider compiler IR may be lower-level and target-specific.

**Aliases:** logical IR, compiler IR; CZ *mezireprezentace*.

**Example:** a saved artifact stores allowlisted logical operations and regions, not Java model callbacks. **Not the same as:** a Mermaid drawing, native machine code or necessarily StableHLO at every layer. **Related:** [graph](#graph), [StableHLO](#stablehlo), [lowering](#lowering).

### IREE {#iree}

IREE is a compiler/runtime stack for ML workloads. Synaptik's IREE provider uses a verified bundled compiler/linker, VMFB compilation and native VM/HAL execution with explicit target limits.

**Aliases:** IREE compiler/runtime provider; CZ *překladač a runtime IREE*.

**Example:** CPU uses the packaged `local-task` path. **Not the same as:** using any arbitrary `iree-compile` on PATH or promising all upstream drivers/dtypes are supported. **Related:** [IREE guide](../backends/iree.md), [HAL](#hal), [VMFB](#vmfb).

## J

### Jacobian {#jacobian}

For a vector-valued function, the Jacobian contains every output derivative with respect to every input component. Synaptik's reverse-mode VJPs avoid materializing the full matrix for scalar losses.

**Aliases:** derivative matrix; CZ *Jacobiho matice*.

**Example:** a function from three inputs to two outputs has a mathematical `2×3` Jacobian. **Not the same as:** the shape-preserving gradient of a scalar objective or an optimizer state tensor. **Related:** [VJP](#vjp), [gradient](#gradient), [notation](notation.md#derivatives).

### Javadoc {#javadoc}

Javadoc renders source-level API contracts, parameter meanings, overloads and examples. Synaptik's manual links the generated public reference and reuses compilable snippet regions.

**Aliases:** generated Java API documentation; CZ *generovaná dokumentace Java API*.

**Example:** an `@param` explains whether an epoch count is total or additional. **Not the same as:** a test proving behavior, or an implied support promise for `.internal` packages. **Related:** [API reference](../reference/api/index.md), [documentation guide](../development/documentation.md), [API](#api).

## K

### Kernel {#kernel}

A compute kernel is a compiled unit of work; a convolution kernel is the filter tensor. Synaptik's logical operations do not promise a one-to-one native kernel mapping.

**Aliases:** native compute kernel, convolution kernel; CZ *výpočetní jádro, konvoluční filtr*.

**Example:** convolution weights `[out,in,...]` are not themselves executable code. **Not the same as:** a Tensor object, a whole model or an operating-system kernel. **Related:** [fusion](#fusion), [compiler](#compiler), [convolution](#convolution).

## L

### Layer {#layer}

A layer composes tensor operations and optionally declared parameter/buffer/RNG state. Synaptik layers participate in model namespaces and optional saved structure metadata.

**Aliases:** NN component/block; CZ *vrstva, blok neuronové sítě*.

**Example:** a Linear layer has learned weight/bias and a logical matrix-affine computation. **Not the same as:** necessarily one IR operation or native kernel; opaque custom callbacks need not have an internal diagram. **Related:** [model](#model), [parameter](#parameter), [graph](#graph).

### Layout {#layout}

Layout can describe semantic axis order or physical storage. Synaptik's host/state contract is dense logical row-major bytes; providers own target-specific physical buffer decisions.

**Aliases:** axis layout, memory layout; CZ *uspořádání os/paměti*.

**Example:** a channel-first convolution descriptor is an API axis convention, not evidence of its native tile layout. **Not the same as:** shape alone or a promise that every logical transpose copies memory. **Related:** [shape](#shape), [stride](#stride), [ABI](#abi).

### LeakyReLU {#leaky-relu}

LeakyReLU returns $x$ for nonnegative inputs and $a x$ otherwise, with fixed finite slope $a$ represented in the activation format. This NN API chooses derivative one at zero.

**Aliases:** leaky rectified linear unit; CZ *propustná ReLU*.

**Example:** slope `0.1` maps `[-2,3]` approximately to `[-0.2,3]`. **Not the same as:** PReLU, where the negative slope is a trainable parameter, or a guarantee that arbitrary coefficients remain finite after low-precision conversion. **Related:** [activation factories](../reference/nn/activation-transforms.md), [ReLU](#relu), [dtype](#dtype).

### Learning rate {#learning-rate}

A learning rate scales an optimizer's parameter update. Synaptik can capture constant/scheduled policies and explicit runtime-rate capability required by plateau control.

**Aliases:** step size, LR; CZ *rychlost učení, velikost kroku*.

**Example:** a warmup schedule changes the rate as committed training progresses. **Not the same as:** measured batches per second or a compiler tuning budget. **Related:** [optimizer](#optimizer), [warmup](#warmup), [hyperparameter](#hyperparameter).

### Lease {#lease}

A lease is an independently closeable claim on a resource lifetime. Synaptik uses explicit ownership for code, device buffers, results and state; aliased publications can share underlying storage safely.

**Aliases:** resource lease, owned handle; CZ *vlastnický pronájem prostředku*.

**Example:** retaining one valid output/state lease is different from retaining a Java reference to an already closed result. **Not the same as:** copying tensor bytes or implicit ownership of the runtime that created it. **Related:** [buffer](#buffer), [donation](#donation), [public ownership](../extensions/public-api.md).

### Logits {#logits}

Logits are real-valued class scores before probability normalization. Synaptik loss/activation APIs distinguish score inputs from already normalized probabilities where the operation contract requires it.

**Aliases:** unnormalized scores; CZ *logity, nenormalizovaná skóre*.

**Example:** `[2,0,-1]` becomes a probability distribution after softmax. **Not the same as:** probabilities, class indices or log-probabilities by definition. **Related:** [softmax](#softmax), [loss](#loss), [numerics](#numerics).

### Loss {#loss}

A loss measures a training objective. Synaptik training expects the declared loss contract, with scalar objectives for ordinary gradient requests and explicit reduction semantics.

**Aliases:** objective; CZ *ztráta, ztrátová funkce*.

**Example:** mean squared error reduces prediction/target differences to a scalar. **Not the same as:** every reported metric, a normalized probability or proof that a nonfinite value was hidden. **Related:** [gradient](#gradient), [metric](#metric), [reduction](#reduction).

### Loss scaling {#loss-scaling}

Loss scaling multiplies the differentiation objective so small lower-precision gradients are less likely to underflow, then unscales/checks gradients according to policy. Synaptik captures scaler state and checked publication behavior.

**Aliases:** gradient scaling, dynamic loss scaling; CZ *škálování ztráty*.

**Example:** a full checkpoint preserves the dynamic scale/controller state, not just weights. **Not the same as:** changing the learning rate, averaging accumulated gradients or autocast. **Related:** [mixed precision](#mixed-precision), [overflow](#overflow), [checkpoint](#checkpoint).

### Lowering {#lowering}

Lowering translates a captured graph into a `StableHloModule` with a concrete signature. It is separate from the provider's native compilation and device execution.

**Aliases:** IR translation/legalization; CZ *převod do nižší reprezentace*.

**Example:** shared emission maps captured logical operations to StableHLO for current providers. **Not the same as:** evaluating the model or reducing dtype precision unless an explicit policy says so. **Related:** [IR](#ir), [StableHLO](#stablehlo), [compiler](#compiler).

### LSTM {#lstm}

An LSTM recurrent cell carries hidden and cell state through gated updates. Synaptik cell/sequence wrappers distinguish those carried values from per-position output tensors and declare direction/layout options.

**Aliases:** long short-term memory; CZ *rekurentní síť s dlouhou krátkodobou pamětí*.

**Example:** a bidirectional sequence combines forward/backward paths rather than running one state backward implicitly. **Not the same as:** a GRU, a dataset sampler or exact run-checkpoint state as a whole. **Related:** [GRU](#gru), [scan](#scan), [state](#state).

## M

### Mask {#mask}

A mask selects permitted lanes or interactions under an operation-specific convention. Synaptik mask shape/dtype and true/false meaning follow the actual API, not a universal external-library convention.

**Aliases:** boolean/attention mask; CZ *maska*.

**Example:** a causal attention mask excludes future keys. **Not the same as:** always multiplying by zero, or padding values being automatically ignored. **Related:** [attention](#attention), [padding](#padding), [broadcasting](#broadcasting).

### Matmul {#matmul}

Matmul contracts compatible feature dimensions and sums products, with operation-specific batch semantics. Synaptik distinguishes it from elementwise multiplication and explicit general contractions.

**Alias:** matrix multiplication; CZ *maticové násobení*.

**Example:** `[2,3] @ [3,4]` yields `[2,4]`; each output is a dot product that sums three products. **Not the same as:** broadcasting `a*b` or multiplying matrices with merely equal element counts. **Related:** [axis](#axis), [reduction](#reduction), [layer](#layer).

### Mean {#mean}

A mean divides a sum by the number/weight of contributions. Synaptik distinguishes tensor reductions, raw batch-loss diagnostics and named weighted metric aggregation.

**Aliases:** arithmetic average; CZ *aritmetický průměr*.

**Example:** averaging two batch means with unequal batch sizes is not generally an example-weighted mean. **Not the same as:** SUM gradient accumulation or every metric's correct reduction. **Related:** [metric](#metric), [reduction](#reduction), [variance](#variance).

### Merging {#merging}

Merging combines outputs from ordered branches sharing an exact input signature and precision policy. `Merging` supports concatenation, stacking, exact-descriptor addition and multiplication, retaining canonical shared state.

**Aliases:** branch merge, joining model outputs; CZ *sloučení větví*.

**Example:** both uses of one shared projection contribute to that parameter's gradient. **Not the same as:** choosing one conditional branch, compiler fusion or silently broadcasting a residual sum. **Related:** [merging factories](../reference/nn/branching.md), [fork](#fork), [concatenation](#concatenation), [stack](#stack).

### Metadata {#metadata}

Metadata describes a program/value/source without being its numerical execution. Synaptik descriptors, model structure, saved options and runtime catalogs are detached metadata.

**Aliases:** descriptive data; CZ *popisná data, metadata*.

**Example:** rendering a state name/F32 shape does not download its parameter lanes. **Not the same as:** guaranteed compatibility on a device or an authoritative public-port mapping inferred from a label. **Related:** [descriptor](#descriptor), [preflight](#preflight), [graph](#graph).

### Metric {#metric}

A metric is a reported quantity with defined aggregation. Synaptik stores ordered metric contracts/progress and separates weighted named metrics from raw scalar-batch loss diagnostics.

**Aliases:** named training/evaluation measure; CZ *metrika*.

**Example:** validation accuracy weights correct counts by example count rather than averaging arbitrary batch percentages. **Not the same as:** necessarily the optimized loss or every trace timing. **Related:** [loss](#loss), [mean](#mean), [validation](#validation).

### Microbatch {#microbatch}

A microbatch is a physical batch contributing to a larger gradient accumulation window. Synaptik still commits source/progress per batch while optimizer updates depend on gradient mode/window.

**Aliases:** accumulation batch; CZ *mikrodávka*.

**Example:** eight microbatches can contribute to one update without allocating one huge input batch. **Not the same as:** an automatically normalized effective batch or an epoch. **Related:** [batch](#batch), [accumulation](#accumulation), [step](#step).

### Mixed precision {#mixed-precision}

Mixed precision uses different floating representations for different parts of a computation/state. Synaptik makes casting/precision/loss-scaling policies explicit; persistent master weights or sensitive work follow the captured policy.

**Aliases:** mixed-dtype computation; CZ *smíšená přesnost*.

**Example:** lower-precision matrix work can coexist with wider optimizer state. **Not the same as:** a backend silently demoting all F64 values or choosing GPU. **Related:** [autocast](#autocast), [loss scaling](#loss-scaling), [dtype](#dtype).

### MLIR {#mlir}

MLIR is a compiler infrastructure with typed extensible dialects and staged lowering. Current Synaptik providers use compiler tooling in that ecosystem, including StableHLO-related representations; the stored logical artifact remains Synaptik's own bounded format.

**Aliases:** Multi-Level Intermediate Representation; CZ *víceúrovňová mezireprezentace*.

**Example:** compiler diagnostics can refer to an MLIR operation/legalization failure. **Not the same as:** automatic Studio support for importing arbitrary `.mlir` files or a public requirement that every provider use the same IR. **Related:** [IR](#ir), [StableHLO](#stablehlo), [lowering](#lowering).

### Model {#model}

A model combines computation with declared state/namespaces and training/inference behavior. Synaptik distinguishes live frontend `Model`, detached `ModelProgram` and `ModelArtifact`.

**Aliases:** neural model, logical predictor; CZ *model*.

**Example:** a saved model can retain logical inference/training graphs without retaining the Java callback that built them. **Not the same as:** a single tensor, a full data/run checkpoint or necessarily a neural hierarchy when imported metadata is absent. **Related:** [layer](#layer), [artifact](#artifact), [state](#state).

### Module {#module}

A module is a build/dependency unit in this repository. Synaptik separates tensor, graph, execution, providers and optional applications; source-free grouping projects organize backends/extensions.

**Aliases:** Gradle project, application/library module; CZ *modul*.

**Example:** The standalone Studio project consumes the published `synaptik-execution` module. **Not the same as:** a dynamically loaded plugin, a native VM module or necessarily a Java Platform Module System descriptor. **Related:** [extension](#extension), [SPI](#spi), [architecture](../architecture/index.md).

### Momentum {#momentum}

Momentum carries a weighted history of gradients into updates. Synaptik captures optimizer-specific equations and slots, including distinctions such as damping/Nesterov options where supported.

**Aliases:** optimizer velocity/history; CZ *momentum, hybnost*.

**Example:** resuming only weights but discarding velocity changes the next SGD update. **Not the same as:** a learning-rate schedule, Adam's entire state or current raw gradient alone. **Related:** [SGD](#sgd), [optimizer](#optimizer), [resume](#resume).

## N

### Native {#native}

Native work runs through platform-specific libraries/compiler outputs. Synaptik provider code owns the native ABI/resources and packaged-binary admission rather than leaking native pointers to the UI.

**Aliases:** non-Java machine/library code; CZ *nativní*.

**Example:** PJRT/IREE calls cross FFM boundaries. **Not the same as:** all Java Tensor construction or a portable logical artifact containing machine code. **Related:** [FFM](#ffm), [ABI](#abi), [runtime](#runtime).

### Normalization {#normalization}

Normalization rescales/centers values according to declared axes/statistics. Synaptik NN normalization families differ in feature axes, training/eval behavior and persistent running state.

**Aliases:** feature/statistical normalization; CZ *normalizace*.

**Example:** BatchNorm running statistics are buffers, while learned scale/offset can be parameters. **Not the same as:** every layer dividing by the global norm or parameter initialization. **Related:** [buffer](#buffer), [variance](#variance), [layer](#layer).

### Numerics {#numerics}

Numerics concerns finite-precision rounding, range, stability and error. Synaptik's explicit dtype/precision policies and backend qualification matter because mathematically equivalent rewrites can round differently.

**Aliases:** floating-point behavior, numerical analysis; CZ *numerika*.

**Example:** relative error near an analytically zero gradient can look huge even when absolute error is tiny. **Not the same as:** proof of incorrectness from non-bitwise equality, or permission for arbitrary error. **Related:** [precision](#precision), [overflow](#overflow), [notation](notation.md#numerical-comparisons).

## O

### ONNX {#onnx}

ONNX is a format for exchanging model graphs and saved values. The [ONNX adapter](../extensions/onnx.md) translates supported graphs to and from Synaptik artifacts. See [ONNX compatibility](../extensions/onnx-compatibility.md) for format versions, operator scope and backend qualifications.

**Aliases:** Open Neural Network Exchange; CZ *výměnný formát ONNX*.

### Operation {#operation}

An operation defines a transformation and its shape/dtype/derivative semantics. Synaptik frontend operations become explicit allowlisted logical graph operations or compositions.

**Aliases:** op, primitive/composite operation; CZ *operace*.

**Example:** adding a primitive requires consistent capture, AD, validation and lowering, not just a UI label. **Not the same as:** one Java method always equalling one native kernel. **Related:** [adding an operation](../development/adding-operation.md), [IR](#ir), [kernel](#kernel).

### Optimizer {#optimizer}

An optimizer maps gradients and auxiliary state to parameter updates. Synaptik freezes its chosen graph/metadata into the training program and preserves its slots in state.

**Aliases:** update rule; CZ *optimalizátor*.

**Example:** Adam needs moments and step history beyond parameter values. **Not the same as:** the native compiler optimizer or Studio autotuning. **Related:** [SGD](#sgd), [Adam](#adam), [hyperparameter](#hyperparameter).

### Overflow / underflow {#overflow}

Overflow exceeds a representation's range; underflow loses tiny magnitudes. Synaptik distinguishes dtype behavior, genuine nonfinite losses and checked state publication; integer counter arithmetic is separately validated for overflow.

**Aliases:** finite-range overflow/underflow; CZ *přetečení/podtečení*.

**Example:** converting a large F32 value to FP16 can yield infinity, while a too-large epoch product is rejected as invalid run metadata. **Not the same as:** a Java array bound error or all rounding error. **Related:** [numerics](#numerics), [loss scaling](#loss-scaling), [preflight](#preflight).

## P

### Padding {#padding}

Padding extends logical input regions or sequence batches under a specified fill/indexing rule. Synaptik convolution/pooling/sequence APIs require their documented pad/layout/mask contracts.

**Aliases:** spatial/sequence padding; CZ *doplnění okrajů, padding*.

**Example:** zero padding can retain a convolution's spatial size, while token padding requires an attention/loss mask when it must be ignored. **Not the same as:** automatically masking all padded entries or allocator alignment. **Related:** [convolution](#convolution), [mask](#mask), [shape](#shape).

### Parameter {#parameter}

A model parameter is a declared model state value that can be selected for optimization. Synaptik's `StateRole.PARAMETER` describes its semantic role; namespace/schema and explicit training targets define actual use.

**Search terms:** weight, trainable weight; CZ *trénovatelný parametr, váha*.

**Example:** `encoder/weight` may be F32 `[128,64]`. **Not the same as:** every Java method parameter, optimizer hyperparameter or persistent BUFFER/RNG entry. **Related:** [state](#state), [hyperparameter](#hyperparameter), [gradient](#gradient).

### Phase {#phase}

A phase denotes a stage under a specific context. A runner phase describes live lifecycle; Studio experiment phases group initial training/fine-tuning lineage and immutable data versions.

**Aliases:** execution phase, training phase; CZ *fáze*.

**Example:** fine-tuning starts fresh epoch counters in a new phase, while a paused run is one lifecycle state of its existing owner. **Not the same as:** an epoch or an automatic reset of optimizer state. **Related:** [resume](#resume), [safe boundary](#safe-boundary), [Studio](../extensions/studio.md#portable-experiment-directories).

### Pipeline {#pipeline}

A pipeline declares how raw samples become ordered tensor batches. Synaptik pipeline configuration owns readers, transforms/tokenization, batching/tail rules and sampler seed/shuffle.

**Aliases:** data preprocessing pipeline; CZ *datová pipeline, řetězec zpracování*.

**Example:** an image Properties recipe decodes, transforms and batches manifest samples. **Not the same as:** a compiler pass pipeline, a fixed batch file or live UI field changes altering the current source. **Related:** [dataset](#dataset), [sampler](#sampler), [vocabulary](#vocabulary).

### PJRT {#pjrt}

PJRT is the native runtime interface used by the XLA provider to compile/execute on concrete devices. Synaptik admits explicit packaged/plugin ABI and ownership constraints around it.

**Aliases:** XLA device/runtime plugin interface; CZ *rozhraní PJRT*.

**Example:** the experimental Metal plugin has host/version/ABI requirements independent of the Java tensor API. **Not the same as:** a general application-extension registry or guaranteed interchangeability of arbitrary native plugin versions. **Related:** [XLA](#xla), [ABI](#abi), [backend](#backend).

### Pooling {#pooling}

Pooling aggregates local windows, commonly by maximum or average. Synaptik pooling families specify spatial dimensions, window/stride/padding/layout and matching derivative behavior.

**Aliases:** spatial aggregation; CZ *sdružování, pooling*.

**Example:** average pooling reduces image spatial resolution while retaining channel semantics. **Not the same as:** global parameter averaging, allocator pools or every tensor reduction. **Related:** [convolution](#convolution), [reduction](#reduction), [layout](#layout).

### Position encoding {#position-encoding}

Position encoding supplies sequence-order information under a chosen mathematical rule. Synaptik distinguishes learned/functional positional models and rotary transformations where supported, with explicit offsets/shape/options.

**Forms:** positional embedding, rotary position encoding (RoPE); CZ *kódování pozice, poziční embedding*.

**Example:** rotary position encoding rotates paired query/key features according to token position instead of adding a learned row to every input. **Not the same as:** sampler cursor position, one universally interchangeable position scheme or automatic vocabulary tokenization. **Related:** [attention](#attention), [embedding](#embedding), [transformer](#transformer).

### Precision {#precision}

Precision describes representable detail and/or a declared arithmetic policy. Synaptik keeps dtype, explicit casts/autocast and backend operation support distinct.

**Aliases:** numerical precision, computation precision policy; CZ *přesnost*.

**Example:** choosing IREE CPU does not authorize silently converting saved F64 optimizer state to F32. **Not the same as:** classification accuracy, hardware selection or a universal bitwise-reproducibility promise. **Related:** [dtype](#dtype), [autocast](#autocast), [numerics](#numerics).

### Preflight {#preflight}

Preflight validates what can be known before numerical execution. Synaptik's public run checks validate progress/metrics and source contracts; Studio also checks artifacts and protected paths without opening a runtime.

**Aliases:** cold admission check; CZ *předběžná kontrola*.

**Example:** reject mismatched saved batch counts before native compilation. **Not the same as:** proving every operation is supported by the chosen device. **Related:** [public preflight](../extensions/public-api.md#cold-preflight-is-not-native-qualification), [schema](#schema), [target](#target).

### Profile {#profile}

A compiler profile names provider-declared options and carries the `StableHloTarget` for lowering with those options. A saved measured selection records which target/options won and its compatibility and timings. These are metadata, not loaded devices or compiled code.

**Aliases:** compiler optimization profile, measured selection; CZ *optimalizační profil*.

**Example:** Studio can show candidates and measured median batch times without retuning. **Not the same as:** user-account settings, trace telemetry, model hyperparameters or a persisted executable. **Related:** [autotuning](#autotuning), [fingerprint](#fingerprint), [trace](#trace).

### Promotion {#promotion}

Promotion chooses a result/computation type when an operation combines compatible types. Synaptik follows explicit dtype rules rather than guessing from Java literal spelling or device preference.

**Aliases:** dtype promotion; CZ *povýšení datového typu*.

**Example:** adding differently typed inputs requires the operation's documented common-type rules. **Not the same as:** broadcasting shapes, autocast policy or preserving unlimited mathematical precision. **Related:** [dtype](#dtype), [autocast](#autocast), [broadcasting](#broadcasting).

### Publication {#publication}

Publication makes an explicitly selected value observable after checked execution. Synaptik separates user forward outputs, gradients, state updates and private status; aliasing can share storage without changing logical output order.

**Aliases:** published result/state update; CZ *zveřejnění výsledku/stavu*.

**Example:** a failed checked state transition must not replace session state or expose successful-looking outputs. **Not the same as:** every intermediate graph value or simply allocating a native buffer. **Related:** [ABI](#abi), [state](#state), [lease](#lease).

## Q

### Quantization {#quantization}

Quantization maps a range of values to a coarser discrete representation, often with scale/zero-point semantics. Synaptik's explicit low-precision floating dtypes and integer operations must not be described as a generic quantized-model import/execution subsystem.

**Aliases:** scaled/discrete numeric encoding; CZ *kvantizace*.

**Example:** storing FLOAT8 bits is not sufficient to implement an INT8 affine-quantized layer. **Not the same as:** every dtype cast, autocast or automatic support for external quantized ONNX models. **Related:** [dtype](#dtype), [FLOAT8](#float8), [precision](#precision).

## R

### Rank {#rank}

Rank is the number of axes in a shape. Synaptik scalar shape has rank zero; `[2,3,4]` has rank three.

**Aliases:** tensor order, ndim; CZ *řád tenzoru, počet os*.

**Example:** `[1]` is a rank-one single-lane vector, not a rank-zero scalar. **Not the same as:** matrix rank from linear algebra, axis extent or total element count. **Related:** [shape](#shape), [scalar](#scalar), [axis](#axis).

### Readback {#readback}

Readback materializes native/device values in host bytes. Synaptik requires explicit reads/snapshots/exports; ordinary per-step telemetry does not download all parameters.

**Aliases:** download, device-to-host transfer; CZ *stažení hodnot ze zařízení*.

**Example:** a bounded live state request downloads selected lanes at a coherent boundary. **Not the same as:** rendering a dtype/shape, copying a Java descriptor or automatic synchronization-free access. **Related:** [host](#host), [fence](#fence), [buffer](#buffer).

### Reduction {#reduction}

A reduction combines lanes along selected axes using a defined operation. Synaptik distinguishes sum/mean/max and dimension-retention choices with explicit shape/gradient behavior.

**Aliases:** aggregation over axes; CZ *redukce*.

**Example:** summing `[2,3]` over axis 1 yields `[2]`, or `[2,1]` when dimensions are retained. **Not the same as:** reshaping six values into two without arithmetic. **Related:** [axis](#axis), [mean](#mean), [loss](#loss).

### ReLU {#relu}

ReLU computes the nonnegative part of a value. Synaptik's frontend/AD contract defines its behavior including the chosen derivative convention at the boundary.

**Aliases:** rectified linear unit; CZ *usměrněná lineární jednotka*.

**Example:** `[-1,0,2]` maps to `[0,0,2]`. **Not the same as:** sigmoid, GELU or a probability normalization. **Related:** [activation](#activation), [GELU](#gelu), [gradient](#gradient).

### Reshape {#reshape}

Reshape changes logical indexing shape while retaining lane order/count under the operation's constraints. Synaptik records it symbolically and validates dimensions before concrete execution.

**Aliases:** shape reinterpretation; CZ *změna tvaru*.

**Example:** `[2,3]` can become `[6]` without changing the ordered six logical values. **Not the same as:** transposing rows/columns, broadcasting new values or proof that a native implementation must avoid every copy. **Related:** [shape](#shape), [transpose](#transpose), [layout](#layout).

### Residual {#residual}

A network residual adds a skip path to a transformed value; an AD residual is information saved for a reverse pass. Synaptik graph-region metadata can use the latter meaning independently of NN residual layers.

**Aliases:** skip connection, saved AD residual; CZ *reziduální spojení, uložená mezihodnota*.

**Example:** `x + block(x)` is a skip connection, while a captured branch can expose saved residual values for VJP. **Not the same as:** always an error vector or trainable state. **Related:** [transformer](#transformer), [VJP](#vjp), [IR](#ir).

### Resume {#resume}

Resume restores a full saved run's model/optimizer/RNG, source cursor, counters and controller state under compatible contracts. Studio keeps the saved execution profile unless explicitly changed.

**Aliases:** exact run continuation; CZ *obnovení běhu, pokračování ze snímku*.

**Example:** continue from the next committed sampler position after restoring momentum. **Not the same as:** `r` continuing a paused live owner, loading weights only, or fine-tuning on different data. **Related:** [checkpoint](#checkpoint), [sampler](#sampler), [phase](#phase).

### RNG — random number generation {#rng}

A pseudorandom generator deterministically evolves explicit state to produce random-looking values. Synaptik distinguishes model RNG state from source sampler randomness and host initialization seeds.

**Aliases:** PRNG, random stream/state; CZ *generátor pseudonáhodných čísel*.

**Example:** dropout state and data shuffling can be separate streams that both matter to continuation. **Not the same as:** one global Java random generator or a promise of identical results across all providers. **Related:** [seed](#seed), [state](#state), [sampler](#sampler).

### Runtime {#runtime}

A runtime owns the native execution context/devices and admits buffers, compiled programs and checked execution. Synaptik `Execution` borrows a caller-owned runtime; sessions/results must be cleaned up under its ownership rules.

**Aliases:** device runtime; CZ *běhové prostředí*.

**Example:** `Runtimes.open(RuntimeConfiguration.cpu("iree"))` explicitly opens the selected provider. **Not the same as:** the Java process, a compiler catalog query or a general extension host. **Related:** [backend](#backend), [device](#device), [lease](#lease).

## S

### Safe boundary {#safe-boundary}

A safe boundary is a point where state, publications and source progress are coherently committed and owner controls may be processed. Synaptik runner pause/stop/read/export commands use these boundaries.

**Aliases:** coherent batch/owner boundary; CZ *bezpečná hranice*.

**Example:** a queued state read sees a committed version rather than half an optimizer update. **Not the same as:** immediate interruption of an in-flight native call or every rendered frame. **Related:** [publication](#publication), [checkpoint](#checkpoint), [fence](#fence).

### Sampler {#sampler}

A sampler decides source order and maintains progress. Synaptik `BatchSourceState` stores kind/content identity, epoch/position and provider-versioned opaque payload; sources validate/restore it.

**Aliases:** data-order/cursor state; CZ *vzorkovač, stav výběru dat*.

**Example:** a shuffled run resumes the saved order, not a newly shuffled dataset at batch zero. **Not the same as:** merely a seed or copying source file paths. **Related:** [RNG](#rng), [resume](#resume), [dataset](#dataset).

### Scalar {#scalar}

A scalar has one logical value and no axes. Synaptik distinguishes scalar tensor shape from `[1]`, which has one axis.

**Aliases:** rank-zero tensor; CZ *skalár*.

**Example:** a fully reduced loss is often a scalar used as an autograd objective. **Not the same as:** every one-element tensor or a Java `ScalarValue` wrapper always being a Tensor. **Related:** [rank](#rank), [shape](#shape), [loss](#loss).

### Scan {#scan}

Scan iterates a body over a sequence with explicitly carried state and optional per-step outputs. Synaptik captures structured regions and recurrent models rather than unrolling every recurrence into UI objects.

**Aliases:** structured recurrence; CZ *sekvenční průchod, scan*.

**Example:** an RNN carries hidden state from one time position to the next. **Not the same as:** reading a dataset cursor or an unrestricted Java loop executed on the device. **Related:** [graph](#graph), [DAG](#dag), [layer](#layer).

### Scatter {#scatter}

Scatter places or combines updates at integer-indexed destinations under explicit collision/reduction semantics. Synaptik distinguishes it from gather and documents operation-specific shape/index/AD rules.

**Aliases:** indexed updates; CZ *zápis podle indexů*.

**Example:** adding multiple indexed contributions to one gradient location needs combination semantics, not an arbitrary “last write” assumption. **Not the same as:** mutating a symbolic Tensor's Java storage, or gather readout. **Related:** [gather](#gather), [operation](#operation), [gradient](#gradient).

### Schedule {#schedule}

A learning-rate schedule changes the rate according to declared progress. Synaptik captures schedule computation/state, while runtime plateau capability is an explicit additional contract.

**Aliases:** learning-rate schedule; CZ *plán rychlosti učení*.

**Example:** a warmup/cosine policy must be configured through the training API before the artifact is frozen. **Not the same as:** a Studio target-epoch field rewriting the optimizer graph, or native thread scheduling. **Related:** [learning rate](#learning-rate), [warmup](#warmup), [checkpoint](#checkpoint).

### Schema {#schema}

A schema declares required names/roles/descriptors or source ports. Synaptik `StateSchema` has canonical name order, exact static declarations and no duplicate names; payload compatibility is validated against it.

**Aliases:** typed declaration/contract; CZ *schéma*.

**Example:** changing `encoder/weight` from F32 `[2,3]` to F32 `[3,2]` is a schema change despite equal byte counts. **Not the same as:** numerical values, a loose label list or a physical allocation plan. **Related:** [state](#state), [descriptor](#descriptor), [checkpoint](#checkpoint).

### Seed {#seed}

A seed initializes a pseudorandom process. Synaptik makes seeds meaningful within particular host/model/sampler algorithms; exact Resume uses the full saved state, not just its starting seed.

**Aliases:** random initialization seed; CZ *semínko, počáteční stav generátoru*.

**Example:** a pipeline seed governs its shuffle recipe, separately from parameter initialization. **Not the same as:** complete sampler state or universal cross-backend bitwise reproducibility. **Related:** [RNG](#rng), [sampler](#sampler), [initialization](#initialization).

### ServiceLoader {#service-loader}

Java `ServiceLoader` discovers implementations of a declared service contract. Synaptik uses it for `RuntimeProvider` IDs/descriptors/opening.

**Aliases:** Java service-provider discovery; CZ *načítání poskytovatelů služeb*.

**Example:** a runtime-only provider JAR can add the `iree` descriptor to `Runtimes.catalog()`. **Not the same as:** a generic Studio extension registry, sandbox, hot reload or proof that native device admission will succeed. **Related:** [SPI](#spi), [backend](#backend), [extension](#extension).

### SGD {#sgd}

SGD updates weights in a descent direction estimated from batch gradients, optionally with captured momentum/decay variants. Synaptik training programs retain the chosen equations/options/state.

**Aliases:** stochastic gradient descent; CZ *stochastický gradientní sestup*.

**Example:** without auxiliary terms, subtract learning rate times gradient. **Not the same as:** Adam, compiler optimization or every batch necessarily causing an update under accumulation. **Related:** [optimizer](#optimizer), [momentum](#momentum), [step](#step).

### Shape {#shape}

A shape is the ordered list of axis extents, possibly with symbolic dimensions/expressions until specialization. Synaptik validates operation constraints and concrete runtime signatures.

**Aliases:** tensor dimensions/extents; CZ *tvar tenzoru, rozměry*.

**Example:** `[2,3]` has rank two and six lanes; `[3,2]` has the same count but a different shape. **Not the same as:** values, physical layout or dtype. **Related:** [rank](#rank), [axis](#axis), [specialization](#specialization).

### Sigmoid {#sigmoid}

Logistic sigmoid smoothly maps real scores into `(0,1)` in exact mathematics, with finite-precision saturation possible. Synaptik implements it as an explicit operation/layer with AD semantics.

**Aliases:** logistic activation; CZ *sigmoida, logistická funkce*.

**Example:** zero maps to one half. **Not the same as:** a multi-class softmax normalization or a complete binary loss function. **Related:** [activation](#activation), [softmax](#softmax), [loss](#loss).

### SiLU {#silu}

SiLU computes $x\,\sigma(x)$, where $\sigma$ is the logistic sigmoid. The NN factory delegates to the existing Tensor operation and its derivative.

**Aliases:** sigmoid linear unit, Swish with unit coefficient; CZ *sigmoidová lineární jednotka*.

**Example:** zero maps to zero, with derivative one half. **Not the same as:** sigmoid alone or the piecewise-linear hard-SiLU approximation. **Related:** [activation factories](../reference/nn/activation-transforms.md), [sigmoid](#sigmoid), [activation](#activation).

### Softmax {#softmax}

Softmax normalizes exponential scores along a selected axis. Synaptik's axis/shape/numerical contract matters for attention and classification.

**Aliases:** normalized exponential; CZ *softmax, normalizovaná exponenciála*.

**Example:** a row of logits becomes positive class weights summing approximately to one. **Not the same as:** elementwise sigmoid, class argmax or a guarantee that naive exponentiation is numerically safe. **Related:** [logits](#logits), [attention](#attention), [numerics](#numerics).

### Softplus {#softplus}

Softplus is $\log(1+\exp(x))$; its derivative is sigmoid. The NN composition evaluates the equivalent stable form $\max(x,0)+\log(1+\exp(-|x|))$, avoiding positive exponential arguments.

**Aliases:** smooth rectifier; CZ *hladká aproximace ReLU*.

**Example:** at zero the mathematical value is $\log 2$ and the chosen derivative is one half. **Not the same as:** softmax across an axis, or naive exponentiation that overflows for large positive finite values. **Related:** [activation factories](../reference/nn/activation-transforms.md), [ReLU](#relu), [sigmoid](#sigmoid), [numerics](#numerics).

### Specialization {#specialization}

Specialization resolves symbolic dimensions/constraints for concrete descriptors. Synaptik supports explicit shape bindings and bounded polymorphic execution variants.

**Aliases:** shape specialization, concrete variant; CZ *specializace*.

**Example:** a symbolic batch axis can compile variants for `[32,16]` and `[7,16]` when the declared program permits both. **Not the same as:** changing tensor semantics, unconstrained dynamic shapes or an unbounded global executable cache. **Related:** [shape](#shape), [capture](#capture), [lowering](#lowering).

### SPI — service provider interface {#spi}

An SPI is implemented by infrastructure providers rather than ordinary applications. Synaptik's runtime provider/compiler/client contracts connect native backends to the neutral API.

**Aliases:** provider contract; CZ *rozhraní poskytovatele služby*.

**Example:** `RuntimeProvider` declares a provider ID/capabilities and opens its native runtime. **Not the same as:** Studio application APIs or a general-purpose extension/plugin registry. **Related:** [API](#api), [ServiceLoader](#service-loader), [adding a backend](../backends/adding-backend.md).

### StableHLO {#stablehlo}

StableHLO specifies portable operation semantics used by current compiler stacks. Synaptik's shared emitter produces textual StableHLO with physical signature, publication and target metadata. Providers receive this module and compile it for their native runtimes.

**Aliases:** portable high-level tensor operation IR; CZ *stabilní vysokoúrovňová tensorová mezireprezentace*.

**Example:** stored logical IR is specialized and emitted as StableHLO before native compilation. **Not the same as:** a `.synmodel` format, native executable or universal device-support promise. **Related:** [official specification](https://openxla.org/stablehlo), [IR](#ir), [lowering](#lowering).

### Stack {#stack}

Stack combines identically shaped, same-dtype values by inserting an axis enumerating them in caller order. NN fork stacking follows the same tensor semantics.

**Aliases:** stacking tensors; CZ *skládání podél nové osy*.

**Example:** two `[2,3]` tensors stacked at axis zero produce `[2,2,3]`. **Not the same as:** concatenating existing axes, changing element order with reshape, or a sequence of layers called a network stack. **Related:** [merging](#merging), [concatenation](#concatenation), [axis](#axis).

### State {#state}

State contains named persistent values with roles/descriptors. Synaptik distinguishes exact detached `StateSnapshot`, owned device state and immutable telemetry; parameters, buffers, RNG and captured auxiliary slots must remain coherent.

**Aliases:** persistent model/training state; CZ *stav*.

**Example:** optimizer moments and running statistics can matter even when model weights look unchanged. **Not the same as:** every intermediate activation or a UI's selected tab. **Related:** [schema](#schema), [parameter](#parameter), [buffer](#buffer), [RNG](#rng).

### Step {#step}

A training batch step is one batch execution; an optimizer step is one parameter update. Synaptik's accumulation modes can consume multiple committed batches before an optimizer step.

**Uses:** optimizer step, training batch step; CZ *krok*.

**Example:** four accumulation microbatches produce four source commits but one update. **Not the same as:** an epoch, a trace event or an assumption that all counters advance together. **Related:** [batch](#batch), [accumulation](#accumulation), [epoch](#epoch).

### Stop-gradient {#stop-gradient}

Stop-gradient preserves a forward value while blocking its derivative contribution along that path. Synaptik treats differentiation semantics in the symbolic graph, not by deleting numerical execution.

**Aliases:** detach from differentiation; CZ *zastavení gradientu*.

**Example:** a target computed from model output can be held constant for one objective. **Not the same as:** closing native resources, copying bytes to host or pausing training. **Related:** [AD](#ad), [gradient](#gradient), [forward](#forward).

### Stride {#stride}

A spatial stride advances a convolution/pooling window; a memory stride maps logical index movement to addresses. Synaptik APIs state their axis/window conventions, while host/state payloads use dense row-major logical bytes.

**Aliases:** spatial step, memory stride; CZ *krok posunu, paměťový krok*.

**Example:** spatial stride two samples every second window origin. **Not the same as:** an optimizer step or arbitrary support for strided host tensor views. **Related:** [convolution](#convolution), [layout](#layout), [step](#step).

### Symbolic dimension {#symbolic-dimension}

A symbolic dimension describes an extent not yet fixed to a concrete nonnegative size, possibly constrained by shape expressions. Synaptik specializes these constraints using explicit bindings and actual descriptors.

**Aliases:** dimension variable/expression; CZ *symbolický rozměr*.

**Example:** a batch symbol can permit several concrete batch lengths while a feature extent remains fixed. **Not the same as:** a runtime numerical Tensor scalar, an axis index or permission for arbitrary incompatible shapes. **Related:** [shape](#shape), [specialization](#specialization), [descriptor](#descriptor).

## T

### Target {#target}

A target specifies where to compile or run, a value to differentiate with respect to, or a label for supervised learning, depending on context. `RuntimeConfiguration` selects provider, device and options; `StableHloTarget` describes lowering capabilities for a provider, device family and compilation profile.

**Uses:** compilation/device target, differentiation target, label; CZ *cílové zařízení, derivační cíl, cílová hodnota*.

**Example:** “gradient targets” are not `--backend cpu` or the label tensor. **Not the same as:** one interchangeable configuration field across these APIs. **Related:** [device](#device), [gradient](#gradient), [loss](#loss).

### Tensor {#tensor}

Mathematically a tensor is a structured multidimensional quantity; in this API `Tensor` is a symbolic expression with dtype, shape and provenance, **not storage**. Concrete values live in host/device containers.

**Aliases:** typed multidimensional value/expression; CZ *tenzor*.

**Example:** `Tensor.full([2,3], 2)` describes six twos but performs no native execution by itself. **Not the same as:** `HostValue`, `DeviceBuffer`, a Java multidimensional array or an eager numeric readback. **Related:** [shape](#shape), [dtype](#dtype), [capture](#capture).

### TopK {#top-k}

TopK selects the largest $k$ elements along an axis and returns both their sorted values and original INT64 coordinates. Floating value gradients follow the selected elements; index results are discrete.

**Aliases:** top-k selection; CZ *výběr k největších hodnot*.

**Example:** `[4,1,3]` with `k=2` returns values `[4,3]` and indices `[0,2]`. **Not the same as:** a values-only reduction or an implicitly differentiable ranking decision. The NN factory preserves both ports; fluent `topKValues` and `topKIndices` explicitly choose one. **Related:** [selection factories](../reference/nn/reduction-selection.md), [gather](#gather), [gradient](#gradient).

### Trace {#trace}

In Synaptik tracing records capture/lowering/native/run phase events and statistics. Graph construction/capture is described separately to avoid confusing telemetry with a second execution engine.

**Aliases:** telemetry/event trace, graph trace in other systems; CZ *trasování, záznam událostí*.

**Example:** Studio Trace shows phase timing/counters; overlapping durations must not be summed as wall time. **Not the same as:** an artifact, model graph diagram or compiler optimization profile. **Related:** [capture](#capture), [profile](#profile), [runtime](#runtime).

### Training {#training}

Training applies a captured loss/gradient/optimizer/state transition to data. Synaptik coordinates coherent state updates, source commits, validation/controllers and optional accumulation in its execution/run layers.

**Aliases:** learning; CZ *trénování, učení*.

**Example:** dropout RNG and normalization buffers can evolve alongside parameters. **Not the same as:** inference, UI draft editing or benchmarking a private model copy. **Related:** [optimizer](#optimizer), [loss](#loss), [safe boundary](#safe-boundary).

### Transformer {#transformer}

A transformer composes attention, normalization, residual paths and feed-forward transformations under explicit options. Synaptik factory models preserve descriptive kinds/options when available, but captured IR remains the execution truth.

**Aliases:** attention-based encoder/decoder block; CZ *transformer*.

**Example:** a decoder can combine causal self-attention and cross-attention. **Not the same as:** automatic tokenization, a pretrained language model download or one native kernel. **Related:** [attention](#attention), [decoder](#decoder), [vocabulary](#vocabulary).

### Transpose {#transpose}

Transpose reorders logical axes under the declared permutation. Synaptik represents it symbolically and leaves physical implementation decisions to lowering/providers.

**Aliases:** axis permutation; CZ *transpozice, permutace os*.

**Example:** `[2,3]` transposed becomes `[3,2]` with index correspondence preserved. **Not the same as:** reshaping by element count, dtype conversion or necessarily an immediate memory copy. **Related:** [shape](#shape), [layout](#layout), [matmul](#matmul).

## V

### Validation {#validation}

Training validation evaluates named metrics on a separate source under the evaluation program. Contract validation checks schema/progress/operation consistency. Synaptik uses both meanings explicitly.

**Aliases:** held-out evaluation, contract validation; CZ *validace, ověření*.

**Example:** a cold source-signature check is not a validation-accuracy measurement. **Not the same as:** parameter updates on the validation set or proof of generalization. **Related:** [metric](#metric), [preflight](#preflight), [data leakage](#data-leakage).

### Variance {#variance}

Variance measures squared spread around a mean, with population/sample conventions changing the divisor. Synaptik normalization/initialization APIs must be read with their particular axis/statistical convention.

**Aliases:** second central moment; CZ *rozptyl*.

**Example:** running BatchNorm variance is persistent buffer state, not an arbitrary sample-variance report. **Not the same as:** standard deviation or every squared-norm reduction. **Related:** [normalization](#normalization), [mean](#mean), [initialization](#initialization).

### Vector {#vector}

In ordinary API examples a vector is a one-axis tensor. Synaptik shape `[4]` denotes four lanes; mathematical row/column orientation is expressed through explicit axes/operations rather than inferred from a Java array.

**Aliases:** rank-one tensor; CZ *vektor*.

**Example:** a feature vector of length four can broadcast across a `[batch,4]` input. **Not the same as:** a scalar `[ ]`, a `[1,4]` matrix or a native SIMD vector instruction. **Related:** [tensor](#tensor), [rank](#rank), [broadcasting](#broadcasting).

### VJP — vector–Jacobian product {#vjp}

A VJP propagates output cotangents to input cotangents without constructing the full Jacobian. Synaptik's symbolic reverse rules implement this central AD operation.

**Aliases:** reverse-mode pullback; CZ *součin vektoru s Jacobiho maticí*.

**Example:** for scalar loss and seed one, a VJP yields the ordinary parameter gradient. **Not the same as:** a forward-mode Jacobian–vector product or multiplying two model outputs elementwise. **Related:** [cotangent](#cotangent), [Jacobian](#jacobian), [notation](notation.md#derivatives).

### VMFB — IREE virtual-machine flatbuffer module {#vmfb}

VMFB is IREE's compiled module container used with its VM/runtime and target executables. Synaptik's IREE provider produces/loads it during native compilation.

**Aliases:** IREE bytecode module/container; CZ *flatbuffer modul virtuálního stroje IREE*.

**Example:** a portable logical artifact is recompiled into VMFB for an admitted IREE target. **Not the same as:** a Java class file, StableHLO source, universal executable across all devices or a resumable `.synmodel`. **Related:** [IREE](#iree), [HAL](#hal), [executable](#executable).

### Vocabulary {#vocabulary}

A vocabulary assigns stable IDs to tokens/special symbols. Synaptik text pipelines and embedding sources depend on exact mapping compatibility; equal vocabulary sizes alone are insufficient.

**Aliases:** token-to-ID mapping; CZ *slovník, mapování tokenů*.

**Example:** swapping IDs for two words changes every affected embedding lookup. **Not the same as:** raw text, tokenization algorithm alone or an embedding matrix's numerical values. **Related:** [embedding](#embedding), [pipeline](#pipeline), [resume](#resume).

## W

### Warmup {#warmup}

Benchmark warmup executes disposable work before timing steady-state samples; learning-rate warmup increases the rate under a captured schedule. Synaptik uses both contexts and keeps them separate.

**Aliases:** benchmark warmup, learning-rate warmup; CZ *zahřátí, rozběh*.

**Example:** autotuning warmups must not advance the user's training state, while scheduled warmup is part of real training. **Not the same as:** compilation time being free or resetting optimizer progress. **Related:** [autotuning](#autotuning), [learning rate](#learning-rate), [profile](#profile).

### Weight decay {#weight-decay}

Weight decay reduces parameter magnitude under an optimizer-specific rule; coupled L2 penalties and decoupled decay are not generally identical for adaptive optimizers. Synaptik captures the chosen optimizer/group equations.

**Aliases:** parameter decay, regularization-related update; CZ *útlum vah*.

**Example:** a parameter group may give bias a different decay policy from matrix weights. **Not the same as:** reducing the learning rate, dropout or automatically adding a loss penalty in every optimizer. **Related:** [optimizer](#optimizer), [group](#group), [hyperparameter](#hyperparameter).

## X

### XLA {#xla}

XLA compiles tensor programs for admitted native devices. Synaptik's XLA provider uses PJRT and explicit runtime configuration; direct CLI defaults retain XLA/CPU/0 for compatibility.

**Aliases:** Accelerated Linear Algebra compiler; CZ *překladač XLA*.

**Example:** CPU and experimental Metal have distinct packaging/option/support constraints. **Not the same as:** the whole Synaptik framework, StableHLO itself or a required backend for cold artifact inspection. **Related:** [XLA guide](../backends/xla.md), [official XLA](https://openxla.org/xla), [PJRT](#pjrt).

## Related topics

- [Mathematical notation](notation.md)
- [Frontend reference](../reference/frontend/index.md), [NN reference](../reference/nn/index.md), [API reference](../reference/api/index.md)
- [Architecture](../architecture/index.md), [backends](../backends/index.md)
- [Studio user guide](../extensions/studio.md), [public API boundary](../extensions/public-api.md)
