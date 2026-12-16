<!-- docusaurus
title: Execution and value ownership
sidebar_position: 5
-->

# Execution and value ownership

Use one-shot execution to get a detached result, a compiled function to reuse code, or a session to keep model state resident. You need an installed [backend](../backends/index.md) to execute; see [symbolic tensors](../reference/frontend/index.md) and [models](../reference/nn/index.md) for graph construction. A `Tensor` is an expression, not storage. `Execution.on(runtime)` borrows the runtime: it neither closes it nor adds an implicit executable cache. Bind concrete inputs as detached `HostValue`s or runtime-owned `DeviceBuffer`s.

```mermaid
flowchart LR
  T[Tensor expressions] --> C[Capture once]
  C --> L[Lower with concrete shapes]
  L --> P[Compiled function lease]
  H[HostValue immutable bytes] -->|explicit upload| B[DeviceBuffer lease]
  B --> P
  P --> R[Owned result publications]
  R -->|explicit download| H2[Detached HostValue]
  M[Named state] --> S[Inference or training session]
  P --> S
```

## Choose the execution level

| Need | Entry point | Ownership and reuse |
| --- | --- | --- |
| One host calculation | `compute(output, bindings)` or list overload | Temporary upload/code/results are closed; detached result survives runtime closure |
| One host gradient calculation | `backward(loss, targets, bindings)` | Objective plus gradients in target order; no gradient attachment to inputs |
| Repeated fixed-shape device computation | `function(outputs).inputs(inputs).compile()` | Caller owns compiled function, input buffers, and returned result |
| Several concrete shapes | `compilePolymorphic()` or bounded overload | One capture, bounded concrete specialization cache |
| Frozen model inference | `inference(model)...compile()` | Session owns state/code; runtime and argument buffers remain borrowed |
| Mutable training state | `training(model)` or `training(step)` | Session owns successive complete state versions; see [training](training.md) |
| Saved program | `load(artifact)` or path/limits overload | Compile inference projection or full training continuation |

Outputs and inputs may be varargs or lists where offered; order is ABI order, not a set. `function(...).gradients(targets...)` differentiates its sole scalar output. The explicit overload `gradients(loss, targets)` chooses a separate objective while preserving requested forward publications. `inputs(...)` declares explicit ABI leaves, including intentionally unused ones. Missing required leaves reject. For host one-shot calls, binding keys are input-leaf tensor identities; descriptors and counts must match rather than being implicitly cast or broadcast.

Borrowed device buffers must belong to the runtime and to the device selected for execution. For example, an XLA buffer from another device ordinal on the same runtime is rejected, not copied implicitly.

**Execution excerpt: one shot.** With the [SDK and XLA CPU backend installed](../start/install-sdk.md), pass `[2, 3]` and read back squares `[4, 9]`, sum `13` and gradient `[4, 6]`.

<ApiExample file="TrainingExamples.java" region="oneShotComputeAndBackward" />

**Execution excerpt: reuse.** On XLA CPU, a frozen model returns `6` for input `3` with weight `2`. A compiled function reuses one capture for two concrete input lengths, returning sums `13` and `14`.

<ApiExample file="TrainingExamples.java" region="inferenceAndFunctions" />

## Detached host values

**Host-only excerpt.** Check shape and carrier bits by reading back detached values; no runtime is needed.

<ApiExample file="TrainingExamples.java" region="hostValues" />

`HostValue` owns immutable dense row-major bytes in native byte order, paired with a fully concrete descriptor. It does not retain its original array, arena, input stream, model, or runtime. `copyOf` copies exact bytes from an array or segment; its descriptor fixes dtype and byte count. `readFrom` consumes exactly the required bytes and optionally swaps bytes *within lanes* from a supplied byte order; it never converts dtype. BOOL raw imports require canonical 0/1 bytes. A value fits at most `Integer.MAX_VALUE - 8` bytes; larger transfers use low-level runtime APIs.

`floats`, `doubles`, `ints`, and `longs` preserve exact carrier bits with an explicit shape. Their array accessors reject a mismatching logical dtype instead of converting. `data()` exposes a read-only segment; `toByteArray()` returns a copy. `fromNestedArray` accepts rectangular primitive arrays: float/double/int/long infer F32/F64/I32/I64, short is **raw BF16 bits**, and byte/boolean infer BOOL (nonzero byte normalizes to one). Ragged, boxed, char, null-child, and Object arrays reject. The dtype overload converts after import according to explicit tensor conversion rules; it does not reinterpret short as ordinary signed integers.

`range` has integral and floating overloads; both are end-exclusive and reject zero/wrong-direction steps and equal bounds. Integral grids keep exact long arithmetic before conversion. Floating grids require finite arguments, use `Math.fma(index, step, start)` after the first sample, and exclude rounded endpoints before destination narrowing. `randomNormal`, `randomUniform`, `randomInt`, and `randomBernoulli` each create a fresh seeded `java.util.Random`; this is host preparation, not the graph RNG stream. Their complete parameters and rounding limits are in [host-value reference](../reference/execution/host-values.md). `stack` copies equal-descriptor samples while prepending a batch axis; its descriptor overload reuses a cached declared batch descriptor.

## Inference sessions

`inference(model).initialState(values)` overrides model initialization with exact inference state. `initializeOnDevice()` evaluates fresh symbolic initializers once, with supplied/restored values taking precedence. `shapes(bindings)` fixes named dimensions before lowering. Compilation captures `ForwardMode.INFERENCE`; it does not change a mutable model mode. `infer(deviceInputs)` returns an owned `StatefulResult`; `run(hostInputs)` uploads, executes, downloads detached values, and closes temporaries. Snapshot/restore are explicit transfers, and restore requires the exact inference schema. `artifact()` and `save(path[, limits])` preserve an inference-only frozen program and values.

For a training session, `infer` projects current model state through independently retained device leases; it does not snapshot/download weights or run optimizer updates. `evaluate` runs separately captured INFERENCE-mode metric publications. A prebuilt `TrainingStep` needs a supplied read-only inference graph for inference/artifact export and an evaluation program for validation. Those graphs must not update state and must use exact subsets of the training state schema.

## Shape polymorphism is specialization

`compilePolymorphic()` uses a default bound of eight; overloads accept a positive maximum. Inference/training builders also offer `polymorphic([maximum])` and convenience compile methods. A polymorphic function infers concrete bindings from descriptors, validates consistency with fixed bindings, and caches concrete lowered/compiled programs. The cache is bounded and evicts leases; it is not a dynamically shaped native executable. Inference/training share one logical current state across specializations, so changing a batch/sequence width must not reinitialize optimizer or model state. State shapes themselves remain concrete. Runners can automatically enable bounded specialization when their declared source signatures require it.

Repeated inference calls with a cached signature reuse the compiled variant without specializing or lowering again. An uncached descriptor-only signature is checked and compiled before the host inputs are uploaded.

Some graphs also compute shapes from **input values**, not just descriptors. The polymorphic path can execute a prelude to obtain these operands; their values are part of the specialization key. Two inputs with identical descriptors can therefore need different compiled variants. Fixed `FunctionBuilder.compile()` rejects graphs that need runtime shape or region execution.

`validateInputDescriptors` and `validateEvaluationInputDescriptors` are cold admission checks on a training session: they compile nothing and change no state. `Execution.validateInputs(program, phase, actual)` checks the same public ABI without a session and returns the inferred bindings. Use `Execution.Phase.EVALUATION` for validation targets; the training graph can declare different targets. Shape values themselves are checked during execution. Apply data-derived bindings with `ArtifactBuilder.constrainShapes(bindings)` to keep them out of exports. See [shape and capture architecture](../architecture/index.md).

**Execution excerpt.** On XLA CPU, run batches of widths `1` and `2` in one training session. The same scalar weight moves from `2` to `1.5` and then to `0.75`; inference sees the committed `0.75`.

<ApiExample file="TrainingExamples.java" region="polymorphicTraining" />

## Exports, detection, and inspection

Training `artifact()`/`save()` includes full optimizer, accumulation, scaler and schedule state plus its frozen program; `inferenceArtifact()`/`saveInference()` projects away state unused by inference. `snapshot()` is full values only, while `modelSnapshot()` excludes training auxiliary slots. These distinctions determine whether optimization can continue exactly.

`StoredDocumentKind.detect(path)` distinguishes model artifacts, run checkpoints, and unknown magic using public bounded header probes; it does not deserialize or prove checksum validity. `ArtifactPaths.sameTarget(a,b)` resolves target aliases for overwrite protection. Never classify by filename extension alone. See [persistence](persistence.md).

**Filesystem excerpt.** Check target identity before overwriting an artifact; matching path targets are not evidence of valid artifact contents.

<ApiExample file="TrainingExamples.java" region="pathIdentity" />

`readState(name, offset, count)` reads at most 256 contiguous flattened row-major lanes, allowing zero count, without a training forward or full state readback. Offset/count are element lanes, not bytes; source shape and dtype remain in `StateSlice.descriptor()`, while its `values()` is a rank-one detached value. Live slices carry the session commit sequence; `StateSlice.from(snapshot,...)` has no live version. Runner reads queue the same operation at safe boundaries.

## Current measured runtime selection

`RuntimeOptimization` is an explicit preparation facility, not an automatic behavior of every `Execution`. It measures detached representative batches on a **private** artifact state and opens/closes candidate runtimes. It never advances the user's source cursor or live training session. `Workload` contains the frozen model, 1–64 representative batches, training/inference mode, positive accumulation window, stable source identity, and optionally up to 64 validation batches (training only). Include all relevant concrete signatures when comparing realistic preparation costs.

`Settings(autotuning,budgetSeconds,refresh)` uses a 1–3600 second budget. `AUTO` and `OFF` do not enumerate additional compiler tuning profiles; automatic provider/device requests may still benchmark available default targets. `ON` also considers advertised extra profiles and rejects unsupported targets with none. An explicit concrete target normally keeps its compilation path without measurement unless `ON` or refresh requests it. The budget gates **additional** candidates; it is not a hard timeout that cancels an ongoing native compilation or skips all default candidates.

**Configuration excerpt.** Compare the tuning settings without opening a runtime, compiling or measuring.

<ApiExample file="TrainingExamples.java" region="runtimePolicies" />

```mermaid
flowchart TD
  R[Requested target + workload fingerprint] --> K{Reusable saved or disk profile?}
  K -->|Yes, not refresh| U[Return selected target, cached=true]
  K -->|No| E[Enumerate installed compatible targets]
  E --> B[Private compile, warmup, five timed samples]
  B --> S[Choose lowest median time]
  S --> O[Return target and detached provenance]
  O --> C[Caller opens selected runtime]
```

Selection performs two warmup traversals and five measured traversals, choosing the median per-batch host-to-host time. Training includes the configured accumulation mode and real stateful updates on the private state; inference includes upload/download. Validation signatures are prepared before training measurements, not included as an epoch-weighted validation benchmark. These timings are not kernel-only throughput or a guarantee for every future batch.

`select(requested,settings,workload,saved,cacheDirectory,cancelled,progress)` reuses a matching profile unless refresh is set, records attempted candidates and diagnostics, and may cache selection properties. A null cache directory disables disk cache. Cancellation is checked between work items and does not guarantee interruption of in-progress native work. No successful candidate is an error, not an invented fallback.

`restore(...)` reuses a compatible saved selection or rejects without retuning. For a legacy checkpoint with no measured selection, it can reuse an explicitly recorded concrete target without benchmarking. `savedSelection` extracts recorded selection; `describe` and result `describe()` produce readable provenance.

`RuntimeTransition.verify(previous,selected,workload,cancelled,progress)` is an explicit bounded compatibility probe for changing a training execution target. It first verifies exact restored bytes, then compares losses and every final state lane after private updates. Integer/BOOL comparisons are exact; floating comparisons use dtype-specific absolute-plus-relative tolerances reported in the result. A missing previous runtime is explicitly recorded as “reference unavailable”; selected-target failures and mismatches abort. This is not a proof of future numerical equivalence, and it leaves original checkpoints/cursors untouched. See [Studio execution controls](../extensions/studio.md), [profiles/backends](../backends/index.md), and [precision](precision.md).

**Execution excerpt.** With XLA CPU installed, select an explicit target with tuning off, then restore its recorded selection. A subsequent compatibility probe updates private state only; the original artifact still holds weight `2`.

<ApiExample file="TrainingExamples.java" region="runtimeSelection" />

## Related topics

- [Training guide](training.md), [execution API families](../reference/execution/index.md)
- [Runner safe boundaries](../reference/execution/runners.md), [trace guide](trace.md)
- [Persistence](persistence.md), [data](data.md), [backend providers](../backends/index.md)
