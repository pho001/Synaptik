<!-- docusaurus
title: Tracing capture, compilation, and execution
sidebar_position: 9
-->

# Tracing capture, compilation, and execution

To see where time or transfers occur, attach the same [trace](../appendix/glossary.md#trace) context to both the runtime and `Execution.on(runtime, trace)`. The facade uses it for capture and lowering; the runtime uses its own context for native compilation, transfers and execution. Tracing observes these boundaries; it does not download all values.

**Execution excerpt.** With the [SDK and XLA CPU backend installed](../start/install-sdk.md), run the [one-shot calculation](execution.md#choose-the-execution-level) with a shared `TraceStatistics`. The result is `13`, and a detached snapshot reports phase counts.

<ApiExample file="TrainingExamples.java" region="tracing" />

`TraceStatistics` aggregates synchronously into per-phase counters without per-event allocation in its accumulator. Taking a snapshot allocates detached immutable statistics. Each `PhaseStats` reports phase, event count, accumulated elapsed nanoseconds, transfer bytes, failures, rejections, and compilation cache hits. Counters saturate rather than wrapping. Negative event durations and transfer-byte values contribute zero. Compilation cache hits count only compilation payloads explicitly marked `HIT`; they are not inferred from short elapsed time.

```mermaid
sequenceDiagram
  participant Caller
  participant Capture
  participant Lowering as StableHloLowering
  participant Runtime
  participant Sink as Trace sink
  Caller->>Capture: Build/capture graph
  Capture-->>Sink: Capture span
  Caller->>Lowering: Specialize and lower
  Lowering-->>Sink: Specialize/lower spans
  Caller->>Runtime: Compile lowered program
  Runtime-->>Sink: Compile span
  Caller->>Runtime: Upload inputs
  Runtime-->>Sink: Transfer spans
  Caller->>Runtime: Execute
  Runtime-->>Sink: Execution span
  Caller->>Runtime: Explicit loss/result readback
  Runtime-->>Sink: Transfer spans
```

## Durations are not additive wall time

An outer phase can contain inner phases. If capture covers differentiation and structural capture, those nested activities are not independent sequential costs. Summing all phase times double-counts overlap. For phase $p$, the aggregate is $T_p=\sum_i \Delta t_{p,i}$, where $\Delta t_{p,i}$ is one reported elapsed duration; total run wall time is a different measurement. The active time in `RunProgress` also has its own scope: the runner measures batch work and does not turn a paused interval into numerical work time.

A failure is not the same as rejection. Rejection means admission did not accept an operation; a failure can occur after work started, including after a state commit. See [training state and acknowledgement](training-run.md#loss-optimizer-updates-and-source-acknowledgement) before assuming that an error means the optimizer did not advance. A nonfinite-gradient loss-scaling skip rejects the **optimizer update**, not the whole execution.

## Trace callbacks run inside execution

Sinks are synchronous observers and must be quick. Do not perform session mutation, native reentry, blocking UI work, or state download from a trace callback. Runtime access rules still apply, including rejection of reentrant mutation. Queue UI/control work through the runner's [safe-boundary APIs](../reference/execution/runners.md) and sample detached snapshots from another thread instead. A trace is not authorization to inspect hidden device memory.

## Interpreting common observations

- Repeated one-shot `compute` calls can compile repeatedly: the facade has no extra executable cache. Compile a function or session for deliberate reuse.
- A new concrete polymorphic signature can lower/compile once, while a cache hit reuses a retained specialization. Eviction can cause later recompilation.
- Device `TrainingSession.step` does not implicitly download loss or all weights. `run`, runner scalar telemetry, explicit snapshots, exports, and slices introduce distinct transfers.
- Inference from a training session projects leased state; a projection is not itself a host weight download.
- Autotuning opens private runtimes and performs warmups and measured host-to-host calls. Those events do not describe optimizer progress in the eventual user run.

## Related topics

[Execution](execution.md), [training](training.md), [runners](../reference/execution/runners.md), [backend architecture](../backends/index.md), [Studio](../extensions/studio.md).
