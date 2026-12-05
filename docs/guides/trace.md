<!-- docusaurus
title: Tracing capture, compilation, and execution
sidebar_position: 9
-->

# Tracing capture, compilation, and execution

Read [execution](execution.md) first. A [trace](../appendix/glossary.md#trace) describes work at explicit boundaries; it is not a hidden profiler that downloads all values. `Execution.on(runtime, trace)` supplies the context used for capture and lowering. Native compilation, transfers, and execution use the runtime's own context. Supply the **same** context at both creation points to observe the complete path.

<ApiExample file="TrainingExamples.java" region="tracing" />

`RunTrace` aggregates synchronously into per-phase counters without per-event allocation in its accumulator. Taking a snapshot allocates detached immutable statistics. Each `PhaseStats` reports phase, event count, accumulated elapsed nanoseconds, transfer bytes, failures, rejections, and compilation cache hits. Counters saturate rather than wrapping. Negative event durations and transfer-byte values contribute zero. Compilation cache hits count only compilation payloads explicitly marked `HIT`; they are not inferred from short elapsed time.

```mermaid
sequenceDiagram
  participant Caller
  participant Capture
  participant Runtime
  participant Sink as Trace sink
  Caller->>Capture: Build/capture graph
  Capture-->>Sink: Capture span
  Caller->>Runtime: Lower and compile
  Runtime-->>Sink: Lower/compile spans
  Caller->>Runtime: Upload inputs
  Runtime-->>Sink: Transfer spans
  Caller->>Runtime: Execute
  Runtime-->>Sink: Execution span
  Caller->>Runtime: Explicit loss/result readback
  Runtime-->>Sink: Transfer spans
```

## Durations are not additive wall time

An outer phase can contain inner phases. If capture covers differentiation and structural capture, those nested activities are not independent sequential costs. Summing all phase times double-counts overlap. For phase $p$, the aggregate is $T_p=\sum_i \Delta t_{p,i}$, where $\Delta t_{p,i}$ is one reported elapsed duration; total run wall time is a different measurement. The active time in `RunProgress` also has its own scope: the runner measures batch work and does not turn a paused interval into numerical work time.

A failure is not the same as rejection. Rejection means admission did not accept an operation; a failure can occur after work started, including after a state commit. Read [training transaction semantics](training.md#state-and-optimizer-acceptance-are-different-transactions) before assuming that an error event means the optimizer did not advance. A nonfinite-gradient loss-scaling skip is a successful execution with a rejected **optimizer update**, not necessarily a thrown error or a trace rejection event.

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
