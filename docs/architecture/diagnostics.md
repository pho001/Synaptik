<!-- docusaurus
title: Diagnostic tracing versus graph capture
sidebar_position: 8
-->

# Diagnostic tracing is not graph capture

“Tracing” can mean recording a program in other systems. In Synaptik, **GraphCapture builds a logical program**, while the dependency-free `trace` module reports completed diagnostic work. Read [the lifecycle](lifecycle.md) for the program transformations and [the trace guide](../guides/trace.md) for consumer configuration.

## Separate data and lifetimes

| Capture | Diagnostic trace |
|---|---|
| Traverses symbolic dependencies | Observes a phase that already performs work |
| Produces Graph/regions/publication metadata | Produces value-only TraceEvent records |
| Input to specialization/lowering | Input to a user-owned observer |
| Preserves mathematical semantics | Contains IDs, elapsed timing, counts/status/failure text |
| Can be saved by the logical artifact layer | Is not a model artifact or resume checkpoint |
| Contains no native resources | Events also contain no buffers/code leases |

A trace of capture does not contain every mathematical operation's runtime values. A graph is not a timeline of kernel execution. Neither implies that host readback or synchronization has occurred beyond what the underlying public operation promises.

<ApiExample file="GraphExamples.java" region="traceDiagnostics" />

The sink receives one completed CAPTURE event for this successful capture. The selected phase filter excludes other phases. This fragment does not compile or execute `x*x`, and its event is not a numerical value of that expression.

## Explicit context and correlation

TraceContext carries a sink, phase filter and diagnostic correlation identity. Pass the same context explicitly across supported boundaries to correlate work; no thread-local ambient capture mode exists. TracePhase covers capture, specialization, lowering, compilation, transfer and execution. TraceEvent combines trace/operation/parent correlation IDs, phase, start/elapsed timing, outcome, optional typed payload and optional detached failure information.

```mermaid
flowchart LR
  C[Shared explicit TraceContext] --> CAP[Capture span]
  C --> SPEC[Specialization span]
  C --> EMIT[Lowering span]
  C --> COMP[Compile/cache span]
  C --> TRANS[Completed transfer span]
  C --> EXEC[Checked execution span]
  CAP --> S[TraceSink]
  SPEC --> S
  EMIT --> S
  COMP --> S
  TRANS --> S
  EXEC --> S
  S --> UI[Logging / metrics / UI projection]
```

Arrows from phases to the sink are observations, not dataflow edges of the captured tensor graph. Parent IDs are diagnostic nesting hints explicitly supplied by callers, not NodeId or ValueId identifiers. Operation IDs cannot be used to bind a graph input or recover a device buffer.

TraceSpan represents one enabled in-progress observation. Callers finish it with a success payload, a failure, or a rejected attempt carrying both a payload and failure snapshot when the underlying work actually completes. Completion is idempotent: the first completion wins. TraceCacheStatus describes cache reuse in compilation payloads. Sink timing is synchronous with event emission, so observers should enqueue or summarize quickly instead of performing blocking I/O or reentering the same runtime.

This instrumentation-only example initializes every phase, payload kind and completion outcome. Its synthetic IDs and explicit event replay demonstrate the diagnostic API; they do not claim that compilation, transfer or execution took place. A real producer completes each span only after its corresponding work has completed.

<ApiExample file="GraphExamples.java" region="traceLifecycle" />

## Disabled and failing observers

An excluded/disabled phase creates no span/event and does not read the clock or allocate an operation ID. `TraceContext.start` therefore returns null for excluded phases; instrumentation checks for null rather than creating dummy spans. Disabling diagnostics does not disable validation or execution.

Sink RuntimeExceptions are warning-isolated so a broken logger does not replace successful capture/execution or obscure the original operation failure. Fatal Errors propagate. This policy is not a guarantee against all possible observer side effects: the observer must still avoid blocking, resource mutation and runtime reentrancy. A failure event contains detached diagnostic type/message information rather than retaining an arbitrary Throwable object graph.

## Where instrumentation belongs

Capture reports the requested preparation/capture unit, including automatic derivatives requested through its facade. Specialization and shared emission report their own transformations. Providers report native compilation/cache outcomes, completed transfers and checked execution. A context passed only to Execution's frontend orchestration does not automatically reconfigure a runtime that was opened with another diagnostic context; configure both boundaries deliberately as their public APIs require.

Use diagnostic payload counts to understand work and compare program stages, not as a permanent graph wire format. Tests should assert that enabling tracing leaves graph identities/numerics unchanged, filters suppress excluded events, sink RuntimeExceptions do not change operation outcomes, and genuine underlying failures remain visible.

## Related topics

- [Trace user guide](../guides/trace.md) and [execution guide](../guides/execution.md)
- [Capture publications](capture-specialization-state.md)
- [Backend diagnostics](../backends/index.md)
- [Trace API/Javadocs](../reference/api/index.md)
