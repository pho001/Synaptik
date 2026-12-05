<!-- docusaurus
title: State and persistence API
sidebar_position: 1
-->

# State and persistence API

Synaptik persists logical declarations and exact current values, not Java frontend identity or native executable addresses. Read [save/load/resume](../../guides/persistence.md) and [tensor/host/device ownership](../../guides/tensors-and-state.md) before choosing a boundary.

```mermaid
flowchart LR
  D[StateEntry + StateSchema] --> S[StateSnapshot]
  S --> V[Checkpoint: SYNSTATE]
  G[ModelProgram and frozen graphs] --> A[ModelArtifact]
  S --> A
  A --> M[Artifacts: SYNMODEL]
  A --> R[RunCheckpoint]
  C[Source cursor + run/controller progress] --> R
  R --> F[RunCheckpoints: SYNAPRUN]
```

| Family | Public API | Reference |
|---|---|---|
| Named raw state | `StateRole`, `StateEntry`, `StateSchema`, `StateSnapshot` | [State](state.md) |
| Logical program/artifact | `ModelProgram`, `TrainingProgram`, `EvaluationProgram`, `ModelArtifact`, `Artifacts`, `ArtifactLimits` | [Artifacts](artifacts.md) |
| Value wire I/O | `Checkpoint`, `CheckpointLimits` | [Formats and exact overloads](formats.md) |
| Coherent training run | Execution-layer `RunCheckpoint`, `RunCheckpointLimits`, `RunCheckpoints`, source state | [Runs](runs.md) |

SYNSTATE writes V1, SYNMODEL writes V5 or V6, and SYNAPRUN writes V7. See [formats](formats.md) for the supported historical layouts. Program decoding uses a fixed list of types and validates model semantics during admission.

## Related topics

[Data reference](../data/index.md) · [Training](../../guides/training.md) · [Execution](../../guides/execution.md) · [Graph architecture](../../architecture/index.md) · [NN reference](../nn/index.md) · [Generated Java API](../api/index.md) · [Glossary](../../appendix/glossary.md)
