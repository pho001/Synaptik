<!-- docusaurus
title: State and persistence API
sidebar_position: 1
-->

# State and persistence API

Choose what must survive the save: exact named values, a runnable logical program, or a full run with its acknowledged data position. None of these formats preserves Java frontend identity or native executable addresses. See [save/load/resume](../../guides/persistence.md) and [tensor/host/device ownership](../../guides/tensors-and-state.md) for examples.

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

| Goal | Use | What restore requires |
|---|---|---|
| Keep or transfer exact named values | [`StateSnapshot`](state.md); [`Checkpoint`](formats.md) for a SYNSTATE file | The exact expected state schema. The file has no program or source cursor. |
| Reopen a model for inference or restore a captured training program and its state | [`ModelArtifact` and `Artifacts`](artifacts.md) for a SYNMODEL file | A compatible runtime to execute the stored logical program. The artifact has no acknowledged source position. |
| Continue a data-driven training run | [`RunCheckpoint` and `RunCheckpoints`](runs.md) for a SYNAPRUN file | Compatible sources and target runtime. The file adds acknowledged cursors and run/controller progress, not the dataset or its callbacks. |

**Wire versions:** SYNSTATE writes V1. SYNMODEL starts at V5 or V6 and selects a later version through V20 when the program requires it. SYNAPRUN writes V7. See [formats](formats.md) for model and value admission and [run formats](runs.md#current-and-imported-formats) for run imports. Decoding uses allowlisted program types and validates model semantics.

## Related topics

[Data reference](../data/index.md) · [Training](../../guides/training.md) · [Execution](../../guides/execution.md) · [Graph architecture](../../architecture/index.md) · [NN reference](../nn/index.md) · [Generated Java API](../api/index.md) · [Glossary](../../appendix/glossary.md)
