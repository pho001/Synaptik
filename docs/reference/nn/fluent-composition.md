<!-- docusaurus
title: Fluent sequential and branched composition
-->

# Fluent sequential and branched composition

A ModelBuilder fork sends one activation to multiple branches and merges their outputs. See [reusable branching factories](branching.md) for standalone composition and [conditional/loop models](structured.md) for structured control flow.

## Sequential and branched construction

<ApiExample file="FluentLayerExamples.java" region="fluentFork" />

Both branches consume the same activation, and concatenation preserves declaration order. The final `Linear` returns logits, not probabilities. Unlike [conditional execution](structured.md), all branches contribute. A callback branch inherits the incoming dtype and shape unchanged: even a scalar reduction or explicit cast before the fork is not treated as a new external input boundary.

<ApiExample file="FluentLayerExamples.java" region="branchConfigured" />

<ApiExample file="FluentLayerExamples.java" region="branchExisting" />

| Branch overload | Build and state behavior |
| --- | --- |
| `branch(name, callback)` | Receives a fresh builder at each outer build and inherits the final outer precision, seed and initialization defaults. The pure callback must not retain or later mutate that builder. |
| `branch(name, model)` | Reuses the child and its canonical state identities. |

Both need compatible precision and exactly one public input and output. Use standalone `Merging` for common multi-input tuples. Updates flow in declaration order; a fork does not introduce Java threads, hidden RNG or a mutable registry.

A fork name scopes its state paths. Named initialization overrides may target the group, a callback branch, or a nested named parameterized step, for example weights("features/left/projection", initializer). Unmatched names still fail rather than being silently ignored. Branch-local explicit configuration can override inherited defaults; a branch may not change the final precision policy. Fresh outer builds create fresh automatic state leaves, while explicitly reused child Models retain their identities.

An open fork must be merged before appending another parent step, naming another step or building. A closed fork handle cannot append branches or merge again. Branch names must be distinct and every fork requires at least two branches. The merge endings are:

- concat(axis): join an existing axis; all other extents and dtype match.
- add(): exact-descriptor elementwise sum, without broadcasting.
- multiply(): exact-descriptor elementwise product, without broadcasting.
- stack(axis): insert a new axis; all branch output descriptors match.

<ApiExample file="FluentLayerExamples.java" region="branchAdd" />

<ApiExample file="FluentLayerExamples.java" region="branchMultiply" />

<ApiExample file="FluentLayerExamples.java" region="branchStack" />
