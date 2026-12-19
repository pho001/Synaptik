<!-- docusaurus
title: Advanced ONNX graphs
-->

# Advanced ONNX graphs

Use these features when a model describes its own training phases or differentiates a graph. These are native Synaptik execution paths, not a way to turn an arbitrary imported inference graph into a Studio training plan.

## Graph-defined training

1. **Open the saved state.** `Execution.on(runtime).statefulTraining(artifact)` opens the session at the artifact's saved state. You do not need to call `initialize()` to start stepping. Call it only to reset: it restores defaults and runs the initialization graphs in declaration order.
2. **Run an update phase.** Use `step(index, inputs)` for tensor phases or `stepValues(index, inputs, overrides)` for structured ports or per-call named overrides.
3. **Inspect or save the result.** Use `predict(inputs)` or `predictValues(inputs)` to run inference with the resulting state. Use `artifact()` to take the updated artifact for native save or ONNX export.

Studio shows typed signatures and the names and types of saved host values separately from editable NN definitions.

For an ONNX algorithm, pass only the required inputs positionally. A guarded initializer declared as a graph input can be replaced by name for that call. If the algorithm binds a result to that initializer, the binding commits normally. STRING and sparse initializers can be updated alongside fixed-shape dense numeric and complex tensors. A sparse update must publish a sparse value with the original logical dtype and shape; it may change the indices and number of stored elements, and explicit zeros or empty strings are retained.

A failed phase does not commit state or RNG updates.

Structured inference, initialization, and update graphs each have a private RNG stream. Native tensor partitions and visited regions within the same graph advance that stream. A failed call does not publish changes to saved values or RNG. `.synmodel` preserves the cursor for exact continuation; ONNX export preserves supported random operations, not their current cursor.

`ai.onnx.preview.training` operators `Adagrad`, `Adam` and `Momentum` (standard and Nesterov modes) take the learning rate, iteration and each parameter's gradient and history as inputs. They return updated parameters and histories. Each parameter tuple has one dtype, FLOAT or DOUBLE, and supports elementwise broadcasting; a node can mix FLOAT and DOUBLE tuples. `Adagrad` and `Adam` default to the ONNX FLOAT value `1e-6f`, including for DOUBLE tuples. Saved state changes only if an ONNX training graph binds these outputs. These operators follow ONNX update rules, not the [native Java optimizer configurations](../reference/training/optimizers.md).

Graph-defined training can also be authored natively with `StatefulTraining.builder` and `ValuePhaseBuilder`. [Standard export](onnx-compatibility.md#standard-export) preserves portable phases and current initializer values, not the current private stream position. Use a native session artifact for defined phase-state continuation, and a `.synmodel` with continuation for resuming a Studio training experiment.

**Native storage:** Synaptik stores ONNX IR 7+ `TrainingInfoProto` as graph-defined training in V23 `.synmodel`, alongside current buffers, reset values and declared tensor constraints. Explicit historical migration preserves what the older file declared; it cannot recover constraints omitted by the original writer.

## Gradient

`Gradient` in `ai.onnx.preview.training` uses native autodiff for floating targets with supported derivatives. Graphs with runtime rank can compose elementwise operations, multiple `MatMul` nodes, sums and means, and supported reshape and indexing operations. The reverse pass combines contributions through shared intermediates and repeated indices. For nonscalar targets, the Jacobian has the target axes followed by the differentiated input axes; a scalar target uses one seed. Replacement values must have matching element types and compatible shapes; a ranked replacement may supply the rank missing from the original value. Neither `Gradient` nor `FlexAttention` creates a stateful training algorithm.

In structured models, `Gradient` evaluates fixed dependencies at the replacement point. Fixed `zs` may be dense tensors, including string and complex tensors, maps, sequences, or optional sequences. Numerical values can carry derivatives through supported `Loop` and `Scan` recurrences. Import rejects recomputations that would require another RNG draw.

For dense graphs, a stochastic gradient at the original point uses the original forward mask. At a different point, Synaptik replays from the recorded starting RNG key and counter without committing the replay's successor. This also works when deterministic control flow changes the data rank before the draw. A draw *inside* a runtime-shaped region still requires retained region residuals and is rejected on that path. Standard ONNX export rejects a fork of the private RNG stream when it cannot preserve the correlation.

### Sequence and optional values

`Gradient.xs` can name a sequence of floating-point tensors whose length, member extents and member ranks are only known at runtime. The result preserves the replacement sequence's length and order, including empty sequences. Each gradient member has the target's axes followed by that member's axes; for a scalar target its shape is just the original member's shape. Positions, lengths and edit decisions are not differentiated. Exported sequence adjoints use `SequencePack`, `SequenceLayout`, `SequenceAddresses` and `SequenceUnpackGradient` from `io.github.pho001.synaptik` opset 1.

`SequenceAt` and `ConcatFromSequence` route gradients through runtime `SequenceInsert`, `SequenceErase` and `SplitToSequence`. `ConcatFromSequence` can concatenate or stack every output row of a deterministic `SequenceMap` with a runtime row count, subject to the usual shape compatibility. In `If` and `Loop`, dense tensor sequences are represented by flat values, member offsets and shapes; optional sequences carry a separate presence bit, distinguishing absence from an empty sequence. A `Loop` can change the sequence length, member extents or ranks, and carry ordinary tensors that depend on the sequence and vice versa. Only the selected `If` branch and executed loop iterations contribute. Adjoint replay can take quadratic work in the number of iterations. This path does not differentiate compound sequence members or stochastic bodies.

For a tensor input differentiated through a sequence-carrying `Loop`, supported stochastic bodies can use the typed graph at the original or replacement point even when the source has no public dropout mask. If no forward recording covers the objective, the native adjoint evaluates from the cursor before the loop and retains the required branch results and masks locally. Only the original execution advances the session's stream. A graph that needs to expose this private cursor to compute the derivative is rejected by standard ONNX export; the natively saved artifact preserves it.

### Maps

`Gradient.xs` can name a map of scalar `FLOAT32` or `FLOAT64` values keyed by `STRING` or `INT64`, used through `DictVectorizer` or floating `CastMap`. The result has exactly the replacement map's keys, including an empty key set; each value is a scalar gradient or, for a nonscalar target, a Jacobian slice with the target's shape. Keys, vocabulary positions and missing slots are not differentiated. A selected `ZipMap` row also carries derivatives back to its tensor through these projections; selection from a sequence of maps is a Synaptik extension. Exported map adjoints use `MapPack`, `MapProjectionIndices` and `MapUnpackGradient` from the Synaptik domain `io.github.pho001.synaptik` (opset 1), not standard ONNX operators.

### Dynamic loops and masked scans

For supported deterministic, numerical `Loop` bodies, the reverse pass can follow a carried tensor whose extent or rank changes between iterations. It replays forward prefixes instead of stacking differently shaped states; for long loops this can require a quadratic number of body evaluations. Standard ONNX export still requires a known rank for every public output, even when the loop changes its internal rank.

Masked reverse `Scan` respects each row's valid length and does not propagate gradients from padding. Standard export of length-masked scans supports row-local computations, terminal row sums for isolated additive shared state, and deterministic nested `If` and `While` regions with shared scalar conditions and row-preserving results and carries. `While` exports as standard `Loop`, including when the initial condition is false. The reverse pass through a row-local `While` follows only executed iterations; on zero trips it passes the incoming cotangent straight to the initial state. Padding and unselected branches are not evaluated. This does not cover arbitrary computations mixing rows.

If an inner `While` reads a shared floating-point parameter, the adjoint makes the row mask explicit before differentiating the temporal `Scan`. It sums parameter gradients over active rows only, including for a broadcast parameter vector. The inner loop's stopping decision is not differentiated. Synaptik preserves the execution boundaries for the forward tape and the adjoint; export uses standard ONNX control flow.

For forwarding explicit RNG cursors through length-masked scans, see [private randomness and explicit RNG cursors](onnx-compatibility.md#private-randomness-and-explicit-rng-cursors).

## Related topics

- [ONNX import and export](onnx.md)
- [ONNX compatibility](onnx-compatibility.md)
- [Studio training and resume](studio-training.md)
