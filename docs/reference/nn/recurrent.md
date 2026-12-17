<!-- docusaurus
title: Recurrent sequences, cells and bidirectional layers
-->

# Recurrent sequences, cells and bidirectional layers

Use a sequence layer for a **time-major** tensor `[T,B,I]`, a length-aware scan for padded prefixes, or a cell for one explicit `[B,I]` step. Bidirectional layers return both directions’ final states as well as a concatenated sequence. All compose `RecurrentScan`; none caches hidden state between calls. See [model boundaries](models.md) and [initialization](../../guides/initialization.md).

## Geometry and canonical parameters

Sequences use **time-major** `x[T,B,I]`. $T$ is time extent, $B$ batch size, $I$ input feature width and $H$ positive hidden width. Current builder/factory geometry requires positive static extents. For $g=1,3,4$ packed gates (RNN, GRU, LSTM), canonical state is `/inputWeight[gH,I]`, `/hiddenWeight[gH,H]`, `/bias[gH]`, always including bias. Initializers receive fans `(I,gH)` and `(H,gH)` respectively. These are parameters, not runtime hidden/cell values.

`RecurrentOptions(hiddenSize, direction, initialState, lengths)` selects positive $H$, traversal direction, initial state and the source of valid prefix lengths. Import `RecurrentOptions`, `RecurrentInitialState` and `SequenceLengths` from `io.github.pho001.synaptik.nn.layers.recurrent`. `RecurrentInitialState.ZERO` constructs zero hidden/cell constants in parameter dtype. `INPUT` adds runtime hidden `[B,H]`, followed by cell `[B,H]` for LSTM.

## Equations and gate ordering

For current input $x_t$, previous hidden $h_{t-1}$ and optional cell $c_{t-1}$, the tanh RNN is

$$
h_t=\tanh(x_tW^T+h_{t-1}U^T+b).
$$

GRU packs **reset, update, candidate** gates. With $a=x_tW^T+b$ split into $a_r,a_z,a_n$ and $u=h_{t-1}U^T$ split correspondingly, this is reset-after GRU:

$$
r=\sigma(a_r+u_r),\quad z=\sigma(a_z+u_z),\quad
n=\tanh(a_n+r\odot u_n),\quad h_t=(1-z)\odot n+z\odot h_{t-1}.
$$

LSTM packs **input, forget, candidate, output**. Splitting $a=x_tW^T+h_{t-1}U^T+b$ into four blocks gives

$$
i=\sigma(a_i),\quad f=\sigma(a_f),\quad g=\tanh(a_g),\quad o=\sigma(a_o),
\quad c_t=f\odot c_{t-1}+i\odot g,\quad h_t=o\odot\tanh(c_t).
$$

$\sigma$ denotes sigmoid and $\odot$ elementwise multiplication. There is one packed bias vector, not separate input/recurrent bias banks. No special forget-bias initializer is silently added.

```mermaid
flowchart LR
  X["x at time t"] --> W[Packed input affine]
  H[Previous hidden] --> U[Packed hidden affine]
  W --> G[Gate equations]
  U --> G
  C[Previous cell, LSTM only] --> G
  G --> N[Next hidden and optional cell]
  N --> E[Aligned dense emission]
  N --> H
```

## All-valid and length-aware sequences

| Builder call (also applies to `rnn` and `gru`) | Runtime lengths |
| --- | --- |
| `lstm(H)` or `lstm(new RecurrentOptions(H, SequenceLengths.FULL))` | Every row uses the full time extent |
| `lstm(new RecurrentOptions(H, SequenceLengths.SHARED_INPUT))` | One shared INT64 `[B]` vector immediately after the features |

To migrate `ModelBuilder.rnnScan`, `gruScan` or `lstmScan`, use the corresponding `rnn`, `gru` or `lstm` method with `SequenceLengths.SHARED_INPUT`. Finish with `build()`, including models that previously used `buildWithLengths()`. Stacked steps that request lengths share the same port and must preserve the same time and batch extents. A `FULL` step in the same model uses the full extent.

The hidden-size shorthand and the two-argument options constructor default to forward traversal and zero initial state. Both length modes return `[T,B,H]` by default.

Each length $\ell_b$ denotes a valid prefix `0 <= t < length[b]`, not an arbitrary padding mask. Forward and reverse scans emit results aligned to original time positions, with zeros outside the valid prefix; reverse traversal starts at the last valid prefix element, not dense `T-1`. Zero-length rows keep initial hidden/cell and emit zeros. Runtime length validation and bounds are owned by the underlying scan contract.

Call `finalHidden()` immediately after `rnn`, `gru` or `lstm` to select one terminal hidden state per row, shaped `[B,H]`. For example, `.lstm(128).finalHidden().linear(10)` produces `[B,10]` with the features as its only runtime input. With `SHARED_INPUT`, each row finishes after its valid prefix, and a zero-length row keeps its initial state. For either length mode the terminal state follows the traversal direction. `lastTimeStep()` selects the emission at time index `T-1`, which can be padding.

A saved fluent model labels the recurrent outputs `sequence`, `finalHidden` and, for LSTM, `finalCell`. These are distinct results of one recurrence; `finalHidden()` sends that existing result to the next layer without running the recurrence again. At the public input boundary, any shared `lengths` port precedes explicitly named inputs, followed by each layer's `<name>/initialHidden` and LSTM `<name>/initialCell`.

<ApiExample file="NeuralExamples.java" region="recurrentLayers" />

### Standalone sequences

Replace `Layers.gru(name, input, H, policy, seed)` with `Model.builder().input(input).precision(policy).seed(seed).named(name).gru(H).build()`. The same pattern works for RNN and LSTM. Pass the original name, including any parent prefix, to preserve parameter paths and their derived seeds.

For an overload taking `RecurrentOptions`, pass those options to the builder step. When migrating `Layers.rnnScan`, `Layers.gruScan` or `Layers.lstmScan`, select `SequenceLengths.SHARED_INPUT` and keep the original direction and initial-state choice. These factories always supplied a lengths port. If the factory received custom initialization, copy its seed and both initializers as in the example below. The single step returns the dense sequence `[T,B,H]`.

<ApiExample file="NeuralExamples.java" region="callModelBuilderGru1" />

## Cells and bidirectional outputs

Import `Recurrent` from `io.github.pho001.synaptik.nn.layers.recurrent`. Its `rnnCell`, `gruCell` and `lstmCell` factories take `(name, input, H, policy, initialization)`. Import `InitializationOptions` from `io.github.pho001.synaptik.nn.initialization`. Pass `new InitializationOptions(seed, weights, biases)` for custom recipes or `InitializationOptions.defaults(seed)` for the defaults. Cells take a floating step `x[B,I]` and an explicit `h[B,H]`. LSTM also takes `c[B,H]` after `h`. RNN and GRU return the next hidden state. LSTM returns the next hidden and cell states in that order.

`Recurrent.bidirectionalRnn`, `bidirectionalGru` and `bidirectionalLstm` take `(name, input, H, initialState, lengths, policy, initialization)`. To migrate a seed-only factory, use `RecurrentInitialState.ZERO`, `SequenceLengths.FULL` and `InitializationOptions.defaults(seed)`. An old `lengthAware=true` maps to `SequenceLengths.SHARED_INPUT`. Keep the original layer name to preserve the independent parameter paths under `name/forward` and `name/reverse`. The dense output concatenates both directions on the last axis `[T,B,2H]`.

| Kind | Input order after `x` | Output order |
|---|---|---|
| RNN / GRU | optional lengths; if INPUT: hForward,hReverse | dense, final hForward, final hReverse |
| LSTM | optional lengths; if INPUT: hForward,cForward,hReverse,cReverse | dense, final hForward,cForward,hReverse,cReverse |

All states in that table are `[B,H]`. Both directions' emissions use original-time alignment. Distinct direction names ensure independent parameter identities; no implicit tying is applied.

In an authored artifact, `lengths` is one shared input for both directions. The declared initial-state inputs and final-state outputs retain their direction and ordering even when their descriptors match. Reconnecting a named initial state or `lengths` does not replace the independently owned recurrent weights.

## Gradients, modes and implementation

Recurrent parameters/inputs differentiate through `RecurrentVjpRules` and structured scans. Reverse mode accumulates shared weight contributions over valid steps, routes cotangents through gate nonlinearities and final-state paths, and keeps padding inactive. Lengths, direction and discrete activity are nondifferentiable controls. Recurrent layers alone have no training/inference state updates; training does not turn runtime hidden inputs into persistent buffers.

The builder and the `Recurrent` factories share parameter declarations and use tensor `RecurrentScan` with `RecurrentVjpRules` for gradients.

The configurable tensor recurrence (`ConfiguredRecurrentScan`, also used by ONNX import) projects the whole input sequence before entering `Scan`. It masks padded inputs before that projection; only the projection of the previous hidden state must run inside each step.

StableHLO lowering stores only the `Scan` histories read by the graph. Gradient paths still retain the histories they use; a forward-only graph pays no storage cost for unused autodiff history.

The backward scan drops unused per-step inputs for both masked and unmasked scans, so unused saved values do not force a forward history.

If an unmasked scan emits its next carry and consumers select only the last executed step, lowering can use the final carry instead of building that sequence. It still runs every recurrent step.

## Explicit cells and independent directions

<ApiExample file="NeuralExamples.java" region="recurrentCells" />

The RNN and reset-after GRU examples supply the initial hidden input for one step.

<ApiExample file="NeuralExamples.java" region="recurrentRnnCell" />

<ApiExample file="NeuralExamples.java" region="recurrentGruCell" />

## Related topics

[Structured scan](structured.md), [model composition](models.md), [precision](../../guides/precision.md), [Java API](../api/index.md).
