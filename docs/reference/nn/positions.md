<!-- docusaurus
title: Learned and rotary positions
-->

# Learned and rotary positions

Use learned positions to add a trainable table row to each `[B,T,C]` activation. Use rotary positions to rotate adjacent feature pairs of a `[B,H,T,D]` tensor without adding state. For explicit offsets, use the standalone rotary API rather than [attention’s automatic rotary option](attention.md). These factories build expressions, not host activation arrays.

## Learned absolute positions

`Positions.learned(name,input,maxLength,policy,seed)` takes floating BTC `[B,T,C]`, creates `name/weight[maxLength,C]`, and adds table row $t$ to every batch row at time $t$. The full overload accepts `explicitPositions`, `paddingMask`, policy and `InitializationOptions`:

$$
y_{b,t,c}=x_{b,t,c}+W_{p_{b,t},c}.
$$

$W$ is the learned table, $p$ the integer position, and $b,t,c$ batch/time/feature indices. `maxLength` is a positive table capacity, not a truncation request; $C$ must be positive and static. Auto positions are an INT64 iota along the time axis. When enabled, explicit INT64 `[B,T]` positions follow the activation, then an optional BOOL `[B,T]` valid mask. Valid positions must be within table bounds. Inactive positions are replaced before lookup and inactive outputs are selected to zero; invalid padded IDs therefore do not trigger a meaningful lookup. The table uses initializer fans `(C,maxLength)` and canonical policy parameter dtype.

Replace `Layers.learnedPositions` with `Positions.learned` using the same arguments. Builder `learnedPositions(maxLength)` is unmasked/automatic; `(maxLength,maskName)` adds validity; `(maxLength,positionsName,maskName)` uses named optional inputs, with null meaning absent. The full runtime order remains activation, optional positions, optional mask.

For a step declared with `.named("pos").learnedPositions(maxLength)`, use `.weights("pos", initializer)` to initialize `pos/weight`. Calling `build()` with a `.biases("pos", initializer)` override throws `IllegalArgumentException` because the table is the layer's only parameter.

## Adjacent-pair rotary positions

`TransformerOps.rotary(input, positions, base)` accepts floating BHTD `[B,H,T,D]` values with positive **even static** head width $D$ and signed integer `[B,T]` positions. To migrate a call to `Positions.rotary`, pass the same three arguments to `TransformerOps.rotary`.

The model factory `Positions.rotaryModel(input,explicitPositions,paddingMask,base,policy)` replaces `Layers.rotaryPositions` and uses optional INT64 positions and BOOL validity boundaries. It declares no parameters or RNG. Builder `rotaryPositions(base)` uses automatic positions; `(base,positionsName,maskName)` binds optional named boundaries.

The overload `Positions.rotaryModel(name,input,explicitPositions,paddingMask,base,policy)` records the layer name. A builder step such as `.named("query").rotaryPositions(10000)` keeps that name in inspection and when reopening a saved model for editing.

`ModelRevision.withRotaryBase(useId, base)` edits one saved rotary use without changing its inputs or any other rotation. For either position layer, `withOperand` can reconnect an existing data, position or mask port to a value with the same logical descriptor in the same graph region. It does not add or remove optional ports.

`withPositionCapacity(useId, capacity)` resizes an independently owned learned table in the root graph. When positions are automatic and unmasked, the capacity must cover the known sequence length. A new capacity changes the table shape and initializes it using its saved portable recipe. It does not copy an old, incompatible table; a custom initializer requires explicit new bytes.

For pair index $j=0,\ldots,D/2-1$, position $p$ and frequency $\omega_j=\mathrm{base}^{-2j/D}$, let $\theta=p\omega_j$. Then

$$
\begin{pmatrix}y_{2j}\\y_{2j+1}\end{pmatrix}
=\begin{pmatrix}\cos\theta&-\sin\theta\\\sin\theta&\cos\theta\end{pmatrix}
\begin{pmatrix}x_{2j}\\x_{2j+1}\end{pmatrix}.
$$

This implementation pairs **adjacent** features, not a split-half convention. `base` must be finite and positive; explicit offsets may be negative. Work expressions use F64 for F64 input, otherwise F32, and cast back to the original floating dtype. Automatic positions vary on BHTD axis two, not the head axis. The model policy may first prepare input precision; the raw operation itself preserves its input type.

The tensor operation computes cosines and sines from the signed offsets and base, then calls `TransformerOps.rotatePairs`. The ONNX path supplies coefficients from its inputs or looks them up in a supplied cache.

```mermaid
flowchart LR
  P[Explicit positions or time iota] --> A[Position × inverse frequencies]
  A --> C[Cosine and sine]
  X[BHTD values] --> Pair[Adjacent even/odd pairs]
  Pair --> R[Two-dimensional rotations]
  C --> R
  R --> Y[Original shape and dtype]
```

<ApiExample file="NeuralExamples.java" region="positionLayers" />

Gradients flow to floating input and learned table, not to integer positions or Boolean masks. Rotary gradients are ordinary reshape/select/multiply/trigonometric graph VJPs; for a fixed position the derivative with respect to the pair is the rotation matrix, so reverse mode multiplies by its transpose. Masked model inputs are sanitized before rotation and selected to zero afterward. Training and inference are identical; neither positional family owns mode-dependent updates. Attention's built-in rotary option supplies its own zero-based positions and rotates Q/K only; use these standalone APIs for explicit offsets.

The rotation is implemented in [TransformerOps.java](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/TransformerOps.java). The named model and its ports are defined in [Positions.java](../../../nn/src/main/java/io/github/pho001/synaptik/nn/layers/transformer/Positions.java).

## Explicit positions and validity boundaries

<ApiExample file="NeuralExamples.java" region="positionsExplicit" />

## Related topics

[Attention](attention.md), [transformers](transformers.md), [precision](../../guides/precision.md), [Java API](../api/index.md).
