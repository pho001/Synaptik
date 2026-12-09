<!-- docusaurus
title: Fluent layer families
-->

# Fluent layers over one tensor frontend

Use a `ModelBuilder` step to append an operation to the current activation; use its family factory for a reusable named `Model`, or write a [Tensor expression](../frontend/index.md) directly. Builder steps import the factory models. All three use the same tensor inference and differentiation, and building neither uploads values nor executes a forward pass.

Terminology: [layer](../../appendix/glossary.md#layer), [fork](../../appendix/glossary.md#fork), [merging](../../appendix/glossary.md#merging), [global pooling](../../appendix/glossary.md#global-pooling), [constant](../../appendix/glossary.md#constant) and [TopK](../../appendix/glossary.md#top-k).

## Find a fluent layer by family

- [Activations](fluent-activations.md) — preserve values, apply nonlinear functions, or normalize an axis.
- [Reductions](fluent-reductions.md) — aggregate explicit axes using sums, extrema, statistics or norms.
- [Shapes, indexing and constants](fluent-shape-indexing.md) — change a descriptor, gather values, select indices or introduce constants.
- [Global pooling and spatial layout](fluent-spatial.md) — summarize channel-first spatial dimensions without reducing batch or channels.
- [Sequential and branched composition](fluent-composition.md) — fork one activation, configure branches and merge their results.

## Sequential and branched construction

See the [fork and merge examples](fluent-composition.md#sequential-and-branched-construction) for branch recipes, inherited configuration and state sharing.

## Per-call fluent catalogue

Each layer step returns the same builder, inherits its model policy, and uses the current activation plus any explicit auxiliary inputs. Array configuration is copied on the fluent call. Negative axes follow the corresponding Tensor operation’s normalization rules. See [models and state](models.md) for input order, naming and build-time defaults.

Each example declares its input and configures its operation. Output shape and mathematical comments describe the symbolic result, not a downloaded runtime value.

The links below preserve the original call targets. Examples and parameter details live in the family chapters.

### [identity](fluent-activations.md#fluentIdentity) {#fluentIdentity}
### [gelu](fluent-activations.md#fluentGelu) {#fluentGelu}
### [geluTanhApproximation](fluent-activations.md#fluentGeluTanhApproximation) {#fluentGeluTanhApproximation}
### [silu](fluent-activations.md#fluentSilu) {#fluentSilu}
### [softplus](fluent-activations.md#fluentSoftplus) {#fluentSoftplus}
### [leakyRelu](fluent-activations.md#fluentLeakyRelu) {#fluentLeakyRelu}
### [elu](fluent-activations.md#fluentElu) {#fluentElu}
### [softmax](fluent-activations.md#fluentSoftmax) {#fluentSoftmax}
### [logSoftmax](fluent-activations.md#fluentLogSoftmax) {#fluentLogSoftmax}
### [reshape(Shape)](fluent-shape-indexing.md#fluentReshape) {#fluentReshape}
### [reshape(long...)](fluent-shape-indexing.md#fluentReshapeExtents) {#fluentReshapeExtents}
### [flatten](fluent-shape-indexing.md#fluentFlatten) {#fluentFlatten}
### [permute](fluent-shape-indexing.md#fluentPermute) {#fluentPermute}
### [squeeze](fluent-shape-indexing.md#fluentSqueeze) {#fluentSqueeze}
### [expandDims](fluent-shape-indexing.md#fluentExpandDims) {#fluentExpandDims}
### [expand](fluent-shape-indexing.md#fluentExpand) {#fluentExpand}
### [tile](fluent-shape-indexing.md#fluentTile) {#fluentTile}
### [sliceAxis](fluent-shape-indexing.md#fluentSliceAxis) {#fluentSliceAxis}
### [pad](fluent-shape-indexing.md#fluentPad) {#fluentPad}
### [cast](fluent-shape-indexing.md#fluentCast) {#fluentCast}
### [sum (axis array)](fluent-reductions.md#fluentSum) {#fluentSum}
### [sum (single axis)](fluent-reductions.md#fluentSumAxis) {#fluentSumAxis}
### [mean (axis array)](fluent-reductions.md#fluentMean) {#fluentMean}
### [mean (single axis)](fluent-reductions.md#fluentMeanAxis) {#fluentMeanAxis}
### [min (axis array)](fluent-reductions.md#fluentMin) {#fluentMin}
### [min (single axis)](fluent-reductions.md#fluentMinAxis) {#fluentMinAxis}
### [max (axis array)](fluent-reductions.md#fluentMax) {#fluentMax}
### [max (single axis)](fluent-reductions.md#fluentMaxAxis) {#fluentMaxAxis}
### [prod (axis array)](fluent-reductions.md#fluentProd) {#fluentProd}
### [prod (single axis)](fluent-reductions.md#fluentProdAxis) {#fluentProdAxis}
### [logSumExp (axis array)](fluent-reductions.md#fluentLogSumExp) {#fluentLogSumExp}
### [logSumExp (single axis)](fluent-reductions.md#fluentLogSumExpAxis) {#fluentLogSumExpAxis}
### [variance (axis array)](fluent-reductions.md#fluentVariance) {#fluentVariance}
### [variance (single axis)](fluent-reductions.md#fluentVarianceAxis) {#fluentVarianceAxis}
### [standardDeviation (axis array)](fluent-reductions.md#fluentStandardDeviation) {#fluentStandardDeviation}
### [standardDeviation (single axis)](fluent-reductions.md#fluentStandardDeviationAxis) {#fluentStandardDeviationAxis}
### [l1Norm (axis array)](fluent-reductions.md#fluentL1Norm) {#fluentL1Norm}
### [l1Norm (single axis)](fluent-reductions.md#fluentL1NormAxis) {#fluentL1NormAxis}
### [l2Norm (axis array)](fluent-reductions.md#fluentL2Norm) {#fluentL2Norm}
### [l2Norm (single axis)](fluent-reductions.md#fluentL2NormAxis) {#fluentL2NormAxis}
### [globalAveragePool1d](fluent-spatial.md#fluentGlobalAveragePool1d) {#fluentGlobalAveragePool1d}
### [globalMaxPool1d](fluent-spatial.md#fluentGlobalMaxPool1d) {#fluentGlobalMaxPool1d}
### [globalAveragePool2d](fluent-spatial.md#fluentGlobalAveragePool2d) {#fluentGlobalAveragePool2d}
### [globalMaxPool2d](fluent-spatial.md#fluentGlobalMaxPool2d) {#fluentGlobalMaxPool2d}
### [globalAveragePool3d](fluent-spatial.md#fluentGlobalAveragePool3d) {#fluentGlobalAveragePool3d}
### [globalMaxPool3d](fluent-spatial.md#fluentGlobalMaxPool3d) {#fluentGlobalMaxPool3d}
### [select](fluent-shape-indexing.md#fluentSelect) {#fluentSelect}
### [gather](fluent-shape-indexing.md#fluentGather) {#fluentGather}
### [gatherElements](fluent-shape-indexing.md#fluentGatherElements) {#fluentGatherElements}
### [gatherNd](fluent-shape-indexing.md#fluentGatherNd) {#fluentGatherNd}
### [oneHot](fluent-shape-indexing.md#fluentOneHot) {#fluentOneHot}
### [argMax](fluent-shape-indexing.md#fluentArgMax) {#fluentArgMax}
### [argMin](fluent-shape-indexing.md#fluentArgMin) {#fluentArgMin}
### [topKValues](fluent-shape-indexing.md#fluentTopKValues) {#fluentTopKValues}
### [topKIndices](fluent-shape-indexing.md#fluentTopKIndices) {#fluentTopKIndices}
### [zerosLike](fluent-shape-indexing.md#fluentZerosLike) {#fluentZerosLike}
### [onesLike](fluent-shape-indexing.md#fluentOnesLike) {#fluentOnesLike}
### [full](fluent-shape-indexing.md#fluentFull) {#fluentFull}
### [iota](fluent-shape-indexing.md#fluentIota) {#fluentIota}

## Discrete outputs, precision and execution

See [selection and constants](fluent-shape-indexing.md#selection-and-constants) for runtime index inputs, discrete outputs, activation casts and constant values.

FluentLayerExamples.verify() compiles representative fork outputs, common-input gradients and global pooling through real XLA CPU and IREE CPU runtimes; it also exercises named runtime gather indices. Family examples provide additional activation, transform, reduction, index and shared-state numerical probes. Passing a source/build check alone does not prove backend execution. See [verification practice](../../development/verifying-changes.md).

## Related topics

- [NN catalogue](index.md) and [model lifecycle](models.md)
- [Activations, shape transforms and constants](activation-transforms.md)
- [Reductions, pooling and selection](reduction-selection.md)
- [Reusable branching factories](branching.md) and [conditional/loop models](structured.md)
- [Adding a layer](../../development/adding-layer.md)
- [Public Java API](../api/index.md)
