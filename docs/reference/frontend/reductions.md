<!-- docusaurus
title: Reductions, statistics and ordering
-->

# Reductions, statistics and ordering

Choose whether to collapse an axis, accumulate along it, or return ordered values or source indices.

| If you need… | Use |
| --- | --- |
| One aggregate per remaining coordinate, optionally keeping reduced axes as size one | [Aggregations, statistics and norms](reductions-aggregations.md) |
| A running sum or product with unchanged shape | [Cumulative scans](reductions-scans.md) |
| An extremum index, a sorted axis, or the top values and their indices | [Ordering and selection](reductions-ordering.md) |

**Shared rules:** axes refer to the input rank. Negative axes normalize once, and duplicates after normalization are rejected when selecting multiple axes. A reduction that accepts `keepDimensions` removes each selected axis when false or replaces its extent with one when true. Values keep their dtype unless the result is an index; BOOL reductions accept only BOOL, and numeric reductions do not treat BOOL as zero or one. See [axis conventions](concepts.md#shape).

## Overload conventions

See [aggregation overload conventions](reductions-aggregations.md#overload-conventions), including the distinction between no arguments and an explicit empty axes array.

### Masked sum and mean

Use [masked `sum(axis,mask)` or `mean(axis,mask)`](reductions-aggregations.md#masked-sum-and-mean) to reduce only included floating values.

### Cumulative scans

Use [`cumSum` or `cumProd`](reductions-scans.md) for prefix results, with inclusive/exclusive and forward/reverse choices.

### Ordering and source indices

Use [ordering and selection](reductions-ordering.md) to choose between values, INT64 indices, or both.

## Implementation and backend scope

[ReductionOps](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/ops/ReductionOps.java) canonicalizes axes, [ReductionInference](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/operation/ReductionInference.java) determines descriptors, and [ExtendedReductionVjpRules](../../../tensor/src/main/java/io/github/pho001/synaptik/tensor/autograd/ExtendedReductionVjpRules.java) constructs extended derivatives. Autocast can insert wider working inputs at designated reduction sites. Floating sums/products depend on a backend reduction tree; equality to Java's left-to-right loop is not promised.

## Complete operation and overload catalogue

The operation links lead to the signatures, examples, and runtime requirements.

### [`all`](reductions-aggregations.md#all) {#all}
### [`any`](reductions-aggregations.md#any) {#any}
### [`argMax`](reductions-ordering.md#argMax) {#argMax}
### [`argMin`](reductions-ordering.md#argMin) {#argMin}
### [`argsort`](reductions-ordering.md#argsort) {#argsort}
### [`cumProd`](reductions-scans.md#cumProd) {#cumProd}
### [`cumSum`](reductions-scans.md#cumSum) {#cumSum}
### [`l1Norm`](reductions-aggregations.md#l1Norm) {#l1Norm}
### [`l2Norm`](reductions-aggregations.md#l2Norm) {#l2Norm}
### [`logSumExp`](reductions-aggregations.md#logSumExp) {#logSumExp}
### [`max`](reductions-aggregations.md#max) {#max}
### [`mean`](reductions-aggregations.md#mean) {#mean}
### [`min`](reductions-aggregations.md#min) {#min}
### [`prod`](reductions-aggregations.md#prod) {#prod}
### [`sort`](reductions-ordering.md#sort) {#sort}
### [`standardDeviation`](reductions-aggregations.md#standardDeviation) {#standardDeviation}
### [`sum`](reductions-aggregations.md#sum) {#sum}
### [`sumToShape`](reductions-aggregations.md#sumToShape) {#sumToShape}
### [`topK`](reductions-ordering.md#topK) {#topK}
### [`variance`](reductions-aggregations.md#variance) {#variance}

## Related topics

- [Frontend index and all operation names](index.md)
- [Dtype, shapes, precision and casting](concepts.md)
- [Supporting public API members](support-api.md)
- [Backend constraints](../../backends/index.md)
