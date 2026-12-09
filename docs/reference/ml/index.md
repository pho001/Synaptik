<!-- docusaurus
title: Classical ML
-->

# Classical ML: apply a fitted model

Use `io.github.pho001.synaptik.ml` (`synaptik-ml`) to preprocess features or apply supplied coefficients, trees, vocabularies and other fitted parameters. These operations do not fit parameters from a dataset.

Dense calls build symbolic `Tensor` expressions for [Execution](../../guides/execution.md); structured calls build operations for a [structured graph](../../architecture/control-flow.md) and can expose text or map ports. [ONNX ML compatibility](../../extensions/onnx-compatibility.md) is a separate interchange contract.

## Prepare dense features

| Call in [`FittedModels`](../../../ml/src/main/java/io/github/pho001/synaptik/ml/FittedModels.java) | What it returns |
| --- | --- |
| `scale(input, offsets, scales)` | Computes `(input-offset)*scale` featurewise, then publishes FLOAT32. Empty lists mean zero offsets or unit scales. |
| `normalize(input, norm)` | Normalizes a vector or each matrix row and returns FLOAT32. `MAX` uses the largest **signed** element. `L1` uses the sum of absolute values and `L2` uses the square root of the squared sum. A zero denominator uses one instead. |
| `binarizer(input, threshold)` | Compares strictly greater than the threshold, returning typed zeros or ones. Plain FLOAT32, FLOAT64, INT32 and INT64 are admitted; integer comparisons do not first round features to a float. |
| `oneHotCategories` / `encodeLabels` | Apply an already fitted categorical list or a key/value table. For floating keys, select stored-bit equality or numeric equality with all NaNs matching. |
| `extractFeatures(input, indices)` / `vectorize(inputs, dimensions)` | Select on the last feature axis (INT64 indices) or concatenate input feature blocks. The dimension list can declare one width per block. |

```java
var input = Tensor.input(DataType.FLOAT32, Shape.of(1, 2));
var output = FittedModels.normalize(input, FittedModels.Norm.MAX);
```

For input `[-4, -2]`, the divisor is `-2` and the result is `[2, 1]`, not `[-1, -0.5]`.

## Classify and score

| API | Fitted inputs and outputs |
| --- | --- |
| `FittedModels.linearClassifier` | One feature vector or a matrix of examples, target-major coefficient rows, optional intercepts, integer labels, a decision rule and a score transform. Outputs are INT64 labels `[examples]` and FLOAT32 scores `[examples, columns]`, in that order. |
| [`FittedSvm`](../../../ml/src/main/java/io/github/pho001/synaptik/ml/FittedSvm.java) | Fitted support vectors/coefficients or a linear margin model. `Kernel` selects linear, polynomial, RBF or sigmoid; `regress` can return a margin or one-class sign. `classify` optionally calibrates scores, but uses votes to choose the class. |
| [`FittedTrees`](../../../ml/src/main/java/io/github/pho001/synaptik/ml/FittedTrees.java) | `predict` takes a rank-two floating feature matrix and produces `[examples, targets]`. Each leaf contributes one target weight; `Aggregate` selects sum, average, min or max. Nonnegative child references point to branches; `~leafIndex` references a leaf. |
| [`FittedTreeVotes`](../../../ml/src/main/java/io/github/pho001/synaptik/ml/FittedTreeVotes.java) | Use when a leaf can contribute votes to multiple output slots, with explicit threshold, weight and base precision controls. Supports regression and classification. |

Do not infer labels by applying a generic `argMax` to the published scores. A linear model may choose by signed margin or threshold; its decisions use the calculation before final FLOAT32 conversion. An SVM's vote and calibrated score are different results. Use the returned labels, or the ordinal variants plus the matching fitted label projection for a text vocabulary.

## Text, vocabularies and maps

[`FittedValues`](../../../ml/src/main/java/io/github/pho001/synaptik/ml/FittedValues.java) uses named structured ports and explicit `ValueType`s. It returns a `ValueOperation` to compose into a graph, not a materialized host value. Evaluate it through a compatible structured session (`runValues`), not a dense device-only input path.

| Goal | API and ordering |
| --- | --- |
| Map text categories and class labels | `classLabels` looks up an ordinal starting at `firstOrdinal`, with empty string for an out-of-table value. `categoryText`, `categoryCodes` and `encodeLabels` apply explicit fitted mappings. `oneHotCategories` appends a feature axis in vocabulary order. |
| Project sparse named features from a map | `dictVectorizer` reads in fitted vocabulary order and supplies zero or empty string for missing keys. `castMap` handles INT64-key maps of FLOAT32 or text scalars, in sorted-key order or at positions in a fixed-width result. |
| Publish scores with named keys | `zipMap` returns a sequence of maps, one per score row, with the supplied INT64 or text keys and FLOAT32 scalar values. |
| Apply fitted text features | `extractTextFeatures` selects indexed features; `tfIdf` applies a precomputed pool grouped by n-gram length, output positions and optional fitted weights. It supports `TF`, `IDF` and `TFIDF`; it does not tokenize raw documents or fit a vocabulary. |

See [dense fitted examples](../../../ml/src/test/java/io/github/pho001/synaptik/ml/FittedPipelineTest.java) and [structured fitted examples](../../../ml/src/test/java/io/github/pho001/synaptik/ml/FittedValuesTest.java) for concrete input and output contracts.
