package io.github.pho001.synaptik.examples.docs;

import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.util.List;
import java.util.Map;

/** Canonical fluent layer fragments and compiled CPU forward/gradient proofs. */
public final class FluentLayerExamples {
    private FluentLayerExamples() {}

    public static Model fluentIdentity() {
        // @start region="fluentIdentity"
        Model model = Model.builder().input(DataType.FLOAT32, 2, 3)
                .identity().build();
        // Input: FLOAT32[2,3]; symbolic output: FLOAT32[2,3].
        // Preserves the activation exactly, including dtype, without declaring state. No execution or state mutation occurs here.
        // @end region="fluentIdentity"
        return model;
    }

    public static Model fluentGelu() {
        // @start region="fluentGelu"
        Model model = Model.builder().input(DataType.FLOAT32, 2, 3)
                .gelu().build();
        // Input: FLOAT32[2,3]; symbolic output: FLOAT32[2,3].
        // Applies exact erf-based Gaussian error linear activation elementwise. No execution or state mutation occurs here.
        // @end region="fluentGelu"
        return model;
    }

    public static Model fluentGeluTanhApproximation() {
        // @start region="fluentGeluTanhApproximation"
        Model model = Model.builder().input(DataType.FLOAT32, 2, 3)
                .geluTanhApproximation().build();
        // Input: FLOAT32[2,3]; symbolic output: FLOAT32[2,3].
        // Applies the tanh approximation of GELU, differentiating that approximation. No execution or state mutation occurs here.
        // @end region="fluentGeluTanhApproximation"
        return model;
    }

    public static Model fluentSilu() {
        // @start region="fluentSilu"
        Model model = Model.builder().input(DataType.FLOAT32, 2, 3)
                .silu().build();
        // Input: FLOAT32[2,3]; symbolic output: FLOAT32[2,3].
        // Applies x times sigmoid(x) elementwise. No execution or state mutation occurs here.
        // @end region="fluentSilu"
        return model;
    }

    public static Model fluentSoftplus() {
        // @start region="fluentSoftplus"
        Model model = Model.builder().input(DataType.FLOAT32, 2, 3)
                .softplus().build();
        // Input: FLOAT32[2,3]; symbolic output: FLOAT32[2,3].
        // Applies numerically stable log(1 + exp(x)) elementwise. No execution or state mutation occurs here.
        // @end region="fluentSoftplus"
        return model;
    }

    public static Model fluentLeakyRelu() {
        // @start region="fluentLeakyRelu"
        Model model = Model.builder().input(DataType.FLOAT32, 2, 3)
                .leakyRelu(0.1).build();
        // Input: FLOAT32[2,3]; symbolic output: FLOAT32[2,3].
        // Applies x for positive values and negativeSlope times x otherwise. No execution or state mutation occurs here.
        // @end region="fluentLeakyRelu"
        return model;
    }

    public static Model fluentElu() {
        // @start region="fluentElu"
        Model model = Model.builder().input(DataType.FLOAT32, 2, 3)
                .elu(0.1).build();
        // Input: FLOAT32[2,3]; symbolic output: FLOAT32[2,3].
        // Applies x for positive values and alpha times expm1(x) otherwise. No execution or state mutation occurs here.
        // @end region="fluentElu"
        return model;
    }

    public static Model fluentSoftmax() {
        // @start region="fluentSoftmax"
        Model model = Model.builder().input(DataType.FLOAT32, 2, 3)
                .softmax(-1).build();
        // Input: FLOAT32[2,3]; symbolic output: FLOAT32[2,3].
        // Normalizes floating activations into probabilities along one axis. No execution or state mutation occurs here.
        // @end region="fluentSoftmax"
        return model;
    }

    public static Model fluentLogSoftmax() {
        // @start region="fluentLogSoftmax"
        Model model = Model.builder().input(DataType.FLOAT32, 2, 3)
                .logSoftmax(-1).build();
        // Input: FLOAT32[2,3]; symbolic output: FLOAT32[2,3].
        // Computes stable log probabilities directly, not log of a rounded softmax. No execution or state mutation occurs here.
        // @end region="fluentLogSoftmax"
        return model;
    }

    public static Model fluentReshape() {
        // @start region="fluentReshape"
        Model model = Model.builder().input(DataType.FLOAT32, 2, 3)
                .reshape(Shape.of(3, 2)).build();
        // Input: FLOAT32[2,3]; symbolic output: FLOAT32[3,2].
        // Changes logical shape without prescribing physical device storage. No execution or state mutation occurs here.
        // @end region="fluentReshape"
        return model;
    }

    public static Model fluentReshapeExtents() {
        // @start region="fluentReshapeExtents"
        Model model = Model.builder().input(DataType.FLOAT32, 2, 3)
                .reshape(3, 2).build();
        // Input: FLOAT32[2,3]; symbolic output: FLOAT32[3,2].
        // Changes logical shape using explicit static target extents. No execution or state mutation occurs here.
        // @end region="fluentReshapeExtents"
        return model;
    }

    public static Model fluentFlatten() {
        // @start region="fluentFlatten"
        Model model = Model.builder().input(DataType.FLOAT32, 2, 3, 4)
                .flatten(1, 2).build();
        // Input: FLOAT32[2,3,4]; symbolic output: FLOAT32[2,12].
        // Combines an inclusive range of logical axes, preserving all other dimensions. No execution or state mutation occurs here.
        // @end region="fluentFlatten"
        return model;
    }

    public static Model fluentPermute() {
        // @start region="fluentPermute"
        Model model = Model.builder().input(DataType.FLOAT32, 2, 3)
                .permute(1, 0).build();
        // Input: FLOAT32[2,3]; symbolic output: FLOAT32[3,2].
        // Reorders logical axes; this is not a physical contiguity promise. No execution or state mutation occurs here.
        // @end region="fluentPermute"
        return model;
    }

    public static Model fluentSqueeze() {
        // @start region="fluentSqueeze"
        Model model = Model.builder().input(DataType.FLOAT32, 2, 1, 3)
                .squeeze(1).build();
        // Input: FLOAT32[2,1,3]; symbolic output: FLOAT32[2,3].
        // Removes one statically singleton axis. No execution or state mutation occurs here.
        // @end region="fluentSqueeze"
        return model;
    }

    public static Model fluentExpandDims() {
        // @start region="fluentExpandDims"
        Model model = Model.builder().input(DataType.FLOAT32, 2, 3)
                .expandDims(1).build();
        // Input: FLOAT32[2,3]; symbolic output: FLOAT32[2,1,3].
        // Inserts one singleton axis without changing logical values. No execution or state mutation occurs here.
        // @end region="fluentExpandDims"
        return model;
    }

    public static Model fluentExpand() {
        // @start region="fluentExpand"
        Model model = Model.builder().input(DataType.FLOAT32, 2, 1)
                .expand(Shape.of(2, 3)).build();
        // Input: FLOAT32[2,1]; symbolic output: FLOAT32[2,3].
        // Broadcasts activations to a target logical shape; gradients sum repeated contributions. No execution or state mutation occurs here.
        // @end region="fluentExpand"
        return model;
    }

    public static Model fluentTile() {
        // @start region="fluentTile"
        Model model = Model.builder().input(DataType.FLOAT32, 2, 3)
                .tile(1, 2).build();
        // Input: FLOAT32[2,3]; symbolic output: FLOAT32[2,6].
        // Repeats the activation along each axis. No execution or state mutation occurs here.
        // @end region="fluentTile"
        return model;
    }

    public static Model fluentSliceAxis() {
        // @start region="fluentSliceAxis"
        Model model = Model.builder().input(DataType.FLOAT32, 2, 3)
                .sliceAxis(1, 0, 3, 2).build();
        // Input: FLOAT32[2,3]; symbolic output: FLOAT32[2,2].
        // Selects an end-exclusive strided slice along one axis. No execution or state mutation occurs here.
        // @end region="fluentSliceAxis"
        return model;
    }

    public static Model fluentPad() {
        // @start region="fluentPad"
        Model model = Model.builder().input(DataType.FLOAT32, 2, 3)
                .pad(new long[]{0, 1}, new long[]{0, 1}, ScalarValue.float32(0)).build();
        // Input: FLOAT32[2,3]; symbolic output: FLOAT32[2,5].
        // Adds explicit constant padding around every axis. No execution or state mutation occurs here.
        // @end region="fluentPad"
        return model;
    }

    public static Model fluentCast() {
        // @start region="fluentCast"
        Model model = Model.builder().input(DataType.FLOAT32, 2, 3)
                .cast(DataType.FLOAT16).build();
        // Input: FLOAT32[2,3]; symbolic output: FLOAT16[2,3].
        // Converts this activation only; it does not change parameter precision or global policy. No execution or state mutation occurs here.
        // @end region="fluentCast"
        return model;
    }

    public static Model fluentSum() {
        // @start region="fluentSum"
        Model model = Model.builder().input(DataType.FLOAT32, 2, 3)
                .sum(new int[]{1}, true).build();
        // Input: FLOAT32[2,3]; symbolic output: FLOAT32[2,1].
        // Sums values over explicit axes. No execution or state mutation occurs here.
        // @end region="fluentSum"
        return model;
    }

    public static Model fluentSumAxis() {
        // @start region="fluentSumAxis"
        Model model = Model.builder().input(DataType.FLOAT32, 2, 3)
                .sum(1, false).build();
        // Input: FLOAT32[2,3]; symbolic output: FLOAT32[2].
        // Sums values over explicit axes. No execution or state mutation occurs here.
        // @end region="fluentSumAxis"
        return model;
    }

    public static Model fluentMean() {
        // @start region="fluentMean"
        Model model = Model.builder().input(DataType.FLOAT32, 2, 3)
                .mean(new int[]{1}, true).build();
        // Input: FLOAT32[2,3]; symbolic output: FLOAT32[2,1].
        // Averages floating values over explicit axes. No execution or state mutation occurs here.
        // @end region="fluentMean"
        return model;
    }

    public static Model fluentMeanAxis() {
        // @start region="fluentMeanAxis"
        Model model = Model.builder().input(DataType.FLOAT32, 2, 3)
                .mean(1, false).build();
        // Input: FLOAT32[2,3]; symbolic output: FLOAT32[2].
        // Averages floating values over explicit axes. No execution or state mutation occurs here.
        // @end region="fluentMeanAxis"
        return model;
    }

    public static Model fluentMin() {
        // @start region="fluentMin"
        Model model = Model.builder().input(DataType.FLOAT32, 2, 3)
                .min(new int[]{1}, true).build();
        // Input: FLOAT32[2,3]; symbolic output: FLOAT32[2,1].
        // Reduces minima; floating tied extrema share gradient contributions. No execution or state mutation occurs here.
        // @end region="fluentMin"
        return model;
    }

    public static Model fluentMinAxis() {
        // @start region="fluentMinAxis"
        Model model = Model.builder().input(DataType.FLOAT32, 2, 3)
                .min(1, false).build();
        // Input: FLOAT32[2,3]; symbolic output: FLOAT32[2].
        // Reduces minima; floating tied extrema share gradient contributions. No execution or state mutation occurs here.
        // @end region="fluentMinAxis"
        return model;
    }

    public static Model fluentMax() {
        // @start region="fluentMax"
        Model model = Model.builder().input(DataType.FLOAT32, 2, 3)
                .max(new int[]{1}, true).build();
        // Input: FLOAT32[2,3]; symbolic output: FLOAT32[2,1].
        // Reduces maxima; floating tied extrema share gradient contributions. No execution or state mutation occurs here.
        // @end region="fluentMax"
        return model;
    }

    public static Model fluentMaxAxis() {
        // @start region="fluentMaxAxis"
        Model model = Model.builder().input(DataType.FLOAT32, 2, 3)
                .max(1, false).build();
        // Input: FLOAT32[2,3]; symbolic output: FLOAT32[2].
        // Reduces maxima; floating tied extrema share gradient contributions. No execution or state mutation occurs here.
        // @end region="fluentMaxAxis"
        return model;
    }

    public static Model fluentProd() {
        // @start region="fluentProd"
        Model model = Model.builder().input(DataType.FLOAT32, 2, 3)
                .prod(new int[]{1}, true).build();
        // Input: FLOAT32[2,3]; symbolic output: FLOAT32[2,1].
        // Multiplies values over explicit axes. No execution or state mutation occurs here.
        // @end region="fluentProd"
        return model;
    }

    public static Model fluentProdAxis() {
        // @start region="fluentProdAxis"
        Model model = Model.builder().input(DataType.FLOAT32, 2, 3)
                .prod(1, false).build();
        // Input: FLOAT32[2,3]; symbolic output: FLOAT32[2].
        // Multiplies values over explicit axes. No execution or state mutation occurs here.
        // @end region="fluentProdAxis"
        return model;
    }

    public static Model fluentLogSumExp() {
        // @start region="fluentLogSumExp"
        Model model = Model.builder().input(DataType.FLOAT32, 2, 3)
                .logSumExp(new int[]{1}, true).build();
        // Input: FLOAT32[2,3]; symbolic output: FLOAT32[2,1].
        // Computes a stable log of summed exponentials over explicit axes. No execution or state mutation occurs here.
        // @end region="fluentLogSumExp"
        return model;
    }

    public static Model fluentLogSumExpAxis() {
        // @start region="fluentLogSumExpAxis"
        Model model = Model.builder().input(DataType.FLOAT32, 2, 3)
                .logSumExp(1, false).build();
        // Input: FLOAT32[2,3]; symbolic output: FLOAT32[2].
        // Computes a stable log of summed exponentials over explicit axes. No execution or state mutation occurs here.
        // @end region="fluentLogSumExpAxis"
        return model;
    }

    public static Model fluentVariance() {
        // @start region="fluentVariance"
        Model model = Model.builder().input(DataType.FLOAT32, 2, 3)
                .variance(new int[]{1}, true).build();
        // Input: FLOAT32[2,3]; symbolic output: FLOAT32[2,1].
        // Computes population variance over explicit axes, with correction zero. No execution or state mutation occurs here.
        // @end region="fluentVariance"
        return model;
    }

    public static Model fluentVarianceAxis() {
        // @start region="fluentVarianceAxis"
        Model model = Model.builder().input(DataType.FLOAT32, 2, 3)
                .variance(1, false).build();
        // Input: FLOAT32[2,3]; symbolic output: FLOAT32[2].
        // Computes population variance over explicit axes, with correction zero. No execution or state mutation occurs here.
        // @end region="fluentVarianceAxis"
        return model;
    }

    public static Model fluentStandardDeviation() {
        // @start region="fluentStandardDeviation"
        Model model = Model.builder().input(DataType.FLOAT32, 2, 3)
                .standardDeviation(new int[]{1}, true).build();
        // Input: FLOAT32[2,3]; symbolic output: FLOAT32[2,1].
        // Computes population standard deviation over explicit axes, with correction zero. No execution or state mutation occurs here.
        // @end region="fluentStandardDeviation"
        return model;
    }

    public static Model fluentStandardDeviationAxis() {
        // @start region="fluentStandardDeviationAxis"
        Model model = Model.builder().input(DataType.FLOAT32, 2, 3)
                .standardDeviation(1, false).build();
        // Input: FLOAT32[2,3]; symbolic output: FLOAT32[2].
        // Computes population standard deviation over explicit axes, with correction zero. No execution or state mutation occurs here.
        // @end region="fluentStandardDeviationAxis"
        return model;
    }

    public static Model fluentL1Norm() {
        // @start region="fluentL1Norm"
        Model model = Model.builder().input(DataType.FLOAT32, 2, 3)
                .l1Norm(new int[]{1}, true).build();
        // Input: FLOAT32[2,3]; symbolic output: FLOAT32[2,1].
        // Sums floating absolute values over explicit axes. No execution or state mutation occurs here.
        // @end region="fluentL1Norm"
        return model;
    }

    public static Model fluentL1NormAxis() {
        // @start region="fluentL1NormAxis"
        Model model = Model.builder().input(DataType.FLOAT32, 2, 3)
                .l1Norm(1, false).build();
        // Input: FLOAT32[2,3]; symbolic output: FLOAT32[2].
        // Sums floating absolute values over explicit axes. No execution or state mutation occurs here.
        // @end region="fluentL1NormAxis"
        return model;
    }

    public static Model fluentL2Norm() {
        // @start region="fluentL2Norm"
        Model model = Model.builder().input(DataType.FLOAT32, 2, 3)
                .l2Norm(new int[]{1}, true).build();
        // Input: FLOAT32[2,3]; symbolic output: FLOAT32[2,1].
        // Computes square root of summed squares over explicit axes. No execution or state mutation occurs here.
        // @end region="fluentL2Norm"
        return model;
    }

    public static Model fluentL2NormAxis() {
        // @start region="fluentL2NormAxis"
        Model model = Model.builder().input(DataType.FLOAT32, 2, 3)
                .l2Norm(1, false).build();
        // Input: FLOAT32[2,3]; symbolic output: FLOAT32[2].
        // Computes square root of summed squares over explicit axes. No execution or state mutation occurs here.
        // @end region="fluentL2NormAxis"
        return model;
    }

    public static Model fluentGlobalAveragePool1d() {
        // @start region="fluentGlobalAveragePool1d"
        Model model = Model.builder().input(DataType.FLOAT32, 2, 3, 4)
                .globalAveragePool1d().build();
        // Input: FLOAT32[2,3,4]; symbolic output: FLOAT32[2,3].
        // Averages all channel-first spatial axes, retaining batch and channel. No execution or state mutation occurs here.
        // @end region="fluentGlobalAveragePool1d"
        return model;
    }

    public static Model fluentGlobalMaxPool1d() {
        // @start region="fluentGlobalMaxPool1d"
        Model model = Model.builder().input(DataType.FLOAT32, 2, 3, 4)
                .globalMaxPool1d().build();
        // Input: FLOAT32[2,3,4]; symbolic output: FLOAT32[2,3].
        // Takes maxima over all channel-first spatial axes, retaining batch and channel. No execution or state mutation occurs here.
        // @end region="fluentGlobalMaxPool1d"
        return model;
    }

    public static Model fluentGlobalAveragePool2d() {
        // @start region="fluentGlobalAveragePool2d"
        Model model = Model.builder().input(DataType.FLOAT32, 2, 3, 4, 4)
                .globalAveragePool2d().build();
        // Input: FLOAT32[2,3,4,4]; symbolic output: FLOAT32[2,3].
        // Averages all channel-first spatial axes, retaining batch and channel. No execution or state mutation occurs here.
        // @end region="fluentGlobalAveragePool2d"
        return model;
    }

    public static Model fluentGlobalMaxPool2d() {
        // @start region="fluentGlobalMaxPool2d"
        Model model = Model.builder().input(DataType.FLOAT32, 2, 3, 4, 4)
                .globalMaxPool2d().build();
        // Input: FLOAT32[2,3,4,4]; symbolic output: FLOAT32[2,3].
        // Takes maxima over all channel-first spatial axes, retaining batch and channel. No execution or state mutation occurs here.
        // @end region="fluentGlobalMaxPool2d"
        return model;
    }

    public static Model fluentGlobalAveragePool3d() {
        // @start region="fluentGlobalAveragePool3d"
        Model model = Model.builder().input(DataType.FLOAT32, 2, 3, 4, 4, 4)
                .globalAveragePool3d().build();
        // Input: FLOAT32[2,3,4,4,4]; symbolic output: FLOAT32[2,3].
        // Averages all channel-first spatial axes, retaining batch and channel. No execution or state mutation occurs here.
        // @end region="fluentGlobalAveragePool3d"
        return model;
    }

    public static Model fluentGlobalMaxPool3d() {
        // @start region="fluentGlobalMaxPool3d"
        Model model = Model.builder().input(DataType.FLOAT32, 2, 3, 4, 4, 4)
                .globalMaxPool3d().build();
        // Input: FLOAT32[2,3,4,4,4]; symbolic output: FLOAT32[2,3].
        // Takes maxima over all channel-first spatial axes, retaining batch and channel. No execution or state mutation occurs here.
        // @end region="fluentGlobalMaxPool3d"
        return model;
    }

    public static Model fluentSelect() {
        // @start region="fluentSelect"
        Model model = Model.builder().input(DataType.FLOAT32, 2, 3)
                .select(1, 0).build();
        // Input: FLOAT32[2,3]; symbolic output: FLOAT32[2].
        // Selects one coordinate and removes its axis. No execution or state mutation occurs here.
        // @end region="fluentSelect"
        return model;
    }

    public static Model fluentGather() {
        // @start region="fluentGather"
        Model model = Model.builder().input(DataType.FLOAT32, 2, 3).input("indices", new TensorDescriptor(DataType.INT64, Shape.of(2)))
                .gather("indices", 1).build();
        // Input: FLOAT32[2,3]; symbolic output: FLOAT32[2,2].
        // Indexes activation data using an explicit named integral runtime input. No execution or state mutation occurs here.
        // @end region="fluentGather"
        return model;
    }

    public static Model fluentGatherElements() {
        // @start region="fluentGatherElements"
        Model model = Model.builder().input(DataType.FLOAT32, 2, 3).input("indices", new TensorDescriptor(DataType.INT64, Shape.of(2, 2)))
                .gatherElements("indices", 1).build();
        // Input: FLOAT32[2,3]; symbolic output: FLOAT32[2,2].
        // Indexes activation data using an explicit named integral runtime input. No execution or state mutation occurs here.
        // @end region="fluentGatherElements"
        return model;
    }

    public static Model fluentGatherNd() {
        // @start region="fluentGatherNd"
        Model model = Model.builder().input(DataType.FLOAT32, 2, 3).input("indices", new TensorDescriptor(DataType.INT64, Shape.of(1, 2)))
                .gatherNd("indices", 0).build();
        // Input: FLOAT32[2,3]; symbolic output: FLOAT32[1].
        // Indexes coordinate tuples using an explicit named integral runtime input. No execution or state mutation occurs here.
        // @end region="fluentGatherNd"
        return model;
    }

    public static Model fluentOneHot() {
        // @start region="fluentOneHot"
        Model model = Model.builder().input(DataType.INT64, 2, 3)
                .oneHot(4).build();
        // Input: INT64[2,3]; symbolic output: BOOL[2,3,4].
        // Appends a Boolean indicator axis to integral class IDs. No execution or state mutation occurs here.
        // @end region="fluentOneHot"
        return model;
    }

    public static Model fluentArgMax() {
        // @start region="fluentArgMax"
        Model model = Model.builder().input(DataType.FLOAT32, 2, 3)
                .argMax(1, true).build();
        // Input: FLOAT32[2,3]; symbolic output: INT64[2,1].
        // Returns nondifferentiable INT64 extremum indices. No execution or state mutation occurs here.
        // @end region="fluentArgMax"
        return model;
    }

    public static Model fluentArgMin() {
        // @start region="fluentArgMin"
        Model model = Model.builder().input(DataType.FLOAT32, 2, 3)
                .argMin(1, true).build();
        // Input: FLOAT32[2,3]; symbolic output: INT64[2,1].
        // Returns nondifferentiable INT64 extremum indices. No execution or state mutation occurs here.
        // @end region="fluentArgMin"
        return model;
    }

    public static Model fluentTopKValues() {
        // @start region="fluentTopKValues"
        Model model = Model.builder().input(DataType.FLOAT32, 2, 3)
                .topKValues(2, 1).build();
        // Input: FLOAT32[2,3]; symbolic output: FLOAT32[2,2].
        // Selects the values port of a largest, sorted TopK; gradients follow selected values. No execution or state mutation occurs here.
        // @end region="fluentTopKValues"
        return model;
    }

    public static Model fluentTopKIndices() {
        // @start region="fluentTopKIndices"
        Model model = Model.builder().input(DataType.FLOAT32, 2, 3)
                .topKIndices(2, 1).build();
        // Input: FLOAT32[2,3]; symbolic output: INT64[2,2].
        // Selects the nondifferentiable INT64 index port of a largest, sorted TopK. No execution or state mutation occurs here.
        // @end region="fluentTopKIndices"
        return model;
    }

    public static Model fluentZerosLike() {
        // @start region="fluentZerosLike"
        Model model = Model.builder().input(DataType.FLOAT32, 2, 3)
                .zerosLike().build();
        // Input: FLOAT32[2,3]; symbolic output: FLOAT32[2,3].
        // Returns typed zeros matching the activation descriptor, not its values. No execution or state mutation occurs here.
        // @end region="fluentZerosLike"
        return model;
    }

    public static Model fluentOnesLike() {
        // @start region="fluentOnesLike"
        Model model = Model.builder().input(DataType.FLOAT32, 2, 3)
                .onesLike().build();
        // Input: FLOAT32[2,3]; symbolic output: FLOAT32[2,3].
        // Returns typed ones matching the activation descriptor, not its values. No execution or state mutation occurs here.
        // @end region="fluentOnesLike"
        return model;
    }

    public static Model fluentFull() {
        // @start region="fluentFull"
        Model model = Model.builder().input(DataType.FLOAT32, 2, 3)
                .full(Shape.of(2, 3), ScalarValue.float32(7)).build();
        // Input: FLOAT32[2,3]; symbolic output: FLOAT32[2,3].
        // Replaces the activation with an explicitly shaped constant fill. No execution or state mutation occurs here.
        // @end region="fluentFull"
        return model;
    }

    public static Model fluentIota() {
        // @start region="fluentIota"
        Model model = Model.builder().input(DataType.FLOAT32, 2, 3)
                .iota(Shape.of(2, 3), 1, DataType.INT64).build();
        // Input: FLOAT32[2,3]; symbolic output: INT64[2,3].
        // Replaces the activation with an integer coordinate grid. No execution or state mutation occurs here.
        // @end region="fluentIota"
        return model;
    }

    public static Model fluentFork() {
        // @start region="fluentFork"
        Model model = Model.builder().input(DataType.FLOAT32, 32, 64).seed(42)
                .fork("features")
                    .branch("left", b -> b.linear(32).relu())
                    .branch("right", b -> b.linear(16).silu())
                .concat(-1).named("classifier").linear(10).build();
        // Both branches receive [32,64]; outputs [32,32] and [32,16] join to [32,48].
        // Final symbolic logits: FLOAT32[32,10]. Parameters remain cold declarations.
        // @end region="fluentFork"
        return model;
    }

    public static Model branchConfigured() {
        // @start region="branchConfigured"
        Model model = Model.builder().input(DataType.FLOAT32, 2, 3)
                .fork("features")
                    .branch("twice", b -> b.then(x -> x.mul(ScalarValue.float32(2))))
                    .branch("square", b -> b.then(x -> x.mul(x)))
                .add().build();
        // Input X[2,3]; output 2*X + X*X, same shape. For all X=2, all outputs are 8.
        // Each callback receives a fresh builder at outer build time, not during execution.
        // @end region="branchConfigured"
        return model;
    }

    public static Model branchExisting() {
        // @start region="branchExisting"
        Model shared = Model.builder().input(DataType.FLOAT32, 2, 3)
                .named("projection").linear(2, false).build();
        Model model = Model.builder().input(DataType.FLOAT32, 2, 3)
                .fork("shared")
                    .branch("first", shared)
                    .branch("second", shared)
                .concat(-1).build();
        // Both outputs [2,2] use ONE shared weight[2,3]; concatenation returns [2,4].
        // Canonical state: shared/first/projection/weight, not a second alias under second/.
        // @end region="branchExisting"
        return model;
    }

    public static Model branchAdd() {
        // @start region="branchAdd"
        Model model = Model.builder().input(DataType.FLOAT32, 2, 3)
                .fork("sum")
                    .branch("skip", b -> b.identity())
                    .branch("twice", b -> b.then(x -> x.mul(ScalarValue.float32(2))))
                .add().build();
        // X[2,3] -> X + 2*X = 3*X; input gradient of sum(output) is all 3.
        // Exact branch output descriptors are required; no implicit broadcasting.
        // @end region="branchAdd"
        return model;
    }

    public static Model branchMultiply() {
        // @start region="branchMultiply"
        Model model = Model.builder().input(DataType.FLOAT32, 2, 3)
                .fork("product")
                    .branch("first", b -> b.identity())
                    .branch("second", b -> b.identity())
                .multiply().build();
        // X[2,3] -> X*X, same shape; gradient of sum(output) is 2*X.
        // @end region="branchMultiply"
        return model;
    }

    public static Model branchStack() {
        // @start region="branchStack"
        Model model = Model.builder().input(DataType.FLOAT32, 2, 3)
                .fork("stack")
                    .branch("positive", b -> b.identity())
                    .branch("negative", b -> b.then(Tensor::neg))
                .stack(0).build();
        // X[2,3] -> [X,-X], FLOAT32[2,2,3]; new axis zero enumerates branches.
        // @end region="branchStack"
        return model;
    }

    /** Executes published fragments and verifies real compiled fluent graphs. */
    public static void verify() {
        fluentIdentity();
        fluentGelu();
        fluentGeluTanhApproximation();
        fluentSilu();
        fluentSoftplus();
        fluentLeakyRelu();
        fluentElu();
        fluentSoftmax();
        fluentLogSoftmax();
        fluentReshape();
        fluentReshapeExtents();
        fluentFlatten();
        fluentPermute();
        fluentSqueeze();
        fluentExpandDims();
        fluentExpand();
        fluentTile();
        fluentSliceAxis();
        fluentPad();
        fluentCast();
        fluentSum();
        fluentSumAxis();
        fluentMean();
        fluentMeanAxis();
        fluentMin();
        fluentMinAxis();
        fluentMax();
        fluentMaxAxis();
        fluentProd();
        fluentProdAxis();
        fluentLogSumExp();
        fluentLogSumExpAxis();
        fluentVariance();
        fluentVarianceAxis();
        fluentStandardDeviation();
        fluentStandardDeviationAxis();
        fluentL1Norm();
        fluentL1NormAxis();
        fluentL2Norm();
        fluentL2NormAxis();
        fluentGlobalAveragePool1d();
        fluentGlobalMaxPool1d();
        fluentGlobalAveragePool2d();
        fluentGlobalMaxPool2d();
        fluentGlobalAveragePool3d();
        fluentGlobalMaxPool3d();
        fluentSelect();
        fluentGather();
        fluentGatherElements();
        fluentGatherNd();
        fluentOneHot();
        fluentArgMax();
        fluentArgMin();
        fluentTopKValues();
        fluentTopKIndices();
        fluentZerosLike();
        fluentOnesLike();
        fluentFull();
        fluentIota();
        fluentFork(); branchExisting(); branchStack();
        for (String provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
                Execution execution = Execution.on(runtime);
                Tensor x = Tensor.input(DataType.FLOAT32, Shape.of(2, 3));
                var feeds = Map.of(x, HostValue.floats(Shape.of(2, 3), -2, -1, 0, 1, 2, 3));
                Tensor y = branchConfigured().forward(x);
                expect(execution.compute(y, feeds), 0, -1, 0, 3, 8, 15);
                expect(execution.backward(y.sum(), List.of(x), feeds).gradients().getFirst(), -2, 0, 2, 4, 6, 8);
                Tensor sum = branchAdd().forward(x);
                expect(execution.compute(sum, feeds), -6, -3, 0, 3, 6, 9);
                Tensor product = branchMultiply().forward(x);
                expect(execution.compute(product, feeds), 4, 1, 0, 1, 4, 9);
                expect(execution.backward(product.sum(), List.of(x), feeds).gradients().getFirst(), -4, -2, 0, 2, 4, 6);
                Tensor image = Tensor.input(DataType.FLOAT32, Shape.of(1, 1, 2, 2));
                Model pooling = Model.builder().input(image.descriptor()).globalAveragePool2d().build();
                var pixels = Map.of(image, HostValue.floats(Shape.of(1, 1, 2, 2), 1, 2, 3, 4));
                Tensor average = pooling.forward(image);
                expect(execution.compute(average, pixels), 2.5f);
                expect(execution.backward(average.sum(), List.of(image), pixels).gradients().getFirst(), .25f, .25f, .25f, .25f);
                if (provider.equals("xla")) verifyNamedIndices(execution);
            }
        }
    }

    private static void verifyNamedIndices(Execution execution) {
        Model model = Model.builder().input(DataType.FLOAT32, 2, 3)
                .input("indices", new TensorDescriptor(DataType.INT64, Shape.of(3)))
                .gather("indices", 1).build();
        Tensor x = Tensor.input(model.inputDescriptors().getFirst());
        Tensor indices = Tensor.input(model.inputDescriptors().get(1));
        Tensor y = model.forward(List.of(x, indices)).getFirst();
        var feeds = Map.of(x, HostValue.floats(Shape.of(2, 3), 1, 2, 3, 4, 5, 6),
                indices, HostValue.longs(Shape.of(3), 2, 0, 2));
        expect(execution.compute(y, feeds), 3, 1, 3, 6, 4, 6);
        expect(execution.backward(y.sum(), List.of(x), feeds).gradients().getFirst(), 1, 0, 2, 1, 0, 2);
    }

    private static void expect(HostValue actual, float... expected) {
        float[] values = actual.toFloatArray();
        if (values.length != expected.length) throw new AssertionError("Unexpected value count");
        for (int i = 0; i < values.length; i++)
            if (!Float.isFinite(values[i]) || Math.abs(values[i] - expected[i]) > 1e-5f)
                throw new AssertionError("Expected " + expected[i] + " at " + i + ", got " + values[i]);
    }
}
