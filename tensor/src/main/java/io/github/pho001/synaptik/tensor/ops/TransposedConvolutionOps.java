package io.github.pho001.synaptik.tensor.ops;

import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.operation.SpatialOperation.TransposedConvolution;
import io.github.pho001.synaptik.tensor.precision.AutocastRules;
import java.util.List;

/** Constructs native channel-first transposed convolutions in any spatial rank. */
public final class TransposedConvolutionOps {
    private TransposedConvolutionOps() {}

    /**
     * Applies grouped transposed convolution, without a bias term.
     * @param input source tensor of shape [N, C_in, spatial...]
     * @param weight tensor of shape [C_in, C_out/groups, kernel...]
     * @param geometry transposed convolution descriptor with bias disabled
     * @return lazy tensor of shape [N, C_out, output spatial...]
     */
    public static Tensor convTranspose(Tensor input, Tensor weight, TransposedConvolution geometry) {
        return AutocastRules.produce(geometry, List.of(input, weight)).output(0);
    }

    /**
     * Applies grouped transposed convolution, with one bias value for each output channel.
     * @param input source tensor of shape [N, C_in, spatial...]
     * @param weight tensor of shape [C_in, C_out/groups, kernel...]
     * @param bias rank-one tensor of length C_out
     * @param geometry transposed convolution descriptor with bias enabled
     * @return lazy tensor of shape [N, C_out, output spatial...]
     */
    public static Tensor convTranspose(Tensor input, Tensor weight, Tensor bias, TransposedConvolution geometry) {
        return AutocastRules.produce(geometry, List.of(input, weight, bias)).output(0);
    }

    /** Pulls a cotangent back to data, weights, and the optional bias, in operand order. */
    public static List<Tensor> adjointComposition(TransposedConvolution geometry, List<Tensor> operands, Tensor cotangent) {
        return ConvolutionAdjointComposition.transpose(geometry, operands, cotangent);
    }
}
