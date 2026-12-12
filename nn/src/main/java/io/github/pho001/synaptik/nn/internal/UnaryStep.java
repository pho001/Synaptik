package io.github.pho001.synaptik.nn.internal;

import io.github.pho001.synaptik.tensor.Tensor;
import java.util.Arrays;
import java.util.Map;
import java.util.Objects;
import java.util.function.UnaryOperator;

/** A tensor operation and the metadata shared by its standalone and sequential forms. */
public record UnaryStep(String kind, UnaryOperator<Tensor> operation, Map<String, String> attributes) {
    public static UnaryStep squeeze(int axis) {
        return new UnaryStep("squeeze", input -> input.squeeze(axis), Map.of("axis", Integer.toString(axis)));
    }

    public static UnaryStep expandDims(int axis) {
        return new UnaryStep("expandDims", input -> input.expandDims(axis), Map.of("axis", Integer.toString(axis)));
    }

    public static UnaryStep permute(int[] axes) {
        int[] order = Objects.requireNonNull(axes, "axes").clone();
        return new UnaryStep("permute", input -> input.permute(order), Map.of("axes", Arrays.toString(order)));
    }
}
