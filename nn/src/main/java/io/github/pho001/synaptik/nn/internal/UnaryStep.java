package io.github.pho001.synaptik.nn.internal;

import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.util.Arrays;
import java.util.Map;
import java.util.Objects;
import java.util.function.UnaryOperator;

/** A tensor operation and the metadata shared by its standalone and sequential forms. */
public record UnaryStep(String kind, UnaryOperator<Tensor> operation, Map<String, String> attributes) {
    public static UnaryStep reshape(Shape shape) {
        Objects.requireNonNull(shape, "shape");
        return new UnaryStep("reshape", input -> input.reshape(shape), Map.of("shape", shape.toString()));
    }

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

    public static UnaryStep expand(Shape shape) {
        Objects.requireNonNull(shape, "shape");
        return new UnaryStep("expand", input -> input.expand(shape), Map.of("shape", shape.toString()));
    }

    public static UnaryStep tile(long[] repeats) {
        long[] counts = Objects.requireNonNull(repeats, "repeats").clone();
        return new UnaryStep("tile", input -> input.tile(counts), Map.of("repeats", Arrays.toString(counts)));
    }

    public static UnaryStep sliceAxis(int axis, long start, long end, long step) {
        return new UnaryStep("sliceAxis", input -> input.sliceAxis(axis, start, end, step),
                Map.of("axis", Integer.toString(axis), "start", Long.toString(start),
                        "end", Long.toString(end), "step", Long.toString(step)));
    }
}
