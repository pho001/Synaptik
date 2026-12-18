package io.github.pho001.synaptik.extensions.workbench.model;

import io.github.pho001.synaptik.tensor.shape.Dimension;
import io.github.pho001.synaptik.tensor.shape.DynamicDimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import java.util.Arrays;
import java.util.OptionalLong;
import java.util.stream.Collectors;

final class InputShapes {
    private InputShapes() {}

    static boolean hasFeatureAxis(Shape shape) {
        return shape.isRanked() && shape.rank() >= 2 && shape.dimension(-1).isStatic();
    }

    static boolean canEdit(Shape shape) {
        return shape.isRanked() && shape.dimensions().stream().allMatch(axis ->
                axis.isStatic() || axis.dynamicSymbol().filter(InputShapes::axisName).isPresent());
    }

    static OptionalLong workflowWidth(Shape input, Shape observed) {
        return observed == null || !observed.isRanked() || observed.rank() != input.rank()
                ? OptionalLong.empty() : observed.dimension(-1).staticSize();
    }

    static String describe(Shape shape) { return "[" + shapeText(shape, ", ") + "]"; }

    static String shapeText(Shape shape) { return shapeText(shape, " "); }

    private static String shapeText(Shape shape, String delimiter) {
        if (!shape.isRanked()) return shape.toString();
        if (shape.rank() == 0) return "scalar";
        return shape.dimensions().stream().map(axis -> axis instanceof StaticDimension extent ? Long.toString(extent.size())
                : axis.dynamicSymbol().orElseGet(axis::toString)).collect(Collectors.joining(delimiter));
    }

    static Shape parseInputShape(String text) {
        var value = text.strip();
        if (value.equals("scalar")) return Shape.scalar();
        Dimension[] dimensions = Arrays.stream(value.split("[ ,]+")).map(InputShapes::parseAxis).toArray(Dimension[]::new);
        if (dimensions.length == 0) throw new IllegalArgumentException("Enter a shape or scalar.");
        return Shape.ofDimensions(dimensions);
    }

    static Dimension parseAxis(String axis) {
        if (axis.matches("[0-9]+")) return new StaticDimension(Long.parseLong(axis));
        if (axisName(axis)) return new DynamicDimension(axis);
        throw new IllegalArgumentException("Enter non-negative extents or named axes, e.g. batch 16.");
    }

    static boolean axisName(String name) { return name.matches("[\\p{L}_][\\p{L}\\p{N}_.-]*"); }

    static long extent(String text, String label) {
        try {
            long value = Long.parseLong(text.strip());
            if (value >= 0) return value;
        } catch (NumberFormatException ignored) {}
        throw new IllegalArgumentException(label + " must be a non-negative integer.");
    }
}
