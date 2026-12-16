package io.github.pho001.synaptik.stablehlo;

import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.operation.SpatialOperation.TransposedConvolution;
import io.github.pho001.synaptik.tensor.operation.TransposedConvolutionInference;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.StringJoiner;

/** Channel-first transposed convolution and native convolution adjoints. */
final class SpatialConvolutionAdjoints {
    private SpatialConvolutionAdjoints() {}

    static MlirContext.Value transposed(MlirContext c, List<MlirContext.Value> in,
            TensorDescriptor out, TransposedConvolution operation) {
        DataType type = MlirContext.workType(out.dataType());
        if (empty(out.shape())) return c.zero(type, out.shape());
        var input = in.get(0);
        var weights = in.get(1);
        MlirContext.Value sum;
        if (empty(input.shape())) {
            sum = c.zero(type, out.shape());
        } else {
            int dimensions = operation.axes().size();
            var strides = new long[dimensions];
            var dilation = new long[dimensions];
            var padding = new long[dimensions][2];
            for (int i = 0; i < dimensions; i++) {
                var axis = operation.axes().get(i);
                strides[i] = axis.stride();
                dilation[i] = axis.dilation();
                long inputSize = MlirContext.dim(input.shape(), i + 2);
                long kernelSize = MlirContext.dim(weights.shape(), i + 2);
                long outputSize = MlirContext.dim(out.shape(), i + 2);
                long before = TransposedConvolutionInference.leadingCrop(
                        axis, operation.padding(), inputSize, kernelSize, outputSize);
                // Reverse the kernel, dilate the input, then shift the convolution window.
                padding[i][0] = Math.subtractExact(dilated(kernelSize, dilation[i]) - 1, before);
                padding[i][1] = Math.addExact(outputSize - dilated(inputSize, strides[i]), before);
            }
            sum = transposedConvolution(c, c.convert(input, type), c.convert(weights, type),
                    new TensorDescriptor(type, out.shape()), strides, padding, dilation, operation.groups());
        }
        if (operation.bias()) {
            var bias = c.broadcast(c.convert(in.get(2), type), out.shape(), List.of(1));
            sum = c.binary("add", sum, bias);
        }
        return sum;
    }

    static MlirContext.Value inputGradient(MlirContext c, List<MlirContext.Value> in,
            TensorDescriptor out, long[] strides, long[] padding, long[] dilation, long groups) {
        DataType type = MlirContext.workType(out.dataType());
        if (empty(out.shape()) || empty(in.get(0).shape()) || empty(in.get(1).shape())) {
            return c.zero(type, out.shape());
        }
        MlirContext.Value cotangent = c.convert(in.get(0), type);
        MlirContext.Value weights = c.convert(in.get(1), type);
        long[][] transposePadding = new long[strides.length][2];
        for (int axis = 0; axis < strides.length; axis++) {
            long kernel = dilated(MlirContext.dim(weights.shape(), axis + 2), dilation[axis]);
            long gradient = dilated(MlirContext.dim(cotangent.shape(), axis + 2), strides[axis]);
            long before = kernel - 1 - padding[axis];
            transposePadding[axis][0] = before;
            transposePadding[axis][1] = Math.addExact(MlirContext.dim(out.shape(), axis + 2), kernel - 1)
                    - gradient - before;
        }
        return transposedConvolution(c, cotangent, weights, new TensorDescriptor(type, out.shape()),
                strides, transposePadding, dilation, groups);
    }

    static MlirContext.Value weightGradient(MlirContext c, List<MlirContext.Value> in,
            TensorDescriptor out, long[] strides, long[] padding, long[] dilation, long groups) {
        DataType type = MlirContext.workType(out.dataType());
        if (empty(out.shape()) || empty(in.get(0).shape()) || empty(in.get(1).shape())) {
            return c.zero(type, out.shape());
        }
        MlirContext.Value input = c.convert(in.get(0), type);
        MlirContext.Value cotangent = c.convert(in.get(1), type);
        long[][] transposePadding = new long[strides.length][2];
        for (int axis = 0; axis < strides.length; axis++) {
            long kernel = dilated(MlirContext.dim(out.shape(), axis + 2), dilation[axis]);
            long gradient = dilated(MlirContext.dim(cotangent.shape(), axis + 2), strides[axis]);
            transposePadding[axis][0] = padding[axis];
            transposePadding[axis][1] = Math.addExact(gradient - MlirContext.dim(input.shape(), axis + 2),
                    kernel - padding[axis] - 1);
        }
        // Original batch becomes the feature contraction. Feature groups become batch groups;
        // no per-example weight-gradient tensor or subsequent batch reduction is materialized.
        return convolution(c, input, cotangent, new TensorDescriptor(type, out.shape()),
                dilation, transposePadding, ones(strides.length), strides, 1, groups, true);
    }

    private static MlirContext.Value transposedConvolution(MlirContext c, MlirContext.Value input,
            MlirContext.Value weights, TensorDescriptor out, long[] strides, long[][] padding, long[] dilation,
            long groups) {
        if (groups != 1) weights = transposeGroups(c, weights, groups);
        // Reverse only the spatial kernel axes. Swapping feature axes is expressed in dnums.
        long[] spatialAxes = new long[strides.length];
        for (int axis = 0; axis < spatialAxes.length; axis++) spatialAxes[axis] = axis + 2;
        weights = c.one("reverse", List.of(weights), new TensorDescriptor(out.dataType(), weights.shape()),
                "dimensions = " + MlirContext.i64Array(spatialAxes));
        return convolution(c, input, weights, out, ones(strides.length), padding, strides, dilation, groups, 1, false);
    }

    private static MlirContext.Value transposeGroups(MlirContext c, MlirContext.Value weights, long groups) {
        long[] original = MlirContext.dims(weights.shape());
        long[] split = new long[original.length + 1];
        split[0] = groups;
        split[1] = original[0] / groups;
        System.arraycopy(original, 1, split, 2, original.length - 1);
        MlirContext.Value grouped = c.reshape(weights, Shape.of(split));
        var permutation = new ArrayList<Integer>(split.length);
        permutation.add(1);
        permutation.add(0);
        for (int axis = 2; axis < split.length; axis++) permutation.add(axis);
        grouped = c.transpose(grouped, permutation);
        original[0] /= groups;
        original[1] = Math.multiplyExact(original[1], groups);
        return c.reshape(grouped, Shape.of(original));
    }

    private static MlirContext.Value convolution(MlirContext c, MlirContext.Value lhs, MlirContext.Value rhs,
            TensorDescriptor out, long[] strides, long[][] padding, long[] lhsDilation, long[] rhsDilation,
            long featureGroups, long batchGroups, boolean weightGradient) {
        int dimensions = strides.length;
        var axes = new StringBuilder();
        for (int i = 0; i < dimensions; i++) axes.append(", ").append(i);
        String spatial = axes.append(']').toString();
        String lhsLayout = (weightGradient ? "[f, b" : "[b, f") + spatial;
        String outLayout = (weightGradient ? "[f, b" : "[b, f") + spatial;
        String layout = "#stablehlo.conv<" + lhsLayout + "x[i, o" + spatial + "->" + outLayout + ">";
        var pads = new StringJoiner(", ", "dense<[", "]> : tensor<" + dimensions + "x2xi64>");
        for (long[] edges : padding) pads.add("[" + edges[0] + ", " + edges[1] + "]");
        String reversals = "array<i1: false" + ", false".repeat(dimensions - 1) + ">";
        // Padding/dilation holes are absent contributions, as in JAX native convolution. They
        // intentionally do not restore the former dense decomposition's 0 * NaN/Inf products.
        return c.one("convolution", List.of(lhs, rhs), out,
                "dimension_numbers = " + layout
                        + ", window_strides = " + MlirContext.i64Array(strides)
                        + ", padding = " + pads
                        + ", lhs_dilation = " + MlirContext.i64Array(lhsDilation)
                        + ", rhs_dilation = " + MlirContext.i64Array(rhsDilation)
                        + ", window_reversal = " + reversals
                        + ", batch_group_count = " + batchGroups + " : i64, feature_group_count = " + featureGroups + " : i64"
                        + ", precision_config = [#stablehlo<precision DEFAULT>, #stablehlo<precision DEFAULT>]");
    }

    private static long dilated(long size, long dilation) {
        return Math.addExact(Math.multiplyExact(size - 1, dilation), 1);
    }

    private static long[] ones(int count) {
        long[] values = new long[count];
        Arrays.fill(values, 1);
        return values;
    }

    private static boolean empty(Shape shape) {
        for (long size : MlirContext.dims(shape)) if (size == 0) return true;
        return false;
    }
}
