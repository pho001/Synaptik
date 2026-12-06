package io.github.pho001.synaptik.stablehlo;

import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.Conv2dAttrs;
import io.github.pho001.synaptik.tensor.operation.Conv3dAttrs;
import io.github.pho001.synaptik.tensor.operation.SpatialOperation;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.util.Arrays;
import java.util.List;
import java.util.StringJoiner;

/** Channel-first spatial convolutions, with literal-zero boundary semantics. */
final class SpatialConvolutionLowering {
    private SpatialConvolutionLowering() {}

    static MlirContext.Value lower(MlirContext c, List<MlirContext.Value> in,
            TensorDescriptor out, Conv2dAttrs attrs) {
        return lower(c, in, out,
                new long[]{attrs.strideHeight(), attrs.strideWidth()},
                new long[]{attrs.paddingHeight(), attrs.paddingWidth()},
                new long[]{attrs.dilationHeight(), attrs.dilationWidth()}, attrs.groups());
    }

    static MlirContext.Value lower(MlirContext c, List<MlirContext.Value> in,
            TensorDescriptor out, Conv3dAttrs attrs) {
        return lower(c, in, out,
                new long[]{attrs.strideDepth(), attrs.strideHeight(), attrs.strideWidth()},
                new long[]{attrs.paddingDepth(), attrs.paddingHeight(), attrs.paddingWidth()},
                new long[]{attrs.dilationDepth(), attrs.dilationHeight(), attrs.dilationWidth()}, attrs.groups());
    }

    static MlirContext.Value lower(MlirContext c, List<MlirContext.Value> in,
            TensorDescriptor out, SpatialOperation.SameConvolution same) {
        int axes = same.strides().size();
        var strides = new long[axes];
        var dilation = new long[axes];
        var before = new long[axes];
        var after = new long[axes];
        for (int i = 0; i < axes; i++) {
            long size = MlirContext.dim(in.getFirst().shape(), i + 2);
            long kernel = MlirContext.dim(in.get(1).shape(), i + 2);
            strides[i] = same.strides().get(i);
            dilation[i] = same.dilations().get(i);
            long effective = Math.incrementExact(Math.multiplyExact(kernel - 1, dilation[i]));
            long total = Math.max(0, effective - (Math.floorMod(size - 1, strides[i]) + 1));
            before[i] = same.lower() ? total - total / 2 : total / 2;
            after[i] = total - before[i];
        }
        return lower(c, in, out, strides, before, after, dilation, same.groups());
    }

    static MlirContext.Value lower(MlirContext c, List<MlirContext.Value> in,
            TensorDescriptor out, SpatialOperation.Convolution conv) {
        int n = conv.axes().size();
        var strides = new long[n];
        var dilation = new long[n];
        var before = new long[n];
        var after = new long[n];
        boolean same = conv.padding() == SpatialOperation.PoolPadding.SAME_LOWER
                || conv.padding() == SpatialOperation.PoolPadding.SAME_UPPER;
        for (int i = 0; i < n; i++) {
            var axis = conv.axes().get(i);
            strides[i] = axis.stride();
            dilation[i] = axis.dilation();
            before[i] = axis.before();
            after[i] = axis.after();
            if (same) {
                long size = MlirContext.dim(in.getFirst().shape(), i + 2);
                long kernel = MlirContext.dim(in.get(1).shape(), i + 2);
                long effective = Math.incrementExact(Math.multiplyExact(kernel - 1, axis.dilation()));
                long total = Math.max(0, effective - (Math.floorMod(size - 1, axis.stride()) + 1));
                before[i] = conv.padding() == SpatialOperation.PoolPadding.SAME_LOWER ? total - total / 2 : total / 2;
                after[i] = total - before[i];
            }
        }
        return lower(c, in, out, strides, before, after, dilation, conv.groups());
    }

    static MlirContext.Value inputGradient(MlirContext c, List<MlirContext.Value> in,
            TensorDescriptor out, Conv2dAttrs attrs) {
        return SpatialConvolutionAdjoints.inputGradient(c, in, out,
                new long[]{attrs.strideHeight(), attrs.strideWidth()},
                new long[]{attrs.paddingHeight(), attrs.paddingWidth()},
                new long[]{attrs.dilationHeight(), attrs.dilationWidth()}, attrs.groups());
    }

    static MlirContext.Value inputGradient(MlirContext c, List<MlirContext.Value> in,
            TensorDescriptor out, Conv3dAttrs attrs) {
        return SpatialConvolutionAdjoints.inputGradient(c, in, out,
                new long[]{attrs.strideDepth(), attrs.strideHeight(), attrs.strideWidth()},
                new long[]{attrs.paddingDepth(), attrs.paddingHeight(), attrs.paddingWidth()},
                new long[]{attrs.dilationDepth(), attrs.dilationHeight(), attrs.dilationWidth()}, attrs.groups());
    }

    static MlirContext.Value weightGradient(MlirContext c, List<MlirContext.Value> in,
            TensorDescriptor out, Conv2dAttrs attrs) {
        return SpatialConvolutionAdjoints.weightGradient(c, in, out,
                new long[]{attrs.strideHeight(), attrs.strideWidth()},
                new long[]{attrs.paddingHeight(), attrs.paddingWidth()},
                new long[]{attrs.dilationHeight(), attrs.dilationWidth()}, attrs.groups());
    }

    static MlirContext.Value weightGradient(MlirContext c, List<MlirContext.Value> in,
            TensorDescriptor out, Conv3dAttrs attrs) {
        return SpatialConvolutionAdjoints.weightGradient(c, in, out,
                new long[]{attrs.strideDepth(), attrs.strideHeight(), attrs.strideWidth()},
                new long[]{attrs.paddingDepth(), attrs.paddingHeight(), attrs.paddingWidth()},
                new long[]{attrs.dilationDepth(), attrs.dilationHeight(), attrs.dilationWidth()}, attrs.groups());
    }

    private static MlirContext.Value lower(MlirContext c, List<MlirContext.Value> in,
            TensorDescriptor out, long[] strides, long[] padding, long[] dilation, long groups) {
        return lower(c, in, out, strides, padding, padding, dilation, groups);
    }

    private static MlirContext.Value lower(MlirContext c, List<MlirContext.Value> in,
            TensorDescriptor out, long[] strides, long[] before, long[] after, long[] dilation, long groups) {
        DataType type = MlirContext.workType(out.dataType());
        // Avoid unsupported native convolution domains, including zero output features/batches.
        if (empty(out.shape())) return c.zero(type, out.shape());
        if (groups == 1 && MlirContext.dim(out.shape(), 1) > 1) {
            var uniform = c.floatingSplat(in.get(1));
            var offset = in.size() == 3 ? c.floatingSplat(in.get(2)) : null;
            if (uniform != null && (in.size() == 2 || offset != null)) {
                // Preserve the graph's real weight/bias operands for named evaluation points.
                // Only the compiled invocation needs one output filter for this proven splat.
                var filterShape = MlirContext.dims(in.get(1).shape());
                filterShape[0] = 1;
                var filter = c.constant(uniform, Shape.of(filterShape));
                var operands = offset == null ? List.of(in.getFirst(), filter)
                        : List.of(in.getFirst(), filter, c.constant(offset, Shape.of(1)));
                var shape = MlirContext.dims(out.shape());
                shape[1] = 1;
                var small = out.withShape(Shape.of(shape));
                var lane = lower(c, operands, small, strides, before, after, dilation, 1);
                return c.explicitBroadcast(c.finish(lane, small), out.shape());
            }
        }
        MlirContext.Value sum;
        if (MlirContext.dim(in.get(1).shape(), 1) == 0) {
            sum = c.zero(type, out.shape());
        } else {
            MlirContext.Value input = c.convert(in.get(0), type);
            MlirContext.Value weights = c.convert(in.get(1), type);
            boolean padded = Arrays.stream(before).anyMatch(value -> value != 0)
                    || before != after && Arrays.stream(after).anyMatch(value -> value != 0);
            MlirContext.Value paddedInput = padded ? pad(c, input, before, after, ScalarValue.zero(type)) : input;
            sum = convolution(c, paddedInput, weights, new TensorDescriptor(type, out.shape()),
                    strides, dilation, groups);
            if (padded) {
                sum = preservePaddingClassification(c, sum, input, weights, before, after, strides, dilation);
            }
        }
        if (in.size() == 3) {
            MlirContext.Value bias = c.broadcast(c.convert(in.get(2), type), out.shape(), List.of(1));
            sum = c.binary("add", sum, bias);
        }
        return sum;
    }

    private static boolean empty(Shape shape) {
        for (long dimension : MlirContext.dims(shape)) if (dimension == 0) return true;
        return false;
    }

    private static MlirContext.Value pad(MlirContext c, MlirContext.Value input,
            long[] before, long[] after, ScalarValue fill) {
        long[] low = new long[input.shape().rank()];
        System.arraycopy(before, 0, low, 2, before.length);
        long[] high = low;
        if (before != after) {
            high = new long[low.length];
            System.arraycopy(after, 0, high, 2, after.length);
        }
        return c.pad(input, low, high, new long[low.length], fill);
    }

    private static MlirContext.Value convolution(MlirContext c, MlirContext.Value input,
            MlirContext.Value weights, TensorDescriptor out, long[] strides, long[] dilation, long groups) {
        int dimensions = strides.length;
        var spatial = new StringJoiner(", ", ", ", "]");
        for (int i = 0; i < dimensions; i++) spatial.add(Integer.toString(i));
        String layout = "#stablehlo.conv<[b, f" + spatial + "x[o, i" + spatial + "->[b, f" + spatial + ">";
        long[] ones = new long[dimensions];
        Arrays.fill(ones, 1);
        String reversals = "array<i1: " + String.join(", ", java.util.Collections.nCopies(dimensions, "false")) + ">";
        return c.one("convolution", List.of(input, weights), out,
                "dimension_numbers = " + layout
                        + ", window_strides = " + MlirContext.i64Array(strides)
                        + ", padding = dense<0> : tensor<" + dimensions + "x2xi64>"
                        + ", lhs_dilation = " + MlirContext.i64Array(ones)
                        + ", rhs_dilation = " + MlirContext.i64Array(dilation)
                        + ", window_reversal = " + reversals
                        + ", batch_group_count = 1 : i64, feature_group_count = " + groups + " : i64"
                        + ", precision_config = [#stablehlo<precision DEFAULT>, #stablehlo<precision DEFAULT>]");
    }

    private static MlirContext.Value preservePaddingClassification(MlirContext c, MlirContext.Value sum,
            MlirContext.Value input, MlirContext.Value weights, long[] before, long[] after, long[] strides, long[] dilation) {
        // Optimizers may absorb an explicit +0 pad into the native convolution. Such a convolution
        // can skip boundary products, whereas our source semantics require +0 * Inf/NaN = NaN.
        // Detect those products with a finite 0/1 convolution, shared by all batches and groups.
        MlirContext.Value finite = c.one("is_finite", List.of(weights),
                new TensorDescriptor(DataType.BOOL, weights.shape()), "");
        MlirContext.Value exceptional = c.reduce(c.unary("not", finite), List.of(1), "or", ScalarValue.bool(false));
        long[] kernelShape = MlirContext.dims(weights.shape());
        kernelShape[1] = 1;
        MlirContext.Value exceptionalKernel = c.reshape(c.convert(exceptional, DataType.FLOAT32), Shape.of(kernelShape));
        long[] maskShape = MlirContext.dims(input.shape());
        maskShape[0] = 1;
        maskShape[1] = 1;
        MlirContext.Value paddingMask = pad(c, c.zero(DataType.FLOAT32, Shape.of(maskShape)),
                before, after, ScalarValue.one(DataType.FLOAT32));
        long[] outputShape = MlirContext.dims(sum.shape());
        outputShape[0] = 1;
        MlirContext.Value count = convolution(c, paddingMask, exceptionalKernel,
                new TensorDescriptor(DataType.FLOAT32, Shape.of(outputShape)), strides, dilation, 1);
        MlirContext.Value contaminated = c.compare("GT", count, c.zero(DataType.FLOAT32, Shape.scalar()));
        return c.select(contaminated, c.number(sum.dataType(), Double.NaN, Shape.scalar()), sum);
    }
}
