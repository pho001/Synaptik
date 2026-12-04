package io.github.pho001.synaptik.execution;

import io.github.pho001.synaptik.artifact.StructuredGraph.ValueOperation;
import io.github.pho001.synaptik.artifact.ValueType.ComplexPrecision;
import io.github.pho001.synaptik.artifact.ValueImageOps;
import io.github.pho001.synaptik.image.ResizeGeometry;
import io.github.pho001.synaptik.image.ResizeGeometry.Axis;
import io.github.pho001.synaptik.image.ResizeOptions;
import io.github.pho001.synaptik.image.ResizeOptions.Coordinates;
import io.github.pho001.synaptik.image.ResizeOptions.Interpolation;
import io.github.pho001.synaptik.tensor.dtype.DataType;

import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.util.ArrayList;
import java.util.List;

import static io.github.pho001.synaptik.execution.StructuredNumericalValues.shape;
import static io.github.pho001.synaptik.execution.StructuredNumericalValues.strides;

/** Host nearest sampling and separable component-wise filtering for Resize. */
final class NativeResize {
    private static final int ROI = 1, SCALES = 2, SIZES = 4;

    private NativeResize() {}

    static List<? extends Value> execute(ValueOperation step, List<Value> inputs) {
        var input = inputs.getFirst();
        var options = ValueImageOps.resizeOptions(step);
        var integers = step.integers();
        var source = shape(input);
        boolean explicitAxes = integers.get(5) != 0;
        var axes = explicitAxes ? new int[integers.size() - 6] : ResizeGeometry.allAxes(source);
        if (explicitAxes) for (int i = 0; i < axes.length; i++) axes[i] = Math.toIntExact(integers.get(6 + i));
        int count = axes.length;

        long mask = integers.getFirst();
        int compact = 1;
        HostValue roi = (mask & ROI) == 0 ? null : control(inputs.get(compact++), "roi", Math.multiplyExact(2, count), true,
                DataType.FLOAT16, DataType.FLOAT32, DataType.FLOAT64);
        HostValue scale = (mask & SCALES) == 0 ? null : control(inputs.get(compact++), "scales", count, true, DataType.FLOAT32);
        HostValue size = (mask & SIZES) == 0 ? null : control(inputs.get(compact), "sizes", count, true, DataType.INT64);
        boolean scales = active(scale, count), sizes = active(size, count);
        require(scales != sizes, "Resize requires exactly one of scales and sizes");
        require(!(input instanceof StringTensorValue) || options.interpolation() == Interpolation.NEAREST,
                "Resize arithmetic interpolation is not defined for STRING");
        int roiLength = options.coordinates() == Coordinates.TF_CROP && active(roi, count)
                ? Math.multiplyExact(2, count) : 0;
        var region = new double[roiLength];
        for (int i = 0; i < region.length; i++) region[i] = real(roi, i);
        var plan = scales ? ResizeGeometry.forScales(source, axes, scale.data().toArray(ValueLayout.JAVA_FLOAT_UNALIGNED), region, options)
                : ResizeGeometry.forSizes(source, axes, size.data().toArray(ValueLayout.JAVA_LONG_UNALIGNED), region, options);
        if (plan.axes().isEmpty()) return List.of(input);
        var output = new StructuredNumericalValues.Remap(input, plan.output());
        if (output.count() == 0) return List.of(output.finish());
        var from = source.toLongArray();
        var to = plan.output().toLongArray();
        if (options.interpolation() == Interpolation.NEAREST) sampleNearest(input, output, from, to, plan.axes(), options);
        else filter((ComplexTensorValue) input, output, from, to, plan.axes(), options);
        return List.of(output.finish());
    }

    private static void sampleNearest(Value input, StructuredNumericalValues.Remap output, long[] from, long[] to,
                                      List<Axis> plans, ResizeOptions options) {
        var sourceStrides = strides(from);
        var targetStrides = strides(to);
        var indices = new int[from.length][];
        int last = 0;
        for (var axis : plans) {
            last = Math.max(last, axis.index());
            var map = new int[Math.toIntExact(axis.outputExtent())];
            for (int i = 0; i < map.length; i++) {
                double x = axis.coordinate(i);
                if (axis.outside(x)) {
                    // ONNX provides a FLOAT extrapolation value, not a STRING conversion rule.
                    require(!(input instanceof StringTensorValue), "Resize cannot use numeric ROI extrapolation for STRING");
                    map[i] = -1;
                } else map[i] = Math.toIntExact(axis.nearestIndex(x, options.nearest()));
            }
            indices[axis.index()] = map;
        }
        var destination = input instanceof ComplexTensorValue ? output.complexData() : null;
        boolean wide = input instanceof ComplexTensorValue complex && complex.type().precision() == ComplexPrecision.COMPLEX128;
        int block = Math.toIntExact(targetStrides[last]);
        for (int i = 0; i < output.count(); i += block) {
            long offset = i, source = 0;
            for (int axis = 0; axis <= last; axis++) {
                int coordinate = (int) (offset / targetStrides[axis]);
                offset %= targetStrides[axis];
                if (indices[axis] != null) coordinate = indices[axis][coordinate];
                if (coordinate < 0) {
                    source = -1;
                    break;
                }
                source += coordinate * sourceStrides[axis];
            }
            if (source < 0) {
                for (int j = 0; j < block; j++) put(destination, wide, i + j, options.extrapolation(), 0);
            } else output.copy(input, Math.toIntExact(source), i, block);
        }
    }

    private static void filter(ComplexTensorValue input, StructuredNumericalValues.Remap output, long[] dims, long[] target,
                               List<Axis> plans, ResizeOptions options) {
        boolean wide = input.type().precision() == ComplexPrecision.COMPLEX128;
        var source = input.interleaved().data();
        var destination = output.complexData();
        boolean cubic = options.interpolation() == Interpolation.CUBIC;
        List<Axis> cropped = new ArrayList<>();
        for (int p = 0; p < plans.size(); p++) {
            var axis = plans.get(p);
            var stride = strides(dims);
            int inner = Math.toIntExact(stride[axis.index()]);
            int inRow = Math.toIntExact(axis.inputExtent() * inner);
            int outRow = Math.toIntExact(axis.outputExtent() * inner);
            int rows = Math.toIntExact(dims[0] * stride[0]) / inRow;
            dims[axis.index()] = axis.outputExtent();
            boolean last = p == plans.size() - 1;
            var result = last ? destination : MemorySegment.ofArray(new double[Math.multiplyExact(2, Math.multiplyExact(rows, outRow))]);
            double scale = options.antialias() ? Math.min(1, axis.nominalScale()) : 1;
            double radius = (cubic ? 2 : 1) / scale;
            long lastIndex = axis.inputExtent() - 1;
            var weights = new double[Math.toIntExact(Math.min(axis.inputExtent(), 2L * (long) Math.ceil(radius)))];
            boolean sourceWide = p != 0 || wide;
            boolean resultWide = !last || wide;
            for (int i = 0; i < axis.outputExtent(); i++) {
                double x = axis.coordinate(i);
                boolean outside = axis.outside(x);
                int start = 0, length = 0;
                double total = 1;
                if (!outside) {
                    long first = (long) Math.floor(x - radius) + 1, end = (long) Math.ceil(x + radius) - 1;
                    if (options.excludeOutside()) {
                        first = Math.max(0, first);
                        end = Math.min(lastIndex, end);
                    }
                    start = (int) Math.clamp(first, 0, lastIndex);
                    length = Math.max(0, (int) Math.clamp(end, 0, lastIndex) - start + 1);
                    java.util.Arrays.fill(weights, 0, length, 0);
                    total = 0;
                    for (long j = first; j <= end; j++) {
                        double weight = coefficient(Math.abs((x - j) * scale), cubic, options.cubicCoefficient());
                        weights[(int) Math.clamp(j, 0, lastIndex) - start] += weight;
                        total += weight;
                    }
                }
                if (outside && (cropped.isEmpty() || cropped.getLast() != axis)) cropped.add(axis);
                for (int row = 0; row < rows; row++) {
                    int read = row * inRow + start * inner;
                    int write = row * outRow + i * inner;
                    for (int k = 0; k < inner; k++) {
                        double re = 0, im = 0;
                        for (int tap = 0; tap < length; tap++) {
                            double weight = weights[tap];
                            if (weight == 0) continue;
                            long lane = 2L * (read + k + tap * inner);
                            re += weight * lane(source, sourceWide, lane);
                            im += weight * lane(source, sourceWide, lane + 1);
                        }
                        if (outside) re = options.extrapolation();
                        else if (total != 0 && total != 1) {
                            re /= total;
                            im /= total;
                        }
                        put(result, resultWide, write + k, re, im);
                    }
                }
            }
            source = result;
        }
        // A crop outside any resized dimension returns the exact extrapolation scalar.
        if (!cropped.isEmpty() && plans.size() > 1) {
            var strides = strides(target);
            for (var axis : cropped) {
                int inner = Math.toIntExact(strides[axis.index()]);
                int row = Math.toIntExact(axis.outputExtent() * inner);
                for (int i = 0; i < axis.outputExtent(); i++) if (axis.outside(axis.coordinate(i)))
                    for (int base = 0; base < output.count(); base += row)
                        for (int k = 0; k < inner; k++) put(destination, wide, base + i * inner + k, options.extrapolation(), 0);
            }
        }
    }

    private static double coefficient(double x, boolean cubic, double a) {
        if (!cubic) return Math.max(0, 1 - x);
        if (x <= 1) return ((a + 2) * x - (a + 3)) * x * x + 1;
        return x < 2 ? a * (x - 1) * (x - 2) * (x - 2) : 0;
    }

    private static boolean active(HostValue control, int count) {
        return control != null && (count == 0 || control.descriptor().shape().elementCount() != 0);
    }

    private static HostValue control(Value value, String name, int expected, boolean empty, DataType... allowed) {
        var tensor = StructuredTensors.tensor(value, "Resize " + name);
        var descriptor = tensor.descriptor();
        boolean accepted = false;
        for (var type : allowed) accepted |= descriptor.dataType() == type;
        require(accepted && !descriptor.hasLogicalFormat(), "Invalid Resize " + name + " dtype");
        var shape = descriptor.shape();
        require(shape.rank() == 1, "Resize " + name + " must be rank one");
        long size = shape.elementCount();
        require(size == expected || empty && size == 0, "Invalid Resize " + name + " length");
        return tensor;
    }

    private static double real(HostValue value, int i) {
        var data = value.data();
        return switch (value.descriptor().dataType()) {
            case FLOAT16 -> Float.float16ToFloat(data.getAtIndex(ValueLayout.JAVA_SHORT_UNALIGNED, i));
            case FLOAT32 -> data.getAtIndex(ValueLayout.JAVA_FLOAT_UNALIGNED, i);
            case FLOAT64 -> data.getAtIndex(ValueLayout.JAVA_DOUBLE_UNALIGNED, i);
            default -> throw new IllegalArgumentException("Resize roi requires a floating point tensor");
        };
    }

    private static double lane(MemorySegment data, boolean wide, long lane) {
        return wide ? data.getAtIndex(ValueLayout.JAVA_DOUBLE_UNALIGNED, lane) : data.getAtIndex(ValueLayout.JAVA_FLOAT_UNALIGNED, lane);
    }

    private static void put(MemorySegment data, boolean wide, int i, double re, double im) {
        if (wide) {
            data.setAtIndex(ValueLayout.JAVA_DOUBLE_UNALIGNED, 2L * i, re);
            data.setAtIndex(ValueLayout.JAVA_DOUBLE_UNALIGNED, 2L * i + 1, im);
        } else {
            data.setAtIndex(ValueLayout.JAVA_FLOAT_UNALIGNED, 2L * i, (float) re);
            data.setAtIndex(ValueLayout.JAVA_FLOAT_UNALIGNED, 2L * i + 1, (float) im);
        }
    }

    private static void require(boolean ok, String message) {
        if (!ok) throw new IllegalArgumentException(message);
    }
}
