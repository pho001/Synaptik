package io.github.pho001.synaptik.execution;

import io.github.pho001.synaptik.artifact.StructuredGraph.ValueOperation;
import io.github.pho001.synaptik.artifact.ValueType.ComplexPrecision;
import io.github.pho001.synaptik.tensor.dtype.BFloat16Bits;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.ops.GridSampleOps;
import io.github.pho001.synaptik.tensor.ops.GridSampleOps.Mode;
import io.github.pho001.synaptik.tensor.ops.GridSampleOps.Padding;

import java.lang.foreign.MemorySegment;
import java.util.Arrays;
import java.util.List;

import static io.github.pho001.synaptik.tensor.ops.GridSampleOps.CUBIC_ALPHA;
import static java.lang.foreign.ValueLayout.JAVA_DOUBLE_UNALIGNED;
import static java.lang.foreign.ValueLayout.JAVA_FLOAT_UNALIGNED;
import static java.lang.foreign.ValueLayout.JAVA_SHORT_UNALIGNED;

/** Exact label/lane sampling, or real-weighted interpolation of both complex lanes. */
final class NativeGridSample {
    private NativeGridSample() {}

    static List<? extends Value> execute(ValueOperation step, List<Value> inputs) {
        var input = inputs.getFirst();
        var grid = StructuredTensors.tensor(inputs.get(1), "GridSample grid");
        var field = grid.descriptor().shape();
        var image = StructuredNumericalValues.shape(input);
        var mode = Mode.valueOf(step.text().getFirst());
        var padding = Padding.valueOf(step.text().get(1));
        var shape = GridSampleOps.outputShape(image, field, padding);
        var output = new StructuredNumericalValues.Remap(input, shape);
        if (output.count() == 0) return List.of(output.finish());
        boolean strings = input instanceof StringTensorValue;
        long inputCount = image.elementCount();
        if (inputCount == 0) {
            if (strings) throw missingLabel();
            return List.of(output.finish());
        }
        var dimensions = image.toLongArray();
        int rank = dimensions.length - 2;
        int batches = Math.toIntExact(dimensions[0]), channels = Math.toIntExact(dimensions[1]);
        int inputSpatial = Math.toIntExact(inputCount / batches / channels);
        int outputSpatial = output.count() / batches / channels;
        var gridType = grid.descriptor().dataType();
        boolean wide = input instanceof ComplexTensorValue complex && complex.type().precision() == ComplexPrecision.COMPLEX128;
        var geometry = new Geometry(grid.data(), gridType, mode, padding, step.integers().getFirst() != 0,
                wide || gridType == DataType.FLOAT64);
        var window = mode == Mode.NEAREST ? null
                : new Window(geometry, rank, channels, inputSpatial, ((ComplexTensorValue) input).interleaved().data(), wide);
        var destination = window == null ? null : output.complexData();
        long location = 0;
        for (int batch = 0; batch < batches; batch++) {
            int source = batch * channels * inputSpatial, target = batch * channels * outputSpatial;
            for (int point = 0; point < outputSpatial; point++, location += rank) {
                if (window == null) {
                    int index = geometry.nearest(dimensions, location);
                    if (index < 0) {
                        if (strings) throw missingLabel();
                        continue;
                    }
                    for (int channel = 0; channel < channels; channel++)
                        output.copy(input, source + channel * inputSpatial + index, target + channel * outputSpatial + point, 1);
                } else if (window.prepare(dimensions, location)) {
                    window.sample(source, destination, target + point, outputSpatial);
                }
            }
        }
        return List.of(output.finish());
    }

    private static IllegalArgumentException missingLabel() {
        return new IllegalArgumentException("GridSample zero padding does not define a STRING value");
    }

    private record Geometry(MemorySegment grid, DataType gridType, Mode mode, Padding padding, boolean align, boolean wide) {
        int nearest(long[] dimensions, long location) {
            int index = 0, stride = 1;
            for (int axis = dimensions.length - 1; axis >= 2; axis--, location++) {
                int size = Math.toIntExact(dimensions[axis]);
                if (!singleton(size)) {
                    int at = paddedIndex(Math.rint(denormalize(location, size)), size);
                    if (at < 0) return -1;
                    index += at * stride;
                }
                stride *= size;
            }
            return index;
        }

        boolean singleton(int size) { return size == 1 && (align || padding != Padding.ZEROS); }

        double denormalize(long location, int size) {
            double normalized = switch (gridType) {
                case FLOAT16 -> Float.float16ToFloat(grid.getAtIndex(JAVA_SHORT_UNALIGNED, location));
                case BFLOAT16 -> BFloat16Bits.toFloat(grid.getAtIndex(JAVA_SHORT_UNALIGNED, location));
                case FLOAT32 -> grid.getAtIndex(JAVA_FLOAT_UNALIGNED, location);
                case FLOAT64 -> grid.getAtIndex(JAVA_DOUBLE_UNALIGNED, location);
                default -> throw new IllegalArgumentException("GridSample grid must be floating");
            };
            if (wide) return align ? (normalized + 1) * 0.5 * (size - 1) : ((normalized + 1) * size - 1) * 0.5;
            float shifted = (float) normalized + 1;
            return align ? shifted * 0.5f * (size - 1) : (shifted * size - 1) * 0.5f;
        }

        double source(double position, int size) {
            if (padding == Padding.ZEROS) return position;
            if (padding == Padding.REFLECTION) position = reflect(position, size);
            if (mode == Mode.LINEAR) return Math.clamp(position, 0, size - 1);
            if (padding == Padding.BORDER) {
                if (position < (align ? 0 : -0.5)) return 0;
                if (position > (align ? size - 1 : size - 0.5)) return size - 1;
            }
            return position;
        }

        int paddedIndex(double index, int size) {
            if (padding == Padding.ZEROS) return index >= 0 && index < size ? (int) index : -1;
            if (padding == Padding.REFLECTION && mode != Mode.LINEAR) index = reflect(index, size);
            if (Double.isNaN(index)) throw new IllegalArgumentException("GridSample coordinate cannot be padded");
            return (int) Math.clamp(index, 0, size - 1);
        }

        double reflect(double position, int size) {
            double low = align ? 0 : -0.5, high = align ? size - 1 : size - 0.5;
            if (position >= low && position <= high) return position;
            double period = 2 * (high - low);
            if (period == 0) return low;
            double offset = Math.abs(position - low) % period;
            return low + Math.min(offset, period - offset);
        }
    }

    private static final class Window {
        private final Geometry geometry;
        private final int taps, inputSpatial;
        private final MemorySegment source;
        private final boolean wide;
        private final double[] coefficients, sums;
        private final int[] offsets, ends;

        Window(Geometry geometry, int rank, int channels, int inputSpatial, MemorySegment source, boolean wide) {
            this.geometry = geometry;
            this.taps = geometry.mode == Mode.CUBIC ? 4 : 2;
            this.inputSpatial = inputSpatial;
            this.source = source;
            this.wide = wide;
            coefficients = new double[rank * taps];
            offsets = new int[coefficients.length];
            ends = new int[rank];
            sums = new double[2 * channels];
        }

        boolean prepare(long[] shape, long location) {
            int stride = 1, rank = shape.length - 2;
            for (int axis = rank - 1; axis >= 0; axis--, location++) {
                int size = Math.toIntExact(shape[axis + 2]);
                if (!configure(axis, location, size, stride)) return false;
                stride *= size;
            }
            return true;
        }

        private boolean configure(int axis, long location, int size, int stride) {
            int first = axis * taps, end = first;
            if (geometry.singleton(size)) {
                offsets[end] = 0;
                coefficients[end++] = 1;
            } else {
                double position = geometry.source(geometry.denormalize(location, size), size);
                double base = Math.floor(position), fraction = position - base;
                for (int i = taps == 4 ? -1 : 0; i <= taps / 2; i++) {
                    int at = geometry.paddedIndex(base + i, size);
                    if (at < 0) continue;
                    offsets[end] = at * stride;
                    coefficients[end++] = taps == 4 ? cubic(Math.abs(fraction - i)) : i == 0 ? 1 - fraction : fraction;
                }
            }
            ends[axis] = end;
            return end != first;
        }

        void sample(int from, MemorySegment destination, int to, int outputSpatial) {
            Arrays.fill(sums, 0);
            accumulate(0, from, 1);
            for (int i = 0; i < sums.length; i += 2, to += outputSpatial) {
                if (wide) {
                    destination.setAtIndex(JAVA_DOUBLE_UNALIGNED, 2L * to, sums[i]);
                    destination.setAtIndex(JAVA_DOUBLE_UNALIGNED, 2L * to + 1, sums[i + 1]);
                } else {
                    destination.setAtIndex(JAVA_FLOAT_UNALIGNED, 2L * to, (float) sums[i]);
                    destination.setAtIndex(JAVA_FLOAT_UNALIGNED, 2L * to + 1, (float) sums[i + 1]);
                }
            }
        }

        private void accumulate(int axis, int from, double weight) {
            if (axis == ends.length) {
                for (int i = 0; i < sums.length; i += 2, from += inputSpatial) {
                    long lane = 2L * from;
                    sums[i] += weight * (wide ? source.getAtIndex(JAVA_DOUBLE_UNALIGNED, lane)
                            : source.getAtIndex(JAVA_FLOAT_UNALIGNED, lane));
                    sums[i + 1] += weight * (wide ? source.getAtIndex(JAVA_DOUBLE_UNALIGNED, lane + 1)
                            : source.getAtIndex(JAVA_FLOAT_UNALIGNED, lane + 1));
                }
            } else {
                for (int tap = axis * taps; tap < ends[axis]; tap++)
                    accumulate(axis + 1, from + offsets[tap], weight * coefficients[tap]);
            }
        }

        private static double cubic(double x) {
            if (x < 1) return ((CUBIC_ALPHA + 2) * x - (CUBIC_ALPHA + 3)) * x * x + 1;
            double end = x - 2;
            return CUBIC_ALPHA * (x - 1) * end * end;
        }
    }
}
