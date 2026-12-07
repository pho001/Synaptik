package io.github.pho001.synaptik.signal;

import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.Conv1dAttrs;
import io.github.pho001.synaptik.tensor.operation.Conv2dAttrs;
import io.github.pho001.synaptik.tensor.shape.Shape;

/** Discrete linear convolution and cross-correlation of real and packed complex signals. */
public final class Convolution {
    private Convolution() {}

    public enum Mode {
        /** All overlaps, using zeros outside the inputs. */
        FULL,
        /** A centered slice with the first input's length. */
        SAME,
        /** Only positions where the shorter input overlaps in full. */
        VALID
    }

    public enum Method { AUTO, DIRECT, FFT }
    public enum Boundary { FILL, WRAP, SYMMETRIC }

    /** Chooses a direct or FFT implementation using operation-count estimates. */
    public static Method chooseMethod(Tensor first, Tensor second) {
        var a = dimensions(fftInput(first));
        var b = dimensions(fftInput(second));
        if (a.length != b.length) throw new IllegalArgumentException("Convolution inputs must have equal rank.");
        if (first.descriptor().dataType().isIntegral() && second.descriptor().dataType().isIntegral())
            return Method.DIRECT;
        double inputSize = 1, kernelSize = 1, fftSize = 1, stages = 0;
        for (int i = 0; i < a.length; i++) {
            long fft = Fourier.nextFastLen(Math.addExact(a[i], b[i] - 1));
            inputSize *= a[i];
            kernelSize *= b[i];
            fftSize *= fft;
            stages += Math.log(fft) / Math.log(2);
        }
        boolean modestGraph = a.length <= 2 || kernelSize <= 32;
        return modestGraph && inputSize * kernelSize <= 8 * fftSize * Math.max(1, stages) ? Method.DIRECT : Method.FFT;
    }

    /** FFT-based linear convolution of real tensors along the selected axes, or all axes if omitted. */
    public static Tensor fftConvolve(Tensor first, Tensor second, Mode mode, int... axes) {
        return linear(first, second, mode, Method.FFT, false, false, axes);
    }

    /** FFT convolution of packed complex inputs along selected axes, or all signal axes if omitted. */
    public static Tensor fftConvolveComplex(Tensor first, Tensor second, Mode mode, int... axes) {
        return linear(first, second, mode, Method.FFT, false, true, axes);
    }

    /** Convolves real N-dimensional inputs, choosing between direct and FFT algorithms. */
    public static Tensor convolve(Tensor first, Tensor second, Mode mode, Method method) {
        return linear(first, second, mode, method, false, false);
    }

    /** Correlates real N-dimensional inputs, choosing between direct and FFT algorithms. */
    public static Tensor correlate(Tensor first, Tensor second, Mode mode, Method method) {
        return linear(first, second, mode, method, true, false);
    }

    /** Convolves packed complex inputs over all signal axes. */
    public static Tensor convolveComplex(Tensor first, Tensor second, Mode mode, Method method) {
        return linear(first, second, mode, method, false, true);
    }

    /** Correlates packed complex inputs, conjugating the second operand. */
    public static Tensor correlateComplex(Tensor first, Tensor second, Mode mode, Method method) {
        return linear(first, second, mode, method, true, true);
    }

    private static Tensor linear(Tensor first, Tensor second, Mode mode, Method method,
                                 boolean correlate, boolean packed, int... axes) {
        var firstType = first.descriptor().dataType();
        var secondType = second.descriptor().dataType();
        if (!packed && firstType.isIntegral() && secondType.isIntegral() && method != Method.FFT) {
            var a = numericDimensions(first);
            var b = numericDimensions(second);
            if (a.length != b.length) throw new IllegalArgumentException("Convolution inputs must have equal rank.");
            int[] selected = Fourier.selectedAxes(first.descriptor().shape(), axes, false);
            if (mode == Mode.VALID) validateValid(a, b, selected);
            if (correlate) second = second.flip(selected);
            var integerType = firstType.bitWidth() >= secondType.bitWidth() ? firstType : secondType;
            return directNd(first.cast(integerType), second.cast(integerType), a, b, selected, mode);
        }
        first = fftInput(first);
        second = fftInput(second);
        var type = first.descriptor().dataType() == DataType.FLOAT64 || second.descriptor().dataType() == DataType.FLOAT64
                ? DataType.FLOAT64 : DataType.FLOAT32;
        first = first.cast(type);
        second = second.cast(type);
        var a = dimensions(first);
        var b = dimensions(second);
        match(first, second, a, b);
        int[] selected = Fourier.selectedAxes(first.descriptor().shape(), axes, packed);
        if (mode == Mode.VALID) validateValid(a, b, selected);
        if (packed && (a[a.length - 1] > 2 || b[b.length - 1] > 2))
            throw new IllegalArgumentException("Expected one or two packed Fourier components per input.");
        if (correlate) {
            for (int axis : selected) second = second.flip(axis);
            if (packed && b[b.length - 1] == 2)
                second = Tensor.stack(-1, second.select(-1, 0), second.select(-1, 1).neg());
        }
        var chosen = method == Method.AUTO
                ? chooseMethod(packed ? first.select(-1, 0) : first, packed ? second.select(-1, 0) : second)
                : method;
        return switch (chosen) {
            case DIRECT -> {
                if (!packed) yield directNd(first, second, a, b, selected, mode);
                var xr = first.select(-1, 0);
                var yr = second.select(-1, 0);
                var zero = ScalarValue.zero(type);
                var xi = a[a.length - 1] == 2 ? first.select(-1, 1) : Tensor.full(xr.descriptor().shape(), zero);
                var yi = b[b.length - 1] == 2 ? second.select(-1, 1) : Tensor.full(yr.descriptor().shape(), zero);
                yield Tensor.stack(-1,
                        directNd(xr, yr, a, b, selected, mode).sub(directNd(xi, yi, a, b, selected, mode)),
                        directNd(xr, yi, a, b, selected, mode).add(directNd(xi, yr, a, b, selected, mode)));
            }
            case FFT -> fftConvolve(first, second, a, b, selected, mode, packed);
            case AUTO -> throw new AssertionError("Expected a concrete convolution method");
        };
    }

    private static Tensor directNd(Tensor first, Tensor second, long[] a, long[] b, int[] axes, Mode mode) {
        if (!first.descriptor().dataType().isIntegral()) {
            if (first.descriptor().shape().rank() == 1) return apply(first, second, mode, true);
            if (first.descriptor().shape().rank() == 2) return convolve2d(first, second, mode, Boundary.FILL, 0);
        }
        // Add shifted copies of the input, one for each kernel coefficient.
        long[] full = a.clone();
        if (a.length != first.descriptor().shape().rank())
            full = java.util.Arrays.copyOf(full, first.descriptor().shape().rank());
        long taps = 1;
        for (int axis : axes) {
            full[axis] = Math.addExact(a[axis], b[axis] - 1);
            taps = Math.multiplyExact(taps, b[axis]);
        }
        var sum = Tensor.full(Shape.of(full), ScalarValue.zero(first.descriptor().dataType()));
        long[] before = new long[full.length];
        long[] after = new long[full.length];
        var zero = ScalarValue.zero(first.descriptor().dataType());
        for (long tap = 0; tap < taps; tap++) {
            var coefficient = second;
            long ordinal = tap;
            for (int i = axes.length - 1; i >= 0; i--) {
                int axis = axes[i];
                long index = ordinal % b[axis];
                ordinal /= b[axis];
                before[axis] = index;
                after[axis] = b[axis] - 1 - index;
                coefficient = coefficient.select(axis, index);
            }
            sum = sum.add(first.mul(coefficient).pad(before, after, zero));
        }
        return crop(sum, a, b, axes, mode, false);
    }

    private static boolean supportedFloat(DataType type) {
        return type == DataType.FLOAT32 || type == DataType.FLOAT64;
    }

    private static Tensor fftInput(Tensor input) {
        var descriptor = input.descriptor();
        if (descriptor.hasLogicalFormat()) throw new IllegalArgumentException("Expected a dense numeric signal.");
        var type = descriptor.dataType();
        if (type == DataType.FLOAT32 || type == DataType.FLOAT64) return input;
        if (type.isIntegral() || type.isBoolean()) return input.cast(DataType.FLOAT64);
        if (type.isFloating()) return input.cast(DataType.FLOAT32);
        throw new IllegalArgumentException("Expected a numeric signal.");
    }

    private static Tensor fftConvolve(Tensor first, Tensor second, long[] a, long[] b, int[] axes, Mode mode, boolean packed) {
        var forward = packed ? Fourier.Mode.FORWARD : Fourier.Mode.RFFT;
        var inverse = packed ? Fourier.Mode.INVERSE : Fourier.Mode.IRFFT;
        long[] lengths = new long[axes.length];
        for (int i = 0; i < lengths.length; i++)
            lengths[i] = Fourier.nextFastLen(Math.addExact(a[axes[i]], b[axes[i]] - 1));
        var x = Fourier.transformNd(packed ? first : first.expandDims(-1), axes, lengths, forward, Fourier.Normalization.BACKWARD);
        var y = Fourier.transformNd(packed ? second : second.expandDims(-1), axes, lengths, forward, Fourier.Normalization.BACKWARD);
        var xr = x.select(-1, 0);
        var xi = x.select(-1, 1);
        var yr = y.select(-1, 0);
        var yi = y.select(-1, 1);
        var product = Tensor.stack(-1, xr.mul(yr).sub(xi.mul(yi)), xr.mul(yi).add(xi.mul(yr)));
        var full = Fourier.transformNd(product, axes, lengths, inverse, Fourier.Normalization.BACKWARD);
        return crop(packed ? full : full.squeeze(-1), a, b, axes, mode, false);
    }

    /** Overlap-add FFT convolution of two real vectors using the chosen input block size. */
    public static Tensor overlapAdd(Tensor first, Tensor second, Mode mode, long blockLength) {
        vectorLength(first);
        vectorLength(second);
        return overlapAddNd(first, second, mode, new int[]{0}, new long[]{blockLength});
    }

    /**
     * Overlap-add FFT convolution along the specified axes, or all axes when omitted.
     * The longer operand is tiled independently along each selected axis.
     */
    public static Tensor overlapAddNd(Tensor first, Tensor second, Mode mode, int... axes) {
        return overlapAdd(first, second, mode, axes, null, false);
    }

    /** Overlap-add with one positive block length for the first operand per selected axis. */
    public static Tensor overlapAddNd(Tensor first, Tensor second, Mode mode, int[] axes, long[] blockLengths) {
        return overlapAdd(first, second, mode, axes, blockLengths.clone(), false);
    }

    /**
     * Overlap-add FFT convolution of packed complex tensors. The final axis contains
     * real/imaginary pairs or a single real component. The result always has two components.
     * As in Fourier transforms, negative axes are relative to the packed rank and may
     * not select the component axis. With no axes, all signal axes are convolved.
     */
    public static Tensor overlapAddComplex(Tensor first, Tensor second, Mode mode, int... axes) {
        return overlapAdd(first, second, mode, axes, null, true);
    }

    /** Packed complex overlap-add with one block length for the first operand per selected axis. */
    public static Tensor overlapAddComplex(Tensor first, Tensor second, Mode mode, int[] axes, long[] blockLengths) {
        return overlapAdd(first, second, mode, axes, blockLengths.clone(), true);
    }

    private static Tensor overlapAdd(Tensor first, Tensor second, Mode mode, int[] axes, long[] blockLengths, boolean packed) {
        first = fftInput(first);
        second = fftInput(second);
        var type = first.descriptor().dataType() == DataType.FLOAT64 || second.descriptor().dataType() == DataType.FLOAT64
                ? DataType.FLOAT64 : DataType.FLOAT32;
        first = first.cast(type);
        second = second.cast(type);
        var a = dimensions(first);
        var b = dimensions(second);
        match(first, second, a, b);
        int[] selected = Fourier.selectedAxes(first.descriptor().shape(), axes, packed);
        int rank = a.length - (packed ? 1 : 0);
        if (packed && (a[rank] > 2 || b[rank] > 2))
            throw new IllegalArgumentException("Expected one or two packed Fourier components per input");
        if (blockLengths != null && blockLengths.length != selected.length)
            throw new IllegalArgumentException("Expected one positive block length per selected axis");
        if (mode == Mode.VALID) validateValid(a, b, selected);

        var axisIndex = new int[rank];
        java.util.Arrays.fill(axisIndex, -1);
        for (int i = 0; i < selected.length; i++) axisIndex[selected[i]] = i;
        var firstBlocks = new long[a.length + selected.length];
        var secondBlocks = new long[firstBlocks.length];
        var tailFirst = new long[a.length];
        var tailSecond = new long[a.length];
        var full = new long[rank];
        var blocks = new long[rank];
        var fftAxes = new int[selected.length];
        var positionAxes = new int[rank];

        int nextAxis = 0;
        for (int axis = 0; axis < rank; axis++) {
            int index = axisIndex[axis];
            if (index < 0) {
                if (a[axis] != b[axis] && a[axis] != 1 && b[axis] != 1)
                    throw new IllegalArgumentException("Unselected convolution dimensions must be broadcastable");
                full[axis] = Math.max(a[axis], b[axis]);
                positionAxes[axis] = nextAxis;
                firstBlocks[nextAxis] = a[axis];
                secondBlocks[nextAxis++] = b[axis];
                continue;
            }
            boolean splitFirst = blockLengths != null || a[axis] >= b[axis];
            long longer = splitFirst ? a[axis] : b[axis];
            long kernel = splitFirst ? b[axis] : a[axis];
            long block = blockLengths != null ? blockLengths[index] : automaticBlock(longer, kernel);
            if (block < 1) throw new IllegalArgumentException("Expected positive overlap-add block lengths");
            block = Math.min(longer, block);
            long count = 1 + (longer - 1) / block;
            long padded = Math.multiplyExact(count, block);
            blocks[axis] = block;
            full[axis] = Math.addExact(padded, kernel - 1);
            positionAxes[axis] = nextAxis;
            fftAxes[index] = nextAxis + 1;
            var splitShape = splitFirst ? firstBlocks : secondBlocks;
            var kernelShape = splitFirst ? secondBlocks : firstBlocks;
            splitShape[nextAxis] = count;
            splitShape[nextAxis + 1] = block;
            kernelShape[nextAxis] = 1;
            kernelShape[nextAxis + 1] = kernel;
            (splitFirst ? tailFirst : tailSecond)[axis] = padded - longer;
            nextAxis += 2;
        }
        if (packed) {
            firstBlocks[nextAxis] = a[rank];
            secondBlocks[nextAxis] = b[rank];
        }

        var zero = ScalarValue.zero(type);
        var x = first.pad(new long[a.length], tailFirst, zero).reshape(firstBlocks);
        var y = second.pad(new long[a.length], tailSecond, zero).reshape(secondBlocks);
        var output = fftConvolve(x, y, firstBlocks, secondBlocks, fftAxes, Mode.FULL, packed);
        for (int axis = rank - 1; axis >= 0; axis--) {
            if (axisIndex[axis] >= 0)
                output = foldBlocks(output, positionAxes[axis], blocks[axis], full[axis], zero);
        }
        output = crop(output, a, b, selected, mode, false);
        if (mode == Mode.SAME) {
            for (int axis = 0; axis < rank; axis++) {
                if (axisIndex[axis] < 0 && a[axis] != full[axis]) {
                    long start = (full[axis] - a[axis]) / 2;
                    output = output.sliceAxis(axis, start, start + a[axis]);
                }
            }
        }
        return output;
    }

    private static Tensor foldBlocks(Tensor filtered, int axis, long block, long length, ScalarValue zero) {
        var shape = dimensions(filtered);
        long support = shape[axis + 1];
        long overlap = 1 + (support - 1) / block;
        var tail = new long[shape.length];
        tail[axis + 1] = Math.multiplyExact(overlap, block) - support;
        var tiles = filtered.pad(new long[shape.length], tail, zero);
        Tensor added = null;
        for (long offset = 0; offset < overlap; offset++) {
            long start = offset * block;
            var before = new long[shape.length];
            var after = new long[shape.length];
            before[axis] = offset;
            after[axis] = overlap - 1 - offset;
            var portion = tiles.sliceAxis(axis + 1, start, start + block).pad(before, after, zero);
            added = added == null ? portion : added.add(portion);
        }
        var merged = new long[shape.length - 1];
        System.arraycopy(shape, 0, merged, 0, axis);
        merged[axis] = Math.multiplyExact(Math.addExact(shape[axis], overlap - 1), block);
        System.arraycopy(shape, axis + 2, merged, axis + 1, shape.length - axis - 2);
        return added.reshape(merged).sliceAxis(axis, 0, length);
    }

    private static long automaticBlock(long length, long kernel) {
        if (kernel == 1 || kernel >= length / 4) return length;
        return Math.min(length, 4 * (kernel - 1) + 1);
    }

    /** Linear 2-D convolution with selectable boundary extension. */
    public static Tensor convolve2d(Tensor first, Tensor second, Mode mode, Boundary boundary, double fill) {
        return spatial(first, second, mode, boundary, fill, false);
    }

    /** 2-D cross-correlation with SciPy's centering rule for even kernels. */
    public static Tensor correlate2d(Tensor first, Tensor second, Mode mode, Boundary boundary, double fill) {
        return spatial(first, second, mode, boundary, fill, true);
    }

    /** Applies odd-length horizontal and vertical FIRs with symmetric boundary extension. */
    public static Tensor separableFir2d(Tensor input, Tensor horizontal, Tensor vertical) {
        long width = vectorLength(horizontal), height = vectorLength(vertical);
        if (width % 2 == 0 || height % 2 == 0) throw new IllegalArgumentException("Separable FIR kernels must have odd length");
        var filtered = convolve2d(input, horizontal.reshape(1, width), Mode.SAME, Boundary.SYMMETRIC, 0);
        return convolve2d(filtered, vertical.reshape(height, 1), Mode.SAME, Boundary.SYMMETRIC, 0);
    }

    private static Tensor spatial(Tensor first, Tensor second, Mode mode, Boundary boundary, double fill, boolean correlate) {
        var a = dimensions(first);
        var b = dimensions(second);
        match(first, second, a, b);
        if (a.length != 2 || !Double.isFinite(fill)) throw new IllegalArgumentException("Expected two matrices and finite fill");
        int[] axes = {0, 1};
        if (mode == Mode.VALID) validateValid(a, b, axes);
        long[] pad = {b[0] - 1, b[1] - 1};
        var input = first;
        var type = first.descriptor().dataType();
        if (boundary == Boundary.FILL || mode == Mode.VALID) {
            double value = mode == Mode.VALID ? 0 : fill;
            input = input.pad(pad, pad, type == DataType.FLOAT64 ? ScalarValue.float64(value) : ScalarValue.float32((float) value));
        } else {
            for (int axis : axes) input = symmetricOrWrapped(input, axis, a[axis], pad[axis], boundary == Boundary.WRAP);
        }
        var kernel = correlate ? second : second.flip(0).flip(1);
        long h = Math.addExact(a[0], b[0] - 1), w = Math.addExact(a[1], b[1] - 1);
        var full = input.expandDims(0).expandDims(0).conv2d(kernel.reshape(1, 1, b[0], b[1]), Conv2dAttrs.defaults()).reshape(h, w);
        return crop(full, a, b, axes, mode, correlate);
    }

    private static Tensor symmetricOrWrapped(Tensor input, int axis, long length, long pad, boolean wrap) {
        long period = wrap ? length : Math.multiplyExact(2, length);
        // An offset that is a multiple of the period keeps the modulo operands nonnegative.
        long offset = (period - pad % period) % period;
        var positions = Tensor.iota(Shape.of(Math.addExact(length, Math.multiplyExact(2, pad))), 0, DataType.INT64)
                .add(ScalarValue.int64(offset));
        var mod = new io.github.pho001.synaptik.tensor.TensorProducer(
                io.github.pho001.synaptik.tensor.operation.ElementwiseOperation.NumericBinary.MOD,
                java.util.List.of(positions, SignalShapes.integer(period))).output(0);
        if (!wrap) mod = mod.minimum(SignalShapes.integer(period - 1).sub(mod));
        return input.gather(mod, axis);
    }

    private static Tensor crop(Tensor full, long[] first, long[] second, int[] axes, Mode mode, boolean spatialCorrelation) {
        for (int axis : axes) {
            var slice = range(first[axis], second[axis], mode);
            long start = spatialCorrelation && mode == Mode.SAME ? second[axis] / 2 : slice.start();
            full = full.sliceAxis(axis, start, start + slice.length());
        }
        return full;
    }

    private static void validateValid(long[] first, long[] second, int[] axes) {
        boolean greater = false;
        boolean less = false;
        for (int axis : axes) {
            greater |= first[axis] > second[axis];
            less |= first[axis] < second[axis];
        }
        if (greater && less) throw new IllegalArgumentException("One input must contain the other along every VALID axis");
    }

    static long[] dimensions(Tensor input) {
        var type = input.descriptor().dataType();
        if (type != DataType.FLOAT32 && type != DataType.FLOAT64)
            throw new IllegalArgumentException("Expected a static real FLOAT32 or FLOAT64 signal");
        return numericDimensions(input);
    }

    private static long[] numericDimensions(Tensor tensor) {
        var shape = tensor.descriptor().shape();
        if (!shape.isFullyStatic() || shape.rank() < 1 || tensor.descriptor().hasLogicalFormat())
            throw new IllegalArgumentException("Expected a dense numeric tensor with a positive static rank.");
        var lengths = new long[shape.rank()];
        for (int i = 0; i < lengths.length; i++) {
            lengths[i] = shape.dimension(i).staticSize().orElseThrow();
            if (lengths[i] < 1) throw new IllegalArgumentException("All signal dimensions must be positive");
        }
        return lengths;
    }

    private static void match(Tensor first, Tensor second, long[] a, long[] b) {
        if (a.length != b.length || first.descriptor().dataType() != second.descriptor().dataType())
            throw new IllegalArgumentException("Convolution inputs must have equal rank and dtype");
    }

    /** Computes the linear convolution of two nonempty vectors of the same FLOAT32 or FLOAT64 dtype. */
    public static Tensor convolve(Tensor first, Tensor second, Mode mode) {
        if (first.descriptor().shape().rank() == 1 && second.descriptor().shape().rank() == 1
                && supportedFloat(first.descriptor().dataType()) && supportedFloat(second.descriptor().dataType()))
            return apply(first, second, mode, true);
        return convolve(first, second, mode, Method.AUTO);
    }

    /** Cross-correlates two nonempty real vectors. A positive lag shifts the second vector later in the first. */
    public static Tensor correlate(Tensor first, Tensor second, Mode mode) {
        if (first.descriptor().shape().rank() == 1 && second.descriptor().shape().rank() == 1
                && supportedFloat(first.descriptor().dataType()) && supportedFloat(second.descriptor().dataType()))
            return apply(first, second, mode, false);
        return correlate(first, second, mode, Method.AUTO);
    }

    /** Returns the signed sample lags aligned with {@link #correlate(Tensor, Tensor, Mode)}. */
    public static Tensor correlationLags(long firstLength, long secondLength, Mode mode) {
        var slice = range(firstLength, secondLength, mode);
        return Tensor.iota(Shape.of(slice.length()), 0, DataType.INT64)
                .add(ScalarValue.int64(slice.start() - (secondLength - 1)));
    }

    private static Tensor apply(Tensor first, Tensor second, Mode mode, boolean reverseKernel) {
        long firstLength = vectorLength(first);
        long secondLength = vectorLength(second);
        if (first.descriptor().dataType() != second.descriptor().dataType())
            throw new IllegalArgumentException("Convolution inputs must have the same dtype.");
        var slice = range(firstLength, secondLength, mode);
        var kernel = reverseKernel ? second.flip(0) : second;
        var full = first.reshape(1, 1, firstLength).conv1d(kernel.reshape(1, 1, secondLength),
                new Conv1dAttrs(1, secondLength - 1, 1, 1)).reshape(-1);
        return mode == Mode.FULL ? full : full.sliceAxis(0, slice.start(), slice.start() + slice.length());
    }

    private static Slice range(long first, long second, Mode mode) {
        if (first <= 0 || second <= 0) throw new IllegalArgumentException("Input lengths must be positive.");
        long full = Math.addExact(first, second - 1);
        return switch (mode) {
            case FULL -> new Slice(0, full);
            case SAME -> new Slice((second - 1) / 2, first);
            case VALID -> new Slice(Math.min(first, second) - 1, Math.abs(first - second) + 1);
        };
    }

    private record Slice(long start, long length) {}

    private static long vectorLength(Tensor vector) {
        var descriptor = vector.descriptor();
        var shape = descriptor.shape();
        var type = descriptor.dataType();
        if (!shape.isRanked() || shape.rank() != 1 || descriptor.hasLogicalFormat()
                || type != DataType.FLOAT32 && type != DataType.FLOAT64)
            throw new IllegalArgumentException("Expected a real FLOAT32 or FLOAT64 vector.");
        return shape.dimension(0).staticSize()
                .orElseThrow(() -> new IllegalArgumentException("The input vector must have a static length."));
    }
}
