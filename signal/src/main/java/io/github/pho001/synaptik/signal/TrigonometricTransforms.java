package io.github.pho001.synaptik.signal;

import io.github.pho001.synaptik.signal.Fourier.Normalization;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorProducer;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.ElementwiseOperation;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.util.Arrays;
import java.util.List;
import java.util.Objects;

/**
 * Discrete cosine and sine transforms over real tensors, with one native FFT per transformed axis.
 * The selected axes have positive static lengths, at least two for DCT-I. ORTHO uses orthonormal bases.
 */
public final class TrigonometricTransforms {
    private TrigonometricTransforms() {}

    /** The four standard cosine and sine basis conventions. */
    public enum Type { I, II, III, IV }

    /** Computes the type-II DCT along the last axis using backward normalization. */
    public static Tensor dct(Tensor input) { return dct(input, -1, Type.II, Normalization.BACKWARD); }

    /** Inverts the default type-II DCT along the last axis. */
    public static Tensor idct(Tensor input) { return idct(input, -1, Type.II, Normalization.BACKWARD); }

    /** Computes the type-II DST along the last axis using backward normalization. */
    public static Tensor dst(Tensor input) { return dst(input, -1, Type.II, Normalization.BACKWARD); }

    /** Inverts the default type-II DST along the last axis. */
    public static Tensor idst(Tensor input) { return idst(input, -1, Type.II, Normalization.BACKWARD); }

    /** Computes a DCT with the selected type and normalization along one real tensor axis. */
    public static Tensor dct(Tensor input, int axis, Type type, Normalization normalization) {
        return dctn(input, type, normalization, axis);
    }

    /** Inverts the DCT of the given type and normalization along one real tensor axis. */
    public static Tensor idct(Tensor input, int axis, Type type, Normalization normalization) {
        return idctn(input, type, normalization, axis);
    }

    /** Computes a DST with the selected type and normalization along one real tensor axis. */
    public static Tensor dst(Tensor input, int axis, Type type, Normalization normalization) {
        return dstn(input, type, normalization, axis);
    }

    /** Inverts the DST of the given type and normalization along one real tensor axis. */
    public static Tensor idst(Tensor input, int axis, Type type, Normalization normalization) {
        return idstn(input, type, normalization, axis);
    }

    /** Applies a separable DCT along the specified axes, or all real tensor axes when omitted. */
    public static Tensor dctn(Tensor input, Type type, Normalization normalization, int... axes) {
        return apply(input, type, normalization, false, false, axes);
    }

    /** Inverts {@link #dctn(Tensor, Type, Normalization, int...)} using the same options. */
    public static Tensor idctn(Tensor input, Type type, Normalization normalization, int... axes) {
        return apply(input, type, normalization, false, true, axes);
    }

    /** Applies a separable DST along the specified axes, or all real tensor axes when omitted. */
    public static Tensor dstn(Tensor input, Type type, Normalization normalization, int... axes) {
        return apply(input, type, normalization, true, false, axes);
    }

    /** Inverts {@link #dstn(Tensor, Type, Normalization, int...)} using the same options. */
    public static Tensor idstn(Tensor input, Type type, Normalization normalization, int... axes) {
        return apply(input, type, normalization, true, true, axes);
    }

    private static Tensor apply(Tensor input, Type type, Normalization normalization, boolean sine, boolean inverse, int[] axes) {
        var descriptor = input.descriptor();
        var dtype = descriptor.dataType();
        var shape = descriptor.shape();
        if (!shape.isRanked() || shape.rank() == 0 || descriptor.hasLogicalFormat() || !dtype.isFloating() || dtype.bitWidth() < 16)
            throw new IllegalArgumentException("Expected a ranked real floating tensor with at least 16 bits per sample");
        Objects.requireNonNull(type, "type");
        Objects.requireNonNull(normalization, "normalization");
        var selected = Fourier.selectedAxes(shape, axes, false);
        var rawType = inverse ? switch (type) {
            case II -> Type.III;
            case III -> Type.II;
            default -> type;
        } : type;
        var values = input.cast(dtype == DataType.FLOAT64 ? dtype : DataType.FLOAT32);
        for (int axis : selected) {
            long length = shape.dimension(axis).staticSize()
                    .orElseThrow(() -> new IllegalArgumentException("DCT and DST require static transform lengths"));
            if (length == 0 || !sine && type == Type.I && length < 2)
                throw new IllegalArgumentException("The selected transform requires a positive length (at least two for DCT-I)");
            boolean ortho = normalization == Normalization.ORTHO;
            if (ortho) values = orthogonalize(values, axis, length, rawType, sine, true);
            values = sine ? sine(values, axis, length, rawType) : cosine(values, axis, length, rawType);
            if (ortho) values = orthogonalize(values, axis, length, rawType, sine, false);
            double logicalLength = 2.0 * length;
            if (type == Type.I) logicalLength += sine ? 2 : -2;
            if (ortho || inverse == (normalization == Normalization.BACKWARD)) {
                double divisor = ortho ? Math.sqrt(logicalLength) : logicalLength;
                values = values.div(scalar(values, divisor));
            }
        }
        return values.cast(dtype);
    }

    private static Tensor cosine(Tensor input, int axis, long length, Type type) {
        return switch (type) {
            case I -> {
                var extended = length == 2 ? input : Tensor.concat(axis, input, input.sliceAxis(axis, 1, length - 1).flip(axis));
                yield realFft(extended, axis).select(-1, 0);
            }
            case II -> cosine2(input, axis, length);
            case III -> cosine3(input, axis, length);
            case IV -> {
                // Odd-indexed DCT-II of an antisymmetric extension is twice DCT-IV.
                var extended = Tensor.concat(axis, input, input.flip(axis).neg());
                long doubled = Math.multiplyExact(length, 2);
                yield cosine2(extended, axis, doubled).sliceAxis(axis, 1, doubled, 2).mul(scalar(input, 0.5));
            }
        };
    }

    private static Tensor sine(Tensor input, int axis, long length, Type type) {
        return switch (type) {
            case I -> {
                var extended = Tensor.concat(axis, zeroPad(input, axis, 1, 1), input.flip(axis).neg());
                yield realFft(extended, axis).select(-1, 1).sliceAxis(axis, 1, length + 1).neg();
            }
            // Alternating signs and reversing coefficients map sine bases II–IV to the cosine bases.
            case II, IV -> cosine(alternateSigns(input, axis, length), axis, length, type).flip(axis);
            case III -> alternateSigns(cosine3(input.flip(axis), axis, length), axis, length);
        };
    }

    private static Tensor cosine2(Tensor input, int axis, long length) {
        var reflected = Tensor.concat(axis, input, input.flip(axis));
        var spectrum = realFft(reflected, axis).sliceAxis(axis, 0, length);
        var phase = phase(input, axis, length);
        return spectrum.select(-1, 0).mul(phase.cos()).add(spectrum.select(-1, 1).mul(phase.sin()));
    }

    private static Tensor cosine3(Tensor input, int axis, long length) {
        var phase = phase(input, axis, length);
        var spectrum = Tensor.stack(-1, input.mul(phase.cos()), input.mul(phase.sin()));
        return Fourier.transform(zeroPad(spectrum, axis, 0, 1), axis, Math.multiplyExact(length, 2),
                Fourier.Mode.IRFFT, Normalization.FORWARD).select(-1, 0).sliceAxis(axis, 0, length);
    }

    private static Tensor realFft(Tensor input, int axis) {
        return Fourier.transform(input.expandDims(-1), axis, Fourier.Mode.RFFT);
    }

    private static Tensor phase(Tensor input, int axis, long length) {
        return indices(input, axis, length).cast(input.descriptor().dataType()).mul(scalar(input, Math.PI / (2.0 * length)));
    }

    private static Tensor alternateSigns(Tensor input, int axis, long length) {
        var index = indices(input, axis, length);
        var half = new TensorProducer(new ElementwiseOperation.PositiveIntDivide(2), List.of(index)).output(0);
        return Tensor.where(index.equalTo(half.mul(ScalarValue.int64(2))), input, input.neg());
    }

    private static Tensor orthogonalize(Tensor input, int axis, long length, Type type, boolean sine, boolean before) {
        boolean both = !sine && type == Type.I;
        if (!both && type != (before ? Type.III : Type.II)) return input;
        var index = indices(input, axis, length);
        var endpoint = index.equalTo(SignalShapes.integer(sine ? length - 1 : 0));
        if (both) endpoint = endpoint.logicalOr(index.equalTo(SignalShapes.integer(length - 1)));
        double scale = before ? Math.sqrt(2) : 1 / Math.sqrt(2);
        return Tensor.where(endpoint, input.mul(scalar(input, scale)), input);
    }

    private static Tensor indices(Tensor input, int axis, long length) {
        var shape = new long[input.descriptor().shape().rank()];
        Arrays.fill(shape, 1);
        shape[axis] = length;
        return Tensor.iota(Shape.of(shape), axis, DataType.INT64);
    }

    private static Tensor zeroPad(Tensor input, int axis, long before, long after) {
        int rank = input.descriptor().shape().rank();
        var left = new long[rank];
        var right = new long[rank];
        left[axis] = before;
        right[axis] = after;
        return input.pad(left, right, ScalarValue.zero(input.descriptor().dataType()));
    }

    private static ScalarValue scalar(Tensor input, double value) {
        return input.descriptor().dataType() == DataType.FLOAT64 ? ScalarValue.float64(value) : ScalarValue.float32((float) value);
    }
}
