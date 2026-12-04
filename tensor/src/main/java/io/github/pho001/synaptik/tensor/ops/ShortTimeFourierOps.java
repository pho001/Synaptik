package io.github.pho001.synaptik.tensor.ops;

import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorProducer;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.ElementwiseOperation;
import io.github.pho001.synaptik.tensor.operation.IndexOperation;
import io.github.pho001.synaptik.tensor.shape.Dimension;
import io.github.pho001.synaptik.tensor.shape.DimensionExpressions;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import java.util.List;
import java.util.function.Function;

/** Windowed Fourier transforms of packed real or complex time series. */
public final class ShortTimeFourierOps {
    private ShortTimeFourierOps() {}

    /**
     * Transforms every complete frame of {@code [batch,time,components]}. A null window gives
     * a rectangular window; a null length uses the window length, or the signal length without
     * a window. Only real input can produce a one-sided spectrum. Output is
     * {@code [batch,frames,frequencies,2]}, with real/imaginary components in the last dimension.
     */
    public static Tensor stft(Tensor signal, long step, Tensor window, Long length, boolean onesided) {
        var lengthDimension = length == null ? null : new StaticDimension(length);
        return stft(signal, window, integer(step), step, length == null ? null : integer(length), lengthDimension,
                onesided, extent -> { throw new IllegalArgumentException("STFT runtime extent needs an index range builder"); });
    }

    /**
     * Transforms complete frames with scalar parameters. Provide descriptor facts when available;
     * otherwise {@code iota} constructs an INT64 index vector of the scalar length at execution time.
     */
    public static Tensor stft(Tensor signal, Tensor window, Tensor step, Long fixedStep, Tensor length,
                              Dimension knownLength, boolean onesided, Function<Tensor, Tensor> iota) {
        var shape = signal.descriptor().shape();
        var type = signal.descriptor().dataType();
        if (shape.rank() != 3 || !type.isFloating() || type.bitWidth() < 16)
            throw new IllegalArgumentException("STFT requires [batch,time,components] floating input");
        int components = onesided ? 1 : 2;
        var width = shape.dimension(2).staticSize();
        if (width.isPresent() && (width.getAsLong() < 1 || width.getAsLong() > components))
            throw new IllegalArgumentException("STFT components must be one (real) or two (complex); one-sided complex input is invalid");
        if (window != null && (window.descriptor().shape().rank() != 1 || window.descriptor().dataType() != type))
            throw new IllegalArgumentException("STFT window must be rank one with the signal dtype");
        requireIntegerScalar(step, "frame step");
        step = positive(step, fixedStep, "frame step");
        var duration = shape.dimension(1);
        var signalLength = extent(signal, 1);
        if (length == null) {
            knownLength = window == null ? duration : window.descriptor().shape().dimension(0);
            length = window == null ? signalLength : extent(window, 0);
        } else {
            requireIntegerScalar(length, "frame length");
        }
        Long fixedLength = knownLength instanceof StaticDimension fixed ? fixed.size() : null;
        var rawLength = length.cast(DataType.INT64);
        length = positive(length, fixedLength, "frame length");
        var frames = fixedStep != null && duration.equals(knownLength) ? signal.expandDims(1)
                : frame(signal, signalLength, duration, step, fixedStep, length, rawLength, knownLength, iota);
        var frameWidth = frames.descriptor().shape().dimension(2);
        if (window != null) {
            if (!window.descriptor().shape().dimension(0).equals(frameWidth)) window = window.reshape(Shape.ofDimensions(frameWidth));
            frames = frames.mul(window.expandDims(-1));
        }
        return FourierOps.transform(frames, 2, length, length, frameWidth, false, onesided, iota);
    }

    private static Tensor frame(Tensor signal, Tensor signalLength, Dimension duration, Tensor step, Long fixedStep,
                                Tensor length, Tensor rawLength, Dimension knownLength, Function<Tensor, Tensor> iota) {
        var lanes = knownLength == null ? iota.apply(length)
                : Tensor.iota(Shape.ofDimensions(knownLength), 0, DataType.INT64);
        Tensor starts;
        if (fixedStep != null && knownLength != null) {
            var count = DimensionExpressions.rangeLength(knownLength, -1, duration, 0, fixedStep);
            var base = rawLength.sub(ScalarValue.int64(1));
            starts = count.isStatic() ? Tensor.iota(Shape.ofDimensions(count), 0, DataType.INT64).mul(ScalarValue.int64(fixedStep))
                    : new TensorProducer(new IndexOperation.DescriptorRange(Shape.ofDimensions(count), fixedStep),
                            List.of(base, signalLength)).output(0).sub(base);
        } else {
            var remaining = signalLength.sub(length);
            var fullSteps = new TensorProducer(ElementwiseOperation.NumericBinary.TRUNCATE_DIVIDE,
                    List.of(remaining.maximum(integer(0)), step)).output(0);
            var count = Tensor.where(remaining.lessThan(integer(0)), integer(0), fullSteps.add(ScalarValue.int64(1)));
            starts = iota.apply(count).mul(step);
        }
        return signal.gather(starts.expandDims(-1).add(lanes.expandDims(0)), 1);
    }

    private static Tensor extent(Tensor input, int axis) {
        var length = input.descriptor().shape().dimension(axis).staticSize();
        return length.isPresent() ? integer(length.getAsLong())
                : new TensorProducer(new IndexOperation.ShapeOf(axis, axis + 1), List.of(input)).output(0).squeeze(0);
    }

    private static void requireIntegerScalar(Tensor value, String role) {
        if (!value.descriptor().dataType().isIntegral() || value.descriptor().shape().rank() != 0)
            throw new IllegalArgumentException("STFT " + role + " must be an INT32 or INT64 scalar");
    }

    private static Tensor positive(Tensor value, Long fixed, String role) {
        if (fixed != null) {
            if (fixed <= 0) throw new IllegalArgumentException("STFT " + role + " must be positive");
            return integer(fixed);
        }
        var size = value.cast(DataType.INT64);
        var bad = size.lessOrEqual(integer(0)).cast(DataType.INT64);
        return size.add(Tensor.full(Shape.of(1), ScalarValue.int64(0)).gather(bad, 0));
    }

    private static Tensor integer(long value) { return Tensor.scalar(ScalarValue.int64(value)); }
}
