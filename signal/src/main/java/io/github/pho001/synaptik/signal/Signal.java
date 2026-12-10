package io.github.pho001.synaptik.signal;

import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorProducer;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.EncodedDataType;
import io.github.pho001.synaptik.tensor.dtype.NarrowInteger;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.IndexOperation;
import io.github.pho001.synaptik.tensor.operation.IndexOperation.CastRounding;
import io.github.pho001.synaptik.tensor.operation.ScatterReduction;
import io.github.pho001.synaptik.tensor.ops.ShortTimeFourierOps;
import io.github.pho001.synaptik.tensor.ops.SignalGeneratorOps;
import io.github.pho001.synaptik.tensor.ops.SignalGeneratorOps.Window;
import io.github.pho001.synaptik.tensor.shape.Dimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;

import java.util.Arrays;
import java.util.List;

/** Signal transforms, window functions, and mel filter banks composed from native tensor operations. */
public final class Signal {
    private Signal() {}

    /** Returns the analytic signal of real samples along the last axis. */
    public static Tensor hilbert(Tensor input) { return hilbert(input, -1); }

    /**
     * Returns the analytic signal along an axis with a positive static length.
     * Appends a size-two component axis with the input in the real component and
     * its Hilbert transform in the imaginary component.
     */
    public static Tensor hilbert(Tensor input, int axis) { return hilbertAtLength(input, axis, 0); }

    /** Returns the analytic signal after cropping or zero-padding the axis to {@code length}. */
    public static Tensor hilbert(Tensor input, int axis, long length) {
        if (length <= 0) throw new IllegalArgumentException("Hilbert transform length must be positive");
        return hilbertAtLength(input, axis, length);
    }

    private static Tensor hilbertAtLength(Tensor input, int axis, long length) {
        var descriptor = input.descriptor();
        var shape = descriptor.shape();
        var type = descriptor.dataType();
        if (!shape.isRanked() || shape.rank() == 0 || descriptor.hasLogicalFormat() || !type.isFloating()
                || type.bitWidth() < 16)
            throw new IllegalArgumentException("Hilbert transform needs a ranked real floating tensor with at least 16 bits per sample");
        int selected = shape.normalizeAxis(axis);
        if (length == 0) {
            length = shape.dimension(selected).staticSize().orElse(0);
            if (length == 0) throw new IllegalArgumentException("Hilbert transform needs a positive static or explicit length");
        }

        var spectrum = Fourier.transform(input.cast(DataType.FLOAT64).expandDims(-1), selected, length, Fourier.Mode.RFFT);
        long count = length / 2 + 1;
        var bins = Tensor.iota(Shape.of(count), 0, DataType.INT64);
        var positive = bins.greaterThan(SignalShapes.integer(0))
                .logicalAnd(bins.lessOrEqual(SignalShapes.integer((length - 1) / 2)));
        var weights = positive.cast(DataType.FLOAT64).add(1);
        var weightShape = new long[shape.rank() + 1];
        Arrays.fill(weightShape, 1);
        weightShape[selected] = count;
        // The inverse pads the absent negative-frequency bins with zeros.
        return Fourier.transform(spectrum.mul(weights.reshape(weightShape)), selected, length, Fourier.Mode.INVERSE).cast(type);
    }

    /** Which part of the spectrum outside the envelope band to return. */
    public enum EnvelopeResidual { NONE, LOW_PASS, ALL }

    public record Envelope(Tensor magnitude, Tensor residual) {}

    /** Returns the envelope of the positive-frequency part of a real signal, excluding DC. */
    public static Tensor envelope(Tensor input) {
        long length = input.descriptor().shape().dimension(-1).staticSize().orElse(0);
        return envelope(input, -1, length < 3 ? 0L : 1L, null, 0, false, EnvelopeResidual.NONE, false).magnitude();
    }

    /**
     * Band-limited envelope and optional residual. Band limits are signed FFT bin
     * numbers, with an inclusive lower and exclusive upper limit. Use null for an
     * unbounded edge and zero output length to retain the sample count.
     */
    public static Envelope envelope(Tensor input, int axis, Long lowerBin, Long upperBin, long outputLength,
                                    boolean squared, EnvelopeResidual residual, boolean packed) {
        var dims = Convolution.dimensions(input);
        int selected = input.descriptor().shape().normalizeAxis(axis);
        if (packed && (dims.length < 2 || dims[dims.length - 1] != 2 || selected == dims.length - 1))
            throw new IllegalArgumentException("Expected a time axis and a final real/imaginary pair.");
        long n = dims[selected];
        long center = n / 2, end = n - center;
        long lo = lowerBin == null ? -center : lowerBin;
        long hi = upperBin == null ? end : upperBin;
        if (lo < -center || hi > end || lo >= hi || outputLength < 0)
            throw new IllegalArgumentException("Invalid envelope band or output length.");
        long out = outputLength == 0 ? n : outputLength;
        var type = input.descriptor().dataType();
        var full = packed
                ? Fourier.transform(input, selected, Fourier.Mode.FORWARD)
                : Fourier.transform(input.expandDims(-1), selected, Fourier.Mode.RFFT);
        long freqLength = packed ? n : center + 1;
        long[] binShape = new long[full.descriptor().shape().rank()];
        Arrays.fill(binShape, 1);
        binShape[selected] = freqLength;
        var natural = Tensor.iota(Shape.of(freqLength), 0, DataType.INT64).reshape(binShape);
        var signed = Tensor.where(natural.lessThan(SignalShapes.integer(end)), natural, natural.sub(SignalShapes.integer(n)));
        var inside = signed.greaterOrEqual(SignalShapes.integer(lo)).logicalAnd(signed.lessThan(SignalShapes.integer(hi)));
        var zero = Tensor.scalar(ScalarValue.zero(type));
        var band = Tensor.where(inside, full, zero);
        if (!packed) {
            var analytic = natural.greaterThan(SignalShapes.integer(0)).logicalAnd(natural.lessThan(SignalShapes.integer(end)));
            band = Tensor.where(analytic, band.add(band), band);
            band = SignalShapes.padAxis(band, selected, 0, n - freqLength);
        }
        // Shift the first included bin to zero before the inverse. A frequency shift preserves magnitude.
        var start = Tensor.iota(Shape.of(hi - lo), 0, DataType.INT64).add(SignalShapes.integer(lo));
        var order = Tensor.where(start.lessThan(SignalShapes.integer(0)), start.add(SignalShapes.integer(n)), start);
        var baseband = band.gather(order, selected);
        var scale = Tensor.scalar(ScalarValue.float64((double) out / n)).cast(type);
        var complex = Fourier.transform(baseband, selected, out, Fourier.Mode.INVERSE).mul(scale);
        var power = complex.mul(complex).sum(-1);
        var magnitude = squared ? power : power.sqrt();
        if (residual == EnvelopeResidual.NONE) return new Envelope(magnitude, null);

        var keep = inside.logicalNot();
        if (residual == EnvelopeResidual.LOW_PASS) {
            var cutoff = SignalShapes.integer(lo);
            keep = keep.logicalAnd(packed ? signed.lessThan(cutoff) : natural.lessThan(cutoff));
        }
        var remaining = Tensor.where(keep, full, zero);
        if (packed) return new Envelope(magnitude,
                Resampling.fourierComplex(remaining, selected, out, Resampling.Domain.FREQUENCY, null));
        long smaller = Math.min(n, out);
        if (n != out && smaller % 2 == 0) {
            var nyquist = natural.equalTo(SignalShapes.integer(smaller / 2));
            var factor = Tensor.scalar(ScalarValue.float64(out < n ? 2 : .5)).cast(type);
            remaining = Tensor.where(nyquist, remaining.mul(factor), remaining);
        }
        var rest = Fourier.transform(remaining, selected, out, Fourier.Mode.IRFFT).squeeze(-1).mul(scale);
        return new Envelope(magnitude, rest);
    }

    /**
     * Transforms complete frames of {@code [batch,time,components]} input. A null window uses a
     * rectangular window. A null frame length uses the window length if supplied, otherwise the
     * input duration. The result is {@code [batch,frames,frequencies,2]}.
     */
    public static Tensor stft(Tensor input, Tensor step, Tensor window, Tensor frameLength, boolean oneSided) {
        return stft(input, step, window, frameLength, dimension(frameLength, "STFT frame length"), oneSided);
    }

    /** Like {@link #stft(Tensor, Tensor, Tensor, Tensor, boolean)}, with a fixed step. */
    public static Tensor stft(Tensor input, long step, Tensor window, Tensor frameLength, boolean oneSided) {
        return stft(input, SignalShapes.integer(step), window, frameLength, oneSided);
    }

    /** Like {@link #stft(Tensor, Tensor, Tensor, Tensor, boolean)}, with a proven explicit frame length descriptor. */
    public static Tensor stft(Tensor input, Tensor step, Tensor window, Tensor frameLength,
                              Dimension knownFrameLength, boolean oneSided) {
        SignalShapes.requireIntegerScalar(step, "STFT frame step");
        if (frameLength != null) SignalShapes.requireIntegerScalar(frameLength, "STFT frame length");
        else if (knownFrameLength != null) throw new IllegalArgumentException("STFT frame length descriptor needs an explicit length");
        return ShortTimeFourierOps.stft(input, window, step, SignalShapes.literal(step), frameLength,
                knownFrameLength, oneSided, SignalShapes::range);
    }

    /**
     * Reconstructs {@code [batch,time,components]} from the packed, unscaled STFT of complete frames.
     * Use the original hop, window and frame length. A null window is rectangular. A one-sided
     * spectrum reconstructs one real component, and a full spectrum reconstructs a real/imaginary pair.
     * The frame count must be static. Uses squared-window normalization and fills uncovered samples with zero.
     */
    public static Tensor istft(Tensor spectrum, long hop, Tensor window, long frameLength, boolean oneSided) {
        if (hop <= 0 || frameLength <= 0) throw new IllegalArgumentException("Hop and frame length must be positive.");
        var descriptor = spectrum.descriptor();
        var shape = descriptor.shape();
        var type = descriptor.dataType();
        long bins = oneSided ? frameLength / 2 + 1 : frameLength;
        if (!shape.isRanked() || shape.rank() != 4 || descriptor.hasLogicalFormat() || !type.isFloating()
                || type.bitWidth() < 16 || shape.dimension(-1).staticSize().orElse(0) != 2
                || shape.dimension(2).staticSize().orElse(0) != bins)
            throw new IllegalArgumentException("Expected [batch,frames,frequency bins,2] matching the frame length and spectrum type.");
        long frames = shape.dimension(1).staticSize()
                .orElseThrow(() -> new IllegalArgumentException("The inverse STFT needs a static frame count."));
        if (window != null && (!window.descriptor().shape().equals(Shape.of(frameLength))
                || window.descriptor().hasLogicalFormat() || window.descriptor().dataType() != type))
            throw new IllegalArgumentException("The window must be a vector of frame length and match the spectrum dtype.");

        var components = new StaticDimension(oneSided ? 1 : 2);
        var batch = shape.dimension(0);
        if (frames == 0) return Tensor.full(Shape.ofDimensions(batch, new StaticDimension(0), components), ScalarValue.zero(type));
        var computeType = type == DataType.FLOAT64 ? type : DataType.FLOAT32;
        var inverse = Fourier.transform(spectrum.cast(computeType), 2, frameLength,
                oneSided ? Fourier.Mode.IRFFT : Fourier.Mode.INVERSE);
        return overlapFrames(inverse, hop, window).cast(type);
    }

    static Tensor overlapFrames(Tensor inverse, long hop, Tensor window) {
        var shape = inverse.descriptor().shape();
        var type = inverse.descriptor().dataType();
        var batch = shape.dimension(0);
        var components = shape.dimension(3);
        long frames = shape.dimension(1).staticSize().orElseThrow();
        long frameLength = shape.dimension(2).staticSize().orElseThrow();
        long length = Math.addExact(Math.multiplyExact(frames - 1, hop), frameLength);
        long points = Math.multiplyExact(frames, frameLength);
        var computeType = type == DataType.FLOAT64 ? type : DataType.FLOAT32;
        var one = ScalarValue.one(computeType);
        var zero = ScalarValue.zero(computeType);
        var weights = window == null ? Tensor.full(Shape.of(frameLength), one) : window.cast(computeType);
        var weighted = inverse.cast(computeType).mul(weights.expandDims(-1));
        var squared = weights.mul(weights);
        if (frames == 1 || hop == frameLength) {
            var outputShape = Shape.ofDimensions(batch, new StaticDimension(length), components);
            return normalizeOverlap(weighted, squared.expandDims(-1)).reshape(outputShape).cast(type);
        }
        var starts = Tensor.iota(Shape.of(frames), 0, DataType.INT64).mul(ScalarValue.int64(hop)).expandDims(-1);
        var lanes = Tensor.iota(Shape.of(frameLength), 0, DataType.INT64);
        var indices = starts.add(lanes).reshape(points, 1);
        var updates = weighted.permute(1, 2, 0, 3)
                .reshape(Shape.ofDimensions(new StaticDimension(points), batch, components));
        var sum = Tensor.full(Shape.ofDimensions(new StaticDimension(length), batch, components), zero)
                .scatterNd(indices, updates, ScatterReduction.ADD);
        var powers = squared.expandDims(0).tile(frames, 1).reshape(points);
        var overlap = Tensor.full(Shape.of(length), zero).scatterNd(indices, powers, ScatterReduction.ADD)
                .reshape(length, 1, 1);
        return normalizeOverlap(sum, overlap).permute(1, 0, 2).cast(type);
    }

    private static Tensor normalizeOverlap(Tensor sum, Tensor overlap) {
        var type = overlap.descriptor().dataType();
        var zero = ScalarValue.zero(type);
        var covered = overlap.greaterThan(Tensor.scalar(zero));
        var denominator = Tensor.where(covered, overlap, Tensor.scalar(ScalarValue.one(type)));
        return Tensor.where(covered, sum.div(denominator), Tensor.scalar(zero));
    }

    /** Generates a fixed-length periodic or symmetric window. */
    public static Tensor window(Window kind, long length, boolean periodic, DataType outputType) {
        return SignalGeneratorOps.window(kind, length, periodic, outputType);
    }

    /** Generates a periodic or symmetric window from a scalar length. */
    public static Tensor window(Window kind, Tensor length, boolean periodic, DataType outputType) {
        return window(kind, length, periodic, outputType, dimension(length, "Window length"));
    }

    /** Like {@link #window(Window, Tensor, boolean, DataType)}, with a proven length descriptor. */
    public static Tensor window(Window kind, Tensor length, boolean periodic, DataType outputType, Dimension knownLength) {
        SignalShapes.requireIntegerScalar(length, "Window length");
        return SignalGeneratorOps.window(kind, length, knownLength, periodic, outputType);
    }

    /** Generates a {@code [floor(dftLength/2)+1, bands]} triangular mel filter bank. */
    public static Tensor melWeightMatrix(Tensor bands, Tensor dftLength, Tensor sampleRate, Tensor lowerHertz,
                                         Tensor upperHertz, DataType outputType) {
        return melWeightMatrix(bands, dftLength, sampleRate, lowerHertz, upperHertz, outputType,
                dimension(bands, "Mel band count"), dimension(dftLength, "Mel DFT length"));
    }

    /** Like {@link #melWeightMatrix(Tensor, Tensor, Tensor, Tensor, Tensor, DataType)}, with proven size descriptors. */
    public static Tensor melWeightMatrix(Tensor bands, Tensor dftLength, Tensor sampleRate, Tensor lowerHertz,
                                         Tensor upperHertz, DataType outputType, Dimension knownBands, Dimension knownDftLength) {
        SignalShapes.requireIntegerScalar(bands, "Mel band count");
        SignalShapes.requireIntegerScalar(dftLength, "Mel DFT length");
        SignalShapes.requireIntegerScalar(sampleRate, "Mel sample rate");
        return SignalGeneratorOps.melWeightMatrix(bands, dftLength, sampleRate, lowerHertz, upperHertz, outputType,
                knownBands, knownDftLength);
    }

    /** Generates a mel filter bank with an exact narrow integer output type. */
    public static Tensor melWeightMatrix(Tensor bands, Tensor dftLength, Tensor sampleRate, Tensor lowerHertz,
                                         Tensor upperHertz, NarrowInteger outputType) {
        return melWeightMatrix(bands, dftLength, sampleRate, lowerHertz, upperHertz, outputType,
                dimension(bands, "Mel band count"), dimension(dftLength, "Mel DFT length"));
    }

    /** Generates narrow integer mel weights with proven size descriptors. */
    public static Tensor melWeightMatrix(Tensor bands, Tensor dftLength, Tensor sampleRate, Tensor lowerHertz,
                                         Tensor upperHertz, NarrowInteger outputType, Dimension knownBands, Dimension knownDftLength) {
        var weights = melWeightMatrix(bands, dftLength, sampleRate, lowerHertz, upperHertz, DataType.INT32,
                knownBands, knownDftLength);
        return new TensorProducer(new IndexOperation.NarrowIntegerCast(outputType), List.of(weights)).output(0);
    }

    /** Generates a mel filter bank with exact UINT32 or UINT64 output. */
    public static Tensor melWeightMatrix(Tensor bands, Tensor dftLength, Tensor sampleRate, Tensor lowerHertz,
                                         Tensor upperHertz, EncodedDataType outputType) {
        return melWeightMatrix(bands, dftLength, sampleRate, lowerHertz, upperHertz, outputType,
                dimension(bands, "Mel band count"), dimension(dftLength, "Mel DFT length"));
    }

    /** Generates UINT32 or UINT64 mel weights with proven size descriptors. */
    public static Tensor melWeightMatrix(Tensor bands, Tensor dftLength, Tensor sampleRate, Tensor lowerHertz,
                                         Tensor upperHertz, EncodedDataType outputType, Dimension knownBands, Dimension knownDftLength) {
        if (!outputType.unsigned()) throw new IllegalArgumentException("Unsupported mel output type: " + outputType);
        var weights = melWeightMatrix(bands, dftLength, sampleRate, lowerHertz, upperHertz, outputType.carrier(),
                knownBands, knownDftLength);
        return new TensorProducer(new IndexOperation.EncodedCast(null, outputType, null, true, CastRounding.UP),
                List.of(weights)).output(0);
    }

    private static Dimension dimension(Tensor value, String role) {
        if (value == null) return null;
        SignalShapes.requireIntegerScalar(value, role);
        return SignalShapes.dimension(value);
    }
}
