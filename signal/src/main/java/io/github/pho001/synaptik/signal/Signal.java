package io.github.pho001.synaptik.signal;

import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorProducer;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.EncodedDataType;
import io.github.pho001.synaptik.tensor.dtype.NarrowInteger;
import io.github.pho001.synaptik.tensor.operation.IndexOperation;
import io.github.pho001.synaptik.tensor.operation.IndexOperation.CastRounding;
import io.github.pho001.synaptik.tensor.ops.ShortTimeFourierOps;
import io.github.pho001.synaptik.tensor.ops.SignalGeneratorOps;
import io.github.pho001.synaptik.tensor.ops.SignalGeneratorOps.Window;
import io.github.pho001.synaptik.tensor.shape.Dimension;

import java.util.List;

/** Time framing, window functions, and mel filter banks composed from native tensor operations. */
public final class Signal {
    private Signal() {}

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
