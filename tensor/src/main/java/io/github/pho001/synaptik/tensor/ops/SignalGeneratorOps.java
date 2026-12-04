package io.github.pho001.synaptik.tensor.ops;

import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorProducer;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.internal.SignalPhase;
import io.github.pho001.synaptik.tensor.operation.ElementwiseOperation;
import io.github.pho001.synaptik.tensor.operation.IndexOperation;
import io.github.pho001.synaptik.tensor.operation.Operation;
import io.github.pho001.synaptik.tensor.shape.Dimension;
import io.github.pho001.synaptik.tensor.shape.DimensionExpressions;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.util.List;
import java.util.Optional;
import java.util.function.Function;

/** Window samples and triangular mel filters built from native tensor operations. */
public final class SignalGeneratorOps {
    private static final double HAMMING_ALPHA = 25.0 / 46.0;
    private static final double LOG_10 = Math.log(10.0);

    public enum Window { BLACKMAN, HAMMING, HANN }

    private SignalGeneratorOps() {}

    /** Generates a window of fixed length. */
    public static Tensor window(Window kind, long size, boolean periodic, DataType outputType) {
        return window(kind, Tensor.scalar(ScalarValue.int64(size)), periodic, outputType,
                ignored -> Tensor.iota(Shape.of(size), 0, DataType.INT64));
    }

    /** Generates a window whose length is specified by an integer scalar at execution time. */
    public static Tensor window(Window kind, Tensor size, boolean periodic, DataType outputType) {
        return window(kind, size, periodic, outputType, SignalGeneratorOps::runtimeIndices);
    }

    /** Generates a window with an optional proven descriptor for its scalar size. */
    public static Tensor window(Window kind, Tensor size, Dimension knownSize, boolean periodic, DataType outputType) {
        return window(kind, size, periodic, outputType, extent -> indices(extent, knownSize));
    }

    /** Like {@link #window(Window, Tensor, boolean, DataType)}, with a caller-supplied INT64 range [0, extent). */
    public static Tensor window(Window kind, Tensor size, boolean periodic, DataType outputType,
                                Function<Tensor, Tensor> indices) {
        requireNumericType(outputType);
        var extent = wideInteger(size);
        var positions = indices.apply(extent).cast(DataType.FLOAT64);
        var denominator = extent.cast(DataType.FLOAT64);
        if (!periodic) denominator = denominator.sub(1.0);
        // A symmetric singleton is NaN in the floating window. Its integer reference result is zero;
        // don't cast a NaN to integer, which is not portable across ONNX backends.
        if (outputType.isIntegral()) denominator = denominator.maximum(ScalarValue.float64(1.0));
        var turns = positions.div(denominator);

        var values = switch (kind) {
            case BLACKMAN -> {
                var cosine = SignalPhase.ofTurns(turns).cosine();
                // cos(2*x) = 2*cos(x)^2 - 1; use the first harmonic for both terms.
                var twice = cosine.mul(cosine).mul(2.0).sub(1.0);
                yield cosine.mul(-0.5).add(twice.mul(0.08)).add(0.42);
            }
            case HAMMING -> floating(HAMMING_ALPHA).sub(SignalPhase.ofTurns(turns).cosine().mul(1 - HAMMING_ALPHA));
            case HANN -> {
                var sine = SignalPhase.ofTurns(turns.mul(.5)).sine();
                yield sine.mul(sine);
            }
        };
        return cast(values, outputType);
    }

    /** Generates a [floor(dftLength/2)+1, melBins] matrix from scalar controls at execution time. */
    public static Tensor melWeightMatrix(Tensor melBins, Tensor dftLength, Tensor sampleRate,
                                         Tensor lowerHertz, Tensor upperHertz, DataType outputType) {
        return melWeightMatrix(melBins, dftLength, sampleRate, lowerHertz, upperHertz, outputType,
                SignalGeneratorOps::runtimeIndices);
    }

    /** Generates mel weights with optional proven descriptors for the band count and DFT length. */
    public static Tensor melWeightMatrix(Tensor melBins, Tensor dftLength, Tensor sampleRate,
                                         Tensor lowerHertz, Tensor upperHertz, DataType outputType,
                                         Dimension knownBands, Dimension knownDftLength) {
        var rows = knownDftLength == null ? null
                : DimensionExpressions.addConstant(DimensionExpressions.floorDivide(knownDftLength, 2), 1);
        var edges = knownBands == null ? null : DimensionExpressions.addConstant(knownBands, 2);
        return melWeightMatrix(melBins, dftLength, sampleRate, lowerHertz, upperHertz, outputType,
                extent -> indices(extent, rows), extent -> indices(extent, edges));
    }

    /** Like {@link #melWeightMatrix(Tensor, Tensor, Tensor, Tensor, Tensor, DataType)}, with a caller-supplied
     * INT64 range [0, extent) for the one-sided DFT coordinates and the mel filter edges. */
    public static Tensor melWeightMatrix(Tensor melBins, Tensor dftLength, Tensor sampleRate,
                                         Tensor lowerHertz, Tensor upperHertz, DataType outputType,
                                         Function<Tensor, Tensor> indices) {
        return melWeightMatrix(melBins, dftLength, sampleRate, lowerHertz, upperHertz, outputType, indices, indices);
    }

    private static Tensor melWeightMatrix(Tensor melBins, Tensor dftLength, Tensor sampleRate,
                                          Tensor lowerHertz, Tensor upperHertz, DataType outputType,
                                          Function<Tensor, Tensor> rowIndices, Function<Tensor, Tensor> edgeIndices) {
        requireNumericType(outputType);
        var bands = wideInteger(melBins);
        var dft = wideInteger(dftLength);
        var rate = wideInteger(sampleRate).cast(DataType.FLOAT64);
        var oneSidedBins = new TensorProducer(new ElementwiseOperation.PositiveIntDivide(2), List.of(dft)).output(0)
                .add(ScalarValue.int64(1));
        var rows = rowIndices.apply(oneSidedBins).expandDims(1);
        var edgeCount = bands.add(ScalarValue.int64(2));
        var positions = edgeIndices.apply(edgeCount);

        var low = hertzToMel(lowerHertz);
        var step = hertzToMel(upperHertz).sub(low).div(edgeCount.cast(DataType.FLOAT64));
        var mel = positions.cast(DataType.FLOAT64).mul(step).add(low);
        var hertz = expMinusOne(mel.div(2595.0).mul(LOG_10)).mul(700.0);
        var bins = hertz.mul(dft.cast(DataType.FLOAT64).add(1.0)).div(rate).floor().cast(DataType.INT64);

        // Compute each shared frequency edge just once, then view the three overlapping spans.
        var count = DimensionExpressions.addConstant(bins.descriptor().shape().dimension(0), -2);
        var left = edgeSpan(bins, count, 0, -2);
        var center = edgeSpan(bins, count, 1, -1);
        var right = edgeSpan(bins, count, 2, Long.MAX_VALUE);
        // An edge equal to its center has zero width. A width of one has the same weights on
        // integer rows and avoids division by zero, including when all three edges coincide.
        var one = ScalarValue.int64(1);
        var rise = center.sub(left).maximum(one);
        var fall = right.sub(center).maximum(one);
        var ascending = rows.sub(center.sub(rise)).cast(DataType.FLOAT64).div(rise.cast(DataType.FLOAT64));
        var descending = center.add(fall).sub(rows).cast(DataType.FLOAT64).div(fall.cast(DataType.FLOAT64));
        return cast(ascending.minimum(descending).maximum(ScalarValue.float64(0.0)), outputType);
    }

    private static Tensor edgeSpan(Tensor bins, Dimension count, long start, long end) {
        Tensor span;
        if (bins.descriptor().shape().isFullyStatic()) {
            span = bins.slice(new long[]{start}, new long[]{end}, new int[]{0}, new long[]{1});
        } else {
            var axis = new Operation.SliceAxis(0, 1, new Operation.SliceBound(start, Optional.empty()),
                    new Operation.SliceBound(end, Optional.empty()));
            span = new TensorProducer(new Operation.SliceByDescriptor(Shape.ofDimensions(count), List.of(axis)),
                    List.of(bins)).output(0);
        }
        return span.expandDims(0);
    }

    private static Tensor hertzToMel(Tensor hertz) {
        var type = hertz.descriptor().dataType();
        requireNumericType(type);
        if (!type.isFloating() || hertz.descriptor().shape().rank() != 0)
            throw new IllegalArgumentException("Mel edge frequencies must be floating scalars");
        // The ONNX reference rounds the ratio, log1p, and scaled result in the edge dtype,
        // then widens to double for the base conversion and interpolation.
        var ratio = roundTo(cast(hertz, DataType.FLOAT64).div(700.0), type);
        var sum = ratio.add(1.0);
        var logarithm = sum.log().add(ratio.sub(sum.sub(1.0)).div(sum));
        var log = roundTo(logarithm, type);
        double scale = switch (type) {
            case FLOAT16 -> 2596.0;
            case BFLOAT16 -> 2592.0;
            default -> 2595.0;
        };
        return roundTo(log.mul(scale), type).div(LOG_10);
    }

    private static Tensor expMinusOne(Tensor x) {
        var exp = x.exp();
        var difference = exp.sub(1.0);
        // Near zero, compensate for the rounding of Exp using (exp(x)-1)/log(exp(x)),
        // and return x if Exp rounded to one. This uses only standard ONNX primitives.
        var near = x.lessThan(floating(1.0));
        var roundedToOne = exp.equalTo(floating(1.0));
        var logInput = Tensor.where(near.logicalAnd(roundedToOne.logicalNot()), exp, floating(2.0));
        var corrected = Tensor.where(roundedToOne, x, x.mul(difference.div(logInput.log())));
        return Tensor.where(near, corrected, difference);
    }

    private static Tensor cast(Tensor value, DataType type) {
        return value.descriptor().dataType() == type ? value : value.cast(type);
    }

    private static Tensor roundTo(Tensor value, DataType type) {
        return type == DataType.FLOAT64 ? value : value.cast(type).cast(DataType.FLOAT64);
    }

    private static Tensor floating(double value) {
        return Tensor.scalar(ScalarValue.float64(value));
    }

    private static Tensor wideInteger(Tensor input) {
        if (!input.descriptor().dataType().isIntegral() || input.descriptor().shape().rank() != 0)
            throw new IllegalArgumentException("Signal generator sizes and sample rate must be integer scalars");
        return cast(input, DataType.INT64);
    }

    private static void requireNumericType(DataType type) {
        if (!type.isIntegral() && (!type.isFloating() || type.bitWidth() < Short.SIZE))
            throw new IllegalArgumentException("Unsupported signal generator dtype: " + type);
    }

    private static Tensor runtimeIndices(Tensor extent) {
        var shape = Shape.ofDimensions(DimensionExpressions.unknown(0, Optional.empty()));
        return new TensorProducer(new Operation.IotaFromSize(shape), List.of(extent.expandDims(0))).output(0);
    }

    private static Tensor indices(Tensor extent, Dimension known) {
        if (known == null) return runtimeIndices(extent);
        var shape = Shape.ofDimensions(known);
        return known.isStatic() ? Tensor.iota(shape, 0, DataType.INT64)
                : new TensorProducer(new IndexOperation.DescriptorRange(shape, 1),
                        List.of(Tensor.scalar(ScalarValue.int64(0)), extent)).output(0);
    }
}
