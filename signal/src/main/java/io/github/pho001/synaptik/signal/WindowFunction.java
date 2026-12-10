package io.github.pho001.synaptik.signal;

import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.internal.SignalPhase;
import io.github.pho001.synaptik.tensor.ops.SignalGeneratorOps.Window;
import io.github.pho001.synaptik.tensor.shape.Shape;

import java.util.function.BiFunction;

/** Window weights for spectral analysis and windowed FIR design. */
public final class WindowFunction {
    public static final WindowFunction RECTANGULAR = new WindowFunction(Kind.RECTANGULAR, 0);
    public static final WindowFunction HANN = new WindowFunction(Kind.HANN, 0);
    /** The conventional Hamming window with alpha = 0.54. */
    public static final WindowFunction HAMMING = new WindowFunction(Kind.HAMMING, 0);
    public static final WindowFunction BLACKMAN = new WindowFunction(Kind.BLACKMAN, 0);
    /** The five-term Flat Top window for measuring spectral amplitudes. */
    public static final WindowFunction FLAT_TOP = new WindowFunction(Kind.FLAT_TOP, 0);

    private enum Kind { RECTANGULAR, HANN, HAMMING, BLACKMAN, FLAT_TOP, KAISER }

    private final Kind kind;
    private final double beta;
    private final String name;
    private final BiFunction<Long, Boolean, Tensor> generator;
    final boolean knownZeroEndpoints;

    private WindowFunction(Kind kind, double beta) {
        this.kind = kind;
        this.beta = beta;
        this.name = null;
        this.generator = null;
        this.knownZeroEndpoints = kind == Kind.HANN || kind == Kind.BLACKMAN;
    }

    WindowFunction(String name, BiFunction<Long, Boolean, Tensor> generator) {
        this(name, generator, false);
    }

    WindowFunction(String name, BiFunction<Long, Boolean, Tensor> generator, boolean knownZeroEndpoints) {
        this.kind = null;
        this.beta = 0;
        this.name = name;
        this.generator = generator;
        this.knownZeroEndpoints = knownZeroEndpoints;
    }

    /** Creates a Kaiser window with a finite, nonnegative shape parameter beta. */
    public static WindowFunction kaiser(double beta) {
        if (!Double.isFinite(beta) || beta < 0) throw new IllegalArgumentException("Kaiser beta must be finite and nonnegative.");
        return new WindowFunction(Kind.KAISER, beta);
    }

    /** Uses a caller-supplied vector as-is, for either a periodic or symmetric window request. */
    public static WindowFunction fixed(Tensor weights) {
        var descriptor = weights.descriptor();
        var shape = descriptor.shape();
        if (!shape.isRanked() || shape.rank() != 1 || descriptor.hasLogicalFormat() || !descriptor.dataType().isFloating())
            throw new IllegalArgumentException("A fixed window needs a real vector of weights.");
        long size = shape.dimension(0).staticSize().orElse(0);
        if (size < 1) throw new IllegalArgumentException("A fixed window needs a positive static length.");
        return new WindowFunction("Fixed window", (length, periodic) -> {
            if (length != size) throw new IllegalArgumentException("The requested length must match the fixed window.");
            return weights;
        });
    }

    /** Returns FLOAT64 window weights, periodic for spectral analysis or symmetric for FIR design. */
    public Tensor samples(long length, boolean periodic) {
        return samples(length, periodic, DataType.FLOAT64);
    }

    /** Returns periodic or symmetric weights in FLOAT32 or FLOAT64. Matching fixed weights are reused. */
    public Tensor samples(long length, boolean periodic, DataType outputType) {
        if (outputType != DataType.FLOAT32 && outputType != DataType.FLOAT64)
            throw new IllegalArgumentException("Window weights require FLOAT32 or FLOAT64 output.");
        var weights = generate(length, periodic, outputType);
        return weights.descriptor().dataType() == outputType ? weights : weights.cast(outputType);
    }

    private Tensor generate(long length, boolean periodic, DataType outputType) {
        var shape = Shape.of(length);
        if (generator != null) return generator.apply(length, periodic);
        if (length <= 1) return Tensor.full(shape, ScalarValue.one(outputType));
        long period = periodic ? length : length - 1;
        return switch (kind) {
            case RECTANGULAR -> Tensor.full(shape, ScalarValue.one(outputType));
            case HANN -> Signal.window(Window.HANN, length, periodic, DataType.FLOAT64);
            case BLACKMAN -> Signal.window(Window.BLACKMAN, length, periodic, DataType.FLOAT64);
            case HAMMING -> cosineTurns(positions(shape).div(period)).mul(-0.46).add(0.54);
            case FLAT_TOP -> flatTop(positions(shape).div(period));
            case KAISER -> beta == 0 ? Tensor.full(shape, ScalarValue.one(outputType))
                    : kaiserWeights(positions(shape).mul(2.0).sub(period).div(period));
        };
    }

    private static Tensor positions(Shape shape) { return Tensor.iota(shape, 0, DataType.INT64).cast(DataType.FLOAT64); }

    private static Tensor flatTop(Tensor turns) {
        return cosineTurns(turns).mul(-0.41663158).add(0.21557895)
                .add(cosineTurns(turns.mul(2.0)).mul(0.277263158))
                .sub(cosineTurns(turns.mul(3.0)).mul(0.083578947))
                .add(cosineTurns(turns.mul(4.0)).mul(0.006947368));
    }

    private static Tensor cosineTurns(Tensor turns) { return SignalPhase.ofTurns(turns).cosine(); }

    private Tensor kaiserWeights(Tensor positions) {
        var squared = positions.mul(positions);
        var radial = squared.neg().add(1.0).maximum(0.0).sqrt();
        var argument = radial.mul(beta);
        // Compute beta*(radial - 1) without cancellation near the center or an overflowing I0.
        var exponent = squared.div(radial.add(1.0)).mul(-beta);
        return i0Scaled(argument).div(i0Scaled(Tensor.scalar(ScalarValue.float64(beta)))).mul(exponent.exp());
    }

    // I0(x) * exp(-x), using the convergent series and the large-argument expansion in DLMF 10.25 and 10.40.
    private static Tensor i0Scaled(Tensor x) {
        var small = x.minimum(32.0);
        var square = small.mul(small).mul(0.25);
        var series = Tensor.scalar(ScalarValue.float64(1));
        for (int k = 48; k >= 1; k--) series = series.mul(square).div((double) k * k).add(1.0);

        var large = x.maximum(32.0);
        var asymptotic = Tensor.scalar(ScalarValue.float64(1));
        for (int k = 12; k >= 1; k--) {
            double odd = 2.0 * k - 1;
            asymptotic = asymptotic.div(large).mul(odd * odd / (8 * k)).add(1.0);
        }
        asymptotic = asymptotic.div(large.sqrt()).mul(1 / Math.sqrt(2 * Math.PI));
        return Tensor.where(x.lessOrEqual(Tensor.scalar(ScalarValue.float64(32))), series.mul(small.neg().exp()), asymptotic);
    }

    @Override public String toString() { return name != null ? name : kind == Kind.KAISER ? "KAISER (β=" + beta + ")" : kind.name(); }
}
