package io.github.pho001.synaptik.signal;

import io.github.pho001.synaptik.tensor.ScanBody;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.internal.SignalPhase;
import io.github.pho001.synaptik.tensor.ops.ScanOps;
import io.github.pho001.synaptik.tensor.shape.Shape;

import java.util.List;

import static io.github.pho001.synaptik.signal.SignalShapes.integer;

/** Tensor generators for common sampled test signals. */
public final class Waveforms {
    private Waveforms() {}

    public enum Sweep { LINEAR, QUADRATIC, LOGARITHMIC, HYPERBOLIC }

    /** Chirp whose instantaneous frequency reaches endHz at endTime. Phase is in degrees. */
    public static Tensor chirp(Tensor time, double startHz, double endTime, double endHz, Sweep sweep, double phaseDegrees) {
        return chirp(time, startHz, endTime, endHz, sweep, phaseDegrees, true);
    }

    /** For a quadratic sweep, vertexAtZero selects which endpoint is the frequency parabola's vertex. */
    public static Tensor chirp(Tensor time, double startHz, double endTime, double endHz, Sweep sweep,
                               double phaseDegrees, boolean vertexAtZero) {
        if (!Double.isFinite(startHz) || !Double.isFinite(endHz) || !Double.isFinite(endTime)
                || endTime <= 0 || !Double.isFinite(phaseDegrees))
            throw new IllegalArgumentException("Expected finite chirp parameters and a positive end time");
        var t = time.cast(DataType.FLOAT64);
        double delta = endHz - startHz;
        var cycles = delta == 0 ? t.mul(startHz) : switch (sweep) {
            case LINEAR -> t.mul(t.mul(delta / (2 * endTime)).add(startHz));
            case QUADRATIC -> {
                var normalized = t.div(endTime);
                var term = normalized.mul(normalized).mul(delta / 3);
                yield vertexAtZero ? t.mul(term.add(startHz))
                        : t.mul(normalized.mul(delta).sub(term).add(startHz));
            }
            case LOGARITHMIC -> {
                if (startHz == 0 || endHz == 0 || Math.copySign(1, startHz) != Math.copySign(1, endHz))
                    throw new IllegalArgumentException("Logarithmic sweep frequencies must have the same nonzero sign");
                double slope = (Math.log(Math.abs(endHz)) - Math.log(Math.abs(startHz))) / endTime;
                yield t.mul(slope).expm1().mul(startHz / slope);
            }
            case HYPERBOLIC -> {
                if (startHz == 0 || endHz == 0)
                    throw new IllegalArgumentException("Hyperbolic sweep frequencies must be nonzero");
                double slope = -delta / (endHz * endTime);
                yield t.mul(slope).add(1).abs().log().mul(startHz / slope);
            }
        };
        return phase(cycles.add(phaseDegrees / 360)).cosine().cast(realType(time));
    }

    /** Chirp with instantaneous frequency given by a polynomial in descending powers of time. */
    public static Tensor sweepPolynomial(Tensor time, double[] frequencyCoefficients, double phaseDegrees) {
        if (!Double.isFinite(phaseDegrees) || frequencyCoefficients.length == 0)
            throw new IllegalArgumentException("Expected a finite phase and a frequency polynomial");
        var t = time.cast(DataType.FLOAT64);
        var cycles = real(0);
        for (int i = 0; i < frequencyCoefficients.length; i++) {
            if (!Double.isFinite(frequencyCoefficients[i])) throw new IllegalArgumentException("Frequency coefficients must be finite");
            cycles = cycles.mul(t).add(frequencyCoefficients[i] / (frequencyCoefficients.length - i));
        }
        return phase(cycles.mul(t).add(phaseDegrees / 360)).cosine().cast(realType(time));
    }

    public record GaussianPulse(Tensor inPhase, Tensor quadrature, Tensor envelope) {}

    /** Gaussian-modulated pulse with bandwidth specified at referenceDb relative to its peak. */
    public static GaussianPulse gaussianPulse(Tensor time, double centerHz, double fractionalBandwidth, double referenceDb) {
        if (!Double.isFinite(centerHz) || centerHz < 0 || !Double.isFinite(fractionalBandwidth)
                || fractionalBandwidth <= 0 || !Double.isFinite(referenceDb) || referenceDb >= 0)
            throw new IllegalArgumentException("Invalid Gaussian pulse parameters");
        var type = realType(time);
        var t = time.cast(DataType.FLOAT64);
        double width = Math.PI * centerHz * fractionalBandwidth;
        var envelope = t.mul(t).mul(width * width / (referenceDb * Math.log(10) / 5)).exp();
        var carrier = phase(t.mul(centerHz));
        return new GaussianPulse(envelope.mul(carrier.cosine()).cast(type), envelope.mul(carrier.sine()).cast(type),
                envelope.cast(type));
    }

    /** Periodic square wave for a phase in radians. */
    public static Tensor square(Tensor radians, double dutyCycle) {
        fraction(dutyCycle);
        return Tensor.where(cycles(radians).lessThan(real(dutyCycle)), real(1), real(-1)).cast(realType(radians));
    }

    /** Periodic sawtooth, with its peak at width times the period (0.5 gives a triangle). */
    public static Tensor sawtooth(Tensor radians, double width) {
        fraction(width);
        var x = cycles(radians);
        var rising = x.mul(2 / (width == 0 ? 1 : width)).sub(1);
        var falling = x.mul(-2 / (width == 1 ? 1 : 1 - width)).add((1 + width) / (width == 1 ? 1 : 1 - width));
        return Tensor.where(x.lessThan(real(width)), rising, falling).cast(realType(radians));
    }

    /** A unit impulse in an arbitrary static shape. */
    public static Tensor unitImpulse(Shape shape, DataType type, long... coordinates) {
        if (!shape.isFullyStatic() || coordinates.length != shape.rank())
            throw new IllegalArgumentException("Expected one impulse coordinate per static axis");
        var mask = Tensor.full(Shape.scalar(), ScalarValue.bool(true));
        for (int axis = 0; axis < coordinates.length; axis++) {
            long size = shape.dimension(axis).staticSize().orElseThrow();
            if (coordinates[axis] < 0 || coordinates[axis] >= size) throw new IllegalArgumentException("Impulse coordinate outside the shape");
            mask = mask.logicalAnd(Tensor.iota(shape, axis, DataType.INT64).equalTo(integer(coordinates[axis])));
        }
        return Tensor.where(mask, Tensor.scalar(ScalarValue.one(type)), Tensor.scalar(ScalarValue.zero(type)));
    }

    // Primitive feedback tap indices for registers of length 2–32.
    private static final int[][] TAPS = {{1}, {2}, {3}, {3}, {5}, {6}, {7, 6, 1}, {5}, {7}, {9}, {11, 10, 4},
            {12, 11, 8}, {13, 12, 2}, {14}, {15, 13, 4}, {14}, {11}, {18, 17, 14}, {17}, {19}, {21},
            {18}, {23, 22, 17}, {22}, {25, 24, 20}, {26, 25, 22}, {25}, {27}, {29, 28, 7}, {28}, {31, 30, 10}};

    public record MaximumLengthSequence(Tensor samples, Tensor finalRegister) {}

    /** Maximum-length binary sequence from an all-ones register. */
    public static MaximumLengthSequence maxLengthSequence(int bits, long length) {
        if (bits < 2 || bits > 32) throw new IllegalArgumentException("Expected 2–32 register bits");
        return maxLengthSequence(Tensor.full(Shape.of(bits), ScalarValue.int64(1)), length, TAPS[bits - 2]);
    }

    /** Generates samples from a supplied INT64 register of zero/one values and feedback taps. */
    public static MaximumLengthSequence maxLengthSequence(Tensor register, long length, int... taps) {
        var shape = register.descriptor().shape();
        long bits = shape.isRanked() && shape.rank() == 1 ? shape.dimension(0).staticSize().orElse(0) : 0;
        if (bits < 2 || register.descriptor().hasLogicalFormat() || register.descriptor().dataType() != DataType.INT64
                || length < 0 || taps.length == 0) throw new IllegalArgumentException("Invalid LFSR configuration");
        var state = Tensor.input(DataType.INT64, shape);
        var dummy = Tensor.input(DataType.INT64, Shape.scalar());
        var output = state.select(0, 0);
        var feedback = output;
        for (int tap : taps) {
            if (tap <= 0 || tap >= bits) throw new IllegalArgumentException("LFSR tap is outside the register");
            feedback = Tensor.where(feedback.notEqualTo(state.select(0, tap)), integer(1), integer(0));
        }
        var next = Tensor.concat(0, state.sliceAxis(0, 1, bits), feedback.expandDims(0));
        var body = new ScanBody(List.of(state), List.of(dummy), List.of(), List.of(next), List.of(output));
        var input = Tensor.full(Shape.of(length), ScalarValue.int64(0));
        var scan = ScanOps.apply(List.of(register), List.of(input), List.of(), body, false);
        return new MaximumLengthSequence(scan.outputs().getFirst(), scan.finalCarry().getFirst());
    }

    private static Tensor cycles(Tensor value) {
        var turns = value.cast(DataType.FLOAT64).div(2 * Math.PI);
        return turns.sub(turns.floor());
    }

    private static SignalPhase.Pair phase(Tensor turns) { return SignalPhase.ofTurns(turns.sub(turns.floor())); }
    private static Tensor real(double value) { return Tensor.scalar(ScalarValue.float64(value)); }
    private static DataType realType(Tensor input) {
        var type = input.descriptor().dataType();
        if (input.descriptor().hasLogicalFormat() || !type.isFloating() || type.bitWidth() < 16)
            throw new IllegalArgumentException("Expected floating time or phase coordinates");
        return type;
    }
    private static void fraction(double value) {
        if (!Double.isFinite(value) || value < 0 || value > 1) throw new IllegalArgumentException("Expected a fraction in [0, 1]");
    }
}
