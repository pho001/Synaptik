package io.github.pho001.synaptik.signal;

import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.internal.SignalPhase;
import io.github.pho001.synaptik.tensor.shape.Shape;

import static io.github.pho001.synaptik.signal.SignalShapes.integer;

/** Real, single-input single-output rational transfer functions. */
public final class TransferFunction {
    private TransferFunction() {}

    /**
     * Ratio of polynomials in descending powers of {@code s}.
     * Coefficients are nonempty static FLOAT32 or FLOAT64 vectors of the same dtype.
     * Coefficients must be finite and the leading denominator coefficient must be nonzero.
     */
    public record Continuous(Tensor numerator, Tensor denominator) {
        public Continuous { validateCoefficients(numerator, denominator); }

        /** Returns a controller canonical realization of a proper transfer function. */
        public Lti.Continuous toStateSpace() {
            var m = realize(numerator, denominator);
            return new Lti.Continuous(m.a(), m.b(), m.c(), m.d());
        }

        /** Evaluates {@code H(j 2π f)} at the supplied rank-one frequency axis in hertz. */
        public FrequencyResponse frequencyResponse(Tensor frequencyHz) {
            var angular = frequency64(frequencyHz).mul(2 * Math.PI);
            return evaluate(numerator, denominator, frequencyHz, new Complex(angular.mul(0), angular));
        }
    }

    /**
     * Ratio of polynomials in descending powers of {@code z}, with the same coefficient rules as
     * {@link Continuous}. The sample period is finite and positive, in seconds.
     */
    public record Discrete(Tensor numerator, Tensor denominator, double samplePeriod) {
        public Discrete {
            validateCoefficients(numerator, denominator);
            Lti.requirePeriod(samplePeriod);
        }

        /** Returns a controller canonical realization with the same sampling period. */
        public Lti.Discrete toStateSpace() {
            var m = realize(numerator, denominator);
            return new Lti.Discrete(m.a(), m.b(), m.c(), m.d(), samplePeriod);
        }

        /** Evaluates {@code H(exp(j 2π f dt))} at the supplied rank-one frequency axis in hertz. */
        public FrequencyResponse frequencyResponse(Tensor frequencyHz) {
            var turns = frequency64(frequencyHz).mul(samplePeriod);
            var phase = SignalPhase.ofTurns(turns.sub(turns.floor()));
            return evaluate(numerator, denominator, frequencyHz, new Complex(phase.cosine(), phase.sine()));
        }

        /** Group delay in samples. Undefined delay at an exact pole or zero is returned as zero. */
        public Tensor groupDelay(Tensor frequencyHz) {
            var turns = frequency64(frequencyHz).mul(samplePeriod);
            var phase = SignalPhase.ofTurns(turns.sub(turns.floor()));
            var point = new Complex(phase.cosine(), phase.sine());
            var delay = polynomialDelay(numerator, frequencyHz, point).sub(polynomialDelay(denominator, frequencyHz, point))
                    .add(size(denominator, 0) - size(numerator, 0));
            return Tensor.where(delay.isFinite(), delay, f64(0));
        }
    }

    private static Tensor polynomialDelay(Tensor coefficients, Tensor frequency, Complex point) {
        var index = Tensor.iota(coefficients.descriptor().shape(), 0, DataType.INT64).cast(DataType.FLOAT64);
        return evaluate(coefficients.cast(DataType.FLOAT64).mul(index), coefficients, frequency, point).real();
    }

    /** Complex response with one FLOAT64 value per input frequency in each component. */
    public record FrequencyResponse(Tensor frequencyHz, Tensor real, Tensor imaginary) {
        /** Returns the absolute gain. */
        public Tensor magnitude() {
            var scale = real.abs().maximum(imaginary.abs());
            var ratio = real.abs().minimum(imaginary.abs()).div(scale);
            return Tensor.where(scale.equalTo(f64(0)).logicalOr(scale.isInf()), scale, scale.mul(ratio.mul(ratio).add(1).sqrt()));
        }

        /** Returns the gain in decibels relative to unity. Zero gain is negative infinity. */
        public Tensor magnitudeDb() { return magnitude().log().mul(20 / Math.log(10)); }

        /** Returns the principal phase in degrees. A zero response has phase zero by convention. */
        public Tensor phaseDegrees() {
            var zero = f64(0);
            var angle = imaginary.div(real).atan();
            var correction = Tensor.where(imaginary.lessThan(zero), f64(-Math.PI), f64(Math.PI));
            var phase = Tensor.where(real.lessThan(zero), angle.add(correction), angle);
            return Tensor.where(real.equalTo(zero), imaginary.sign().mul(Math.PI / 2), phase).mul(180 / Math.PI);
        }

        /** Unwraps the phase in sample order on a static frequency grid with steps below 180 degrees. */
        public Tensor unwrappedPhaseDegrees() {
            var phase = phaseDegrees();
            long count = phase.descriptor().shape().dimension(0).staticSize().orElseThrow(
                    () -> new IllegalArgumentException("Unwrapped phase requires a static frequency count"));
            if (count < 2) return phase;
            var delta = phase.sliceAxis(0, 1, count).sub(phase.sliceAxis(0, 0, count - 1));
            var turns = Tensor.where(delta.abs().greaterThan(f64(180)), delta.sign().mul(360), f64(0));
            return phase.sub(turns.pad(new long[]{1}, new long[]{0}, 0).cumSum(0));
        }
    }

    private record Complex(Tensor real, Tensor imaginary) {}
    private record Matrices(Tensor a, Tensor b, Tensor c, Tensor d) {}
    record Coefficients(Tensor numerator, Tensor denominator) {}

    static Coefficients fromStateSpace(Tensor a, Tensor b, Tensor c, Tensor d, int input, int output) {
        if (input < 0 || input >= size(b, 1) || output < 0 || output >= size(c, 0))
            throw new IllegalArgumentException("LTI input or output channel is out of range");
        long states = size(a, 0);
        var type = a.descriptor().dataType();
        var feedthrough = d.select(0, output).select(0, input).cast(DataType.FLOAT64);
        if (states == 0) return new Coefficients(feedthrough.cast(type).expandDims(0), one(type).expandDims(0));
        var matrix = a.cast(DataType.FLOAT64);
        var column = b.select(1, input).cast(DataType.FLOAT64);
        var row = c.select(0, output).cast(DataType.FLOAT64);
        var index = Tensor.iota(Shape.of(states), 0, DataType.INT64);
        var eye = Tensor.where(index.expandDims(1).equalTo(index.expandDims(0)), f64(1), f64(0));
        var adjugate = eye;
        var numerator = new Tensor[Math.toIntExact(states + 1)];
        var denominator = new Tensor[numerator.length];
        numerator[0] = feedthrough;
        denominator[0] = f64(1);
        // Faddeev–LeVerrier gives both the characteristic polynomial and the resolvent's adjugate.
        for (int k = 1; k < numerator.length; k++) {
            var product = k == 1 ? matrix : matrix.matmul(adjugate);
            var coefficient = Tensor.einsum("ii->", product).div(-k);
            denominator[k] = coefficient;
            numerator[k] = row.mul(adjugate.matmul(column)).sum().add(feedthrough.mul(coefficient));
            adjugate = product.add(eye.mul(coefficient));
        }
        return new Coefficients(Tensor.stack(0, numerator).cast(type), Tensor.stack(0, denominator).cast(type));
    }

    private static Matrices realize(Tensor numerator, Tensor denominator) {
        var type = numerator.descriptor().dataType();
        var order = size(denominator, 0) - 1;
        var padding = order + 1 - size(numerator, 0);
        if (padding < 0) throw new IllegalArgumentException("State space requires numerator degree at most denominator degree");
        var leading = denominator.select(0, 0);
        var aligned = numerator.pad(new long[]{padding}, new long[]{0}, ScalarValue.zero(type)).div(leading);
        var direct = aligned.select(0, 0);
        if (order == 0) return new Matrices(zeros(type, 0, 0), zeros(type, 0, 1), zeros(type, 1, 0), direct.reshape(1, 1));
        var tail = denominator.sliceAxis(0, 1, order + 1).div(leading);
        var indices = Tensor.iota(Shape.of(order), 0, DataType.INT64);
        var first = indices.equalTo(integer(0));
        var zero = Tensor.scalar(ScalarValue.zero(type));
        var subdiagonal = Tensor.where(indices.expandDims(1).equalTo(indices.expandDims(0).add(integer(1))), one(type), zero);
        var a = Tensor.where(first.expandDims(1), tail.neg().expandDims(0), subdiagonal);
        var c = aligned.sliceAxis(0, 1, order + 1).sub(tail.mul(direct)).expandDims(0);
        return new Matrices(a, Tensor.where(first, one(type), zero).expandDims(1), c, direct.reshape(1, 1));
    }

    private static FrequencyResponse evaluate(Tensor numerator, Tensor denominator, Tensor frequencyHz, Complex point) {
        var b = polynomial(numerator.cast(DataType.FLOAT64), point);
        var a = polynomial(denominator.cast(DataType.FLOAT64), point);
        var scale = a.real().abs().maximum(a.imaginary().abs());
        var ar = a.real().div(scale);
        var ai = a.imaginary().div(scale);
        var br = b.real().div(scale);
        var bi = b.imaginary().div(scale);
        var power = ar.mul(ar).add(ai.mul(ai));
        return new FrequencyResponse(frequencyHz, br.mul(ar).add(bi.mul(ai)).div(power),
                bi.mul(ar).sub(br.mul(ai)).div(power));
    }

    private static Complex polynomial(Tensor coefficients, Complex point) {
        var imaginary = Tensor.where(point.imaginary().isFinite(), f64(0), f64(Double.NaN));
        var real = imaginary.add(coefficients.select(0, 0));
        long count = size(coefficients, 0);
        for (long i = 1; i < count; i++) {
            var next = real.mul(point.real()).sub(imaginary.mul(point.imaginary())).add(coefficients.select(0, i));
            imaginary = real.mul(point.imaginary()).add(imaginary.mul(point.real()));
            real = next;
        }
        return new Complex(real, imaginary);
    }

    private static Tensor frequency64(Tensor frequencyHz) {
        var type = frequencyHz.descriptor().dataType();
        var shape = frequencyHz.descriptor().shape();
        if (frequencyHz.descriptor().hasLogicalFormat() || (type != DataType.FLOAT32 && type != DataType.FLOAT64)
                || !shape.isRanked() || shape.rank() != 1)
            throw new IllegalArgumentException("Frequency axis must be a FLOAT32 or FLOAT64 vector in hertz");
        return frequencyHz.cast(DataType.FLOAT64);
    }

    private static void validateCoefficients(Tensor numerator, Tensor denominator) {
        var type = numerator.descriptor().dataType();
        for (var coefficients : new Tensor[]{numerator, denominator}) {
            var shape = coefficients.descriptor().shape();
            if (coefficients.descriptor().hasLogicalFormat() || (type != DataType.FLOAT32 && type != DataType.FLOAT64)
                    || coefficients.descriptor().dataType() != type || !shape.isFullyStatic() || shape.rank() != 1 || size(coefficients, 0) == 0)
                throw new IllegalArgumentException("LTI coefficients must be nonempty static vectors of the same FLOAT32 or FLOAT64 dtype");
        }
    }

    private static long size(Tensor tensor, int axis) { return tensor.descriptor().shape().dimension(axis).staticSize().orElseThrow(); }
    private static Tensor zeros(DataType type, long... shape) { return Tensor.full(Shape.of(shape), ScalarValue.zero(type)); }
    private static Tensor one(DataType type) { return f64(1).cast(type); }
    private static Tensor f64(double value) { return Tensor.scalar(ScalarValue.float64(value)); }
}
