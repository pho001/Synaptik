package io.github.pho001.synaptik.signal;

import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.internal.SignalPhase;

/** Frequency measures for unevenly sampled observations and event times. */
public final class IrregularSpectrum {
    private IrregularSpectrum() {}

    public enum LombNormalization { POWER, NORMALIZED, AMPLITUDE }

    /** Weighted Lomb–Scargle periodogram. AMPLITUDE returns packed cosine and sine coefficients. */
    public static Tensor lombScargle(Tensor time, Tensor values, Tensor angularFrequency, Tensor weights,
                                    boolean floatingMean, LombNormalization normalization) {
        long count = vector(time);
        if (vector(values) != count || weights != null && vector(weights) != count)
            throw new IllegalArgumentException("Time, values and weights must have equal lengths");
        vector(angularFrequency);
        var t = time.cast(DataType.FLOAT64);
        var y = values.cast(DataType.FLOAT64);
        var w = weights == null ? t.mul(0).add(1.0 / count) : weights.cast(DataType.FLOAT64).div(weights.cast(DataType.FLOAT64).sum());
        var phase = phases(angularFrequency.cast(DataType.FLOAT64).div(2 * Math.PI).expandDims(1).mul(t));
        var c = phase.cosine();
        var s = phase.sine();
        if (floatingMean) {
            c = c.sub(c.mul(w).sum(1, true));
            s = s.sub(s.mul(w).sum(1, true));
            y = y.sub(y.mul(w).sum());
        }
        var cross = c.mul(s).mul(w).sum(-1);
        var cc = c.mul(c).mul(w).sum(-1);
        var ss = s.mul(s).mul(w).sum(-1);
        var yc = y.mul(c).mul(w).sum(-1);
        var ys = y.mul(s).mul(w).sum(-1);
        var angle = new TransferFunction.FrequencyResponse(angularFrequency, cc.sub(ss), cross.mul(2))
                .phaseDegrees().div(720);
        var rotation = phases(angle);
        var u = rotation.cosine();
        var v = rotation.sine();
        var major = c.mul(u.expandDims(-1)).add(s.mul(v.expandDims(-1)));
        var minor = s.mul(u.expandDims(-1)).sub(c.mul(v.expandDims(-1)));
        var cu = yc.mul(u).add(ys.mul(v));
        var cv = ys.mul(u).sub(yc.mul(v));
        var ampU = projection(cu, major, w);
        var ampV = projection(cv, minor, w);
        var power = cu.mul(ampU).add(cv.mul(ampV));
        return switch (normalization) {
            case POWER -> power.mul(count * .5);
            case NORMALIZED -> power.div(y.mul(y).mul(w).sum());
            case AMPLITUDE -> Tensor.stack(-1, ampU.mul(u).sub(ampV.mul(v)), ampU.mul(v).add(ampV.mul(u)));
        };
    }

    public record VectorStrength(Tensor strength, Tensor phaseRadians) {}

    /** Circular concentration and mean phase of events for each supplied period. */
    public static VectorStrength vectorStrength(Tensor events, Tensor periods) {
        long count = vector(events);
        vector(periods);
        var p = periods.cast(DataType.FLOAT64);
        var phase = phases(events.cast(DataType.FLOAT64).div(p.expandDims(1)));
        var re = phase.cosine().sum(-1).div(count);
        var im = phase.sine().sum(-1).div(count);
        var response = new TransferFunction.FrequencyResponse(periods, re, im);
        var valid = p.isFinite().logicalAnd(p.greaterThan(real(0)));
        return new VectorStrength(Tensor.where(valid, response.magnitude(), real(Double.NaN)),
                Tensor.where(valid, response.phaseDegrees().mul(Math.PI / 180), real(Double.NaN)));
    }

    private static Tensor projection(Tensor correlation, Tensor basis, Tensor weights) {
        var energy = basis.mul(basis).mul(weights).sum(-1);
        return Tensor.where(energy.greaterThan(real(16 * Math.ulp(1.0))), correlation.div(energy), real(0));
    }
    private static SignalPhase.Pair phases(Tensor turns) { return SignalPhase.ofTurns(turns.sub(turns.floor())); }
    private static long vector(Tensor input) {
        var dims = Convolution.dimensions(input);
        if (dims.length != 1) throw new IllegalArgumentException("Expected a real nonempty vector");
        return dims[0];
    }
    private static Tensor real(double value) { return Tensor.scalar(ScalarValue.float64(value)); }
}
