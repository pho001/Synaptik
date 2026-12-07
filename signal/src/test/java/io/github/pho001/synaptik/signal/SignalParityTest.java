package io.github.pho001.synaptik.signal;

import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Shape;
import org.junit.jupiter.api.Test;

import java.util.List;
import java.util.Map;

import static io.github.pho001.synaptik.signal.Convolution.Mode.FULL;
import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;

/** Numerical reference values from SciPy 1.18.1. */
class SignalParityTest {
    @Test void ndConvolutionAndCorrelationAcceptBothMethodsAndPackedComponents() {
        var a = Tensor.iota(Shape.of(12), 0, DataType.INT64).cast(DataType.FLOAT64).sub(2).reshape(2, 2, 3);
        var b = values(1, 2, -1, 3).reshape(1, 2, 2);
        var c = values(3, 1, -1, 3, 0, 0).reshape(3, 2);
        var d = values(1, -3, 3, 1).reshape(2, 2);
        var integer = b.cast(DataType.INT64);
        var direct = Convolution.correlate(a, b, FULL, Convolution.Method.DIRECT);
        var fft = Convolution.correlate(a, b, FULL, Convolution.Method.FFT);
        var auto = Convolution.correlate(a, b, FULL);
        var cd = Convolution.correlateComplex(c, d, FULL, Convolution.Method.DIRECT);
        var cf = Convolution.correlateComplex(c, d, FULL, Convolution.Method.FFT);
        var oa = Convolution.overlapAddNd(a.cast(DataType.FLOAT32), integer, FULL);
        var conv = Convolution.fftConvolve(a, b, FULL);
        var exact = Convolution.convolve(Tensor.iota(Shape.of(2), 0, DataType.INT64)
                .add(io.github.pho001.synaptik.tensor.dtype.ScalarValue.int64(9007199254740993L)),
                values(1, -1).cast(DataType.INT64), FULL);
        var output = evaluate(direct, fft, auto, cd, cf, oa, conv, exact);
        var real = new double[]{-6,-1,1,0,-1,1,6,-3,2,5,8,3,12,11,13,-6,29,31,36,-3,14,23,26,9};
        assertClose(output.get(0), real);
        assertClose(output.get(1), real);
        assertClose(output.get(2), real);
        assertClose(output.get(3), 10,0,0,20,-10,0,0,0);
        assertClose(output.get(4), 10,0,0,20,-10,0,0,0);
        assertClose(output.get(5), output.get(6).toDoubleArray());
        assertArrayEquals(new long[]{9007199254740993L, 1, -9007199254740994L}, output.get(7).toLongArray());
    }

    @Test void spectralEstimatesAcceptTimeAxesCustomDetrendAndUnequalInputs() {
        var s = samples();
        var v = values(1, 3, 0, -2, 2);
        var segments = new Spectral.Segments(4, 2, WindowFunction.RECTANGULAR);
        var csd = Spectral.crossSpectralDensity(Tensor.stack(1, s, s.mul(2)), Tensor.stack(1, v, v.mul(3)), 8, 0,
                segments, Spectral.Sides.ONE_SIDED, Spectral.Average.MEAN, Spectral.Scaling.DENSITY, false,
                (frames, axis) -> frames.sub(frames.select(axis, 0).expandDims(axis)));
        var complex = Tensor.stack(-1, s.sliceAxis(0, 0, 4), v.sliceAxis(0, 0, 4));
        var periodogram = Spectral.periodogramComplex(complex, 8, 0, WindowFunction.RECTANGULAR, 3,
                Spectral.Detrend.CONSTANT, Spectral.Scaling.SPECTRUM);
        var phase = Spectral.spectrogram(s, 8, 0, new Spectral.Segments(4, 2, 4, WindowFunction.RECTANGULAR, false),
                Spectral.Sides.ONE_SIDED, Spectral.Scaling.DENSITY, false, Spectral.SpectrogramMode.PHASE, null);
        var result = evaluate(csd.values(), periodogram.values(), phase.values());
        assertClose(result.get(0), .2916666666666666,0,1.75,0,-.3541666666666666,-.4375,-2.125,-2.625,-.3958333333333333,0,-2.375,0);
        assertClose(result.get(1), 0,4.146723119520975,.2977213249234696);
        assertClose(result.get(2), 0,1.1071487177940904,Math.PI,0,-2.677945044588987,-Math.PI,0,-.6435011087932844,-Math.PI);
    }

    @Test void centeredStftMatchesScaledFramesAndReconstructsSignal() {
        var plan = new ShortTimeFFT(values(1, 2, 3, 1), 2, 5, 8, ShortTimeFFT.Mode.ONE_SIDED_DOUBLED,
                ShortTimeFFT.Scaling.PSD, 0L);
        var frames = plan.transform(samples(), 0);
        var complex = Tensor.stack(-1, samples(), samples().flip(0));
        var centered = new ShortTimeFFT(values(1, 2, 3, 1), 2, 6, 8, ShortTimeFFT.Mode.CENTERED,
                ShortTimeFFT.Scaling.MAGNITUDE, -1L);
        var full = centered.transform(complex, 0, true, centered.firstFrame(), centered.endFrame(8), 0,
                SignalBoundary.REFLECT, null);
        var out = evaluate(frames.timeSeconds(), frames.values(), plan.inverse(frames, 0, 8), plan.invertible(),
                centered.inverse(full, 0, 8));
        assertClose(out.get(0), 0,.25,.5,.75,1);
        assertClose(out.get(1), .7302967433402214,0,1.122001081431917,.1227808682971057,1.2663386487293236,.0758827497758358,
                .5477225575051661,0,-.1936491673103709,-.6318178287522329,-.1936491673103709,-.8995218533221676,
                1.8257418583505536,0,1.3331115832657967,.7366852097826344,-.6876143588978937,.4552964986550146,
                .4564354645876384,0,-.6244386571029074,1.0112315776314118,-1.6348016281847526,.285617511836639,
                0,0,.2886751345948129,.0937962370425399,-.2886751345948129,.3973272361458831);
        assertClose(out.get(2), 3,-1,0,5,2,4,-2,1);
        assertArrayEquals(new byte[]{1}, out.get(3).toByteArray());
        assertClose(out.get(4), 3,1,-1,-2,0,4,5,2,2,5,4,0,-2,-1,1,3);
    }

    @Test void forwardBackwardFilteringHandlesBatchAxesAndShortImpulseResponses() {
        var s = samples();
        var x = Tensor.stack(1, s, s.mul(2));
        var a = values(1, -.38, .2);
        var b = values(.3, .15);
        var y = Iir.directFilter(x, b, a, 0);
        var padded = Iir.directFilterZeroPhase(x, b, a, 0, SignalBoundary.ANTISYMMETRIC_REFLECT, 2);
        var full = Iir.directFilterGustafsson(x, b, a, 0, 0);
        var truncated = Iir.directFilterGustafsson(x, b, a, 0, 3);
        var shortSignal = Iir.directFilterGustafsson(s.sliceAxis(0, 0, 2), b, a, 0, 0);
        var out = evaluate(y.select(1, 0), padded.select(1, 0), full.select(1, 0), truncated.select(1, 0), shortSignal,
                SavitzkyGolay.filter(s, 4, 2, 0, 1),
                SavitzkyGolay.filter(x, 0, 4, 2, 0, 1, SignalBoundary.REFLECT, 0).select(1, 0));
        assertClose(out.get(0), .9,.492,-.14304,1.3472448,1.890561024,1.94896422912,.3624942022656,-.2520450489630719);
        assertClose(out.get(1), .8031170193032987,-.0699688100383949,.1672507497764097,.9438082601330066,
                1.098777986736517,.6297818127802027,.0635713790120541,.2267803984893746);
        assertClose(out.get(2), .3811310174398048,.0378283952885407,.2879543495370735,.9686796761699205,
                1.1084417275269374,.671933618139135,.0384520510730488,-.0829527475819095);
        assertClose(out.get(3), .3814188752855277,.0406683365750151,.2940945109497278,.9739001497807274,
                1.1057568750860864,.6688932407378286,.0348629059354777,-.0829096870325358);
        assertClose(out.get(4), .2907176845492023,.0587356857363012);
        assertClose(out.get(5), 2.95,-.85,2.75,3.6875,3.1875,.9375,.55,.15);
        assertClose(out.get(6), 1.1875,-1.0625,2.75,3.6875,3.1875,.9375,-.6875,-.6875);
    }

    @Test void resamplingAndEnvelopeSupportComplexSignalsAndExtendedBoundaries() {
        var s = samples();
        var x = Tensor.stack(1, s.sliceAxis(0, 0, 3), s.mul(2).sliceAxis(0, 0, 3));
        var packed = Tensor.stack(-1, s.sliceAxis(0, 0, 4), values(1, 3, 0, -2));
        var frequency = Fourier.transform(packed, 0, Fourier.Mode.FORWARD);
        var resized = Resampling.fourierComplex(frequency, 0, 7, Resampling.Domain.FREQUENCY, values(1, .5, .75, .9));
        var antireflect = Resampling.upFirDown(x, values(1, 2, 3), 0, 2, 1, SignalBoundary.ANTISYMMETRIC_REFLECT, 0);
        var polyphase = Resampling.polyphase(s, 0, 2, 3, values(.05,.25,.4,.25,.05), SignalBoundary.REFLECT, 0);
        var env = Signal.envelope(s, 0, 1L, 3L, 6, false, Signal.EnvelopeResidual.ALL, false);
        var complexEnv = Signal.envelope(Tensor.stack(-1, s, s.flip(0)), 0, -2L, 3L, 4,
                true, Signal.EnvelopeResidual.LOW_PASS, true);
        var out = evaluate(resized, antireflect, polyphase, env.magnitude(), env.residual(),
                Resampling.decimate(s, 0, 2, Resampling.DecimationFilter.FIR, true),
                complexEnv.magnitude(), complexEnv.residual(),
                Resampling.fourierComplex(packed, 0, 1, Resampling.Domain.TIME, null),
                Resampling.decimate(Tensor.stack(1, s.tile(4), s.tile(4).mul(2)), 0, 2, Resampling.DecimationFilter.IIR, true)
                        .select(1, 0).sliceAxis(0, 0, 6));
        assertClose(out.get(0), 2.1125,.25,.5709791012030527,1.4777831991139598,-.1533106753079166,1.9692757061527226,
                .2697953065700408,1.354373638696064,2.005330263040273,.0961107952551455,
                3.7464009734193775,-.8580152391745657,3.698305031075172,-.7895281000433266);
        assertClose(out.get(1), 24,48,6,12,8,16,-2,-4,-3,-6,0,0,1,2);
        assertClose(out.get(2), 2.2,-.5,4.2,3,-1.1,-.5);
        assertClose(out.get(3), .5911237746609341,1.923761059769154,2.9797915151874705,3.2720068818337773,
                2.7119365288761563,1.4752284154508917);
        assertClose(out.get(4), 3.340990257669732,-.3409902576697319,3.340990257669732,-.3409902576697319,
                3.340990257669732,-.3409902576697319);
        assertClose(out.get(5), .8668850235294266,.9190635494438103,3.8531111519435886,.0235609933259898);
        assertClose(out.get(6), 3.748791501015239,4.932296179957174,28.24232502250158,.9375);
        assertClose(out.get(7), 0,0,0,0,0,0,0,0);
        assertClose(out.get(8), 1.75,.5);
        assertClose(out.get(9), 2.9312665522538355,.6882756462762896,3.332929911800857,.9860582682138036,
                .0787742318340104,1.979372957260784);
    }

    @Test void advancedFirDesignAndPeakMeasurementsMatchSciPy() {
        var type3 = FirDesign.frequencySampling(7, new double[]{0,.25,.75,1}, new double[]{0,1,1,0}, 2,
                WindowFunction.HAMMING, FirDesign.Symmetry.ANTISYMMETRIC, 9);
        var type4 = FirDesign.frequencySampling(6, new double[]{0,.25,1}, new double[]{0,1,1}, 2,
                WindowFunction.HAMMING, FirDesign.Symmetry.ANTISYMMETRIC, 9);
        var radial = FirDesign.circularLowPass(3, 3, .4, 2, WindowFunction.HAMMING);
        var minimum = FirDesign.minimumPhase(Filters.firLowPass(7, .4, 2), true, 64, FirDesign.MinimumPhaseMethod.HILBERT);
        var peakShape = Shape.of(9);
        var x = Tensor.input(DataType.FLOAT64, peakShape);
        var indices = values(2,5,7).cast(DataType.INT64);
        var p = Peaks.findPeaks(x, new Peaks.Criteria(new Peaks.Options(1, 0, 0), new Peaks.Bounds(3, 6),
                null, new Peaks.Bounds(2, Double.POSITIVE_INFINITY), new Peaks.Bounds(2, 6), new Peaks.Bounds(1, 3), 5));
        var out = evaluate(type3, type4, radial, minimum);
        assertClose(out.get(0), .005727262301542021,0,.447048145751973,0,-.447048145751973,0,-.005727262301542021);
        assertClose(out.get(1), .0051969939974342,.068156753041589,.5677025623405684,-.5677025623405685,
                -.0681567530415889,-.0051969939974342);
        var expected = new double[9];
        java.util.Arrays.fill(expected, .0021003303066621);
        assertClose(out.get(2), expected);
        assertClose(out.get(3), .3215410869709243,.5278898864847635,.1846211923243458,-.0418778790218406);
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"));
             var function = Execution.on(runtime).function(p.indices(), Peaks.prominences(x, indices, 5).values(),
                     Peaks.widths(x, indices, 5, .5).values()).inputs(x).compilePolymorphic()) {
            var peaks = function.run(List.of(HostValue.doubles(peakShape, 0,5,5,5,2,6,0,2,0)));
            assertArrayEquals(new long[]{2}, peaks.get(0).toLongArray());
            assertClose(peaks.get(1), 3,4,2);
            assertClose(peaks.get(2), 2.8,.833333333333333,1);
        }
    }

    @Test void checksComputedPolesSmoothingLimitAndMixedRadixLength() {
        var placement = Lti.placePoles(new double[][]{{1,2},{3,4}}, new double[][]{{1,0},{0,1}},
                List.of(new Zpk.Root(-1, 2), new Zpk.Root(-1, -2)), Lti.PoleMethod.YT);
        assertEquals(-1, placement.computedPoles().getFirst().real(), 1e-12);
        assertEquals(-2, placement.computedPoles().getFirst().imaginary(), 1e-12);
        assertEquals(2, placement.computedPoles().getLast().imaginary(), 1e-12);
        assertEquals(336, Fourier.nextFastLen(333, false));
        assertEquals(360, Fourier.nextFastLen(333, true));
        assertEquals(330, Fourier.prevFastLen(333, false));
        assertEquals(324, Fourier.prevFastLen(333, true));
        assertEquals(0, Fourier.nextFastLen(0, false));
        var fit = Splines.whittakerHenderson(values(2, 4, 9, 8, 10), Double.POSITIVE_INFINITY, 2, 1, 1, 0, 1, 1);
        var alternating = values(1, -1, 1, -1, 1, -1, 1, -1);
        var auto = Splines.whittakerHendersonAuto(alternating, 1);
        var result = evaluate(fit, auto.signal(), auto.penalty());
        assertClose(result.getFirst(), 2,4,6,8,10);
        assertClose(result.get(1), 0,0,0,0,0,0,0,0);
        assertEquals(Double.POSITIVE_INFINITY, result.get(2).toDoubleArray()[0]);
    }

    private static Tensor samples() { return values(3, -1, 0, 5, 2, 4, -2, 1); }
    private static Tensor values(double... data) { return Zpk.tensor(data); }

    private static List<HostValue> evaluate(Tensor... outputs) {
        try (var xla = Runtimes.open(RuntimeConfiguration.cpu("xla"));
             var iree = Runtimes.open(RuntimeConfiguration.cpu("iree"))) {
            var reference = Execution.on(xla).compute(List.of(outputs), Map.of());
            var alternate = Execution.on(iree).compute(List.of(outputs), Map.of());
            for (int i = 0; i < reference.size(); i++) {
                var expected = reference.get(i);
                var actual = alternate.get(i);
                assertEquals(expected.descriptor(), actual.descriptor());
                if (expected.descriptor().dataType() == DataType.FLOAT64) assertClose(actual, expected.toDoubleArray());
                else assertArrayEquals(expected.toByteArray(), actual.toByteArray());
            }
            return reference;
        }
    }

    private static void assertClose(HostValue host, double... expected) {
        assertArrayEquals(expected, host.toDoubleArray(), 1e-9);
    }
}
