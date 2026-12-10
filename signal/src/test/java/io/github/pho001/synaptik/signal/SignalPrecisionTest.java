package io.github.pho001.synaptik.signal;

import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.util.Arrays;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;
import org.junit.jupiter.params.provider.EnumSource;

import static io.github.pho001.synaptik.tensor.dtype.DataType.FLOAT32;
import static io.github.pho001.synaptik.tensor.dtype.DataType.FLOAT64;
import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

class SignalPrecisionTest {
    private record Expected(Tensor output, double... samples) {}

    private static void verify(DataType type, Map<Tensor, HostValue> bindings, Expected... expected) {
        var outputs = Arrays.stream(expected).map(Expected::output).toList();
        for (String provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
                var actual = Execution.on(runtime).compute(outputs, bindings);
                for (int i = 0; i < expected.length; i++) {
                    var value = actual.get(i);
                    var samples = expected[i].samples();
                    String label = provider + " output " + i;
                    assertEquals(type, value.descriptor().dataType(), label);
                    if (type == FLOAT64) {
                        assertArrayEquals(samples, value.toDoubleArray(), 1e-12, label);
                    } else {
                        var rounded = HostValue.fromNestedArray(FLOAT32, samples);
                        assertArrayEquals(rounded.toFloatArray(), value.toFloatArray(), 1e-6f, label);
                    }
                }
            }
        }
    }

    @ParameterizedTest
    @EnumSource(value = DataType.class, names = {"FLOAT32", "FLOAT64"})
    void transformsKeepTheSampleOrSpectrumType(DataType type) {
        var input = Tensor.input(type, Shape.of(4));
        var impulse = HostValue.fromNestedArray(type, new double[]{0, 1, 0, 0});
        var envelope = Signal.envelope(input, 0, 1L, 2L, 0, false, Signal.EnvelopeResidual.LOW_PASS, false);
        var window = WindowFunction.RECTANGULAR.samples(4, false, type);
        var stft = Signal.stft(input.reshape(1, 4, 1), 4, window, null, true);
        verify(type, Map.of(input, impulse),
                new Expected(Signal.hilbert(input), 0, -.5, 1, 0, 0, .5, 0, 0),
                new Expected(envelope.magnitude(), .5, .5, .5, .5),
                new Expected(envelope.residual(), .25, .25, .25, .25),
                new Expected(stft, 1, 0, 0, -1, -1, 0),
                new Expected(Signal.istft(stft, 4, window, 4, true), 0, 1, 0, 0),
                new Expected(ChirpZ.plan(4, 4).apply(input.expandDims(-1)), 1, 0, 0, -1, -1, 0, 0, 1),
                new Expected(FirDesign.minimumPhase(input, false, 4), 1 + 1e-7, 0, 0, 0));
    }

    @ParameterizedTest
    @EnumSource(value = DataType.class, names = {"FLOAT16", "BFLOAT16"})
    void transformsAcceptingHalfPrecisionReturnHalfPrecision(DataType type) {
        var input = Tensor.input(type, Shape.of(4));
        var bindings = Map.of(input, HostValue.fromNestedArray(type, new double[]{1, 1, 1, 1}));
        var stft = Signal.stft(input.reshape(1, 4, 1), 4, null, null, true);
        var hankel = Hankel.fht(input, .2, 0);
        var cases = List.of(
                new Expected(Signal.hilbert(input), 1, 0, 1, 0, 1, 0, 1, 0),
                new Expected(stft, 4, 0, 0, 0, 0, 0),
                new Expected(Signal.istft(stft, 4, null, 4, true), 1, 1, 1, 1),
                new Expected(ChirpZ.plan(4, 4).apply(input.expandDims(-1)), 4, 0, 0, 0, 0, 0, 0, 0),
                new Expected(Resampling.fourier(input, 2), 1, 1),
                new Expected(hankel, 1, 1, 1, 1),
                new Expected(Hankel.ifht(hankel, .2, 0), 1, 1, 1, 1));
        for (String provider : List.of("iree", "xla")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
                var execution = Execution.on(runtime);
                for (var example : cases) {
                    var values = execution.compute(List.of(example.output(), example.output().cast(FLOAT32)), bindings);
                    assertEquals(type, values.getFirst().descriptor().dataType(), provider);
                    var expected = HostValue.fromNestedArray(FLOAT32, example.samples());
                    assertArrayEquals(expected.toFloatArray(), values.getLast().toFloatArray(), 1e-6f, provider);
                }
            }
        }
    }

    @ParameterizedTest
    @EnumSource(value = DataType.class, names = {"FLOAT32", "FLOAT64"})
    void localFiltersKeepTheSampleType(DataType type) {
        var input = Tensor.input(type, Shape.of(4));
        var impulse = HostValue.fromNestedArray(type, new double[]{0, 1, 0, 0});
        // The mean of these offset samples lies between adjacent FLOAT32 values.
        var offset = Tensor.scalar(ScalarValue.float64(8388608)).cast(type);
        var centered = SignalProcessing.detrend(input.add(offset), 0, SignalProcessing.Trend.CONSTANT);
        verify(type, Map.of(input, impulse),
                new Expected(centered, -.25, .75, -.25, -.25),
                new Expected(SignalProcessing.localWiener(input, 1, 3), 1.0 / 3, 1.0 / 3, 1.0 / 3, 0),
                new Expected(SignalProcessing.medianFilter(input, 3), 0, 0, 0, 0),
                new Expected(SignalProcessing.orderFilter(input, new long[]{3}, new boolean[]{true, true, true}, 2), 1, 1, 1, 0));
    }

    @ParameterizedTest
    @EnumSource(value = DataType.class, names = {"FLOAT32", "FLOAT64"})
    void recursiveFiltersAndResamplingKeepTheSignalType(DataType type) {
        var input = Tensor.input(type, Shape.of(4));
        var impulse = HostValue.fromNestedArray(type, new double[]{0, 1, 0, 0});
        var taps = Zpk.tensor(new double[]{1, .5}).cast(type);
        var denominator = Zpk.tensor(new double[]{1}).cast(type);
        var sections = Zpk.tensor(new double[]{1, .5, 0, 1, 0, 0}).reshape(1, 6).cast(type);
        var zero = SignalBoundary.CONSTANT;
        var other = type == FLOAT32 ? FLOAT64 : FLOAT32;
        var spectralWeights = Tensor.full(Shape.of(4), ScalarValue.float64(2)).cast(other);
        verify(type, Map.of(input, impulse),
                new Expected(Iir.directFilter(input, taps, denominator), 0, 1, .5, 0),
                new Expected(Iir.sosFilter(input, sections), 0, 1, .5, 0),
                new Expected(Iir.directFilterZeroPhase(input, taps, denominator, 0, zero, 0), .5, 1.25, .5, 0),
                new Expected(Iir.sosFilterZeroPhase(input, sections, 0), .5, 1.25, .5, 0),
                new Expected(Iir.directFilterGustafsson(input, taps, denominator, 0, 0), .5, 1.25, .5, 0),
                new Expected(Resampling.decimate(input, 0, 2, sections, false, 0), 0, .5),
                new Expected(Resampling.polyphase(input, 0, 1, 2, taps, zero, 0), 0, .5),
                new Expected(Resampling.polyphase(input, 0, 2, 1, taps, zero, 0), 0, 0, 2, 1, 0, 0, 0, 0),
                new Expected(Resampling.upFirDown(input, taps, 1, 2), 0, .5, 0),
                new Expected(Resampling.fourier(input, 0, 4, spectralWeights), 0, 2, 0, 0));
    }

    @Test void splineResultFollowsCoefficientsAndRetainsCoordinatePrecision() {
        var singles = Tensor.input(FLOAT32, Shape.of(4));
        var doubles = Tensor.input(FLOAT64, Shape.of(4));
        double origin = 0x1p26;
        var wideX = Tensor.input(FLOAT64, Shape.of(2));
        var narrowX = Tensor.input(FLOAT32, Shape.of(2));
        var cubic = Splines.Degree.CUBIC;
        // An early FLOAT32 cast would round both coordinates to the origin.
        verify(FLOAT32, Map.of(singles, HostValue.floats(Shape.of(4), 0, 2, 4, 6),
                        wideX, HostValue.doubles(Shape.of(2), origin + 1, origin + 1.5)),
                new Expected(Splines.evaluate(singles, wideX, cubic, 1, origin), 2, 3));
        double delta = 0x1p-30;
        verify(FLOAT64, Map.of(doubles, HostValue.doubles(Shape.of(4), delta, 2 + delta, 4 + delta, 6 + delta),
                        narrowX, HostValue.floats(Shape.of(2), 1, 1.5f)),
                new Expected(Splines.evaluate(doubles, narrowX, cubic, 1, 0), 2 + delta, 3 + delta));
    }

    @Test void resizingEvenSinglePrecisionSignalsSplitsTheNyquistBin() {
        var input = Tensor.input(FLOAT32, Shape.of(4));
        var alternating = HostValue.floats(Shape.of(4), 1, -1, 1, -1);
        var envelope = Signal.envelope(input, 0, 1L, 2L, 8, false, Signal.EnvelopeResidual.ALL, false);
        var resampled = Resampling.fourierComplex(input.expandDims(-1), 0, 8, Resampling.Domain.TIME, null);
        verify(FLOAT32, Map.of(input, alternating),
                new Expected(envelope.residual(), 1, 0, -1, 0, 1, 0, -1, 0),
                new Expected(resampled, 1, 0, 0, 0, -1, 0, 0, 0, 1, 0, 0, 0, -1, 0, 0, 0));
    }

    @Test void boundaryExtensionKeepsSinglePrecisionForReflectedAndMedianPadding() {
        var input = Tensor.input(FLOAT32, Shape.of(4));
        var taps = WindowFunction.RECTANGULAR.samples(3, false, FLOAT32);
        verify(FLOAT32, Map.of(input, HostValue.floats(Shape.of(4), 2, 3, 7, 8)),
                new Expected(Resampling.upFirDown(input, taps, 0, 1, 1, SignalBoundary.ANTISYMMETRIC_REFLECT, 0),
                        0, 6, 12, 18, 24, 30),
                new Expected(Resampling.upFirDown(input, taps, 0, 1, 1, SignalBoundary.MEDIAN, 0),
                        12, 10, 12, 18, 20, 18));
        var longerTaps = WindowFunction.RECTANGULAR.samples(6, false, FLOAT32);
        verify(FLOAT32, Map.of(input, HostValue.floats(Shape.of(4), 2, 3, 7, 8)),
                new Expected(Resampling.upFirDown(input.sliceAxis(0, 0, 2), longerTaps, 0, 1, 1,
                        SignalBoundary.ANTISYMMETRIC_REFLECT, 0), -3, 3, 9, 15, 21, 27, 33));
    }

    @Test void inverseStftNormalizesAdjacentFramesIndependentlyForEveryBatch() {
        var shape = Shape.of(2, 4, 1);
        var input = Tensor.input(FLOAT32, shape);
        var window = Zpk.tensor(new double[]{0, -2}).cast(FLOAT32);
        var stft = Signal.stft(input, 2, window, null, true);
        var result = Signal.istft(stft, 2, window, 2, true);
        assertEquals(shape, result.descriptor().shape());
        verify(FLOAT32, Map.of(input, HostValue.floats(shape, 1, 2, 3, 4, 5, 6, 7, 8)),
                new Expected(result, 0, 2, 0, 4, 0, 6, 0, 8));
    }

    @Test void medianCrossSpectrumRetainsSinglePrecisionAcrossSegments() {
        var input = Tensor.input(FLOAT32, Shape.of(8));
        var segments = new Spectral.Segments(2, 2, 2, WindowFunction.RECTANGULAR, false);
        var first = input.sliceAxis(0, 0, 4);
        var pair = Spectral.crossSpectralDensity(first, first, 1, segments, Spectral.Sides.ONE_SIDED, Spectral.Average.MEDIAN);
        var result = Spectral.crossSpectralDensity(input, input, 1, segments, Spectral.Sides.ONE_SIDED, Spectral.Average.MEDIAN);
        verify(FLOAT32, Map.of(input, HostValue.floats(Shape.of(8), 1, 0, 2, 0, 3, 0, 4, 0)),
                new Expected(pair.values(), 1.25, 0, 1.25, 0),
                new Expected(result.values(), 3.9, 0, 3.9, 0));
    }

    @Test void spectralDensityNormalizesFixedDoubleWindowForSinglePrecisionSamples() {
        var input = Tensor.input(FLOAT32, Shape.of(2));
        var weights = Tensor.full(Shape.of(2), ScalarValue.float64(1));
        var segments = new Spectral.Segments(2, 2, 2, WindowFunction.fixed(weights), false);
        var csd = Spectral.crossSpectralDensity(input, input, 1, segments);
        var spectrum = Spectral.crossSpectralDensity(input, input, 1, -1, segments, Spectral.Sides.ONE_SIDED,
                Spectral.Average.MEAN, Spectral.Scaling.SPECTRUM, false, null);
        verify(FLOAT32, Map.of(input, HostValue.floats(Shape.of(2), 1, 0)),
                new Expected(csd.values(), .5, 0, .5, 0),
                new Expected(spectrum.values(), .25, 0, .25, 0));
    }

    @Test void crossSpectrumPromotesEitherOperandAndPreservesTheirPhaseOrder() {
        var x = Tensor.input(FLOAT32, Shape.of(4));
        var y = Tensor.input(FLOAT64, Shape.of(4));
        var segments = new Spectral.Segments(4, 4, 4, WindowFunction.RECTANGULAR, false);
        var xy = Spectral.crossSpectralDensity(x, y, 1, segments);
        var yx = Spectral.crossSpectralDensity(y, x, 1, segments);
        double gain = 1 + 0x1p-28;
        verify(FLOAT64, Map.of(x, HostValue.floats(Shape.of(4), 1, 0, 0, 0),
                        y, HostValue.doubles(Shape.of(4), 0, gain, 0, 0)),
                new Expected(xy.values(), gain / 4, 0, 0, -gain / 2, -gain / 4, 0),
                new Expected(yx.values(), gain / 4, 0, 0, gain / 2, -gain / 4, 0),
                new Expected(xy.frequencyHz(), 0, .25, .5));
    }

    @Test void callerSuppliedFilterCoefficientsAndStftWindowsMustMatch() {
        var input = Tensor.input(FLOAT32, Shape.of(4));
        var window = WindowFunction.RECTANGULAR.samples(4, true);
        var sections = Tensor.input(FLOAT64, Shape.of(1, 6));
        assertThrows(IllegalArgumentException.class, () -> Filters.applyFir(input, window));
        assertThrows(IllegalArgumentException.class, () -> Iir.directFilter(input, window, window));
        assertThrows(IllegalArgumentException.class, () -> Iir.sosFilter(input, sections));
        assertThrows(IllegalArgumentException.class, () -> Resampling.polyphase(input, 0, 1, 2, window, SignalBoundary.CONSTANT, 0));
        assertThrows(IllegalArgumentException.class, () -> Signal.stft(input.reshape(1, 4, 1), 4, window, null, true));
        var spectrum = Tensor.input(FLOAT32, Shape.of(1, 1, 3, 2));
        assertThrows(IllegalArgumentException.class, () -> Signal.istft(spectrum, 4, window, 4, true));
    }

    @ParameterizedTest
    @CsvSource({"FLOAT32, FLOAT32", "FLOAT64, FLOAT32", "FLOAT32, FLOAT64", "FLOAT64, FLOAT64"})
    void transferResponsesAndGroupDelayReturnDouble(DataType coefficientType, DataType frequencyType) {
        var numerator = Tensor.input(coefficientType, Shape.of(1));
        var denominator = Zpk.tensor(new double[]{1, 0}, coefficientType);
        var frequency = Tensor.input(frequencyType, Shape.of(1));
        var analog = new TransferFunction.Continuous(numerator, denominator).frequencyResponse(frequency);
        var delay = new TransferFunction.Discrete(numerator, denominator, .25);
        var digital = delay.frequencyResponse(frequency);
        assertEquals(frequencyType, analog.frequencyHz().descriptor().dataType());
        assertEquals(frequencyType, digital.frequencyHz().descriptor().dataType());

        double gain = coefficientType == FLOAT64 ? 1 + 0x1p-28 : 1;
        double hz = frequencyType == FLOAT64 ? 1 + 0x1p-27 : 1;
        double omega = 2 * Math.PI * hz;
        // The analog integrator has response gain/(j*omega), the digital delay gain*exp(-j*omega*dt).
        verify(FLOAT64, Map.of(numerator, HostValue.fromNestedArray(coefficientType, new double[]{gain}),
                        frequency, HostValue.fromNestedArray(frequencyType, new double[]{hz})),
                new Expected(analog.real(), 0), new Expected(analog.imaginary(), -gain / omega),
                new Expected(digital.real(), gain * Math.cos(omega * .25)),
                new Expected(digital.imaginary(), -gain * Math.sin(omega * .25)),
                new Expected(delay.groupDelay(frequency), 1));
    }

    @ParameterizedTest
    @CsvSource({"FLOAT32, FLOAT32", "FLOAT64, FLOAT32", "FLOAT32, FLOAT64", "FLOAT64, FLOAT64"})
    void irregularSpectrumReturnsDoubleAcrossInputPrecisions(DataType timeType, DataType valueType) {
        var time = Tensor.input(timeType, Shape.of(2));
        var values = Tensor.input(valueType, Shape.of(2));
        var frequency = Zpk.tensor(new double[]{1}, timeType);
        var weights = Zpk.tensor(new double[]{1, 3}, valueType);
        var period = Zpk.tensor(new double[]{4}, valueType);
        var concentration = IrregularSpectrum.vectorStrength(time, period);
        double t = timeType == FLOAT64 ? 1 + 0x1p-26 : 1;
        double y = valueType == FLOAT64 ? 2 + 0x1p-28 : 2;
        double phase = Math.PI * t / 4;
        var bindings = Map.of(time, HostValue.fromNestedArray(timeType, new double[]{0, t}),
                values, HostValue.fromNestedArray(valueType, new double[]{y, -1}));
        // At times 0 and t the fitted sinusoid satisfies a = y and a*cos(t) + b*sin(t) = -1.
        verify(FLOAT64, bindings,
                new Expected(IrregularSpectrum.lombScargle(time, values, frequency, weights, false,
                        IrregularSpectrum.LombNormalization.AMPLITUDE), y, (-1 - y * Math.cos(t)) / Math.sin(t)),
                new Expected(IrregularSpectrum.lombScargle(time, values, frequency, weights, false,
                        IrregularSpectrum.LombNormalization.POWER), (y * y + 3) / 4),
                new Expected(IrregularSpectrum.lombScargle(time, values, frequency, weights, false,
                        IrregularSpectrum.LombNormalization.NORMALIZED), 1),
                new Expected(concentration.strength(), Math.cos(phase)), new Expected(concentration.phaseRadians(), phase));
    }

    @Test void spectrogramCoordinatesStayDoubleForSinglePrecisionSamples() {
        var input = Tensor.input(FLOAT32, Shape.of(4));
        var segments = new Spectral.Segments(4, 2, 4, WindowFunction.RECTANGULAR, false);
        var spectrogram = Spectral.spectrogram(input, 8, 0, segments, Spectral.Sides.ONE_SIDED, Spectral.Scaling.DENSITY, false);
        var plan = new ShortTimeFFT(WindowFunction.RECTANGULAR.samples(4, true, FLOAT32), 2, 4, 8);
        var frames = plan.transform(input, 0);
        verify(FLOAT64, Map.of(),
                new Expected(spectrogram.frequencyHz(), 0, 2, 4), new Expected(spectrogram.timeSeconds(), .25),
                new Expected(frames.frequencyHz(), 0, 2, 4), new Expected(frames.timeSeconds(), 0, .25, .5));
    }
}
