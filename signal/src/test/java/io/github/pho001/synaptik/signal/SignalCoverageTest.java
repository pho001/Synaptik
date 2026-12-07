package io.github.pho001.synaptik.signal;

import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Shape;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Test;

import static io.github.pho001.synaptik.signal.SignalShapes.integer;
import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;

class SignalCoverageTest {
    @Test void newWindowsMatchReferenceSamplesAcrossBothBackends() {
        var windows = List.of(Windows.BARTLETT, Windows.TRIANGULAR, Windows.BARTLETT_HANN, Windows.BLACKMAN_HARRIS,
                Windows.NUTTALL, Windows.BOHMAN, Windows.PARZEN, Windows.COSINE, Windows.LANCZOS,
                Windows.generalCosine(.4, .5, .1), Windows.generalHamming(.6), Windows.gaussian(1.8),
                Windows.generalGaussian(1.5, 2), Windows.exponential(2), Windows.tukey(.4), Windows.kaiserBesselDerived(4),
                Windows.chebyshev(60), Windows.taylor(4, 32, true));
        double[] expected = {
                0, .2857142857143, .8571428571429, .125, .375, .875, 0, .2116453038651, .9280824555172,
                .00006, .0333917234782, .8893697722233, .0003628, .0377757689535, .8918518610777,
                0, .0707247468111, .9103685132462, .00390625, .10546875, .91796875,
                .1950903220161, .5555702330196, .9807852804032, 0, .348410566279, .9667663853086,
                0, .066003005675, .9128334141371, .2, .3506040792565, .960387547161,
                .1510065449955, .381171386053, .9621544917135, .0685845834881, .3766034507109, .9922179382602,
                .1737739434504, .2865047968602, .7788007830714, 0, .8117449009294, 1,
                .1902781108532, .543509582369, .9817302279802, .068475554164, .3032191616552, 1,
                .2465973580844, .4922324233679, .9737294357336
        };
        var points = Tensor.stack(0, integer(0), integer(1), integer(3));
        var actual = Tensor.stack(0, windows.stream().map(window -> window.samples(8, false).gather(points, 0)).toArray(Tensor[]::new));
        for (String provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
                assertArrayEquals(expected, Execution.on(runtime).compute(actual, Map.of()).toDoubleArray(), 3e-12, provider);
            }
        }
    }

    @Test void transformsFiltersAndIrregularSpectrumMatchReferenceFixtures() {
        var x = values(1, 3, -2, 5);
        var y = values(2, -1, 3);
        var fft = Convolution.fftConvolve(x, y, Convolution.Mode.FULL);
        var overlap = Convolution.overlapAdd(x, y, Convolution.Mode.FULL, 2);
        var resampled = Resampling.fourier(x, 7);
        var czt = ChirpZ.transform(x.expandDims(-1), 5);
        var wiener = SignalProcessing.localWiener(x, Double.NaN, 3);
        var mls = Waveforms.maxLengthSequence(4, 16).samples();
        var spectrum = IrregularSpectrum.lombScargle(values(0, .3, 1, 1.7, 2.1), values(2, 1, -1, .3, 1.3),
                values(.75, 2, 4), null, true, IrregularSpectrum.LombNormalization.POWER);
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"))) {
            var result = Execution.on(runtime).compute(List.of(fft, overlap, resampled, czt, wiener, mls, spectrum), Map.of());
            for (int i = 0; i < 2; i++) assertArrayEquals(new double[]{2, 5, -4, 21, -11, 15}, result.get(i).toDoubleArray(), 1e-12);
            assertArrayEquals(new double[]{1, 2.40407532, 2.46847064, -1.4381891, -.57042162, 4.41832646, 3.96773829},
                    result.get(2).toDoubleArray(), 1e-8);
            assertArrayEquals(new double[]{7, 0, -.5, 1.26132722, -.5, -8.42075137, -.5, 8.42075137, -.5, -1.26132722},
                    result.get(3).toDoubleArray(), 1e-8);
            assertArrayEquals(new double[]{4.0 / 3, 2.0 / 3, 2.0 / 3, 7.0 / 3}, result.get(4).toDoubleArray(), 1e-12);
            assertArrayEquals(new long[]{1, 1, 1, 1, 0, 1, 0, 1, 1, 0, 0, 1, 0, 0, 0, 1}, result.get(5).toLongArray());
            assertArrayEquals(new double[]{2.48881247, 2.5497821, 1.29741701}, result.get(6).toDoubleArray(), 1e-8);
        }
    }

    @Test void analogPrototypeResponsesAgreeWithScipy() {
        var designs = List.of(IirDesign.butterworthPrototype(4), IirDesign.chebyshev1Prototype(4, 1),
                IirDesign.chebyshev2Prototype(4, 40), IirDesign.ellipticPrototype(4, 1, 40),
                IirDesign.besselPrototype(4, IirDesign.BesselNormalization.PHASE));
        var frequencies = values(0, .5 / (2 * Math.PI), 1 / (2 * Math.PI), 2 / (2 * Math.PI));
        var responses = new ArrayList<Tensor>();
        for (var design : designs) responses.add(design.toTransferFunction().frequencyResponse(frequencies).real());
        double[] expected = {1, .20813359, -.70710678, .01300835, .89125094, -.09693421, -.57652985, .01747067,
                1, -.68758306, .00166067, -.00388287, .89125094, .15566505, -.66633172, -.00867574,
                1, -.02414753, -.41770416, -.00163697};
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"))) {
            var result = Execution.on(runtime).compute(Tensor.stack(0, responses.toArray(Tensor[]::new)), Map.of());
            assertArrayEquals(expected, result.toDoubleArray(), 1e-8);
        }
    }

    @Test void digitalDesignAndSmoothingAgreeWithReference() {
        int[] orders = {9, 5, 5, 4};
        double[][] edges = {{1.92870144, 4.04355655}, {2, 4}, {1.56015943, 4.25439774}, {2, 4}};
        for (var family : IirDesign.Family.values()) {
            var design = IirDesign.digitalOrder(family, new double[]{2, 4}, new double[]{1.5, 4.4}, 1, 32, 10);
            assertEquals(orders[family.ordinal()], design.order());
            assertArrayEquals(edges[family.ordinal()], design.critical(), 1e-8);
        }
        var samples = values(1, 3, -2, 5, 4);
        var bands = FirDesign.leastSquares(7, new double[]{0, 1.5, 2.2, 5}, new double[]{1, 1, 0, 0}, new double[]{1, 1}, 10);
        var minimum = FirDesign.minimumPhase(Filters.firLowPass(7, 2.1, 10, WindowFunction.HAMMING), true, 64);
        var polynomial = SavitzkyGolay.filter(samples, 5, 2, 0, 1);
        var spline = Splines.coefficients(samples, Splines.Degree.CUBIC, 0);
        var reconstructed = Splines.evaluate(spline, values(0, 1, 2, 3, 4), Splines.Degree.CUBIC, 1, 0);
        var comb = IirDesign.comb(100, 10, 500, false, true).numerator();
        var gammatone = IirDesign.gammatone(700, 6000).numerator().sliceAxis(0, 0, 5);
        var groupDelay = new TransferFunction.Discrete(values(.5, 0, 0), values(1, -.5), .1).groupDelay(values(.25, 1, 4));
        var dpss = Windows.dpss(8, 2.5, 3, false);
        var maxima = Peaks.relativeExtremaMask(samples, 0, 1, false, Tensor::greaterThan).cast(DataType.INT64);
        var place = Lti.placePoles(values(0, 1, 0, 0).reshape(2, 2), values(0, 1).reshape(2, 1),
                List.of(new Zpk.Root(-1, 0), new Zpk.Root(-2, 0)));
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"))) {
            var output = Execution.on(runtime).compute(List.of(bands, minimum, polynomial, reconstructed, comb,
                    gammatone, groupDelay, dpss.tapers(), dpss.concentrationRatios(), maxima, place), Map.of());
            assertArrayEquals(new double[]{-.03195687, .10665072, .28765085, .37181625, .28765085, .10665072, -.03195687},
                    output.get(0).toDoubleArray(), 1e-8);
            assertArrayEquals(new double[]{.46797324, .47713222, .06911269, -.01421814}, output.get(1).toDoubleArray(), 1e-8);
            assertArrayEquals(new double[]{1.45714286, .97142857, 1.34285714, 2.57142857, 4.65714286},
                    output.get(2).toDoubleArray(), 1e-8);
            assertArrayEquals(new double[]{1, 3, -2, 5, 4}, output.get(3).toDoubleArray(), 1e-12);
            assertArrayEquals(new double[]{.13672874, 0, 0, 0, 0, .13672874}, output.get(4).toDoubleArray(), 1e-8);
            assertArrayEquals(new double[]{.00021195, -.00056611, .00010732, .00036151, -.00013514},
                    output.get(5).toDoubleArray(), 1e-8);
            assertArrayEquals(new double[]{-.07040285, -.64962709, -1.31787426}, output.get(6).toDoubleArray(), 1e-8);
            assertArrayEquals(new double[]{.03123383, .15686306, .38130151, .57360926, .57360926, .38130151, .15686306, .03123383,
                    .11133547, .3749691, .52823191, .26071754, -.26071754, -.52823191, -.3749691, -.11133547,
                    .2647831, .51996461, .24218795, -.31760307, -.31760307, .24218795, .51996461, .2647831},
                    output.get(7).toDoubleArray(), 1e-8);
            assertArrayEquals(new double[]{.99999985, .99997872, .99887384}, output.get(8).toDoubleArray(), 1e-8);
            assertArrayEquals(new long[]{0, 1, 0, 1, 0}, output.get(9).toLongArray());
            assertArrayEquals(new double[]{2, 3}, output.get(10).toDoubleArray(), 1e-12);
        }
    }

    @Test void partialFractionsExchangeAndWaveletRidgesAgreeWithReference() {
        var analog = PartialFractions.continuous(new double[]{1, 1}, new double[]{1, 5, 8, 4}, 1e-3);
        assertArrayEquals(new double[]{0, 0, 1}, analog.residues().stream().mapToDouble(Zpk.Root::real).toArray(), 1e-10);
        var delay = PartialFractions.discrete(new double[]{1, .3, .2}, new double[]{1, -1, .25}, 1e-3);
        assertArrayEquals(new double[]{-2.2, 2.4}, delay.residues().stream().mapToDouble(Zpk.Root::real).toArray(), 1e-10);
        assertArrayEquals(new double[]{.8}, delay.direct(), 1e-10);
        var delayRebuilt = PartialFractions.inverseDiscrete(delay, .1);
        var equiripple = Equiripple.design(13, new double[]{0, 1.5, 2.2, 5}, new double[]{1, 0}, new double[]{1, 1},
                10, Equiripple.Type.BAND_PASS);
        var smoothed = Splines.whittakerHenderson(values(1, 3, -2, 5, 4), 2, 2);
        var x = Tensor.iota(Shape.of(80), 0, DataType.INT64).cast(DataType.FLOAT64);
        var shapes = List.of(x.sub(16).div(2), x.sub(36).div(2.5), x.sub(65).div(3));
        var signal = shapes.stream().map(t -> t.mul(t).mul(-.5).exp()).reduce(Tensor::add).orElseThrow();
        double[] widths = {1, 2, 3, 4, 5, 6};
        var wavelets = WaveletPeaks.transform(signal, widths);
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"))) {
            var result = Execution.on(runtime).compute(List.of(delayRebuilt.numerator(), delayRebuilt.denominator(),
                    equiripple, smoothed, wavelets), Map.of());
            assertArrayEquals(new double[]{1, .3, .2}, result.get(0).toDoubleArray(), 1e-10);
            assertArrayEquals(new double[]{1, -1, .25}, result.get(1).toDoubleArray(), 1e-10);
            assertArrayEquals(new double[]{.036648298447, -.046175119412, -.080690283312, -.039317262703, .109134710192,
                    .288677256114, .369814549346, .288677256114, .109134710192, -.039317262703, -.080690283312,
                    -.046175119412, .036648298447}, result.get(2).toDoubleArray(), 8e-5);
            assertArrayEquals(new double[]{.953867028494, 1.301221166893, 1.671641791045, 2.937584803256, 4.135685210312},
                    result.get(3).toDoubleArray(), 1e-11);
            assertArrayEquals(new int[]{16, 37, 51, 66}, WaveletPeaks.find(result.get(4).toDoubleArray(), 80, widths));
        }
    }

    @Test void directFiltersOverlapAndFrequencySubstitutionMatchReference() {
        var samples = values(1, 3, -2, 5, 4);
        var b = values(.2, .1, .2);
        var a = values(1, -.4, .15);
        var filter = Iir.directFilter(samples, b, a);
        var steady = Iir.directInitialState(b, a);
        var history = Iir.initialStateFromHistory(b, a, values(1, .5), values(2, -1));
        var source = values(1, 2, 3, 4, 5, 6).reshape(2, 3);
        var weights = values(1, 2, 3, 4).reshape(2, 2);
        var convolution = Convolution.convolve2d(source, weights, Convolution.Mode.SAME, Convolution.Boundary.SYMMETRIC, 0);
        var correlation = Convolution.correlate2d(source, weights, Convolution.Mode.SAME, Convolution.Boundary.WRAP, 0);
        var dual = ShortTimeWindows.closestDualWindow(WindowFunction.HANN.samples(8, true), 4, null, true);
        var prototype = IirDesign.chebyshev2Prototype(3, 25);
        var transformed = IirDesign.analog(prototype.toTransferFunction(), IirDesign.Band.BAND_STOP, 3, 8);
        var expected = IirDesign.analog(prototype, IirDesign.Band.BAND_STOP, 3, 8).toTransferFunction();
        var frequency = values(.3, .7, 1, 1.5, 2);
        var maximaInput = Tensor.input(DataType.FLOAT64, Shape.of(5));
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"))) {
            var execution = Execution.on(runtime);
            var result = execution.compute(List.of(filter, steady, history, convolution, correlation, dual.window(), dual.scale(),
                    transformed.frequencyResponse(frequency).real(), expected.frequencyResponse(frequency).real()), Map.of());
            assertArrayEquals(new double[]{.2, .78, .382, 1.4358, 1.41702}, result.get(0).toDoubleArray(), 1e-12);
            assertArrayEquals(new double[]{.4666666666666667, .1}, result.get(1).toDoubleArray(), 1e-12);
            assertArrayEquals(new double[]{1.15, -.1}, result.get(2).toDoubleArray(), 1e-12);
            assertArrayEquals(new double[]{10, 14, 24, 19, 23, 33}, result.get(3).toDoubleArray(), 1e-12);
            assertArrayEquals(new double[]{37, 47, 39, 25, 35, 27}, result.get(4).toDoubleArray(), 1e-12);
            assertArrayEquals(new double[]{1, 1, 1, 1, 1, 1, 1, 1}, result.get(5).toDoubleArray(), 1e-12);
            assertArrayEquals(new double[]{1}, result.get(6).toDoubleArray(), 1e-12);
            assertArrayEquals(result.get(8).toDoubleArray(), result.get(7).toDoubleArray(), 1e-11);
            try (var maxima = execution.function(Peaks.relativeMaxima(maximaInput, 0, 1, false)).inputs(maximaInput).compilePolymorphic()) {
                var peaks = maxima.run(List.of(HostValue.doubles(Shape.of(5), 1, 3, -2, 5, 4)));
                assertArrayEquals(new long[]{1, 3}, peaks.getFirst().toLongArray());
            }
        }
    }

    private static Tensor values(double... samples) { return Zpk.tensor(samples); }
}
