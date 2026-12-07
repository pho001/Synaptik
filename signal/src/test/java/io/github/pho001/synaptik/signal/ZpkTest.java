package io.github.pho001.synaptik.signal;

import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;

import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

class ZpkTest {
    @Test void leastSquaresOscillatorMatchesAnIndependentComplexFitOnBothBackends() {
        double period = .08;
        var oscillator = Zpk.Continuous.fromTransferFunction(new double[]{64}, new double[]{1, 6.4, 64});
        var leastSquares = oscillator.discretizeLeastSquares(period);
        assertEquals(period, leastSquares.samplePeriod());
        var step = leastSquares.toStateSpace().stepResponse(6).output();
        var frequency = Zpk.tensor(new double[]{0});
        var dcGain = leastSquares.frequencyResponse(frequency).real();
        for (String provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
                var result = Execution.on(runtime).compute(List.of(leastSquares.numerator(), leastSquares.denominator(),
                        step, dcGain), Map.of());
                assertArrayEquals(new double[]{.0417232505321371, .2433073136483319, .0268322286244549},
                        result.get(0).toDoubleArray(), 1e-12, provider);
                assertArrayEquals(new double[]{1, -1.2894794179365034, .5992957878455384},
                        result.get(1).toDoubleArray(), 1e-12, provider);
                assertArrayEquals(new double[]{.0417232505321371, .3388318369910681, .7237749044473886,
                        1.042095142612078, 1.2218677791511763, 1.262912915958437},
                        result.get(2).toDoubleArray(), 1e-12, provider);
                assertEquals(1.006605276849928, result.get(3).toDoubleArray()[0], 1e-12, provider);
            }
        }
    }

    @Test void leastSquaresHandlesFiniteZerosAndValidatesItsFrequencyFitDomain() {
        var finiteZero = Zpk.Continuous.fromTransferFunction(new double[]{1, 4}, new double[]{1, 3, 2});
        var fitted = finiteZero.discretizeLeastSquares(.2);
        var gain = new Zpk.Continuous(List.of(), List.of(), -2).discretizeLeastSquares(.2);
        var zero = new Zpk.Continuous(List.of(), List.of(new Zpk.Root(0, 0)), 0).discretizeLeastSquares(.2);
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"))) {
            var result = Execution.on(runtime).compute(List.of(fitted.numerator(), fitted.denominator(),
                    gain.numerator(), zero.numerator(), zero.denominator()), Map.of());
            assertArrayEquals(new double[]{.1039925382529454, .0778954830211191, -.0621936419365604},
                    result.get(0).toDoubleArray(), 1e-12);
            assertArrayEquals(new double[]{1, -1.4890507991136213, .5488116360940264}, result.get(1).toDoubleArray(), 1e-12);
            assertArrayEquals(new double[]{-2}, result.get(2).toDoubleArray());
            assertArrayEquals(new double[]{0}, result.get(3).toDoubleArray());
            assertArrayEquals(new double[]{1, -1}, result.get(4).toDoubleArray());
        }
        assertThrows(IllegalArgumentException.class, () -> finiteZero.discretizeLeastSquares(0));
        assertThrows(IllegalArgumentException.class,
                () -> Zpk.Continuous.fromTransferFunction(new double[]{1, 0}, new double[]{1}).discretizeLeastSquares(.2));
        assertThrows(IllegalArgumentException.class,
                () -> Zpk.Continuous.fromTransferFunction(new double[]{1}, new double[]{1, 0, 4}).discretizeLeastSquares(.2));
    }

    @Test void matchedOscillatorSharesZohPolesAndDcGainAndRejectsNyquist() {
        double period = .08;
        var oscillator = Zpk.Continuous.fromTransferFunction(new double[]{64}, new double[]{1, 6.4, 64});
        var matched = oscillator.discretizeMatched(period);
        assertEquals(period, matched.samplePeriod());
        var nyquistZero = new Zpk.Root(-1, 0);
        assertEquals(List.of(nyquistZero, nyquistZero), matched.zeros());
        assertEquals(.6447397089682517, matched.poles().getLast().real(), 1e-14);
        assertEquals(.42849328527419484, matched.poles().getLast().imaginary(), 1e-14);
        assertEquals(.07745409247725873, matched.gain(), 1e-14);

        var matchedTransfer = matched.toTransferFunction();
        var zoh = oscillator.toTransferFunction().toStateSpace().discretize(period);
        var zohTransfer = zoh.toTransferFunction();
        var frequency = Zpk.tensor(new double[]{0, 3, 6.25});
        var zohResponse = zohTransfer.frequencyResponse(frequency);
        var matchedResponse = matchedTransfer.frequencyResponse(frequency);
        var step = matchedTransfer.toStateSpace().stepResponse(6).output();
        for (String provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
                var result = Execution.on(runtime).compute(List.of(matchedTransfer.denominator(), zohTransfer.denominator(),
                        matchedResponse.magnitude(), zohResponse.magnitude(), step), Map.of());
                assertArrayEquals(result.get(1).toDoubleArray(), result.get(0).toDoubleArray(), 1e-13, provider);
                assertArrayEquals(new double[]{1, .13123461980679216, 0}, result.get(2).toDoubleArray(), 1e-12, provider);
                assertEquals(1, result.get(3).toDoubleArray()[0], 1e-13, provider);
                assertEquals(.009237343677609318, result.get(3).toDoubleArray()[2], 1e-13, provider);
                assertArrayEquals(new double[]{.07745409247725873, .3322377355161519, .6918121803459245,
                        1.002785262084711, 1.1882872003157816, 1.2411232736326747},
                        result.get(4).toDoubleArray(), 1e-13, provider);
            }
        }
    }

    @Test void matchedMappingPreservesLowFrequencyLimitsAndValidatesTheModel() {
        var dc = new Zpk.Root(1, 0);
        var origin = new Zpk.Root(0, 0);
        var integrator = new Zpk.Continuous(List.of(), List.of(origin), -2).discretizeMatched(.2);
        assertEquals(List.of(dc), integrator.poles());
        assertEquals(-.2, integrator.gain(), 1e-15);

        var highPass = Zpk.Continuous.fromTransferFunction(new double[]{3, 0}, new double[]{1, 2}).discretizeMatched(.2);
        assertEquals(List.of(dc), highPass.zeros());
        assertEquals(3 * -Math.expm1(-.4) / .4, highPass.gain(), 1e-14);
        var finiteZero = Zpk.Continuous.fromTransferFunction(new double[]{1, -3}, new double[]{1, 2}).discretizeMatched(.2);
        assertEquals(Math.exp(.6), finiteZero.zeros().getFirst().real(), 1e-15);
        assertEquals(-1.5, finiteZero.gain() * (1 - finiteZero.zeros().getFirst().real())
                / (1 - finiteZero.poles().getFirst().real()), 1e-14);
        assertEquals(-2, new Zpk.Continuous(List.of(), List.of(), -2).discretizeMatched(.2).gain());
        var zero = new Zpk.Continuous(List.of(), List.of(origin), 0).discretizeMatched(.2);
        assertEquals(0, zero.gain());
        assertEquals(List.of(dc), zero.poles());
        assertThrows(IllegalArgumentException.class, () -> new Zpk.Continuous(List.of(), List.of(), 1).discretizeMatched(0));
        assertThrows(IllegalArgumentException.class, () -> new Zpk.Continuous(List.of(origin), List.of(), 1).discretizeMatched(.2));
        var aliased = new Zpk.Continuous(List.of(), List.of(new Zpk.Root(0, 2 * Math.PI), new Zpk.Root(0, -2 * Math.PI)), 1);
        assertThrows(ArithmeticException.class, () -> aliased.discretizeMatched(1));
    }

    @Test void oscillatorAndItsSampledModelMatchScipy() {
        var oscillator = Zpk.Continuous.fromTransferFunction(new double[]{0, 0, 128}, new double[]{0, 2, 12.8, 128});
        assertEquals(64, oscillator.gain());
        assertEquals(List.of(), oscillator.zeros());
        assertEquals(-3.2, oscillator.poles().getFirst().real(), 1e-14);
        assertEquals(-7.332121111929344, oscillator.poles().getFirst().imaginary(), 1e-14);
        assertEquals(7.332121111929344, oscillator.poles().getLast().imaginary(), 1e-14);
        var sampled = oscillator.toTransferFunction().toStateSpace().discretize(.01).toTransferFunction();

        for (String provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
                var execution = Execution.on(runtime);
                var values = execution.compute(List.of(sampled.numerator(), sampled.denominator()), Map.of());
                var zpk = Zpk.Discrete.fromTransferFunction(values.get(0).toDoubleArray(), values.get(1).toDoubleArray(), .01);
                assertEquals(.0031311484543712353, zpk.gain(), 1e-13, provider);
                assertEquals(-.9788887905211079, zpk.zeros().getFirst().real(), 1e-10, provider);
                assertEquals(.9659044024764585, zpk.poles().getLast().real(), 1e-12, provider);
                assertEquals(.0709484658560397, zpk.poles().getLast().imaginary(), 1e-12, provider);
                var roundTrip = zpk.toTransferFunction();
                assertEquals(.01, roundTrip.samplePeriod());
                var restored = execution.compute(List.of(roundTrip.numerator(), roundTrip.denominator()), Map.of());
                assertArrayEquals(new double[]{.0031311484543712353, .0030650461234415}, restored.get(0).toDoubleArray(), 1e-13);
                assertArrayEquals(values.get(1).toDoubleArray(), restored.get(1).toDoubleArray(), 1e-14);
            }
        }
    }

    @Test void preservesMultiplicityAndOriginFactorsAndDealsWithZeroGain() {
        var zpk = Zpk.Continuous.fromTransferFunction(new double[]{3, -12, 12, 0}, new double[]{1, 5, 11, 15, 0});
        assertEquals(3, zpk.gain());
        assertEquals(new Zpk.Root(0, 0), zpk.zeros().getFirst());
        assertEquals(2, zpk.zeros().get(1).real(), 1e-12);
        assertEquals(2, zpk.zeros().get(2).real(), 1e-12);
        assertEquals(4, zpk.poles().size());
        assertEquals(new Zpk.Root(0, 0), zpk.poles().getLast());
        assertArrayEquals(new double[]{3, -12, 12, 0}, Zpk.coefficients(zpk.zeros(), zpk.gain()), 1e-12);
        assertArrayEquals(new double[]{1, 5, 11, 15, 0}, Zpk.coefficients(zpk.poles(), 1), 1e-12);
        var zero = Zpk.Continuous.fromTransferFunction(new double[]{0, 0}, new double[]{1, 2});
        assertEquals(0, zero.gain());
        assertEquals(List.of(), zero.zeros());
        assertEquals(-2, zero.poles().getFirst().real(), 1e-15);
        assertArrayEquals(new double[]{0}, Zpk.coefficients(zero.zeros(), 0));
        assertThrows(IllegalArgumentException.class,
                () -> Zpk.Continuous.fromTransferFunction(new double[]{1}, new double[]{0, 0}));
        assertThrows(IllegalArgumentException.class,
                () -> Zpk.Continuous.fromTransferFunction(new double[]{1, Double.NaN}, new double[]{1}));
        assertThrows(IllegalArgumentException.class,
                () -> new Zpk.Continuous(List.of(new Zpk.Root(0, 1)), List.of(), 1));
    }

    @Test void solvesHigherOrderPolynomialsWithAndWithoutRealRoots() {
        var coefficients = new double[]{1, 0, 0, 0, 0, 0, 0, 0, 1};
        var poles = Zpk.Continuous.fromTransferFunction(new double[]{1}, coefficients).poles();
        assertEquals(8, poles.size());
        for (var pole : poles) assertEquals(1, Math.hypot(pole.real(), pole.imaginary()), 1e-13);
        assertArrayEquals(coefficients, Zpk.coefficients(poles, 1), 1e-12);

        var real = List.of(new Zpk.Root(-1e6, 0), new Zpk.Root(1e-5, 0), new Zpk.Root(1, 0), new Zpk.Root(3, 0));
        var resolved = Zpk.Continuous.fromTransferFunction(Zpk.coefficients(real, 1), new double[]{1}).zeros();
        for (int i = 0; i < real.size(); i++) {
            double root = real.get(i).real();
            assertEquals(root, resolved.get(i).real(), Math.abs(root) * 1e-10);
            assertEquals(0, resolved.get(i).imaginary());
        }
    }
}
