package io.github.pho001.synaptik.signal;

import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.tensor.Tensor;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;

class WaveformsTest {
    @Test void adjacentSweepFrequenciesConvergeToTheConstantTone() {
        double[] seconds = {0, .000125, .0005, .000875, .12525, .87525};
        var time = Zpk.tensor(seconds);
        for (String provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
                for (double start : new double[]{1000, -1000}) {
                    var waves = new ArrayList<Tensor>();
                    for (var sweep : List.of(Waveforms.Sweep.LOGARITHMIC, Waveforms.Sweep.HYPERBOLIC)) {
                        for (double end : new double[]{Math.nextDown(start), start, Math.nextUp(start)})
                            waves.add(Waveforms.chirp(time, start, 1, end, sweep, 0));
                    }
                    var tone = Arrays.stream(seconds).map(t -> Math.cos(2 * Math.PI * start * t)).toArray();
                    for (var result : Execution.on(runtime).compute(waves, Map.of()))
                        assertArrayEquals(tone, result.toDoubleArray(), 1e-11, provider);
                }
            }
        }
    }

    @Test void smallFrequencyChangesStillAccumulatePhase() {
        double start = 1024, end = start + 1.0 / 1024;
        double[] seconds = {0, .125, .50025, .87525};
        var time = Zpk.tensor(seconds);
        var waves = List.of(Waveforms.chirp(time, start, 1, end, Waveforms.Sweep.LOGARITHMIC, 60),
                Waveforms.chirp(time, start, 1, end, Waveforms.Sweep.HYPERBOLIC, 60));
        double logSlope = Math.log1p((end - start) / start);
        double hyperbolicSlope = (start - end) / end;
        var logarithmic = Arrays.stream(seconds).map(t -> Math.cos(Math.PI / 3
                + 2 * Math.PI * start * Math.expm1(t * logSlope) / logSlope)).toArray();
        var hyperbolic = Arrays.stream(seconds).map(t -> Math.cos(Math.PI / 3
                + 2 * Math.PI * start * Math.log1p(t * hyperbolicSlope) / hyperbolicSlope)).toArray();
        for (String provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
                var result = Execution.on(runtime).compute(waves, Map.of());
                assertArrayEquals(logarithmic, result.get(0).toDoubleArray(), 1e-11, provider);
                assertArrayEquals(hyperbolic, result.get(1).toDoubleArray(), 1e-11, provider);
            }
        }
    }

    @Test void nonlinearSweepsKeepTheirPhaseAwayFromTheConstantLimitAndAcrossAHyperbolicPole() {
        double[] seconds = {-.25, 0, .5, 1, 2};
        var time = Zpk.tensor(seconds);
        var waves = List.of(Waveforms.chirp(time, 2, 2, 8, Waveforms.Sweep.LOGARITHMIC, 30),
                Waveforms.chirp(time, 2, 2, -2, Waveforms.Sweep.HYPERBOLIC, 30));
        double[] logarithmic = Arrays.stream(seconds).map(t -> Math.cos(Math.PI / 6
                + 2 * Math.PI * 4 * (Math.pow(4, t / 2) - 1) / Math.log(4))).toArray();
        double[] hyperbolic = Arrays.stream(seconds).map(t -> Math.cos(Math.PI / 6
                - 4 * Math.PI * Math.log(Math.abs(1 - t)))).toArray();
        for (String provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
                var result = Execution.on(runtime).compute(waves, Map.of());
                assertArrayEquals(logarithmic, result.get(0).toDoubleArray(), 1e-11, provider);
                assertArrayEquals(hyperbolic, result.get(1).toDoubleArray(), 1e-11, provider);
            }
        }
    }

    @Test void finiteHyperbolicSlopeCanSpanAnOverflowingFrequencyRatio() {
        double[] seconds = {0, .125, .5};
        var wave = Waveforms.chirp(Zpk.tensor(seconds), 10, 1e308, 4e-308, Waveforms.Sweep.HYPERBOLIC, 0);
        var expected = Arrays.stream(seconds).map(t -> Math.cos(8 * Math.PI * Math.log1p(2.5 * t))).toArray();
        for (String provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
                assertArrayEquals(expected, Execution.on(runtime).compute(wave, Map.of()).toDoubleArray(), 1e-12, provider);
            }
        }
    }
}
