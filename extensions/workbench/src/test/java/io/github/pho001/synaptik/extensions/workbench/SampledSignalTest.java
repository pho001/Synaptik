package io.github.pho001.synaptik.extensions.workbench;

import io.github.pho001.synaptik.signal.WindowFunction;
import java.util.Arrays;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class SampledSignalTest {
    @Test void scalesOnlyBinsWithANegativeFrequencyPartner() {
        var samples = new double[]{3, 0, 3, 0};
        var signal = SampledSignal.of(samples, 8);
        samples[0] = 100;
        signal.samples()[0] = 200;
        var even = signal.amplitudeSpectrum();
        assertArrayEquals(new double[]{0, 2, 4}, even.frequencyHz(), 1e-12);
        assertArrayEquals(new double[]{1.5, 0, 1.5}, even.magnitudes(), 1e-12);

        var odd = SampledSignal.of(new double[]{1, 0, 0, 0, 0}, 10).amplitudeSpectrum();
        assertArrayEquals(new double[]{0, 2, 4}, odd.frequencyHz(), 1e-12);
        assertArrayEquals(new double[]{0.2, 0.4, 0.4}, odd.magnitudes(), 1e-12);
    }

    @Test void filterResponsesMatchCausalFilteringAndHaveUnitDcGain() {
        var impulse = new double[128];
        impulse[0] = 1;
        var filter = Fir.lowPass(33, 100, 1024);
        assertEquals(16, filter.groupDelaySamples());
        assertEquals(33, filter.impulseResponse().sampleCount());
        assertArrayEquals(filter.impulseResponse(128).samples(),
                filter.apply(SampledSignal.of(impulse, 1024)).samples(), 1e-12);

        var response = filter.frequencyResponse(128);
        var magnitudes = response.magnitudes();
        assertEquals(512, response.frequencyHz()[64], 1e-12);
        assertEquals(1, magnitudes[0], 1e-12);
        assertEquals(0, response.decibels()[0], 1e-12);
        assertTrue(magnitudes[5] > 0.98);
        assertTrue(magnitudes[25] < 0.01);
        assertThrows(IllegalArgumentException.class, () -> filter.apply(SampledSignal.of(impulse, 512)));
        assertThrows(IllegalArgumentException.class, () -> filter.frequencyResponse(16));
        assertThrows(IllegalArgumentException.class, () -> Fir.lowPass(33, 512, 1024));
    }

    @Test void reportsCoordinatesForCompleteFramesAndDisplaysSilenceAtTheFloor() {
        var signal = SampledSignal.of(new double[9], 10);
        var windowed = signal.spectrogram(5, 2);
        assertEquals(3, windowed.frames());
        assertEquals(3, windowed.frequencyBins());
        assertArrayEquals(new double[]{200, 400, 600}, windowed.timeMilliseconds(), 1e-12);
        assertArrayEquals(new double[]{0, 2, 4}, windowed.frequencyHz(), 1e-12);
        assertArrayEquals(new double[9], windowed.power(), 1e-12);
        for (double level : windowed.relativePowerDb()) assertEquals(-60, level);
        assertThrows(IllegalArgumentException.class, () -> signal.spectrogram(10, 2));
        assertThrows(IllegalArgumentException.class, () -> signal.spectrogram(5, 0));
    }

    @Test void wienerReturnsASignalAndGainWithTheirPhysicalCoordinates() {
        var input = SampledSignal.of(new double[]{2, 2, 2, 2, 2}, 10);
        var noise = SampledSignal.of(new double[]{1, -1}, 10);
        var result = input.wienerDenoise(noise);
        assertEquals(10, result.signal().sampleRateHz());
        assertArrayEquals(new double[]{1.9, 1.9, 1.9, 1.9, 1.9}, result.signal().samples(), 1e-12);
        assertArrayEquals(new double[]{0, 2, 4}, result.gain().frequencyHz(), 1e-12);
        assertArrayEquals(new double[]{0.95, 0, 0}, result.gain().magnitudes(), 1e-12);
        assertThrows(IllegalArgumentException.class,
                () -> input.wienerDenoise(SampledSignal.of(new double[]{1, -1}, 20)));
    }

    @Test void selectedWindowAffectsStftAndSpectrumCompensatesWindowGain() {
        var constant = SampledSignal.of(new double[]{2, 2, 2, 2}, 8);
        assertEquals(2, constant.amplitudeSpectrum(WindowFunction.HANN).magnitudes()[0], 1e-12);
        assertEquals(2, constant.amplitudeSpectrum(WindowFunction.FLAT_TOP).magnitudes()[0], 1e-12);
        var rectangular = constant.spectrogram(4, 2, WindowFunction.RECTANGULAR);
        var defaultHann = constant.spectrogram(4, 2);
        assertArrayEquals(new double[]{64, 0, 0}, rectangular.power(), 1e-12);
        assertArrayEquals(new double[]{16, 4, 0}, defaultHann.power(), 1e-12);
        assertArrayEquals(defaultHann.timeMilliseconds(), rectangular.timeMilliseconds());

        var offBinSamples = new double[1024];
        Arrays.setAll(offBinSamples, i -> Math.sin(2 * Math.PI * 200.5 * i / offBinSamples.length));
        var tone = SampledSignal.of(offBinSamples, 1024);
        assertEquals(0.998875565447787, tone.amplitudeSpectrum(WindowFunction.FLAT_TOP).magnitudes()[200], 1e-5);
        assertEquals(0.6369670037871298, tone.amplitudeSpectrum().magnitudes()[200], 1e-5);
    }
}
