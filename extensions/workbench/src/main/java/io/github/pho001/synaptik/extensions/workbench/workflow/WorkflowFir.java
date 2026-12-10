package io.github.pho001.synaptik.extensions.workbench.workflow;

import io.github.pho001.synaptik.extensions.workbench.ui.Figure.Plot;
import io.github.pho001.synaptik.extensions.workbench.workflow.WorkflowCatalog.Choice;
import io.github.pho001.synaptik.extensions.workbench.workflow.WorkflowCatalog.Parameter;
import io.github.pho001.synaptik.signal.Filters;
import io.github.pho001.synaptik.signal.Fourier;
import io.github.pho001.synaptik.signal.WindowFunction;
import io.github.pho001.synaptik.tensor.Tensor;
import java.util.Arrays;
import java.util.List;
import java.util.Map;
import java.util.function.DoubleFunction;
import java.util.stream.IntStream;

/** FIR filter parameters and Synaptik execution for a stereo workflow. */
final class WorkflowFir {
    private enum Mode {
        LOW_PASS("Low-pass"), HIGH_PASS("High-pass"), BAND_PASS("Band-pass"), BAND_STOP("Band-stop");

        final String label;
        Mode(String label) { this.label = label; }
        boolean band() { return this == BAND_PASS || this == BAND_STOP; }
    }

    private enum Window {
        RECTANGULAR("Rectangular", beta -> WindowFunction.RECTANGULAR),
        HANN("Hann", beta -> WindowFunction.HANN),
        HAMMING("Hamming", beta -> WindowFunction.HAMMING),
        BLACKMAN("Blackman", beta -> WindowFunction.BLACKMAN),
        FLAT_TOP("Flat Top", beta -> WindowFunction.FLAT_TOP),
        KAISER("Kaiser", WindowFunction::kaiser);

        final String label;
        final DoubleFunction<WindowFunction> create;

        Window(String label, DoubleFunction<WindowFunction> create) {
            this.label = label;
            this.create = create;
        }
    }

    static final List<Parameter> PARAMETERS = List.of(
            Parameter.choice("mode", "Filter type", "LOW_PASS",
                    Arrays.stream(Mode.values()).map(mode -> new Choice(mode.name(), mode.label)).toList()),
            Parameter.decimal("cutoffHz", "Cutoff / lower edge (Hz)", 900, Math.nextUp(0.0), 10),
            Parameter.decimal("upperHz", "Upper edge (Hz)", 1100, Math.nextUp(0.0), 10).when(options ->
                    Mode.valueOf(options.get("mode")).band()),
            Parameter.integer("taps", "Number of taps", 511, 1, 4095),
            Parameter.choice("window", "Window", "HAMMING",
                    Arrays.stream(Window.values()).map(window -> new Choice(window.name(), window.label)).toList()),
            Parameter.decimal("kaiserBeta", "Kaiser beta", 8.6, 0, 0.1).when(options ->
                    "KAISER".equals(options.get("window"))));

    private WorkflowFir() {}

    static void validate(Map<String, String> options) {
        var mode = Mode.valueOf(options.get("mode"));
        if (mode.band() && Double.parseDouble(options.get("upperHz")) <= Double.parseDouble(options.get("cutoffHz")))
            throw new IllegalArgumentException("The upper band edge must exceed the lower band edge.");
        if ((mode == Mode.HIGH_PASS || mode == Mode.BAND_STOP) && Integer.parseInt(options.get("taps")) % 2 == 0)
            throw new IllegalArgumentException("High-pass and band-stop filters need an odd number of taps.");
    }

    static String summary(Workflow.Block block) {
        return Mode.valueOf(block.parameters().get("mode")).label;
    }

    static WorkflowRun.Node run(Workflow.Block block, WorkflowRun.Context context, WorkflowRun.Inputs inputs) {
        var source = inputs.signal(0);
        double sampleRate = source.sampleRate();
        var coefficients = coefficients(block.parameters(), sampleRate);
        int taps = Math.toIntExact(coefficients.descriptor().shape().dimension(0).staticSize().orElseThrow());
        var input = source.input();
        var tapsForSignal = coefficients.cast(input.descriptor().dataType());
        var filtered = Tensor.stack(1, IntStream.range(0, source.channels())
                .mapToObj(channel -> Filters.applyFir(input.select(1, channel), tapsForSignal)).toArray(Tensor[]::new));
        int fftSize = Math.max(2048, 2 * Integer.highestOneBit(taps - 1));
        var gainDb = Filters.firMagnitudeResponse(coefficients, fftSize).maximum(1e-8).log().mul(20 / Math.log(10));
        var values = context.execution().compute(List.of(filtered, coefficients, Fourier.rfftfreq(fftSize, 1 / sampleRate), gainDb),
                source.bind(input));
        var result = source.withValues(values.getFirst());
        var time = IntStream.range(0, taps).mapToDouble(i -> 1000 * i / sampleRate).toArray();
        return new WorkflowRun.Node(new WorkflowRun.SignalOutput(result, null), null,
                List.of(new Plot("Impulse response", time, values.get(1).toDoubleArray(), "Time (ms)", "Amplitude"),
                        new Plot("Frequency response", values.get(2).toDoubleArray(), values.get(3).toDoubleArray(),
                                "Frequency (Hz)", "Gain (dB)")), null);
    }

    static Tensor coefficients(Map<String, String> options, double sampleRate) {
        validate(options);
        int taps = Integer.parseInt(options.get("taps"));
        double cutoff = Double.parseDouble(options.get("cutoffHz"));
        double upper = Double.parseDouble(options.get("upperHz"));
        var window = Window.valueOf(options.get("window")).create.apply(Double.parseDouble(options.get("kaiserBeta")));
        return switch (Mode.valueOf(options.get("mode"))) {
            case LOW_PASS -> Filters.firLowPass(taps, cutoff, sampleRate, window);
            case HIGH_PASS -> Filters.firHighPass(taps, cutoff, sampleRate, window);
            case BAND_PASS -> Filters.firBandPass(taps, cutoff, upper, sampleRate, window);
            case BAND_STOP -> Filters.firBandStop(taps, cutoff, upper, sampleRate, window);
        };
    }
}
