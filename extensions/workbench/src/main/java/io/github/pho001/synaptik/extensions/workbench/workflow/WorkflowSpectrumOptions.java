package io.github.pho001.synaptik.extensions.workbench.workflow;

import io.github.pho001.synaptik.extensions.workbench.workflow.WorkflowCatalog.Choice;
import io.github.pho001.synaptik.extensions.workbench.workflow.WorkflowCatalog.Parameter;
import io.github.pho001.synaptik.extensions.workbench.workflow.WorkflowSignal.SpectrumMethod;
import io.github.pho001.synaptik.signal.Spectral;
import io.github.pho001.synaptik.signal.WindowFunction;
import java.util.Arrays;
import java.util.List;
import java.util.Map;

record WorkflowSpectrumOptions(WindowFunction window, int fftSize, int length, int overlap, String detrend,
                               Spectral.Average average) {
    static final WorkflowSpectrumOptions DEFAULT = new WorkflowSpectrumOptions(WindowFunction.HANN, 0, 0, 50, "Auto", Spectral.Average.MEAN);

    static final List<Parameter> SPECTRUM = List.of(
            Parameter.choice("method", "Method", SpectrumMethod.WELCH.name(),
                    Arrays.stream(SpectrumMethod.values()).map(method -> new Choice(method.name(), method.label)).toList()),
            windowParameter(), Parameter.integer("fftSize", "FFT size (0 = auto)", 0, 0, 65536),
            Parameter.integer("length", "Segment size (0 = auto)", 0, 0, 65536).when(WorkflowSpectrumOptions::welch),
            Parameter.integer("overlap", "Overlap (%)", 50, 0, 99).when(WorkflowSpectrumOptions::welch),
            Parameter.select("detrend", "Detrend", "Auto", "NONE", "CONSTANT", "LINEAR"),
            Parameter.select("average", "Welch average", "MEAN", "MEDIAN").when(WorkflowSpectrumOptions::welch));

    static final List<Parameter> SPECTROGRAM = List.of(windowParameter(),
            Parameter.integer("length", "Frame size (0 = auto)", 0, 0, 4096),
            Parameter.integer("overlap", "Overlap (%)", 50, 0, 99),
            Parameter.decimal("lowDb", "Color minimum (dB/Hz)", -85, -200, 190, 1),
            Parameter.decimal("highDb", "Color maximum (dB/Hz)", -20, -190, 200, 1));

    static final List<Parameter> PAIR = List.of(windowParameter(),
            Parameter.integer("length", "Segment size (0 = auto)", 0, 0, 65536),
            Parameter.integer("overlap", "Overlap (%)", 50, 0, 99),
            Parameter.select("detrend", "Detrend", "Auto", "NONE", "CONSTANT", "LINEAR"),
            Parameter.select("average", "Cross-spectrum average", "MEAN", "MEDIAN"));

    static WorkflowSpectrumOptions read(Workflow.Block block) {
        var options = block.parameters();
        return new WorkflowSpectrumOptions(window(options.get("window")),
                Integer.parseInt(options.getOrDefault("fftSize", "0")), Integer.parseInt(options.getOrDefault("length", "0")),
                Integer.parseInt(options.get("overlap")), options.getOrDefault("detrend", "Auto"),
                Spectral.Average.valueOf(options.getOrDefault("average", "MEAN")));
    }

    Spectral.Segments segments(int frames) {
        int size = segmentLength(frames, fftSize == 0 ? 4096 : Math.min(4096, fftSize));
        int fft = fftSize == 0 ? size : fftSize;
        return new Spectral.Segments(size, hop(size), fft, window, detrend(false, size));
    }

    int segmentLength(int frames, int automaticMax) {
        if (length > frames) throw new IllegalArgumentException("The selected segment is longer than the signal.");
        return length == 0 ? Math.min(automaticMax, Integer.highestOneBit(frames)) : length;
    }

    int hop(int size) { return size - size * overlap / 100; }

    static void requireFrameBudget(int samples, int channels, Spectral.Segments segments) {
        long frames = 1 + (samples - segments.size()) / segments.hop();
        if (frames * segments.fftSize() * channels > 16_777_216)
            throw new IllegalArgumentException("Reduce overlap or trim the signal for this spectral estimate.");
    }

    Spectral.Detrend detrend(boolean amplitude, int length) {
        return detrend.equals("Auto") ? amplitude || length == 1 ? Spectral.Detrend.NONE : Spectral.Detrend.CONSTANT
                : Spectral.Detrend.valueOf(detrend);
    }

    static Parameter windowParameter() {
        return Parameter.select("window", "Window", "Hann", "Rectangular", "Hamming", "Blackman", "Flat top", "Kaiser");
    }

    private static boolean welch(Map<String, String> options) { return options.get("method").equals("WELCH"); }

    static WindowFunction window(String name) {
        return switch (name) {
            case "Hann" -> WindowFunction.HANN;
            case "Rectangular" -> WindowFunction.RECTANGULAR;
            case "Hamming" -> WindowFunction.HAMMING;
            case "Blackman" -> WindowFunction.BLACKMAN;
            case "Flat top" -> WindowFunction.FLAT_TOP;
            case "Kaiser" -> WindowFunction.kaiser(8.6);
            default -> throw new IllegalArgumentException("Unknown window.");
        };
    }
}
