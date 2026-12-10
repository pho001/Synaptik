package io.github.pho001.synaptik.extensions.workbench.workflow;

import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.extensions.workbench.workflow.WorkflowRun.Context;
import io.github.pho001.synaptik.extensions.workbench.workflow.WorkflowRun.Node;
import io.github.pho001.synaptik.extensions.workbench.workflow.WorkflowRun.SignalOutput;
import io.github.pho001.synaptik.extensions.workbench.workflow.WorkflowValue.ComplexSpectrum;
import io.github.pho001.synaptik.extensions.workbench.workflow.WorkflowValue.TimeFrequency;
import io.github.pho001.synaptik.signal.Fourier;
import io.github.pho001.synaptik.signal.ShortTimeFFT;
import io.github.pho001.synaptik.signal.WindowFunction;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.util.List;
import java.util.Map;

final class WorkflowSpectral {
    private WorkflowSpectral() {}

    static Node stft(Workflow.Block block, Context context, WorkflowRun.Inputs inputs) {
        var source = inputs.signal(0);
        int size = Integer.parseInt(block.parameters().get("windowSize"));
        int hop = size / 2;
        var plan = plan(size, hop, source.sampleRate());
        var input = source.input();
        var frames = plan.transform(input, 0);
        var coefficients = context.execution().compute(frames.values(), source.bind(input));
        return new Node(new TimeFrequency(coefficients, source.sources(), source.sampleRate(), source.channels(),
                source.frames(), size, hop, frames.firstFrame()), null, List.of(), null);
    }

    static Node mask(Workflow.Block block, Context context, WorkflowRun.Inputs inputs) {
        double low = Double.parseDouble(block.parameters().get("lowerHz"));
        double high = Double.parseDouble(block.parameters().get("upperHz"));
        double gain = Math.pow(10, Double.parseDouble(block.parameters().get("gainDb")) / 20);
        return switch (inputs.get(0)) {
            case TimeFrequency frames -> {
                var hz = plan(frames.windowSize(), frames.hop(), frames.sampleRate()).frequencies();
                var weights = bandWeights(hz, frames.sampleRate(), low, high, gain).expandDims(-1);
                yield new Node(frames.withCoefficients(masked(context, frames.coefficients(), weights, gain)), null, List.of(), null);
            }
            case ComplexSpectrum spectrum -> {
                var hz = spectrum.oneSided() ? Fourier.rfftfreq(spectrum.fftSize(), 1.0 / spectrum.sampleRate())
                        : Fourier.fftfreq(spectrum.fftSize(), 1.0 / spectrum.sampleRate());
                if (spectrum.centered()) hz = Fourier.fftshift(hz);
                var weights = bandWeights(hz.abs(), spectrum.sampleRate(), low, high, gain).expandDims(1).expandDims(2);
                yield new Node(spectrum.withCoefficients(masked(context, spectrum.coefficients(), weights, gain)), null, List.of(), null);
            }
            default -> throw new IllegalArgumentException("Connect a complex spectrum or STFT.");
        };
    }

    private static Tensor bandWeights(Tensor hz, float sampleRate, double low, double high, double gain) {
        if (high <= low || high > sampleRate / 2.0)
            throw new IllegalArgumentException("The upper band edge must exceed the lower edge and stay within Nyquist.");
        var band = hz.greaterOrEqual(Tensor.scalar(ScalarValue.float64(low)))
                .logicalAnd(hz.lessOrEqual(Tensor.scalar(ScalarValue.float64(high))));
        return Tensor.where(band, Tensor.scalar(ScalarValue.float64(gain)), Tensor.scalar(ScalarValue.float64(1)));
    }

    private static HostValue masked(Context context, HostValue coefficients, Tensor weights, double gain) {
        if (gain == 1) return coefficients;
        var input = Tensor.input(coefficients.descriptor());
        return context.execution().compute(input.mul(weights), Map.of(input, coefficients));
    }

    static Node fft(Workflow.Block block, Context context, WorkflowRun.Inputs inputs) {
        var source = inputs.signal(0);
        int size = Integer.parseInt(block.parameters().get("fftSize"));
        if (size == 0) size = source.frames();
        var bins = block.parameters().get("bins");
        boolean oneSided = bins.equals("One sided"), centered = bins.equals("Centered");
        var normalization = Fourier.Normalization.valueOf(block.parameters().get("normalization"));
        var input = source.input();
        var fft = Fourier.transform(input.expandDims(-1), 0, size,
                oneSided ? Fourier.Mode.RFFT : Fourier.Mode.FORWARD, normalization);
        if (centered) fft = Fourier.fftshift(fft, 0);
        var values = context.execution().compute(fft, source.bind(input));
        var spectrum = new ComplexSpectrum(values, source.sources(), source.sampleRate(), source.channels(),
                Math.min(size, source.frames()), size, oneSided, centered, normalization);
        return new Node(spectrum, null, List.of(), null);
    }

    static Node inverseFft(Workflow.Block block, Context context, WorkflowRun.Inputs inputs) {
        var spectrum = (ComplexSpectrum) inputs.get(0);
        var input = Tensor.input(spectrum.coefficients().descriptor());
        var ordered = spectrum.centered() ? Fourier.ifftshift(input, 0) : input;
        var signal = Fourier.transform(ordered, 0, spectrum.fftSize(),
                spectrum.oneSided() ? Fourier.Mode.IRFFT : Fourier.Mode.INVERSE, spectrum.normalization())
                .select(-1, 0).sliceAxis(0, 0, spectrum.samples());
        var values = context.execution().compute(signal, Map.of(input, spectrum.coefficients())).toDoubleArray();
        return WorkflowRun.stream(new WorkflowSignal.Samples(spectrum.sources(), spectrum.sampleRate(), spectrum.channels(), values));
    }

    static Node inverse(Workflow.Block block, Context context, WorkflowRun.Inputs inputs) {
        var frames = (TimeFrequency) inputs.get(0);
        var plan = plan(frames.windowSize(), frames.hop(), frames.sampleRate());
        var input = Tensor.input(frames.coefficients().descriptor());
        var frameShape = input.descriptor().shape().dimension(1).staticSize().orElseThrow();
        var times = Tensor.iota(Shape.of(frameShape), 0, DataType.INT64).cast(DataType.FLOAT64).add(frames.firstFrame())
                .mul(frames.hop() / (double) frames.sampleRate());
        var transformed = new ShortTimeFFT.Frames(times, plan.frequencies(), input, frames.firstFrame());
        var output = plan.inverse(transformed, 0, frames.samples()).select(-1, 0).transpose();
        var values = context.execution().compute(output, Map.of(input, frames.coefficients())).toDoubleArray();
        var signal = new WorkflowSignal.Samples(frames.sources(), frames.sampleRate(), frames.channels(), values);
        return new Node(new SignalOutput(signal, null), null, List.of(), null);
    }

    private static ShortTimeFFT plan(int size, int hop, float sampleRate) {
        return new ShortTimeFFT(WindowFunction.HANN.samples(size, true), hop, size, sampleRate);
    }
}
