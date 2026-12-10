package io.github.pho001.synaptik.extensions.workbench.workflow;

import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.extensions.workbench.ui.Figure.Heatmap;
import io.github.pho001.synaptik.extensions.workbench.ui.Figure.Plot;
import io.github.pho001.synaptik.extensions.workbench.ui.Figure;
import io.github.pho001.synaptik.extensions.workbench.workflow.WorkflowRun.Context;
import io.github.pho001.synaptik.extensions.workbench.workflow.WorkflowRun.Node;
import io.github.pho001.synaptik.extensions.workbench.workflow.WorkflowValue.RealCoefficients;
import io.github.pho001.synaptik.signal.ChirpZ;
import io.github.pho001.synaptik.signal.Fourier;
import io.github.pho001.synaptik.signal.Hankel;
import io.github.pho001.synaptik.signal.IrregularSpectrum;
import io.github.pho001.synaptik.signal.Spectral;
import io.github.pho001.synaptik.signal.TransferFunction;
import io.github.pho001.synaptik.signal.TrigonometricTransforms;
import io.github.pho001.synaptik.signal.WaveletPeaks;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.stream.IntStream;

import static io.github.pho001.synaptik.extensions.workbench.workflow.WorkflowBasic.integer;
import static io.github.pho001.synaptik.extensions.workbench.workflow.WorkflowBasic.number;

final class WorkflowSpectralAnalysis {
    private WorkflowSpectralAnalysis() {}

    static Node crossSpectrum(Workflow.Block block, Context context, WorkflowRun.Inputs inputs) {
        return pair(block, context, inputs, true);
    }

    static Node coherence(Workflow.Block block, Context context, WorkflowRun.Inputs inputs) {
        return pair(block, context, inputs, false);
    }

    private static Node pair(Workflow.Block block, Context context, WorkflowRun.Inputs inputs, boolean cross) {
        var a = inputs.signal(0);
        var b = inputs.signal(1);
        if (a.sampleRate() != b.sampleRate() || a.frames() != b.frames())
            throw new IllegalArgumentException("The inputs must have the same sample rate and frame count.");
        var inputA = a.input();
        var inputB = b.input();
        var x = inputA.select(1, 0);
        var y = inputB.select(1, 0);
        var options = WorkflowSpectrumOptions.read(block);
        var segments = options.segments(a.frames());
        WorkflowSpectrumOptions.requireFrameBudget(a.frames(), 1, segments);
        var bindings = Map.of(inputA, a.hostSamples(), inputB, b.hostSamples());
        if (!cross) {
            var estimate = Spectral.coherence(x, y, a.sampleRate(), segments);
            return plots(context, bindings, estimate.frequencyHz(), estimate.values(), "Magnitude-squared coherence", "Coherence");
        }
        var estimate = Spectral.crossSpectralDensity(x, y, a.sampleRate(), segments, Spectral.Sides.ONE_SIDED, options.average());
        var spectrum = estimate.values().cast(DataType.FLOAT64);
        var response = new TransferFunction.FrequencyResponse(estimate.frequencyHz(), spectrum.select(-1, 0), spectrum.select(-1, 1));
        var magnitude = response.magnitude().maximum(1e-14).log().mul(10 / Math.log(10));
        var values = context.execution().compute(List.of(estimate.frequencyHz(), magnitude, response.phaseDegrees()), bindings);
        var hz = values.getFirst().toDoubleArray();
        return new Node(null, null, List.of(new Plot("Cross spectral density", hz, values.get(1).toDoubleArray(), "Frequency (Hz)", "dB/Hz"),
                new Plot("Relative phase", hz, values.get(2).toDoubleArray(), "Frequency (Hz)", "Phase (°)")), null);
    }

    static Node zoom(Workflow.Block block, Context context, WorkflowRun.Inputs inputs) {
        var source = inputs.signal(0);
        int bins = integer(block, "bins");
        double low = number(block, "lowerHz"), high = number(block, "upperHz");
        if (high <= low || high > source.sampleRate() / 2)
            throw new IllegalArgumentException("Choose ordered frequency bounds within Nyquist.");
        var input = source.input();
        var values = ChirpZ.zoomFft(input.transpose().expandDims(-1), bins, low, high, source.sampleRate(), true);
        var magnitude = values.mul(values).sum(-1).sqrt().div(WorkflowSignal.scalar(values, source.frames()));
        var computed = WorkflowSignal.amplitudes(context.execution().compute(magnitude, source.bind(input)));
        var hz = IntStream.range(0, bins).mapToDouble(i -> low + i * (high - low) / (bins - 1)).toArray();
        var figures = new ArrayList<Figure>();
        for (int channel = 0; channel < source.channels(); channel++) {
            var y = new double[bins];
            for (int i = 0; i < bins; i++)
                y[i] = computed[channel * bins + i] * (hz[i] > 0 && hz[i] < source.sampleRate() / 2.0 ? 2 : 1);
            figures.add(new Plot(source.channelNames().get(channel) + " · Zoom FFT", hz, y, "Frequency (Hz)", "Amplitude"));
        }
        return new Node(null, null, figures, null);
    }

    static Node lomb(Workflow.Block block, Context context, WorkflowRun.Inputs inputs) {
        var options = block.parameters();
        var times = WorkflowParameters.numbers(options.get("times"));
        var samples = WorkflowParameters.numbers(options.get("values"));
        if (times.length < 3 || times.length != samples.length)
            throw new IllegalArgumentException("Enter at least three timestamp and amplitude pairs.");
        int bins = integer(block, "bins");
        double low = number(block, "lowerHz"), high = number(block, "upperHz");
        if (high <= low) throw new IllegalArgumentException("The upper frequency must exceed the lower frequency.");
        if ((long) bins * times.length > 4_194_304)
            throw new IllegalArgumentException("Use fewer frequencies or samples for the irregular spectrum.");
        var shape = Shape.of(times.length);
        var time = Tensor.input(DataType.FLOAT64, shape);
        var values = Tensor.input(DataType.FLOAT64, shape);
        var frequency = Tensor.iota(Shape.of(bins), 0, DataType.INT64).cast(DataType.FLOAT64).mul((high - low) / (bins - 1)).add(low);
        var mode = IrregularSpectrum.LombNormalization.valueOf(options.get("normalization"));
        var estimate = IrregularSpectrum.lombScargle(time, values, frequency.mul(2 * Math.PI), null,
                options.get("mean").equals("Floating"), mode);
        if (mode == IrregularSpectrum.LombNormalization.AMPLITUDE) estimate = estimate.mul(estimate).sum(-1).sqrt();
        return plots(context, Map.of(time, HostValue.doubles(shape, times), values, HostValue.doubles(shape, samples)),
                frequency, estimate, "Lomb–Scargle", mode == IrregularSpectrum.LombNormalization.AMPLITUDE ? "Amplitude" : "Power");
    }

    static Node wavelet(Workflow.Block block, Context context, WorkflowRun.Inputs inputs) {
        var source = inputs.signal(0);
        double first = number(block, "first"), last = number(block, "last");
        int count = integer(block, "count");
        if (last <= first) throw new IllegalArgumentException("The largest width must exceed the smallest width.");
        if ((long) count * source.frames() > 8_388_608) throw new IllegalArgumentException("Trim the input or reduce the wavelet widths.");
        double step = (last - first) / (count - 1);
        var widths = IntStream.range(0, count).mapToDouble(i -> first + i * step).toArray();
        var input = source.input();
        var transform = WaveletPeaks.transform(input.select(1, 0), widths);
        int stride = Math.ceilDiv(source.frames(), 512);
        var preview = transform.transpose().sliceAxis(0, 0, source.frames(), stride);
        var values = context.execution().compute(List.of(transform, preview), source.bind(input));
        var heatmap = new Heatmap("Ricker wavelet coefficients", "Time (ms)", "Width (samples)", "Coefficient",
                0, first, 1000.0 * stride / source.sampleRate(), step, count, WorkflowSignal.amplitudes(values.getLast()), Double.NaN, Double.NaN);
        return new Node(new WorkflowValue.TensorValue(values.getFirst()), null, List.of(heatmap), null);
    }

    static Node transform(Workflow.Block block, Context context, WorkflowRun.Inputs inputs) {
        var source = inputs.signal(0);
        var family = block.parameters().get("family");
        var type = TrigonometricTransforms.Type.valueOf(block.parameters().get("type"));
        var norm = Fourier.Normalization.valueOf(block.parameters().get("normalization"));
        double spacing = number(block, "spacing"), order = number(block, "order");
        double offset = number(block, "offset"), bias = number(block, "bias");
        var input = source.input();
        var result = switch (family) {
            case "DCT" -> TrigonometricTransforms.dct(input, 0, type, norm);
            case "DST" -> TrigonometricTransforms.dst(input, 0, type, norm);
            default -> Hankel.fht(input.transpose(), spacing, order, offset, bias).transpose();
        };
        var host = context.execution().compute(result, source.bind(input));
        var coefficients = new RealCoefficients(host, source.sources(), source.sampleRate(), source.channels(), family, type,
                norm, spacing, order, offset, bias);
        return new Node(coefficients, null, List.of(), null);
    }

    static Node inverse(Workflow.Block block, Context context, WorkflowRun.Inputs inputs) {
        var transform = (RealCoefficients) inputs.get(0);
        var input = Tensor.input(transform.coefficients().descriptor());
        var result = switch (transform.family()) {
            case "DCT" -> TrigonometricTransforms.idct(input, 0, transform.transformType(), transform.normalization());
            case "DST" -> TrigonometricTransforms.idst(input, 0, transform.transformType(), transform.normalization());
            default -> Hankel.ifht(input.transpose(), transform.spacing(), transform.order(), transform.offset(), transform.bias()).transpose();
        };
        var restored = context.execution().compute(result, Map.of(input, transform.coefficients()));
        return WorkflowRun.stream(new WorkflowSignal.Samples(transform.sources(), transform.sampleRate(), restored));
    }

    private static Node plots(Context context, Map<Tensor, HostValue> bindings, Tensor hz, Tensor values, String title, String label) {
        var result = context.execution().compute(List.of(hz, values), bindings);
        return new Node(null, null, List.of(new Plot(title, result.getFirst().toDoubleArray(), WorkflowSignal.amplitudes(result.getLast()),
                "Frequency (Hz)", label)), null);
    }
}
