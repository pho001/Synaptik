package io.github.pho001.synaptik.extensions.workbench.workflow;

import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.extensions.workbench.ui.Figure.Plot;
import io.github.pho001.synaptik.extensions.workbench.ui.Figure.ValuesTable;
import io.github.pho001.synaptik.extensions.workbench.ui.Figure;
import io.github.pho001.synaptik.extensions.workbench.workflow.WorkflowCatalog.Parameter;
import io.github.pho001.synaptik.extensions.workbench.workflow.WorkflowRun.Context;
import io.github.pho001.synaptik.extensions.workbench.workflow.WorkflowRun.Node;
import io.github.pho001.synaptik.extensions.workbench.workflow.WorkflowRun.SignalOutput;
import io.github.pho001.synaptik.extensions.workbench.workflow.WorkflowValue.Filter;
import io.github.pho001.synaptik.signal.Convolution;
import io.github.pho001.synaptik.signal.Equiripple;
import io.github.pho001.synaptik.signal.Filters;
import io.github.pho001.synaptik.signal.FirDesign;
import io.github.pho001.synaptik.signal.Fourier;
import io.github.pho001.synaptik.signal.Iir;
import io.github.pho001.synaptik.signal.IirDesign;
import io.github.pho001.synaptik.signal.SignalBoundary;
import io.github.pho001.synaptik.signal.Splines;
import io.github.pho001.synaptik.signal.Waveforms;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.io.IOException;
import java.nio.file.Files;
import java.util.ArrayList;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.stream.IntStream;

import static io.github.pho001.synaptik.extensions.workbench.workflow.WorkflowBasic.integer;
import static io.github.pho001.synaptik.extensions.workbench.workflow.WorkflowBasic.number;

final class WorkflowFilters {
    static final List<Parameter> DESIGN = designParameters();

    private WorkflowFilters() {}

    private static List<Parameter> designParameters() {
        var fields = new ArrayList<>(List.of(
                Parameter.select("strategy", "Design", "Window FIR", "Least squares FIR", "Equiripple FIR", "SOS design", "FIR file", "SOS file"),
                Parameter.integer("rate", "Sample rate (Hz)", 16000, 1, 1 << 24)));
        for (var field : WorkflowFir.PARAMETERS) {
            fields.add(field.when(options -> field.enabled().test(options) && switch (field.id()) {
                case "mode", "cutoffHz", "upperHz" -> window(options) || sos(options);
                case "taps" -> window(options) || bands(options);
                default -> window(options);
            }));
        }
        for (var field : WorkflowIir.PARAMETERS) {
            if (fields.stream().noneMatch(known -> known.id().equals(field.id())) && !field.id().equals("phase"))
                fields.add(field.when(options -> sos(options) && field.enabled().test(options)));
        }
        fields.add(Parameter.text("bands", "Band edges (Hz)", "0 900 1100 8000").when(WorkflowFilters::bands));
        fields.add(Parameter.text("desired", "Band gains", "1 0").when(WorkflowFilters::bands));
        fields.add(Parameter.text("weights", "Band weights", "1 1").when(WorkflowFilters::bands));
        fields.add(Parameter.text("path", "Coefficients file", "").when(p -> p.get("strategy").endsWith("file")));
        return List.copyOf(fields);
    }

    private static boolean window(Map<String, String> options) { return options.get("strategy").equals("Window FIR"); }
    private static boolean sos(Map<String, String> options) { return options.get("strategy").equals("SOS design"); }
    private static boolean bands(Map<String, String> options) {
        var strategy = options.get("strategy");
        return strategy.equals("Least squares FIR") || strategy.equals("Equiripple FIR");
    }

    static Node convolution(Workflow.Block block, Context context, WorkflowRun.Inputs inputs) {
        var a = inputs.signal(0);
        var b = inputs.signal(1);
        if (a.sampleRate() != b.sampleRate() || (b.channels() != 1 && a.channels() != b.channels()))
            throw new IllegalArgumentException("Match sample rates and use a mono kernel or one kernel per channel.");
        var mode = Convolution.Mode.valueOf(block.parameters().get("mode"));
        var method = block.parameters().get("method");
        if (mode == Convolution.Mode.FULL && a.frames() + (long) b.frames() - 1 > WorkflowSignal.maxAudioFrames(a.channels()))
            throw new IllegalArgumentException("The full convolution would exceed the signal size limit.");
        var input = a.input();
        var kernel = b.input();
        var result = Tensor.stack(1, IntStream.range(0, a.channels()).mapToObj(channel -> {
            var x = input.select(1, channel);
            var h = kernel.select(1, b.channels() == 1 ? 0 : channel);
            return method.equals("Overlap-add") ? Convolution.overlapAddNd(x, h, mode, 0)
                    : Convolution.convolve(x, h, mode, Convolution.Method.valueOf(method));
        }).toArray(Tensor[]::new));
        var values = context.execution().compute(result, Map.of(input, a.hostSamples(), kernel, b.hostSamples()));
        var paths = new HashSet<>(a.sources());
        paths.addAll(b.sources());
        return WorkflowRun.stream(new WorkflowSignal.Samples(paths, a.sampleRate(), values));
    }

    static Node whittaker(Workflow.Block block, Context context, WorkflowRun.Inputs inputs) {
        var source = inputs.signal(0);
        var input = source.input();
        var weights = WorkflowParameters.numbers(block.parameters().get("weights"));
        int order = integer(block, "order");
        boolean auto = block.parameters().get("mode").equals("Automatic");
        var channels = new Tensor[source.channels()];
        var outputs = new ArrayList<Tensor>();
        for (int channel = 0; channel < channels.length; channel++) {
            var samples = input.select(1, channel);
            if (auto) {
                var result = Splines.whittakerHendersonAuto(samples, order, weights);
                channels[channel] = result.signal();
                outputs.add(result.penalty());
            } else channels[channel] = Splines.whittakerHenderson(samples, number(block, "penalty"), order, weights);
        }
        outputs.addFirst(Tensor.stack(1, channels));
        var values = context.execution().compute(outputs, source.bind(input));
        var signal = source.withValues(values.getFirst());
        var figures = new ArrayList<>(WorkflowSignal.waveforms(signal));
        if (auto) {
            var rows = IntStream.range(0, channels.length).mapToObj(i -> List.of(source.channelNames().get(i),
                    WorkflowBasic.format(values.get(i + 1).toDoubleArray()[0]))).toList();
            figures.addFirst(new ValuesTable("Selected penalty", List.of("Channel", "Penalty"), rows));
        }
        return new Node(new SignalOutput(signal, null), null, figures, null);
    }

    static Node design(Workflow.Block block, Context context, WorkflowRun.Inputs inputs) throws IOException {
        var options = block.parameters();
        int rate = integer(block, "rate");
        var strategy = options.get("strategy");
        boolean sections = strategy.startsWith("SOS");
        Tensor coefficients;
        if (window(options)) coefficients = WorkflowFir.coefficients(options, rate);
        else if (sos(options)) coefficients = WorkflowIir.sections(options, rate);
        else if (bands(options)) {
            var edges = WorkflowParameters.numbers(options.get("bands"));
            var gains = WorkflowParameters.numbers(options.get("desired"));
            var weights = WorkflowParameters.numbers(options.get("weights"));
            int taps = integer(block, "taps");
            if (strategy.equals("Equiripple FIR"))
                coefficients = Equiripple.design(taps, edges, gains, weights, rate, Equiripple.Type.BAND_PASS);
            else {
                var endpoints = new double[2 * gains.length];
                for (int i = 0; i < gains.length; i++) endpoints[2 * i] = endpoints[2 * i + 1] = gains[i];
                coefficients = FirDesign.leastSquares(taps, edges, endpoints, weights, rate);
            }
        } else {
            if (options.get("path").isBlank()) throw new IllegalArgumentException("Enter a coefficients file path.");
            var path = context.base().resolve(options.get("path"));
            if (!Files.isRegularFile(path) || Files.size(path) > 65_536) throw new IOException("Choose a text coefficients file up to 64 KiB.");
            var entries = WorkflowParameters.numbers(Files.readString(path));
            if (sections && (entries.length == 0 || entries.length % 6 != 0))
                throw new IllegalArgumentException("A SOS file must contain rows of six coefficients.");
            coefficients = WorkflowParameters.vector(entries);
            if (sections) coefficients = coefficients.reshape(entries.length / 6, 6);
        }
        long length = coefficients.descriptor().shape().dimension(0).staticSize().orElseThrow();
        int impulseLength = sections ? 512 : Math.toIntExact(length);
        int fftSize = (int) Fourier.nextFastLen(Math.max(2048, length));
        var hz = Fourier.rfftfreq(fftSize, 1.0 / rate);
        var magnitude = sections ? WorkflowIir.magnitude(coefficients, hz, rate) : Filters.firMagnitudeResponse(coefficients, fftSize);
        var db = magnitude.maximum(1e-8).log().mul(20 / Math.log(10));
        var outputs = sections ? List.of(coefficients,
                Iir.sosFilter(Waveforms.unitImpulse(Shape.of(impulseLength), DataType.FLOAT64, 0), coefficients), hz, db)
                : List.of(coefficients, hz, db);
        var values = context.execution().compute(outputs, Map.of());
        return new Node(new Filter(values.getFirst(), rate, sections), null,
                response(sections ? values.subList(1, 4) : values, rate, impulseLength), null);
    }

    static Node apply(Workflow.Block block, Context context, WorkflowRun.Inputs inputs) {
        var source = inputs.signal(0);
        var filter = (Filter) inputs.get(1);
        if (source.sampleRate() != filter.sampleRate()) throw new IllegalArgumentException("Match the filter and signal sample rates.");
        var input = source.input();
        var coefficients = Tensor.input(filter.coefficients().descriptor());
        boolean zeroPhase = zeroPhase(block);
        var filtered = filter.sections() ? WorkflowIir.apply(input, coefficients, zeroPhase)
                : direct(input, coefficients, WorkflowParameters.vector(1), zeroPhase);
        var values = context.execution().compute(filtered, Map.of(input, source.hostSamples(), coefficients, filter.coefficients()));
        return WorkflowRun.stream(source.withValues(values));
    }

    static Node peak(Workflow.Block block, Context context, WorkflowRun.Inputs inputs) {
        var source = inputs.signal(0);
        return resonator(block, context, source, IirDesign.peak(number(block, "frequency"), number(block, "quality"), source.sampleRate()));
    }

    static Node comb(Workflow.Block block, Context context, WorkflowRun.Inputs inputs) {
        var source = inputs.signal(0);
        double spacing = number(block, "frequency");
        if (source.sampleRate() / spacing > 4096) throw new IllegalArgumentException("Choose a spacing that gives a comb delay of at most 4096 samples.");
        return resonator(block, context, source, IirDesign.comb(spacing, number(block, "quality"), source.sampleRate(),
                block.parameters().get("mode").equals("Notches"), block.parameters().get("dc").equals("Pass")));
    }

    private static Node resonator(Workflow.Block block, Context context, WorkflowSignal.Samples source,
                                   io.github.pho001.synaptik.signal.TransferFunction.Discrete filter) {
        var input = source.input();
        boolean zero = zeroPhase(block);
        var filtered = direct(input, filter.numerator(), filter.denominator(), zero);
        var frequency = Fourier.rfftfreq(2048, 1.0 / source.sampleRate());
        var gain = filter.frequencyResponse(frequency).magnitude().maximum(1e-8).log().mul((zero ? 40 : 20) / Math.log(10));
        var values = context.execution().compute(List.of(filtered, frequency, gain), source.bind(input));
        return new Node(new SignalOutput(source.withValues(values.getFirst()), null), null,
                List.of(new Plot("Frequency response", values.get(1).toDoubleArray(), values.get(2).toDoubleArray(), "Frequency (Hz)", "Gain (dB)")), null);
    }

    private static boolean zeroPhase(Workflow.Block block) { return block.parameters().get("phase").equals("Zero phase"); }

    private static Tensor direct(Tensor input, Tensor numerator, Tensor denominator, boolean zeroPhase) {
        var type = input.descriptor().dataType();
        numerator = numerator.cast(type);
        denominator = denominator.cast(type);
        if (!zeroPhase) return Iir.directFilter(input, numerator, denominator, 0);
        long length = input.descriptor().shape().dimension(0).staticSize().orElseThrow();
        long taps = numerator.descriptor().shape().dimension(0).staticSize().orElseThrow();
        return Iir.directFilterZeroPhase(input, numerator, denominator, 0, SignalBoundary.ANTISYMMETRIC_REFLECT,
                Math.min(length - 1, 3 * taps));
    }

    private static List<Figure> response(List<HostValue> values, double rate, int length) {
        var time = IntStream.range(0, length).mapToDouble(i -> 1000.0 * i / rate).toArray();
        return List.of(new Plot("Impulse response", time, values.getFirst().toDoubleArray(), "Time (ms)", "Amplitude"),
                new Plot("Frequency response", values.get(1).toDoubleArray(), values.get(2).toDoubleArray(), "Frequency (Hz)", "Gain (dB)"));
    }
}
