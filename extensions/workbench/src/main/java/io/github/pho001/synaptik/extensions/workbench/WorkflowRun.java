package io.github.pho001.synaptik.extensions.workbench;

import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.extensions.workbench.NotebookDisplay.Audio;
import io.github.pho001.synaptik.extensions.workbench.NotebookDisplay.Figure;
import io.github.pho001.synaptik.extensions.workbench.NotebookDisplay.MetricRow;
import io.github.pho001.synaptik.extensions.workbench.NotebookDisplay.PlotLines;
import io.github.pho001.synaptik.extensions.workbench.NotebookDisplay.SignalMetrics;
import io.github.pho001.synaptik.extensions.workbench.NotebookDisplay.SpectrumComparison;
import io.github.pho001.synaptik.extensions.workbench.WorkflowSignal.SpectrumMethod;
import io.github.pho001.synaptik.extensions.workbench.WorkflowValue.Frequency;
import io.github.pho001.synaptik.extensions.workbench.WorkflowValue.Lag;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.signal.Kalman;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.shape.Dimension;
import java.io.IOException;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.function.Consumer;

final class WorkflowRun {
    private WorkflowRun() {}

    record Node(WorkflowValue value, PlotLines inputSpectrum, List<Figure> figures, String error,
                Map<String, WorkflowValue> outlets, boolean trainingStopped, WorkflowText.Generation generation,
                int failedInput) {
        Node(WorkflowValue value, PlotLines inputSpectrum, List<Figure> figures, String error) {
            this(value, inputSpectrum, figures, error, Map.of());
        }

        Node(WorkflowValue value, PlotLines inputSpectrum, List<Figure> figures, String error,
             Map<String, WorkflowValue> outlets) {
            this(value, inputSpectrum, figures, error, outlets, false);
        }

        Node(WorkflowValue value, PlotLines inputSpectrum, List<Figure> figures, String error,
             Map<String, WorkflowValue> outlets, boolean trainingStopped) {
            this(value, inputSpectrum, figures, error, outlets, trainingStopped, null);
        }

        Node(WorkflowValue value, PlotLines inputSpectrum, List<Figure> figures, String error,
             Map<String, WorkflowValue> outlets, boolean trainingStopped, WorkflowText.Generation generation) {
            this(value, inputSpectrum, figures, error, outlets, trainingStopped, generation, -1);
        }

        SignalOutput samples() { return value instanceof SignalOutput output ? output : null; }
        Lag lag() { return value instanceof Lag lag ? lag : null; }

        Node atOutput(String id) {
            return outlets.isEmpty() ? this : new Node(outlets.get(id), null, List.of(), null);
        }

        Workflow.Type outputType() { return value == null ? null : value.type(); }

        static Node failed(Exception error, PlotLines spectrum) {
            var message = error.getMessage() == null ? error.getClass().getSimpleName() : error.getMessage();
            return new Node(null, spectrum, List.of(), message, Map.of(), false, null,
                    error instanceof InputMismatch input ? input.port : -1);
        }
    }

    @SuppressWarnings("serial")
    static final class InputMismatch extends IllegalArgumentException {
        private final int port;

        InputMismatch(int port, TensorDescriptor expected, TensorDescriptor actual) {
            this(port, "Expected " + describe(expected) + ", got " + describe(actual) + ".");
        }

        InputMismatch(int port, String message) {
            super(message);
            this.port = port;
        }

        private static String describe(TensorDescriptor descriptor) {
            return descriptor.dataType() + " " + descriptor.shape().toString().replaceFirst("^Shape", "");
        }
    }

    static void validateTensor(int port, TensorDescriptor expected, TensorDescriptor actual, Map<Dimension, Long> fixed) {
        var target = expected.shape();
        var supplied = actual.shape();
        if (!expected.hasSameElementType(actual) || target.isRanked() && target.rank() != supplied.rank())
            throw new InputMismatch(port, expected, actual);
        if (!target.isRanked()) return;
        for (int i = 0; i < target.rank(); i++) {
            var axis = target.dimension(i);
            long extent = axis.staticSize().orElse(fixed.getOrDefault(axis, -1L));
            if (extent >= 0 && supplied.dimension(i).staticSize().orElse(-1) != extent)
                throw new InputMismatch(port, expected, actual);
        }
    }

    record TrainResult(Node node, String targetParameter) {
        io.github.pho001.synaptik.execution.run.RunCheckpoint checkpoint() {
            return ((WorkflowValue.Checkpoint) node.atOutput("checkpoint").value()).run();
        }
    }

    record SignalOutput(WorkflowSignal.Samples signal, byte[] wav) implements WorkflowValue {
        @Override public Workflow.Type type() { return signal.type(); }
    }

    @FunctionalInterface
    interface Operation {
        Node run(Workflow.Block block, Context context, Node[] inputs) throws Exception;
    }

    interface Observer {
        Observer NONE = new Observer() {};

        default void checkCancelled() {}
        default void blockStarted(Workflow.Block block) {}
        default void trainingStarted(Workflow.Block block, WorkflowLearning.LiveLoss loss) {}
        default void blockFinished(Workflow.Block block, Node result) {}
    }

    record Context(Execution execution, Path base, Workflow.Snapshot graph, Map<WorkflowSignal.Samples, PlotLines> welchSpectra,
                   Set<Path> ancestors, Map<Path, Workflow.Snapshot> subworkflows, Consumer<String> progress,
                   Map<String, TrainResult> lastTraining, Observer observer) {
        PlotLines spectrum(WorkflowSignal.Samples signal, SpectrumMethod method) {
            if (method == SpectrumMethod.WELCH)
                return welchSpectra.computeIfAbsent(signal, source -> WorkflowSignal.spectrum(execution, source, method));
            return WorkflowSignal.spectrum(execution, signal, method);
        }
    }

    static Map<String, Node> evaluate(Workflow.Snapshot graph, Path base, Map<String, Node> cached) {
        return evaluate(graph, base, cached, message -> {}, Map.of());
    }

    static Map<String, Node> evaluate(Workflow.Snapshot graph, Path base, Map<String, Node> cached,
                                      Consumer<String> progress, Map<String, TrainResult> lastTraining) {
        return evaluate(graph, base, cached, progress, lastTraining, Observer.NONE);
    }

    static Map<String, Node> evaluate(Workflow.Snapshot graph, Path base, Map<String, Node> cached,
                                      Consumer<String> progress, Map<String, TrainResult> lastTraining, Observer observer) {
        observer.checkCancelled();
        if (graph.blocks().stream().allMatch(block -> cached.containsKey(block.id()))) return new LinkedHashMap<>(cached);
        try (var runtime = Runtimes.open()) {
            return evaluate(new Context(Execution.on(runtime), base, graph, new HashMap<>(), Set.of(), new HashMap<>(),
                    progress, lastTraining, observer), cached);
        }
    }

    static Map<String, Node> evaluate(Context context, Map<String, Node> cached) {
        var graph = context.graph();
        var results = new LinkedHashMap<>(cached);
        var pending = new ArrayList<>(graph.blocks().stream().filter(block -> !results.containsKey(block.id())).toList());
        while (!pending.isEmpty()) {
            context.observer().checkCancelled();
            var ready = pending.stream().filter(block -> graph.wires().stream()
                    .filter(wire -> wire.to().equals(block.id())).allMatch(wire -> results.containsKey(wire.from())))
                    .findFirst().orElseThrow(() -> new IllegalArgumentException("Workflow connections must be acyclic."));
            pending.remove(ready);
            try {
                var inputs = new Node[ready.kind().inputs.size()];
                for (var wire : graph.wires()) {
                    if (wire.to().equals(ready.id())) inputs[wire.input()] = results.get(wire.from()).atOutput(wire.output());
                }
                if (ready.kind() == WorkflowCatalog.TRAIN
                        && (!ready.file().isBlank() || context.lastTraining().containsKey(ready.id()))) inputs[0] = null;
                for (int i = 0; i < inputs.length; i++) {
                    if (inputs[i] != null && inputs[i].error() != null)
                        throw new IllegalArgumentException("An upstream block could not run.");
                    var port = ready.kind().inputs.get(i);
                    if (inputs[i] == null && port.required())
                        throw new IllegalArgumentException("Connect the " + port.name() + " input.");
                    if (inputs[i] != null && inputs[i].value() == null)
                        throw new IllegalArgumentException("The selected upstream output did not produce a value.");
                    if (inputs[i] != null && !port.type().accepts(inputs[i].outputType()))
                        throw new IllegalArgumentException("The " + port.name() + " input requires " + port.type().label + ".");
                }
                context.observer().blockStarted(ready);
                var result = ready.kind().operation.run(ready, context, inputs);
                if (result.error() == null) {
                    for (var port : ready.kind().outputs) {
                        if ((port.required() || result.atOutput(port.id()).value() != null)
                                && !port.type().accepts(result.atOutput(port.id()).outputType()))
                            throw new IllegalStateException("The " + port.name() + " output requires " + port.type().label + ".");
                    }
                }
                results.put(ready.id(), result);
            } catch (java.util.concurrent.CancellationException cancelled) {
                throw cancelled;
            } catch (Exception error) {
                results.put(ready.id(), Node.failed(error, null));
            }
            var result = results.get(ready.id());
            context.observer().blockFinished(ready, result);
            if (result.trainingStopped()) break;
        }
        return results;
    }

    static Node readAudio(Workflow.Block block, Context context, Node[] inputs) throws Exception {
        if (block.file().isBlank()) throw new IllegalArgumentException("Choose or record a WAV.");
        var signal = WorkflowSignal.read(context.base().resolve(block.file()));
        var channels = block.parameters().get("channels");
        if (!channels.equals("Auto") && !channels.equals(signal.channels() == 1 ? "Mono" : "Stereo"))
            throw new IllegalArgumentException("Set Channels to match the WAV or select Auto.");
        return audio(signal, "Original audio", true);
    }

    static Node resample(Workflow.Block block, Context context, Node[] inputs) {
        int rate = Integer.parseInt(block.parameters().get("sampleRate"));
        var signal = WorkflowSignal.resample(context.execution(), inputs[0].samples().signal(), rate);
        return new Node(new SignalOutput(signal, null), null, List.of(), null);
    }

    static Node delay(Workflow.Block block, Context context, Node[] inputs) {
        int samples = Integer.parseInt(block.parameters().get("samples"));
        return stream(WorkflowSignal.delay(context.execution(), inputs[0].samples().signal(), samples));
    }

    static Node correlation(Workflow.Block block, Context context, Node[] inputs) {
        int maxLag = Integer.parseInt(block.parameters().get("maxLag"));
        var estimate = WorkflowSignal.correlate(context.execution(), inputs[0].samples().signal(), inputs[1].samples().signal(), maxLag);
        return new Node(estimate.lag(), null, List.of(estimate.plot()), null);
    }

    static Node alignSignals(Workflow.Block block, Context context, Node[] inputs) {
        var a = inputs[0].samples().signal();
        var b = inputs[1].samples().signal();
        var lag = inputs[2] == null ? new Lag(Integer.parseInt(block.parameters().get("lagSamples")), a.sampleRate()) : inputs[2].lag();
        var aligned = WorkflowSignal.align(context.execution(), a, b, lag);
        return new Node(null, null, List.of(), null, Map.of(
                "a", new SignalOutput(aligned.getFirst(), null), "b", new SignalOutput(aligned.getLast(), null)));
    }

    static Node gain(Workflow.Block block, Context context, Node[] inputs) {
        return stream(WorkflowSignal.gain(context.execution(), inputs[0].samples().signal(),
                Double.parseDouble(block.parameters().get("gainDb"))));
    }

    static Node mix(Workflow.Block block, Context context, Node[] inputs) {
        return stream(WorkflowSignal.mix(context.execution(), inputs[0].samples().signal(), inputs[1].samples().signal(),
                Double.parseDouble(block.parameters().get("balance")) / 100));
    }

    static Node difference(Workflow.Block block, Context context, Node[] inputs) {
        var signal = WorkflowSignal.difference(context.execution(), inputs[0].samples().signal(), inputs[1].samples().signal());
        return new Node(new SignalOutput(signal, null), null, WorkflowSignal.waveforms(signal), null);
    }

    static Node signalMetrics(Workflow.Block block, Context context, Node[] inputs) {
        var reference = inputs[3] == null ? null : inputs[3].samples().signal();
        boolean detail = reference != null || block.parameters().get("view").equals("Detailed");
        var rows = new ArrayList<MetricRow>();
        var wires = context.graph().wires().stream().filter(wire -> wire.to().equals(block.id()) && wire.input() < 3)
                .sorted(Comparator.comparingInt(Workflow.Wire::input)).toList();
        for (var wire : wires) {
            var signal = inputs[wire.input()].samples().signal();
            var source = context.graph().blocks().stream().filter(candidate -> candidate.id().equals(wire.from()))
                    .findFirst().orElseThrow().kind();
            var label = block.kind().inputs.get(wire.input()).name() + " · " + source.label;
            if (source.outputs.size() > 1) label += " · " + source.outputPort(wire.output()).name();
            var input = signal.input();
            var outputs = new ArrayList<>(List.of(WorkflowBasic.rms(input, 0), input.abs().max(0)));
            if (detail) {
                outputs.add(input.mean(0));
                outputs.add(input.abs().greaterOrEqual(Tensor.scalar(ScalarValue.float64(WorkflowBasic.number(block, "clip"))))
                        .cast(DataType.INT64).sum(0));
            }
            var bindings = new HashMap<>(signal.bind(input));
            if (reference != null) {
                if (!signal.shape().equals(reference.shape()) || signal.sampleRate() != reference.sampleRate())
                    throw new IllegalArgumentException("Match channels, frame count and sample rate with the clean reference for SNR.");
                var ref = reference.input();
                bindings.put(ref, reference.hostSamples());
                outputs.add(WorkflowBasic.rms(ref, 0).log().sub(WorkflowBasic.rms(input.sub(ref), 0).log()).mul(20 / Math.log(10)));
            }
            var values = context.execution().compute(outputs, bindings);
            var rmsValues = values.getFirst().toDoubleArray();
            var peaks = values.get(1).toDoubleArray();
            var dc = detail ? values.get(2).toDoubleArray() : null;
            var clipped = detail ? values.get(3).toLongArray() : null;
            var snr = reference == null ? null : values.get(4).toDoubleArray();
            var channels = signal.channelNames();
            for (int channel = 0; channel < signal.channels(); channel++) {
                var name = signal.channels() == 1 ? label : label + " · " + channels.get(channel);
                rows.add(new MetricRow(name, rmsValues[channel], peaks[channel], detail ? dc[channel] : Double.NaN,
                        detail ? clipped[channel] : 0, snr == null ? Double.NaN : snr[channel]));
            }
        }
        return new Node(null, null, List.of(new SignalMetrics(rows, detail, reference != null)), null);
    }

    static Node split(Workflow.Block block, Context context, Node[] inputs) {
        var channels = WorkflowSignal.split(context.execution(), inputs[0].samples().signal());
        return new Node(null, null, List.of(), null, Map.of(
                "left", new SignalOutput(channels.getFirst(), null), "right", new SignalOutput(channels.getLast(), null)));
    }

    static Node join(Workflow.Block block, Context context, Node[] inputs) {
        return stream(WorkflowSignal.join(context.execution(), inputs[0].samples().signal(), inputs[1].samples().signal()));
    }

    static Node stream(WorkflowSignal.Samples signal) {
        return new Node(new SignalOutput(signal, null), null, List.of(), null);
    }

    static Node spectrum(Workflow.Block block, Context context, Node[] inputs) {
        var method = SpectrumMethod.valueOf(block.parameters().get("method"));
        var source = inputs[0].samples().signal();
        var options = WorkflowSpectrumOptions.read(block);
        var plot = options.equals(WorkflowSpectrumOptions.DEFAULT) ? context.spectrum(source, method)
                : WorkflowSignal.spectrum(context.execution(), source, method, options);
        return new Node(null, null, List.of(plot), null);
    }

    static Node spectrumComparison(Workflow.Block block, Context context, Node[] inputs) {
        var source = inputs[0].samples().signal();
        var comparison = new SpectrumComparison(context.spectrum(source, SpectrumMethod.WELCH),
                context.spectrum(source, SpectrumMethod.PERIODOGRAM), context.spectrum(source, SpectrumMethod.FFT_AMPLITUDE));
        return new Node(null, null, List.of(comparison), null);
    }

    static Node waveform(Workflow.Block block, Context context, Node[] inputs) {
        return new Node(null, null, WorkflowSignal.waveforms(inputs[0].samples().signal()), null);
    }

    static Node spectrogram(Workflow.Block block, Context context, Node[] inputs) {
        return new Node(null, null, WorkflowSignal.spectrograms(context.execution(), inputs[0].samples().signal(),
                WorkflowSpectrumOptions.read(block), WorkflowBasic.number(block, "lowDb"), WorkflowBasic.number(block, "highDb")), null);
    }

    static Node notch(Workflow.Block block, Context context, Node[] inputs) {
        var stereo = inputs[0].samples().signal();
        var plot = context.spectrum(stereo, SpectrumMethod.WELCH);
        try {
            double frequency = inputs[1] == null ? block.frequency() : ((Frequency) inputs[1].value()).hertz();
            var filtered = WorkflowSignal.notch(context.execution(), stereo, frequency, block.quality());
            return new Node(new SignalOutput(filtered, null), plot, List.of(), null);
        } catch (IllegalArgumentException error) {
            return Node.failed(error, plot);
        }
    }

    static Node wiener(Workflow.Block block, Context context, Node[] inputs) {
        var filtered = WorkflowSignal.wiener(context.execution(), inputs[0].samples().signal(), inputs[1].samples().signal());
        return new Node(new SignalOutput(filtered, null), null, List.of(), null);
    }

    static Node localWiener(Workflow.Block block, Context context, Node[] inputs) {
        int window = Integer.parseInt(block.parameters().get("window"));
        var filtered = WorkflowSignal.localWiener(context.execution(), inputs[0].samples().signal(), window);
        return new Node(new SignalOutput(filtered, null), null, List.of(), null);
    }

    static Node median(Workflow.Block block, Context context, Node[] inputs) {
        int window = Integer.parseInt(block.parameters().get("window"));
        var filtered = WorkflowSignal.median(context.execution(), inputs[0].samples().signal(), window);
        return new Node(new SignalOutput(filtered, null), null, List.of(), null);
    }

    static Node savitzkyGolay(Workflow.Block block, Context context, Node[] inputs) {
        var options = block.parameters();
        var filtered = WorkflowSignal.savitzkyGolay(context.execution(), inputs[0].samples().signal(),
                Integer.parseInt(options.get("window")), Integer.parseInt(options.get("order")),
                Integer.parseInt(options.get("derivative")));
        return new Node(new SignalOutput(filtered, null), null, List.of(), null);
    }

    static Node kalmanFilter(Workflow.Block block, Context context, Node[] inputs) {
        return kalman(block, context, inputs[0].samples().signal(), false);
    }

    static Node kalmanSmoother(Workflow.Block block, Context context, Node[] inputs) {
        return kalman(block, context, inputs[0].samples().signal(), true);
    }

    private static Node kalman(Workflow.Block block, Context context, WorkflowSignal.Samples source, boolean smooth) {
        var options = block.parameters();
        double process = Double.parseDouble(options.get("processVariance"));
        double measurement = Double.parseDouble(options.get("measurementVariance"));
        double initial = Double.parseDouble(options.get("initialVariance"));
        var input = source.input();
        var estimate = smooth ? Kalman.smooth(input, 0, process, measurement, initial)
                : Kalman.filter(input, 0, process, measurement, initial);
        var values = context.execution().compute(estimate.state(), source.bind(input)).toDoubleArray();
        return stream(source.withValues(values));
    }

    static Node compare(Workflow.Block block, Context context, Node[] inputs) {
        return new Node(null, null, WorkflowSignal.compare(context.execution(), inputs[0].samples().signal(),
                inputs[1].samples().signal()), null);
    }

    static Node alignment(Workflow.Block block, Context context, Node[] inputs) {
        return new Node(null, null, List.of(WorkflowSignal.alignment(inputs[0].samples().signal(),
                inputs[1].samples().signal(), inputs[2].samples().signal())), null);
    }

    static Node playOutput(Workflow.Block block, Context context, Node[] inputs) throws IOException {
        return audio(inputs[0].samples().signal(), "Output audio", true);
    }

    static Node playLegacy(Workflow.Block block, Context context, Node[] inputs) throws IOException {
        return audio(inputs[0].samples().signal(), "Playback", false);
    }

    static Node exportWav(Workflow.Block block, Context context, Node[] inputs) throws IOException {
        var stereo = inputs[0].samples().signal();
        return new Node(new SignalOutput(stereo, WorkflowSignal.encode(stereo)), null, List.of(), null);
    }

    private static Node audio(WorkflowSignal.Samples stereo, String title, boolean showWaveform) throws java.io.IOException {
        var wav = WorkflowSignal.encode(stereo);
        var player = new Audio(title, wav);
        var figures = new ArrayList<Figure>();
        figures.add(player);
        if (showWaveform) figures.addAll(WorkflowSignal.waveforms(stereo));
        return new Node(new SignalOutput(stereo, wav), null, figures, null);
    }
}
