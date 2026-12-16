package io.github.pho001.synaptik.extensions.workbench.workflow;

import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.extensions.workbench.ui.Figure.Audio;
import io.github.pho001.synaptik.extensions.workbench.ui.Figure.MetricRow;
import io.github.pho001.synaptik.extensions.workbench.ui.Figure.PlotLines;
import io.github.pho001.synaptik.extensions.workbench.ui.Figure.SignalMetrics;
import io.github.pho001.synaptik.extensions.workbench.ui.Figure.SpectrumComparison;
import io.github.pho001.synaptik.extensions.workbench.ui.Figure;
import io.github.pho001.synaptik.extensions.workbench.workflow.WorkflowSignal.SpectrumMethod;
import io.github.pho001.synaptik.extensions.workbench.workflow.WorkflowValue.Frequency;
import io.github.pho001.synaptik.extensions.workbench.workflow.WorkflowValue.Lag;
import io.github.pho001.synaptik.runtime.DeviceRuntime;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.signal.Kalman;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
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
import java.util.function.Supplier;

final class WorkflowRun {
    private WorkflowRun() {}

    record Node(WorkflowValue value, PlotLines inputSpectrum, List<Figure> figures, String error,
                Map<String, WorkflowValue> outlets, boolean trainingStopped, WorkflowText.Generation generation,
                int failedInput, Map<String, List<Figure>> outletFigures) {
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
            this(value, inputSpectrum, figures, error, outlets, trainingStopped, generation, -1, Map.of());
        }

        static Node withPreviews(String primaryPort, Map<String, WorkflowValue> outlets, List<Figure> figures,
                                 Map<String, List<Figure>> outletFigures) {
            return new Node(outlets.get(primaryPort), null, List.copyOf(figures), null, Map.copyOf(outlets), false, null, -1, Map.copyOf(outletFigures));
        }

        SignalOutput samples() { return value instanceof SignalOutput output ? output : null; }
        Lag lag() { return value instanceof Lag lag ? lag : null; }

        WorkflowValue output(String id) { return outlets.isEmpty() ? value : outlets.get(id); }

        Node atOutput(String id) {
            return outlets.isEmpty() ? this : new Node(outlets.get(id), null, outletFigures.getOrDefault(id, List.of()), null);
        }

        static Node failed(Exception error, PlotLines spectrum) {
            var message = error.getMessage() == null ? error.getClass().getSimpleName() : error.getMessage();
            return new Node(null, spectrum, List.of(), message, Map.of(), false, null,
                    error instanceof InputMismatch input ? input.port : -1, Map.of());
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

    static void validateTensor(int port, TensorDescriptor expected, TensorDescriptor actual) {
        var target = expected.shape();
        var supplied = actual.shape();
        if (!expected.hasSameElementType(actual) || target.isRanked() && target.rank() != supplied.rank())
            throw new InputMismatch(port, expected, actual);
        if (!target.isRanked()) return;
        for (int i = 0; i < target.rank(); i++) {
            long extent = target.dimension(i).staticSize().orElse(-1L);
            if (extent >= 0 && supplied.dimension(i).staticSize().orElse(-1) != extent)
                throw new InputMismatch(port, expected, actual);
        }
    }

    record TrainResult(Node node, String targetParameter) {
        io.github.pho001.synaptik.execution.run.RunCheckpoint checkpoint() {
            return ((WorkflowValue.Checkpoint) node.output("checkpoint")).run();
        }
    }

    record SignalOutput(WorkflowSignal.Samples signal, byte[] wav) implements WorkflowValue {
        @Override public Workflow.Type type() { return signal.type(); }
    }

    /** Inputs expose values to block implementations. Workflow boundaries can also forward the selected result's figures. */
    static final class Inputs {
        private final Node[] sources;
        private final String[] ports;

        Inputs(int size) { this(new Node[size]); }

        Inputs(Node... sources) {
            this.sources = sources;
            this.ports = new String[sources.length];
        }

        int size() { return sources.length; }

        WorkflowValue get(int index) {
            var source = sources[index];
            if (source == null) return null;
            return ports[index] == null ? source.value() : source.output(ports[index]);
        }

        WorkflowSignal.Samples signal(int index) { return ((SignalOutput) get(index)).signal(); }

        Node forward(int index) {
            return ports[index] == null ? sources[index] : sources[index].atOutput(ports[index]);
        }
    }

    @FunctionalInterface
    interface Operation {
        Node run(Workflow.Block block, Context context, Inputs inputs) throws Exception;
    }

    interface Observer {
        Observer NONE = new Observer() {};

        default void checkCancelled() {}
        default void blockStarted(Workflow.Block block) {}
        default void trainingStarted(Workflow.Block block, WorkflowLearning.LiveLoss loss) {}
        default void blockFinished(Workflow.Block block, Node result) {}
    }

    record Context(RuntimeConfiguration configuration, Supplier<Execution> executionSource, Path base, Workflow.Snapshot graph,
                   Map<WorkflowSignal.Samples, PlotLines> welchSpectra, Set<Path> ancestors,
                   Map<Path, Workflow.Snapshot> subworkflows, Consumer<String> progress,
                   Map<String, TrainResult> lastTraining, Observer observer) {
        Execution execution() { return executionSource.get(); }

        Path source(Workflow.Block block) {
            if (block.file().isBlank()) throw new IllegalArgumentException("Choose an input file.");
            return base.resolve(block.file()).normalize();
        }

        PlotLines spectrum(WorkflowSignal.Samples signal, SpectrumMethod method) {
            if (method == SpectrumMethod.WELCH)
                return welchSpectra.computeIfAbsent(signal, source -> WorkflowSignal.spectrum(execution(), source, method));
            return WorkflowSignal.spectrum(execution(), signal, method);
        }
    }

    static Map<String, Node> evaluate(Workflow.Snapshot graph, Path base, Map<String, Node> cached) {
        return evaluate(graph, base, cached, RuntimeConfiguration.defaults());
    }

    static Map<String, Node> evaluate(Workflow.Snapshot graph, Path base, Map<String, Node> cached,
                                      RuntimeConfiguration configuration) {
        return evaluate(graph, base, cached, message -> {}, Map.of(), Observer.NONE, configuration);
    }

    static Map<String, Node> evaluate(Workflow.Snapshot graph, Path base, Map<String, Node> cached,
                                      Consumer<String> progress, Map<String, TrainResult> lastTraining) {
        return evaluate(graph, base, cached, progress, lastTraining, Observer.NONE);
    }

    static Map<String, Node> evaluate(Workflow.Snapshot graph, Path base, Map<String, Node> cached,
                                      Consumer<String> progress, Map<String, TrainResult> lastTraining, Observer observer) {
        return evaluate(graph, base, cached, progress, lastTraining, observer, RuntimeConfiguration.defaults());
    }

    static Map<String, Node> evaluate(Workflow.Snapshot graph, Path base, Map<String, Node> cached,
                                      Consumer<String> progress, Map<String, TrainResult> lastTraining, Observer observer,
                                      RuntimeConfiguration configuration) {
        return evaluate(graph, base, cached, progress, lastTraining, observer, configuration, () -> Runtimes.open(configuration));
    }

    static Map<String, Node> evaluate(Workflow.Snapshot graph, Path base, Map<String, Node> cached,
                                      Consumer<String> progress, Map<String, TrainResult> lastTraining, Observer observer,
                                      RuntimeConfiguration configuration, Supplier<DeviceRuntime> open) {
        observer.checkCancelled();
        if (graph.blocks().stream().allMatch(block -> cached.containsKey(block.id()))) return new LinkedHashMap<>(cached);
        try (var execution = new RunExecution(open)) {
            return evaluate(new Context(configuration, execution, base, graph, new HashMap<>(), Set.of(), new HashMap<>(),
                    progress, lastTraining, observer), cached);
        }
    }

    private static final class RunExecution implements Supplier<Execution>, AutoCloseable {
        private final Supplier<DeviceRuntime> open;
        private Execution execution;
        private RuntimeException openFailure;

        RunExecution(Supplier<DeviceRuntime> open) { this.open = open; }

        @Override public Execution get() {
            if (openFailure != null) throw openFailure;
            if (execution == null) {
                try {
                    execution = Execution.on(open.get());
                } catch (RuntimeException failure) {
                    openFailure = failure;
                    throw failure;
                }
            }
            return execution;
        }

        @Override public void close() {
            if (execution != null) execution.runtime().close();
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
                var inputs = new Inputs(ready.kind().inputs.size());
                for (var wire : graph.wires()) {
                    if (!wire.to().equals(ready.id())) continue;
                    inputs.sources[wire.input()] = results.get(wire.from());
                    inputs.ports[wire.input()] = wire.output();
                }
                if (ready.kind() == WorkflowCatalog.TRAIN
                        && (!ready.file().isBlank() || context.lastTraining().containsKey(ready.id()))) inputs.sources[0] = null;
                for (int i = 0; i < inputs.size(); i++) {
                    var source = inputs.sources[i];
                    if (source != null && source.error() != null)
                        throw new IllegalArgumentException("An upstream block could not run.");
                    var port = ready.kind().inputs.get(i);
                    if (source == null && port.required())
                        throw new IllegalArgumentException("Connect the " + port.name() + " input.");
                    if (source == null) continue;
                    var value = inputs.get(i);
                    if (value == null)
                        throw new IllegalArgumentException("The selected upstream output did not produce a value.");
                    if (!port.type().accepts(value.type()))
                        throw new IllegalArgumentException("The " + port.name() + " input requires " + port.type().label + ".");
                }
                context.observer().blockStarted(ready);
                var result = ready.kind().operation.run(ready, context, inputs);
                if (result.error() == null) {
                    for (var port : ready.kind().outputs) {
                        var output = result.output(port.id());
                        if ((port.required() || output != null) && !port.type().accepts(output == null ? null : output.type()))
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

    static Node readAudio(Workflow.Block block, Context context, Inputs inputs) throws Exception {
        if (block.file().isBlank()) throw new IllegalArgumentException("Choose or record a WAV.");
        var signal = WorkflowSignal.read(context.base().resolve(block.file()));
        var channels = block.parameters().get("channels");
        if (!channels.equals("Auto") && !channels.equals(signal.channels() == 1 ? "Mono" : "Stereo"))
            throw new IllegalArgumentException("Set Channels to match the WAV or select Auto.");
        return audio(signal, "Original audio", true);
    }

    static Node resample(Workflow.Block block, Context context, Inputs inputs) {
        int rate = Integer.parseInt(block.parameters().get("sampleRate"));
        var signal = WorkflowSignal.resample(context.execution(), inputs.signal(0), rate);
        return new Node(new SignalOutput(signal, null), null, List.of(), null);
    }

    static Node delay(Workflow.Block block, Context context, Inputs inputs) {
        int samples = Integer.parseInt(block.parameters().get("samples"));
        return stream(WorkflowSignal.delay(context.execution(), inputs.signal(0), samples));
    }

    static Node correlation(Workflow.Block block, Context context, Inputs inputs) {
        int maxLag = Integer.parseInt(block.parameters().get("maxLag"));
        var estimate = WorkflowSignal.correlate(context.execution(), inputs.signal(0), inputs.signal(1), maxLag);
        return new Node(estimate.lag(), null, List.of(estimate.plot()), null);
    }

    static Node alignSignals(Workflow.Block block, Context context, Inputs inputs) {
        var a = inputs.signal(0);
        var b = inputs.signal(1);
        var lag = inputs.get(2) == null ? new Lag(Integer.parseInt(block.parameters().get("lagSamples")), a.sampleRate()) : ((Lag) inputs.get(2));
        var aligned = WorkflowSignal.align(context.execution(), a, b, lag);
        return new Node(null, null, List.of(), null, Map.of(
                "a", new SignalOutput(aligned.getFirst(), null), "b", new SignalOutput(aligned.getLast(), null)));
    }

    static Node gain(Workflow.Block block, Context context, Inputs inputs) {
        return stream(WorkflowSignal.gain(context.execution(), inputs.signal(0),
                Double.parseDouble(block.parameters().get("gainDb"))));
    }

    static Node mix(Workflow.Block block, Context context, Inputs inputs) {
        return stream(WorkflowSignal.mix(context.execution(), inputs.signal(0), inputs.signal(1),
                Double.parseDouble(block.parameters().get("balance")) / 100));
    }

    static Node difference(Workflow.Block block, Context context, Inputs inputs) {
        var signal = WorkflowSignal.difference(context.execution(), inputs.signal(0), inputs.signal(1));
        return new Node(new SignalOutput(signal, null), null, WorkflowSignal.waveforms(signal), null);
    }

    static Node signalMetrics(Workflow.Block block, Context context, Inputs inputs) {
        var reference = inputs.get(3) == null ? null : inputs.signal(3);
        boolean detail = reference != null || block.parameters().get("view").equals("Detailed");
        var rows = new ArrayList<MetricRow>();
        var wires = connectedInputs(context, block);
        for (var wire : wires) {
            if (wire.input() == 3) continue; // The reference is used for SNR only.
            var signal = inputs.signal(wire.input());
            var label = inputLabel(context, block, wire);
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
                var logRatio = WorkflowBasic.rms(ref, 0).log().sub(WorkflowBasic.rms(input.sub(ref), 0).log());
                outputs.add(logRatio.mul(WorkflowSignal.scalar(logRatio, 20 / Math.log(10))));
            }
            var values = context.execution().compute(outputs, bindings);
            var rmsValues = WorkflowSignal.amplitudes(values.getFirst());
            var peaks = WorkflowSignal.amplitudes(values.get(1));
            var dc = detail ? WorkflowSignal.amplitudes(values.get(2)) : null;
            var clipped = detail ? values.get(3).toLongArray() : null;
            var snr = reference == null ? null : WorkflowSignal.amplitudes(values.get(4));
            var channels = signal.channelNames();
            for (int channel = 0; channel < signal.channels(); channel++) {
                var name = signal.channels() == 1 ? label : label + " · " + channels.get(channel);
                rows.add(new MetricRow(name, rmsValues[channel], peaks[channel], detail ? dc[channel] : Double.NaN,
                        detail ? clipped[channel] : 0, snr == null ? Double.NaN : snr[channel]));
            }
        }
        return new Node(null, null, List.of(new SignalMetrics(rows, detail, reference != null)), null);
    }

    static Node split(Workflow.Block block, Context context, Inputs inputs) {
        var channels = WorkflowSignal.split(context.execution(), inputs.signal(0));
        return new Node(null, null, List.of(), null, Map.of(
                "left", new SignalOutput(channels.getFirst(), null), "right", new SignalOutput(channels.getLast(), null)));
    }

    static Node join(Workflow.Block block, Context context, Inputs inputs) {
        return stream(WorkflowSignal.join(context.execution(), inputs.signal(0), inputs.signal(1)));
    }

    static Node stream(WorkflowSignal.Samples signal) {
        return new Node(new SignalOutput(signal, null), null, List.of(), null);
    }

    static Node spectrum(Workflow.Block block, Context context, Inputs inputs) {
        var method = SpectrumMethod.valueOf(block.parameters().get("method"));
        var source = inputs.signal(0);
        var options = WorkflowSpectrumOptions.read(block);
        var plot = options.equals(WorkflowSpectrumOptions.DEFAULT) ? context.spectrum(source, method)
                : WorkflowSignal.spectrum(context.execution(), source, method, options);
        return new Node(null, null, List.of(plot), null);
    }

    static Node spectrumComparison(Workflow.Block block, Context context, Inputs inputs) {
        var source = inputs.signal(0);
        var comparison = new SpectrumComparison(context.spectrum(source, SpectrumMethod.WELCH),
                context.spectrum(source, SpectrumMethod.PERIODOGRAM), context.spectrum(source, SpectrumMethod.FFT_AMPLITUDE));
        return new Node(null, null, List.of(comparison), null);
    }

    static Node waveform(Workflow.Block block, Context context, Inputs inputs) {
        return new Node(null, null, WorkflowSignal.waveforms(inputs.signal(0)), null);
    }

    static Node spectrogram(Workflow.Block block, Context context, Inputs inputs) {
        return new Node(null, null, WorkflowSignal.spectrograms(context.execution(), inputs.signal(0),
                WorkflowSpectrumOptions.read(block), WorkflowBasic.number(block, "lowDb"), WorkflowBasic.number(block, "highDb")), null);
    }

    static Node notch(Workflow.Block block, Context context, Inputs inputs) {
        var stereo = inputs.signal(0);
        var plot = context.spectrum(stereo, SpectrumMethod.WELCH);
        try {
            double frequency = inputs.get(1) == null ? block.frequency() : ((Frequency) inputs.get(1)).hertz();
            var filtered = WorkflowSignal.notch(context.execution(), stereo, frequency, block.quality());
            return new Node(new SignalOutput(filtered, null), plot, List.of(), null);
        } catch (IllegalArgumentException error) {
            return Node.failed(error, plot);
        }
    }

    static Node wiener(Workflow.Block block, Context context, Inputs inputs) {
        var filtered = WorkflowSignal.wiener(context.execution(), inputs.signal(0), inputs.signal(1));
        return new Node(new SignalOutput(filtered, null), null, List.of(), null);
    }

    static Node localWiener(Workflow.Block block, Context context, Inputs inputs) {
        int window = Integer.parseInt(block.parameters().get("window"));
        var filtered = WorkflowSignal.localWiener(context.execution(), inputs.signal(0), window);
        return new Node(new SignalOutput(filtered, null), null, List.of(), null);
    }

    static Node median(Workflow.Block block, Context context, Inputs inputs) {
        int window = Integer.parseInt(block.parameters().get("window"));
        var filtered = WorkflowSignal.median(context.execution(), inputs.signal(0), window);
        return new Node(new SignalOutput(filtered, null), null, List.of(), null);
    }

    static Node savitzkyGolay(Workflow.Block block, Context context, Inputs inputs) {
        var options = block.parameters();
        var filtered = WorkflowSignal.savitzkyGolay(context.execution(), inputs.signal(0),
                Integer.parseInt(options.get("window")), Integer.parseInt(options.get("order")),
                Integer.parseInt(options.get("derivative")));
        return new Node(new SignalOutput(filtered, null), null, List.of(), null);
    }

    static Node kalmanFilter(Workflow.Block block, Context context, Inputs inputs) {
        return kalman(block, context, inputs.signal(0), false);
    }

    static Node kalmanSmoother(Workflow.Block block, Context context, Inputs inputs) {
        return kalman(block, context, inputs.signal(0), true);
    }

    private static Node kalman(Workflow.Block block, Context context, WorkflowSignal.Samples source, boolean smooth) {
        var options = block.parameters();
        double process = Double.parseDouble(options.get("processVariance"));
        double measurement = Double.parseDouble(options.get("measurementVariance"));
        double initial = Double.parseDouble(options.get("initialVariance"));
        var input = source.input();
        var estimate = smooth ? Kalman.smooth(input, 0, process, measurement, initial)
                : Kalman.filter(input, 0, process, measurement, initial);
        var values = context.execution().compute(estimate.state(), source.bind(input));
        return stream(source.withValues(values));
    }

    static Node compare(Workflow.Block block, Context context, Inputs inputs) {
        return new Node(null, null, WorkflowSignal.compare(context.execution(), inputs.signal(0),
                inputs.signal(1)), null);
    }

    private static List<Workflow.Wire> connectedInputs(Context context, Workflow.Block block) {
        return context.graph().wires().stream().filter(wire -> wire.to().equals(block.id()))
                .sorted(Comparator.comparingInt(Workflow.Wire::input)).toList();
    }

    private static String inputLabel(Context context, Workflow.Block block, Workflow.Wire wire) {
        var source = context.graph().blocks().stream().filter(candidate -> candidate.id().equals(wire.from()))
                .findFirst().orElseThrow();
        return block.inputName(wire.input()) + " · " + source.outputLabel(wire.output());
    }

    static Node alignment(Workflow.Block block, Context context, Inputs inputs) {
        var wires = connectedInputs(context, block);
        var names = wires.stream().map(wire -> inputLabel(context, block, wire)).toList();
        var signals = wires.stream().map(wire -> inputs.signal(wire.input())).toArray(WorkflowSignal.Samples[]::new);
        return new Node(null, null, WorkflowSignal.overlay(names, signals), null);
    }

    static Node playOutput(Workflow.Block block, Context context, Inputs inputs) throws IOException {
        return audio(inputs.signal(0), "Output audio", true);
    }

    static Node playLegacy(Workflow.Block block, Context context, Inputs inputs) throws IOException {
        return audio(inputs.signal(0), "Playback", false);
    }

    static Node exportWav(Workflow.Block block, Context context, Inputs inputs) throws IOException {
        var stereo = inputs.signal(0);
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
