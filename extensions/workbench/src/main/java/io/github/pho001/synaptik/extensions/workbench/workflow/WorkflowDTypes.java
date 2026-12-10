package io.github.pho001.synaptik.extensions.workbench.workflow;

import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.DataTypePromotion;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;

/** Resolves element types for one diagram refresh, using evaluated outlets when available. */
final class WorkflowDTypes {
    private record Outlet(String block, String port) {}
    private record PortType(Workflow.Type valueType, Enum<?> dtype) {
        private static final PortType UNKNOWN = new PortType(Workflow.Type.VALUE, null);
    }

    private final Workflow workflow;
    private final Map<String, WorkflowRun.Node> cached;
    private final Path base;
    private final Map<String, PortType> supplied;
    private final Set<Path> ancestors;
    private final Map<Path, Workflow> files;
    private final Map<String, WorkflowDTypes> calls = new HashMap<>();
    private final Map<Outlet, PortType> resolved = new HashMap<>();

    WorkflowDTypes(Workflow workflow, Map<String, WorkflowRun.Node> cached) {
        this(workflow, cached, Path.of("").toAbsolutePath());
    }

    WorkflowDTypes(Workflow workflow, Map<String, WorkflowRun.Node> cached, Path base) {
        this(workflow, cached, base, Map.of(), Set.of(), new HashMap<>());
    }

    private WorkflowDTypes(Workflow workflow, Map<String, WorkflowRun.Node> cached, Path base,
                           Map<String, PortType> supplied, Set<Path> ancestors, Map<Path, Workflow> files) {
        this.workflow = workflow;
        this.cached = cached;
        this.base = base;
        this.supplied = supplied;
        this.ancestors = ancestors;
        this.files = files;
    }

    static List<Workflow.Port> displayedPorts(Workflow workflow, Workflow.Block block) {
        var kind = block.kind();
        if (kind == WorkflowCatalog.WORKFLOW_INPUT || kind == WorkflowCatalog.SUBWORKFLOW
                || kind == WorkflowCatalog.TENSOR_TRANSFORM || kind == WorkflowCatalog.FEATURE_SCALING)
            return kind.outputs;
        if (kind == WorkflowCatalog.WORKFLOW_OUTPUT) return kind.inputs;
        boolean signalInput = kind.inputs.stream().anyMatch(WorkflowDTypes::signalData);
        var outputs = kind.outputs.stream().filter(p -> signalData(p) || signalInput && p.type() == Workflow.Type.TENSOR).toList();
        if (!outputs.isEmpty()) return outputs;
        return kind.inputs.stream().filter(WorkflowDTypes::signalData)
                .filter(p -> p.required() || workflow.incoming(block.id(), kind.inputs.indexOf(p)) != null)
                .toList();
    }

    static boolean signalData(Workflow.Port port) {
        return switch (port.type()) {
            case SIGNAL, MONO, STEREO, COMPLEX_SPECTRUM, TIME_FREQUENCY, FREQUENCY_DATA, REAL_TRANSFORM, FILTER, LTI_MODEL -> true;
            default -> false;
        };
    }

    String inputName(String block, int index) { return name(input(block, index)); }
    String outputName(String block, String port) { return name(output(block, port).dtype()); }
    private static String name(Enum<?> type) { return type == null ? "?" : type.name(); }

    private Enum<?> input(String block, int index) { return inputPort(block, index).dtype(); }

    private PortType inputPort(String block, int index) {
        var wire = workflow.incoming(block, index);
        return wire == null ? PortType.UNKNOWN : output(wire.from(), wire.output());
    }

    private PortType output(String id, String port) {
        var key = new Outlet(id, port);
        if (resolved.containsKey(key)) return resolved.get(key);
        var node = cached.get(id);
        var block = workflow.block(id);
        PortType type;
        if (node != null) {
            var value = node.output(port);
            type = value == null ? PortType.UNKNOWN : new PortType(value.type(), actual(value));
        } else type = switch (block.kind()) {
            case WORKFLOW_INPUT -> supplied.getOrDefault(id, PortType.UNKNOWN);
            case SUBWORKFLOW -> callOutput(block, port);
            default -> new PortType(block.kind().outputPort(port).type(), inferred(block, port));
        };
        resolved.put(key, type);
        return type;
    }

    private static Enum<?> actual(WorkflowValue value) {
        var descriptor = switch (value) {
            case WorkflowRun.SignalOutput signal -> signal.signal().hostSamples().descriptor();
            case WorkflowValue.TensorValue tensor -> tensor.tensor().descriptor();
            case WorkflowValue.TimeFrequency stft -> stft.coefficients().descriptor();
            case WorkflowValue.ComplexSpectrum fft -> fft.coefficients().descriptor();
            case WorkflowValue.RealCoefficients real -> real.coefficients().descriptor();
            case WorkflowValue.Filter filter -> filter.coefficients().descriptor();
            case WorkflowValue.ContinuousSystem system -> system.model().a().descriptor();
            case WorkflowValue.DiscreteSystem system -> system.model().a().descriptor();
            case null, default -> null;
        };
        return descriptor == null ? null : logicalType(descriptor);
    }

    static Enum<?> logicalType(TensorDescriptor descriptor) {
        if (descriptor.encodedDataType().isPresent()) return descriptor.encodedDataType().orElseThrow();
        if (descriptor.narrowInteger().isPresent()) return descriptor.narrowInteger().orElseThrow();
        return descriptor.dataType();
    }

    private Enum<?> inferred(Workflow.Block block, String port) {
        var id = block.id();
        return switch (block.kind()) {
            case WAV, CSV_SIGNAL, GENERATOR, FILTER_DESIGN, LTI_SYSTEM, POLE_PLACEMENT, KALMAN_FILTER, KALMAN_SMOOTHER -> DataType.FLOAT64;
            case TABLE_TENSOR -> DataType.FLOAT32;
            case FEATURE_SCALING -> WorkflowFeatures.scalingType(input(id, 0));
            case SYSTEM_RESPONSE, SIMULATE_SYSTEM -> input(id, 0);
            case DISCRETIZE -> switch (block.parameters().get("method")) {
                case "Matched pole-zero", "Least squares" -> DataType.FLOAT64;
                default -> input(id, 0);
            };
            case CAST, TENSOR_TRANSFORM -> {
                var target = block.parameters().get("dtype");
                if (!target.equals(WorkflowCast.KEEP)) yield DataType.valueOf(target);
                var source = input(id, 0);
                if (block.kind() == WorkflowCatalog.TENSOR_TRANSFORM && !block.parameters().get("meanAxes").isBlank()
                        && !singleOrDouble(source)) yield null;
                yield source;
            }
            case ALIGN_SIGNALS -> input(id, port.equals("b") ? 1 : 0);
            case JOIN, WIENER -> {
                var first = input(id, 0);
                yield first == input(id, 1) ? first : null;
            }
            case MIX, DIFFERENCE, CONVOLUTION -> {
                var first = input(id, 0);
                var second = input(id, 1);
                if (!(first instanceof DataType a && second instanceof DataType b)
                        || a.category() != b.category() || a.isBoolean()) yield null;
                // Convolution has method-specific promotion for integral and low-precision inputs.
                if (block.kind() == WorkflowCatalog.CONVOLUTION && !(singleOrDouble(a) && singleOrDouble(b))) yield null;
                yield DataTypePromotion.promoteNumeric(a, b);
            }
            case WAVELET, FIR -> {
                var source = input(id, 0);
                yield singleOrDouble(source) ? source : null;
            }
            case TRIM, SEGMENT, SPLIT, DELAY -> input(id, 0);
            case GAIN, CHANNEL_MAP, RESAMPLE, NORMALIZE, DETREND, ENVELOPE, MEDIAN, WHITTAKER,
                 LOCAL_WIENER, SAVITZKY_GOLAY, BUTTERWORTH, NOTCH, IIR_PEAK, IIR_COMB, APPLY_FILTER,
                 FFT, INVERSE_FFT, STFT, INVERSE_STFT, MEL_FEATURES, SPECTRAL_MASK, REAL_TRANSFORM, INVERSE_REAL_TRANSFORM -> {
                var source = input(id, 0);
                yield source instanceof DataType ? source : null;
            }
            default -> null;
        };
    }

    WorkflowDTypes forCall(Workflow.Block call, Workflow child, Map<String, WorkflowRun.Node> results, Path file) {
        var bindings = new HashMap<String, PortType>();
        var graph = child.snapshot();
        for (int i = 0; i < call.kind().inputs.size(); i++) {
            if (workflow.incoming(call.id(), i) == null) continue;
            var marker = WorkflowComposition.findMarker(graph, WorkflowCatalog.WORKFLOW_INPUT, call.inputBinding(i));
            if (marker == null) continue;
            // An audio dataset is mapped one decoded WAV at a time.
            var type = inputPort(call.id(), i);
            if (i == 0 && type.valueType() == Workflow.Type.AUDIO_DATASET)
                type = new PortType(Workflow.Type.SIGNAL, DataType.FLOAT64);
            bindings.merge(marker.id(), type, (first, duplicate) -> PortType.UNKNOWN);
        }
        var visited = new HashSet<>(ancestors);
        visited.add(file);
        return new WorkflowDTypes(child, results, file.getParent(), bindings, visited, files);
    }

    private PortType callOutput(Workflow.Block call, String port) {
        var index = call.kind().outputs.indexOf(call.kind().outputPort(port));
        if (index < 0 || call.outputBinding(index).isEmpty() || call.file().isBlank()) return PortType.UNKNOWN;
        if (inputPort(call.id(), 0).valueType() == Workflow.Type.AUDIO_DATASET) return new PortType(Workflow.Type.DATASET, null);
        if (!calls.containsKey(call.id())) calls.put(call.id(), loadCall(call));
        var child = calls.get(call.id());
        if (child == null) return PortType.UNKNOWN;
        var marker = WorkflowComposition.findMarker(child.workflow.snapshot(), WorkflowCatalog.WORKFLOW_OUTPUT, call.outputBinding(index));
        return marker == null ? PortType.UNKNOWN : child.inputPort(marker.id(), 0);
    }

    private WorkflowDTypes loadCall(Workflow.Block call) {
        try {
            var file = base.resolve(call.file()).toRealPath();
            if (ancestors.contains(file) || ancestors.size() >= WorkflowComposition.MAX_DEPTH || !Files.isRegularFile(file)) return null;
            var child = files.get(file);
            if (child == null) {
                child = Workflow.read(file);
                files.put(file, child);
            }
            return forCall(call, child, Map.of(), file);
        } catch (IOException ignored) {
            return null; // Missing or invalid references have no inferred output.
        }
    }

    private static boolean singleOrDouble(Enum<?> type) { return type == DataType.FLOAT32 || type == DataType.FLOAT64; }
}
