package io.github.pho001.synaptik.extensions.workbench.workflow;

import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.DataTypePromotion;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

/** Resolves element types for one diagram refresh, using evaluated outlets when available. */
final class WorkflowDTypes {
    private record Outlet(String block, String port) {}

    private final Workflow workflow;
    private final Map<String, WorkflowRun.Node> cached;
    private final Map<Outlet, Enum<?>> resolved = new HashMap<>();

    WorkflowDTypes(Workflow workflow, Map<String, WorkflowRun.Node> cached) {
        this.workflow = workflow;
        this.cached = cached;
    }

    static List<Workflow.Port> displayedPorts(Workflow workflow, Workflow.Block block) {
        var kind = block.kind();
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
    String outputName(String block, String port) { return name(output(block, port)); }
    private static String name(Enum<?> type) { return type == null ? "?" : type.name(); }

    private Enum<?> input(String block, int index) {
        var wire = workflow.incoming(block, index);
        return wire == null ? null : output(wire.from(), wire.output());
    }

    private Enum<?> output(String id, String port) {
        var key = new Outlet(id, port);
        if (resolved.containsKey(key)) return resolved.get(key);
        var node = cached.get(id);
        var type = node == null ? inferred(workflow.block(id), port) : actual(node.output(port));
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
            case TABLE_TENSOR, MEL_FEATURES -> DataType.FLOAT32;
            case SYSTEM_RESPONSE, SIMULATE_SYSTEM -> input(id, 0);
            case DISCRETIZE -> switch (block.parameters().get("method")) {
                case "Matched pole-zero", "Least squares" -> DataType.FLOAT64;
                default -> input(id, 0);
            };
            case CAST, TENSOR_TRANSFORM -> {
                var target = block.parameters().get("dtype");
                if (!target.equals(WorkflowCast.KEEP)) yield DataType.valueOf(target);
                if (block.kind() == WorkflowCatalog.TENSOR_TRANSFORM && !block.parameters().get("meanAxes").isBlank()) yield null;
                yield input(id, 0);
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
                 FFT, INVERSE_FFT, STFT, INVERSE_STFT, SPECTRAL_MASK, REAL_TRANSFORM, INVERSE_REAL_TRANSFORM -> {
                var source = input(id, 0);
                yield source instanceof DataType ? source : null;
            }
            default -> null;
        };
    }

    private static boolean singleOrDouble(Enum<?> type) { return type == DataType.FLOAT32 || type == DataType.FLOAT64; }
}
