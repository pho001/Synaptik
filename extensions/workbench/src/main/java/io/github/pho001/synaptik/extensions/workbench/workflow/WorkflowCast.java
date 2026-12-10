package io.github.pho001.synaptik.extensions.workbench.workflow;

import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.concurrent.CancellationException;

final class WorkflowCast {
    static final String KEEP = "Keep";

    private WorkflowCast() {}

    static WorkflowCatalog.Parameter outputTypeParameter() {
        var choices = new ArrayList<WorkflowCatalog.Choice>();
        choices.add(new WorkflowCatalog.Choice(KEEP, "Zachovat"));
        for (var type : DataType.values()) choices.add(new WorkflowCatalog.Choice(type.name(), type.name()));
        return WorkflowCatalog.Parameter.choice("dtype", "Output data type", KEEP, List.copyOf(choices));
    }

    static String inputType(Workflow workflow, String block, Map<String, WorkflowRun.Node> cached) {
        var wire = workflow.incoming(block, 0);
        if (wire == null) return "?";
        var result = cached.get(wire.from());
        if (result != null) {
            var samples = elements(result.output(wire.output()));
            return samples == null ? "?" : typeName(samples.descriptor());
        }
        var source = workflow.block(wire.from());
        return switch (source.kind()) {
            case WAV, CSV_SIGNAL, GENERATOR -> DataType.FLOAT64.name();
            case TABLE_TENSOR -> DataType.FLOAT32.name();
            case CAST, TENSOR_TRANSFORM -> {
                var target = source.parameters().get("dtype");
                if (!target.equals(KEEP)) yield target;
                if (source.kind() == WorkflowCatalog.TENSOR_TRANSFORM && !source.parameters().get("meanAxes").isBlank()) yield "?";
                yield inputType(workflow, source.id(), cached);
            }
            case DELAY, SPLIT -> inputType(workflow, source.id(), cached);
            default -> "?";
        };
    }

    private static String typeName(TensorDescriptor descriptor) {
        if (descriptor.encodedDataType().isPresent()) return descriptor.encodedDataType().orElseThrow().name();
        if (descriptor.narrowInteger().isPresent()) return descriptor.narrowInteger().orElseThrow().name();
        return descriptor.dataType().name();
    }

    private static HostValue elements(WorkflowValue value) {
        if (value instanceof WorkflowRun.SignalOutput signal) return signal.signal().hostSamples();
        if (value instanceof WorkflowValue.TensorValue tensor) return tensor.tensor();
        return null;
    }

    static WorkflowRun.Node run(Workflow.Block block, WorkflowRun.Context context, WorkflowRun.Inputs inputs) {
        var value = inputs.get(0);
        var source = elements(value);
        if (source == null) throw new IllegalArgumentException("Cast requires a signal or tensor.");
        var descriptor = source.descriptor();
        var target = block.parameters().get("dtype");
        if (target.equals(KEEP) || !descriptor.hasLogicalFormat() && descriptor.dataType().name().equals(target))
            return new WorkflowRun.Node(value, null, List.of(), null);

        var input = Tensor.input(descriptor);
        HostValue converted;
        try {
            converted = context.execution().compute(input.cast(DataType.valueOf(target)), Map.of(input, source));
        } catch (CancellationException cancelled) {
            throw cancelled;
        } catch (RuntimeException error) {
            throw new IllegalArgumentException("Cast " + typeName(descriptor) + " → " + target + " on "
                    + context.execution().runtime().device() + " failed: " + error.getMessage(), error);
        }
        if (value instanceof WorkflowRun.SignalOutput signal)
            return WorkflowRun.stream(signal.signal().withValues(converted));
        var tensor = (WorkflowValue.TensorValue) value;
        return new WorkflowRun.Node(new WorkflowValue.TensorValue(converted, tensor.words(), tensor.labels()), null, List.of(), null);
    }
}
