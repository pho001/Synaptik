package io.github.pho001.synaptik.execution;

import io.github.pho001.synaptik.graph.capture.CapturedGraph;
import io.github.pho001.synaptik.graph.ir.ValueId;
import io.github.pho001.synaptik.graph.specialization.GraphSpecializer;
import io.github.pho001.synaptik.graph.specialization.ShapeBindings;
import io.github.pho001.synaptik.runtime.DeviceBuffer;
import io.github.pho001.synaptik.runtime.DeviceRuntime;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.function.Function;
import java.util.function.IntFunction;

final class SpecializationInputs {
    record Signature(List<TensorDescriptor> descriptors, Map<ValueId, List<Long>> values,
                     List<TensorDescriptor> stagedDescriptors, ShapeBindings preludeBindings) {
        static Signature descriptorsOnly(List<TensorDescriptor> descriptors) {
            return new Signature(descriptors, Map.of(), List.of(), null);
        }

        ShapeBindings bind(List<TensorDescriptor> inputs, ShapeBindings fixed) {
            // A prelude has the same original formals and already inferred their bindings.
            return preludeBindings == null ? ShapeBindings.infer(inputs, descriptors, fixed) : preludeBindings;
        }
    }

    record Variant<T>(T function, ShapeBindings bindings) {}

    private final DeviceRuntime runtime;
    private final int arity;
    private final Map<ValueId, Integer> positions;
    private final Map<ValueId, Integer> computed;
    private final GraphSpecializer.ShapeValueStage stage;

    SpecializationInputs(DeviceRuntime runtime, CapturedGraph graph, List<ValueId> publicInputs) {
        this.runtime = runtime;
        arity = publicInputs.size();
        var operands = GraphSpecializer.shapeValueInputs(graph);
        var indirect = operands.stream().filter(input -> !publicInputs.contains(input)).toList();
        stage = indirect.isEmpty() ? null : GraphSpecializer.stageShapeValues(graph, indirect);
        var indices = new LinkedHashMap<ValueId, Integer>();
        var results = new LinkedHashMap<ValueId, Integer>();
        for (var input : stage == null ? operands : stage.shapeValueInputs()) {
            int index = publicInputs.indexOf(input);
            if (index < 0) results.put(input, indirect.indexOf(input));
            else indices.put(input, index);
        }
        positions = Map.copyOf(indices);
        computed = Map.copyOf(results);
    }

    boolean hasValues() { return !positions.isEmpty() || stage != null; }
    boolean hasComputedValues() { return stage != null; }
    CapturedGraph dependencies() { return stage == null ? null : stage.prelude(); }

    GraphSpecializer.ShapeResolution specialize(CapturedGraph graph, ShapeBindings bindings, Signature signature) {
        return stage == null ? GraphSpecializer.resolveShapeValues(graph, bindings, signature.values())
                : stage.resolve(bindings, signature.values(), signature.stagedDescriptors());
    }

    List<DeviceBuffer> stagedArguments(List<DeviceBuffer> actual, List<DeviceBuffer> derived) {
        var indices = stage.argumentIndices();
        if (indices.isEmpty()) return actual;
        var arguments = new ArrayList<DeviceBuffer>(arity + indices.size());
        for (var argument : actual) arguments.add(argument);
        for (int index : indices) arguments.add(derived.get(index));
        return arguments;
    }

    Signature fromHost(List<HostValue> actual) {
        return signature(actual.stream().map(HostValue::descriptor).toList(), index -> actual.get(index).toLongArray(),
                List.of(), null);
    }

    Signature fromDevice(List<DeviceBuffer> actual, List<DeviceBuffer> derived, ShapeBindings preludeBindings) {
        return signature(actual.stream().map(DeviceBuffer::descriptor).toList(), index -> read(actual.get(index)),
                derived, preludeBindings);
    }

    private long[] read(DeviceBuffer value) {
        if (!runtime.devices().contains(value.device()))
            throw new IllegalArgumentException("Shape input belongs to another runtime");
        return HostValue.adopt(value.descriptor(), value.toHost()).toLongArray();
    }

    private Signature signature(List<TensorDescriptor> actual, IntFunction<long[]> read, List<DeviceBuffer> derived,
                                ShapeBindings preludeBindings) {
        if (actual.size() != arity) throw new IllegalArgumentException("Input count mismatch");
        if (derived.size() != (stage == null ? 0 : stage.prelude().forwardOutputs().size()))
            throw new IllegalArgumentException("Computed shape operands are missing");
        if (!hasValues()) return Signature.descriptorsOnly(actual);
        var values = new LinkedHashMap<ValueId, List<Long>>();
        positions.forEach((id, index) -> {
            boundedVector(actual.get(index));
            values.put(id, Arrays.stream(read.apply(index)).boxed().toList());
        });
        computed.forEach((id, index) -> {
            var result = derived.get(index);
            boundedVector(result.descriptor());
            values.put(id, Arrays.stream(read(result)).boxed().toList());
        });
        var staged = stage == null ? List.<TensorDescriptor>of() : stage.argumentIndices().stream()
                .map(index -> derived.get(index).descriptor()).toList();
        return new Signature(actual, Map.copyOf(values), staged, preludeBindings);
    }

    private static void boundedVector(TensorDescriptor descriptor) {
        boundedVector(descriptor, 64);
    }

    static int boundedVector(TensorDescriptor descriptor, int maximum) {
        var shape = descriptor.shape();
        if (descriptor.dataType() != DataType.INT64 || descriptor.hasLogicalFormat() || shape.rank() != 1
                || shape.elementCount() > maximum)
            throw new IllegalArgumentException("Runtime shape operands require an INT64 vector of at most " + maximum + " entries");
        return Math.toIntExact(shape.elementCount());
    }

    static <T> boolean matches(List<TensorDescriptor> signature, List<T> actual, Function<T, TensorDescriptor> descriptor) {
        if (signature.size() != actual.size()) return false;
        for (int i = 0; i < signature.size(); i++) if (!signature.get(i).equals(descriptor.apply(actual.get(i)))) return false;
        return true;
    }
}
