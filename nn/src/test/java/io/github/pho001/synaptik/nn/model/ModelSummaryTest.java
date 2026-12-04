package io.github.pho001.synaptik.nn.model;

import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.DynamicDimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.concurrent.atomic.AtomicInteger;
import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;

class ModelSummaryTest {
    @Test
    void repeatedNamedBlocksCountCanonicalStateOnlyOnce() {
        Tensor weight = Tensor.input(DataType.FLOAT32, Shape.of(2, 2));
        var entry = new StateEntry("weight", StateRole.PARAMETER, weight.descriptor());
        var descriptor = new TensorDescriptor(DataType.FLOAT32, Shape.of(1, 2));
        Model block = Model.define(PrecisionPolicy.FLOAT32, List.of(descriptor),
                new StateSchema(List.of(entry)), java.util.Map.of("weight", weight),
                (inputs, state, mode) -> ForwardResult.of(List.of(inputs.getFirst().matmul(state.get("weight")))));
        Model model = Model.builder().input(DataType.FLOAT32, 1, 2)
                .then("first", block).then("second", block).build();
        ModelSummary summary = ModelSummary.from(model);
        assertEquals(4, summary.parameterCount());
        assertEquals(16, summary.parameterBytes());
        assertEquals(16, summary.stateBytes());
        assertEquals(4, summary.rows().stream().mapToLong(ModelSummary.Row::parameterCount).sum());
        assertEquals(16, summary.rows().stream().mapToLong(ModelSummary.Row::stateBytes).sum());
        assertTrue(summary.rows().stream().anyMatch(row -> row.layer().name().startsWith("first")));
        assertTrue(summary.rows().stream().anyMatch(row -> row.layer().name().startsWith("second")));
        assertEquals(summary.toString(), model.summary().toString());
        assertThrows(UnsupportedOperationException.class, () -> summary.rows().clear());
    }

    @Test
    void largeCountsIncludeBuffersAndRngWithoutAllocatingState() {
        Model model = identity(List.of(
                entry("weight", StateRole.PARAMETER, DataType.FLOAT32, 3_000_000_000L),
                entry("buffer", StateRole.BUFFER, DataType.FLOAT64, 2),
                entry("rng", StateRole.RNG, DataType.INT64, 2)), new AtomicInteger());
        ModelSummary summary = model.summary();
        assertEquals(3_000_000_000L, summary.parameterCount());
        assertEquals(12_000_000_000L, summary.parameterBytes());
        assertEquals(12_000_000_032L, summary.stateBytes());
        assertTrue(summary.toString().contains("3000000000"));
    }

    @Test
    void aggregateOverflowIsCheckedEvenWhenIndividualStatesFit() {
        long size = Long.MAX_VALUE / 2 + 1;
        Model parameters = identity(List.of(
                entry("a", StateRole.PARAMETER, DataType.BOOL, size),
                entry("b", StateRole.PARAMETER, DataType.BOOL, size)), new AtomicInteger());
        assertThrows(ArithmeticException.class, parameters::summary);
        Model buffers = identity(List.of(
                entry("a", StateRole.BUFFER, DataType.BOOL, size),
                entry("b", StateRole.RNG, DataType.BOOL, size)), new AtomicInteger());
        assertThrows(ArithmeticException.class, buffers::summary);
    }

    @Test
    void symbolicDescriptorsPrintWithoutResolvingOrRecapturing() {
        var calls = new AtomicInteger();
        Model model = identity(List.of(), calls);
        int capturedCalls = calls.get();
        ModelSummary summary = model.summary();
        String rendered = summary.toString();
        assertEquals(capturedCalls, calls.get());
        assertTrue(rendered.contains("batch"));
        assertTrue(rendered.contains("FLOAT32"));
        assertTrue(rendered.contains("Custom"));
        assertEquals(0, summary.stateBytes());
        assertEquals(rendered, summary.toString());
    }

    @Test
    void layerInfoSnapshotsItsCollections() {
        var descriptors = new ArrayList<>(List.of(new TensorDescriptor(DataType.FLOAT32, Shape.of(2))));
        var names = new ArrayList<>(List.of("weight"));
        var info = new LayerInfo("block", "Custom", descriptors, descriptors, names);
        descriptors.clear();
        names.clear();
        assertEquals(1, info.inputs().size());
        assertEquals(1, info.outputs().size());
        assertEquals(List.of("weight"), info.stateNames());
        assertThrows(UnsupportedOperationException.class, () -> info.stateNames().clear());
    }

    private static StateEntry entry(String name, StateRole role, DataType type, long size) {
        return new StateEntry(name, role, new TensorDescriptor(type, Shape.of(size)));
    }

    private static Model identity(List<StateEntry> entries, AtomicInteger calls) {
        var bindings = new LinkedHashMap<String, Tensor>();
        for (StateEntry entry : entries) bindings.put(entry.name(), Tensor.input(entry.descriptor()));
        var input = new TensorDescriptor(DataType.FLOAT32, Shape.ofDimensions(new DynamicDimension("batch")));
        return Model.define(PrecisionPolicy.FLOAT32, List.of(input), new StateSchema(entries), bindings,
                (inputs, state, mode) -> {
                    calls.incrementAndGet();
                    return ForwardResult.of(inputs);
                });
    }
}
