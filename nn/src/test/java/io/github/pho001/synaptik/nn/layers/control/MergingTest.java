package io.github.pho001.synaptik.nn.layers.control;

import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.initialization.Initializers;
import io.github.pho001.synaptik.nn.initialization.StateInitializer;
import io.github.pho001.synaptik.nn.model.ForwardMode;
import io.github.pho001.synaptik.nn.model.ForwardResult;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.lang.foreign.ValueLayout;
import java.util.List;
import java.util.Map;
import java.util.concurrent.atomic.AtomicInteger;
import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;

class MergingTest {
    @Test void stackKeepsDeclarationOrderAndPassesTheUpdatedBufferToTheNextBranch() {
        var buffer = Tensor.input(DataType.FLOAT32, Shape.scalar());
        var inputs = List.of(buffer.descriptor());
        var schema = new StateSchema(List.of(new StateEntry("count", StateRole.BUFFER, buffer.descriptor())));
        var bindings = Map.of("count", buffer);
        Model writer = Model.define(PrecisionPolicy.FLOAT32, inputs, schema, bindings, (values, state, mode) ->
                new ForwardResult(List.of(state.get("count")),
                        mode == ForwardMode.TRAINING ? Map.of("count", values.getFirst()) : Map.of()));
        Model reader = Model.define(PrecisionPolicy.FLOAT32, inputs, schema, bindings,
                (values, state, mode) -> ForwardResult.of(state.get("count")));
        var merged = Merging.stack("pair", 0, List.of(
                new Merging.Branch("writer", writer), new Merging.Branch("reader", reader)));

        var before = Tensor.scalar(ScalarValue.float32(5));
        var after = Tensor.scalar(ScalarValue.float32(6));
        var result = merged.forward(List.of(after), Map.of("pair/writer/count", before), ForwardMode.TRAINING);
        assertEquals(List.of(before, after), result.output().provenance().orElseThrow().producer().inputs());
        assertEquals(Map.of("pair/writer/count", after), result.updates());
    }

    @Test void sharedViewsKeepOneColdRecipeAndFreezingCannotBeUndoneByAnotherUse() {
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2));
        Tensor gain = Tensor.input(input);
        var calls = new AtomicInteger();
        StateInitializer recipe = (entry, seed) -> {
            calls.incrementAndGet();
            return Initializers.ones().initialize(entry, seed);
        };
        Model block = Model.define(PrecisionPolicy.FLOAT32, List.of(input),
                new StateSchema(List.of(new StateEntry("gain", StateRole.PARAMETER, input))),
                Map.of("gain", gain), Map.of("gain", new Model.Initialization(recipe, 19)),
                (values, state, mode) -> ForwardResult.of(values.getFirst().mul(state.get("gain"))));
        Model frozen = block.withTrainableParameters(List.of());
        for (boolean frozenFirst : List.of(false, true)) {
            Model merged = Merging.add("sum", List.of(
                    new Merging.Branch("first", frozenFirst ? frozen : block),
                    new Merging.Branch("second", frozenFirst ? block : frozen),
                    new Merging.Branch("again", block)));
            assertEquals(0, calls.get());
            assertSame(gain, merged.stateInputs().get("sum/first/gain"));
            assertEquals(List.of("sum/first/gain"), merged.parameters());
            assertTrue(merged.trainableParameters().isEmpty());
            merged.forward(Tensor.input(input));
            assertEquals(0, calls.get());
            assertArrayEquals(new float[]{1, 1}, merged.initialState().data("sum/first/gain")
                    .toArray(ValueLayout.JAVA_FLOAT_UNALIGNED));
            assertEquals(1, calls.get());
            calls.set(0);
        }
        assertEquals(List.of("gain"), block.trainableParameters());
        assertSame(gain, frozen.stateInputs().get("gain"));
    }

    @Test void differentlyNamedLocalBindingsStillShareTheOriginalLeafIdentity() {
        TensorDescriptor input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2));
        Tensor gain = Tensor.input(input);
        Model first = scaled("weight", gain, input);
        Model second = scaled("scale", gain, input);
        Model merged = Merging.multiply("product", List.of(
                new Merging.Branch("left", first), new Merging.Branch("right", second)));
        assertEquals(List.of("product/left/weight"), merged.parameters());
        assertSame(gain, merged.stateInputs().get("product/left/weight"));
        Tensor x = Tensor.input(input);
        assertEquals(input, merged.forward(x).descriptor());
        assertArrayEquals(new float[]{1, 1}, merged.initialState().data("product/left/weight")
                .toArray(ValueLayout.JAVA_FLOAT_UNALIGNED));
        assertEquals(List.of("weight"), first.parameters());
        assertEquals(List.of("scale"), second.parameters());
    }

    private static Model scaled(String name, Tensor gain, TensorDescriptor input) {
        return Model.define(PrecisionPolicy.FLOAT32, List.of(input),
                new StateSchema(List.of(new StateEntry(name, StateRole.PARAMETER, input))),
                Map.of(name, gain), Map.of(name, new Model.Initialization(Initializers.ones(), 0)),
                (values, state, mode) -> ForwardResult.of(values.getFirst().mul(state.get(name))));
    }
}
