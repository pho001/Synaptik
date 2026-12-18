package io.github.pho001.synaptik.nn.layers.control;

import io.github.pho001.synaptik.graph.capture.CaptureRequest;
import io.github.pho001.synaptik.graph.capture.GraphCapture;
import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.initialization.Initializers;
import io.github.pho001.synaptik.nn.initialization.StateInitializer;
import io.github.pho001.synaptik.nn.model.AuthoredPorts;
import io.github.pho001.synaptik.nn.model.ForwardMode;
import io.github.pho001.synaptik.nn.model.ForwardResult;
import io.github.pho001.synaptik.nn.model.LayerInfo;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import io.github.pho001.synaptik.nn.model.ModelSummary;
import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.StructuredOperation;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.lang.foreign.ValueLayout;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.concurrent.atomic.AtomicInteger;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;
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

        var source = merged.source().orElseThrow();
        String slot = "pair/writer/count";
        var uses = source.structure().children();
        assertNotEquals(uses.get(0).useId().orElseThrow(), uses.get(1).useId().orElseThrow());
        var count = new ModelStructure.StateUse("count", slot);
        assertEquals(List.of(count), uses.get(0).stateUses());
        assertEquals(List.of(count), uses.get(1).stateUses());
        var binding = source.computation().bindings().getFirst();
        assertEquals(List.of(slot), source.computation().schema().entries().stream().map(StateEntry::name).toList());
        assertEquals(1, binding.updateIndex().orElseThrow());
        assertEquals(source.computation().graph().forwardOutputs().getFirst(), uses.getLast().anchor().orElseThrow().result());

        var before = Tensor.scalar(ScalarValue.float32(5));
        var after = Tensor.scalar(ScalarValue.float32(6));
        var values = Map.of(slot, before);
        var training = merged.forward(List.of(after), values, ForwardMode.TRAINING);
        assertEquals(List.of(before, after), training.output().provenance().orElseThrow().producer().inputs());
        assertEquals(Map.of(slot, after), training.updates());
        var inference = merged.forward(List.of(after), values, ForwardMode.INFERENCE);
        assertEquals(List.of(before, before), inference.output().provenance().orElseThrow().producer().inputs());
        assertTrue(inference.updates().isEmpty());
    }

    @Test void repeatedAuthoredDropoutConsumesThePreviousBranchesRngUpdate() {
        var input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2));
        Model child = Model.builder().inputExact(input).named("drop").dropout(0.25).build();
        var merged = Merging.stack("pair", 0, List.of(
                new Merging.Branch("first", child), new Merging.Branch("second", child)));

        String slot = "pair/first/drop/rng";
        var rng = Tensor.input(merged.stateInputs().get(slot).descriptor());
        var data = Tensor.input(input);
        var state = Map.of(slot, rng);
        var training = merged.forward(List.of(data), state, ForwardMode.TRAINING);
        var draws = training.output().provenance().orElseThrow().producer().inputs();
        var first = draws.get(0).provenance().orElseThrow().producer();
        var second = draws.get(1).provenance().orElseThrow().producer();
        assertInstanceOf(StructuredOperation.Dropout.class, first.operation());
        assertInstanceOf(StructuredOperation.Dropout.class, second.operation());
        assertSame(rng, first.inputs().getLast());
        assertSame(first.outputs().get(2), second.inputs().getLast());
        assertSame(second.outputs().get(2), training.updates().get(slot));

        var inference = merged.forward(List.of(data), state, ForwardMode.INFERENCE);
        assertEquals(List.of(data, data), inference.output().provenance().orElseThrow().producer().inputs());
        assertTrue(inference.updates().isEmpty());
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
            String slot = "sum/first/gain";
            assertEquals(List.of(slot), merged.parameters());
            assertTrue(merged.trainableParameters().isEmpty());
            var source = merged.source().orElseThrow();
            var first = source.structure().children().getFirst();
            var again = source.structure().children().get(2);
            assertNotEquals(first.useId().orElseThrow(), again.useId().orElseThrow());
            assertEquals(List.of(new ModelStructure.StateUse("gain", slot)), first.stateUses());
            assertEquals(first.stateUses(), again.stateUses());
            assertFalse(source.stateSlots().get(slot).trainable());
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
        var source = merged.source().orElseThrow();
        var uses = source.structure().children();
        String slot = "product/left/weight";
        assertEquals(List.of(new ModelStructure.StateUse("weight", slot)), uses.get(0).stateUses());
        assertEquals(List.of(new ModelStructure.StateUse("scale", slot)), uses.get(1).stateUses());
        assertEquals("weight", source.stateSlots().get(slot).localName());
        Tensor x = Tensor.input(input);
        assertEquals(input, merged.forward(x).descriptor());
        assertArrayEquals(new float[]{1, 1}, merged.initialState().data("product/left/weight")
                .toArray(ValueLayout.JAVA_FLOAT_UNALIGNED));
        assertEquals(List.of("weight"), first.parameters());
        assertEquals(List.of("scale"), second.parameters());
    }

    @Test void opaqueOwnerKeepsItsFrozenSlotWhenAnotherBranchBorrowsItAsWeight() {
        var input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 2));
        var table = Tensor.input(input);
        var bias = Tensor.input(DataType.FLOAT32, Shape.of(2));
        Model owner = scaled("table", table, input).withTrainableParameters(List.of());
        Model borrower = Model.builder().inputExact(input).linear(table, bias).build();
        var merged = Model.builder().inputExact(input).fork("sum")
                .branch("owner", owner).branch("borrower", borrower).add().build();

        String shared = "sum/owner/table";
        String ownBias = "sum/borrower/layers/0/bias";
        var source = merged.source().orElseThrow();
        var branches = source.structure().children().getFirst().children();
        assertEquals(List.of(new ModelStructure.StateUse("table", shared)), branches.get(0).stateUses());
        assertEquals(List.of(new ModelStructure.StateUse("weight", shared),
                new ModelStructure.StateUse("bias", ownBias)), branches.get(1).stateUses());
        var sharedSlot = source.stateSlots().get(shared);
        assertEquals("table", sharedSlot.localName());
        assertNotEquals(sharedSlot.ownerId(), source.stateSlots().get(ownBias).ownerId());
        assertEquals(List.of(ownBias, shared), merged.parameters());
        assertEquals(List.of(ownBias), merged.trainableParameters());
    }

    @Test void opaqueSequentialLabelPreservesTheDeclaredMergeRowAndSharedStateAccounting() {
        var input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2));
        var gain = Tensor.input(input);
        var child = Model.define(PrecisionPolicy.FLOAT32, List.of(input),
                new StateSchema(List.of(new StateEntry("gain", StateRole.PARAMETER, input))),
                Map.of("gain", gain), Map.of("gain", new Model.Initialization(Initializers.ones(), 0)),
                (values, state, mode) -> ForwardResult.of(values.getFirst().mul(state.get("gain"))),
                boundary -> new ModelStructure(
                        new LayerInfo("fused", "Sequential", boundary.inputs(), boundary.outputs(), boundary.stateNames()),
                        List.of(new ModelStructure(new LayerInfo("detail", "Multiply",
                                boundary.inputs(), boundary.outputs(), List.of()), List.of(), Map.of())), Map.of()));
        var merged = Merging.add("sum", List.of(new Merging.Branch("first", child), new Merging.Branch("again", child)));
        var reopened = Model.fromSource(merged.source().orElseThrow(), merged.initialState());

        assertEquals(List.of("sum/first/fused", "sum/again/fused", "sum/merge"),
                merged.layers().stream().map(LayerInfo::name).toList());
        assertEquals(List.of("Sequential", "Sequential", "ADD"), merged.layers().stream().map(LayerInfo::kind).toList());
        assertEquals(List.of("sum/first", "sum/again", "sum/merge"),
                reopened.layers().stream().map(LayerInfo::name).toList());
        assertEquals(List.of("Opaque", "Opaque", "ADD"), reopened.layers().stream().map(LayerInfo::kind).toList());

        var shared = List.of("sum/first/gain");
        for (var model : List.of(merged, reopened)) {
            var summary = model.summary();
            assertEquals(List.of(shared, shared, List.of()), model.layers().stream().map(LayerInfo::stateNames).toList());
            assertEquals(List.of(2L, 0L, 0L), summary.rows().stream().map(ModelSummary.Row::parameterCount).toList());
            assertEquals(List.of(8L, 0L, 0L), summary.rows().stream().map(ModelSummary.Row::parameterBytes).toList());
            assertEquals(List.of(8L, 0L, 0L), summary.rows().stream().map(ModelSummary.Row::stateBytes).toList());
            assertEquals(2, summary.parameterCount());
            assertEquals(8, summary.parameterBytes());
            assertEquals(8, summary.stateBytes());
        }
    }

    @ParameterizedTest
    @ValueSource(booleans = {false, true})
    void foldInletsKeepBranchOrderWithoutAbsorbingNestedOrDuplicateOperands(boolean multiply) {
        var input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2));
        Model plain = Model.builder().inputExact(input).identity().build();
        var nestedBranches = List.of(new Merging.Branch("a", plain), new Merging.Branch("b", plain));
        Model nested = multiply ? Merging.multiply("inner", nestedBranches) : Merging.add("inner", nestedBranches);
        var outerBranches = List.of(new Merging.Branch("nested", nested), new Merging.Branch("two", plain),
                new Merging.Branch("three", plain), new Merging.Branch("four", plain));
        Model outer = multiply ? Merging.multiply("outer", outerBranches) : Merging.add("outer", outerBranches);
        var source = outer.source().orElseThrow();
        var uses = source.structure().children();
        var merge = uses.getLast();
        var inner = uses.getFirst().children().getFirst().children().getLast();
        assertEquals("outer/nested/inner/merge", inner.layer().name());
        assertEquals(List.of(inner.anchor().orElseThrow().result(), uses.get(1).anchor().orElseThrow().result(),
                uses.get(2).anchor().orElseThrow().result(), uses.get(3).anchor().orElseThrow().result()),
                new AuthoredPorts(source.graph()).inputs(merge));

        var x = Tensor.input(input);
        var y = Tensor.input(input);
        var output = multiply ? x.mul(y).mul(x).mul(y) : x.add(y).add(x).add(y);
        var captured = GraphCapture.capture(CaptureRequest.forward(List.of(output)).withInputs(List.of(x, y)));
        var graph = captured.graph();
        var repeated = new ModelStructure(merge.layer(), List.of(), merge.attributes(), merge.useId(), List.of(),
                Optional.of(new ModelStructure.Anchor(List.of(), captured.forwardOutputs().getFirst())));
        assertEquals(List.of(graph.inputs().get(0), graph.inputs().get(1), graph.inputs().get(0), graph.inputs().get(1)),
                new AuthoredPorts(graph).inputs(repeated));
    }

    private static Model scaled(String name, Tensor gain, TensorDescriptor input) {
        return Model.define(PrecisionPolicy.FLOAT32, List.of(input),
                new StateSchema(List.of(new StateEntry(name, StateRole.PARAMETER, input))),
                Map.of(name, gain), Map.of(name, new Model.Initialization(Initializers.ones(), 0)),
                (values, state, mode) -> ForwardResult.of(values.getFirst().mul(state.get(name))));
    }
}
