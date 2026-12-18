package io.github.pho001.synaptik.nn.model;

import io.github.pho001.synaptik.graph.capture.CaptureRequest;
import io.github.pho001.synaptik.graph.capture.GraphCapture;
import io.github.pho001.synaptik.graph.ir.GraphOperation;
import io.github.pho001.synaptik.graph.ir.ValueId;
import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.internal.LayerState;
import io.github.pho001.synaptik.nn.internal.WiredPlan;
import io.github.pho001.synaptik.nn.internal.WiredPlan.Block;
import io.github.pho001.synaptik.nn.internal.WiredPlan.Port;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.operation.ElementwiseOperation;
import io.github.pho001.synaptik.tensor.shape.Shape;
import org.junit.jupiter.api.Test;

import java.lang.foreign.ValueLayout;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.List;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class WiredPlanTest {
    private static final TensorDescriptor DATA = new TensorDescriptor(DataType.FLOAT32, Shape.of(1, 2));
    private static final String WEIGHT = "projection/weight";

    @Test
    void capturesAndReopensNonSequentialEdgesAndOrderedPublications() {
        var projection = Model.builder().inputExact(DATA).named("projection").linear(2, false).build();
        var side = Model.builder().inputExact(DATA).named("side").relu().build();
        var consumer = Model.builder().inputExact(DATA).named("consumer").tanh().build();
        var state = new LayerState(PrecisionPolicy.FLOAT32);
        state.add(projection);
        state.add(side);
        state.add(consumer);
        var blocks = List.of(new Block("projection", projection, List.of(new Port(-1, 0))),
                new Block("side", side, List.of(new Port(-1, 1))),
                new Block("consumer", consumer, List.of(new Port(0, 0))));
        var model = state.model(List.of(DATA, DATA),
                new WiredPlan("wired", blocks, List.of(new Port(2, 0), new Port(1, 0)), state));
        var source = model.source().orElseThrow();
        var graph = source.graph();
        var ports = new AuthoredPorts(graph);

        assertEquals(List.of("input", "input/1"), source.inputs().stream().map(Model.DataInput::name).toList());
        assertEquals(List.of("output/0", "output/1"), source.outputNames());
        var left = graph.inputs().get(source.inputs().getFirst().graphInputIndex());
        var right = graph.inputs().get(source.inputs().getLast().graphInputIndex());
        assertNotEquals(left, right);
        var uses = source.structure().children();
        var blocksInOrder = uses.stream()
                .filter(use -> !List.of("ScopeInput", "ScopeOutput").contains(use.layer().kind())).toList();
        assertEquals(List.of("projection", "side", "consumer"),
                blocksInOrder.stream().map(use -> use.layer().name()).toList());
        assertEquals(List.of(left, right), uses.stream().filter(use -> use.layer().kind().equals("ScopeInput"))
                .map(WiredPlanTest::anchor).map(value -> withoutAliases(ports, value)).toList());
        var projected = blockResult(blocksInOrder.get(0));
        var sideResult = blockResult(blocksInOrder.get(1));
        var consumerResult = blockResult(blocksInOrder.get(2));
        var publications = source.computation().graph().forwardOutputs();
        assertEquals(publications, uses.stream().filter(use -> use.layer().kind().equals("ScopeOutput"))
                .map(WiredPlanTest::anchor).toList());
        assertEquals(List.of(withoutAliases(ports, consumerResult), withoutAliases(ports, sideResult)),
                publications.stream().map(value -> withoutAliases(ports, value)).toList());

        var sideNode = ports.producer(withoutAliases(ports, sideResult));
        var consumerNode = ports.producer(withoutAliases(ports, consumerResult));
        assertEquals(new GraphOperation.Primitive(new ElementwiseOperation.Relu()), sideNode.operation());
        assertEquals(new GraphOperation.Primitive(new ElementwiseOperation.Tanh()), consumerNode.operation());
        assertEquals(List.of(right), sideNode.inputs().stream().map(value -> withoutAliases(ports, value)).toList());
        assertEquals(List.of(withoutAliases(ports, projected)),
                consumerNode.inputs().stream().map(value -> withoutAliases(ports, value)).toList());

        var computation = source.computation();
        assertEquals(List.of(WEIGHT), computation.schema().entries().stream().map(entry -> entry.name()).toList());
        var binding = computation.bindings().getFirst();
        var weightInput = graph.inputs().get(binding.inputIndex());
        assertNotEquals(left, weightInput);
        assertNotEquals(right, weightInput);
        assertTrue(binding.updateIndex().isEmpty());
        assertEquals(List.of(WEIGHT), source.trainableParameters());

        var weights = ByteBuffer.allocate(4 * Float.BYTES).order(ByteOrder.nativeOrder())
                .putFloat(1).putFloat(2).putFloat(3).putFloat(4).array();
        var restored = Model.fromSource(source, model.initialState(Map.of(WEIGHT, weights)));
        assertArrayEquals(weights, restored.initialState().data(WEIGHT).toArray(ValueLayout.JAVA_BYTE));
        var x = Tensor.input(DATA);
        var y = Tensor.input(DATA);
        var weight = restored.stateInputs().get(WEIGHT);
        var frame = List.of(x, y, weight);
        var expected = List.of(x.linear(weight).tanh(), y.relu());
        assertEquals(GraphCapture.capture(CaptureRequest.forward(expected).withInputs(frame)),
                GraphCapture.capture(CaptureRequest.forward(restored.forward(List.of(x, y))).withInputs(frame)));
    }

    @Test
    void rejectsFutureOperandsAndMissingOutputPublications() {
        var relu = Model.builder().inputExact(DATA).relu().build();
        var tanh = Model.builder().inputExact(DATA).tanh().build();
        var state = new LayerState(PrecisionPolicy.FLOAT32);
        state.add(relu);
        state.add(tanh);
        var producer = new Block("producer", relu, List.of(new Port(-1, 0)));
        var future = new Block("consumer", tanh, List.of(new Port(1, 0)));
        var futureError = assertThrows(IllegalArgumentException.class,
                () -> new WiredPlan("wired", List.of(future, producer), List.of(new Port(0, 0)), state));
        assertEquals("Wired operand 0 at consumer must refer to a root input or an earlier block, got block 1",
                futureError.getMessage());

        var missing = assertThrows(IllegalArgumentException.class,
                () -> new WiredPlan("wired", List.of(producer), List.of(new Port(0, 1)), state));
        assertEquals("Wired output 0 at wired refers to missing output 1 of block producer", missing.getMessage());
    }

    private static ValueId blockResult(ModelStructure block) {
        return anchor(block.anchor().isPresent() ? block : block.children().getFirst());
    }

    private static ValueId anchor(ModelStructure use) {
        var anchor = use.anchor().orElseThrow();
        assertTrue(anchor.region().isEmpty());
        return anchor.result();
    }

    private static ValueId withoutAliases(AuthoredPorts ports, ValueId result) {
        var producer = ports.producer(result);
        while (producer != null && producer.operation() instanceof GraphOperation.Alias) {
            result = producer.inputs().getFirst();
            producer = ports.producer(result);
        }
        return result;
    }
}
