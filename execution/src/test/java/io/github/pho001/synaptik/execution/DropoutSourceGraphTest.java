package io.github.pho001.synaptik.execution;

import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelProgram;
import io.github.pho001.synaptik.graph.capture.CaptureRequest;
import io.github.pho001.synaptik.graph.capture.StateCapture;
import io.github.pho001.synaptik.graph.ir.Graph;
import io.github.pho001.synaptik.graph.ir.GraphNode;
import io.github.pho001.synaptik.graph.ir.GraphOperation;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.GraphRngState;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.IndexOperation;
import io.github.pho001.synaptik.tensor.operation.Operation;
import io.github.pho001.synaptik.tensor.operation.StructuredOperation;
import io.github.pho001.synaptik.tensor.ops.RandomOps;
import io.github.pho001.synaptik.tensor.shape.Shape;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

import java.io.IOException;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;
import java.util.Optional;

import static org.junit.jupiter.api.Assertions.*;

class DropoutSourceGraphTest {
    private static final Shape VECTOR = Shape.of(4);
    private static final TensorDescriptor IDS = new TensorDescriptor(DataType.INT64, VECTOR);
    private static final TensorDescriptor MODE = new TensorDescriptor(DataType.BOOL, Shape.scalar());
    private static final String RNG = "dropout/rng";
    private static final HostValue START = HostValue.longs(Shape.of(2), 42, 7);
    @TempDir Path directory;

    @ParameterizedTest
    @ValueSource(strings = {"xla", "iree"})
    void explicitModePreservesConcatOrderAndDropoutPlacementAfterReopening(String provider) throws IOException {
        var plainFirst = roundTrip(sourceGraph(false), "plain-first.synmodel");
        var dropoutFirst = roundTrip(sourceGraph(true), "dropout-first.synmodel");
        assertWiring(plainFirst, false);
        assertWiring(dropoutFirst, true);

        var data = HostValue.floats(VECTOR, 2, 3, 5, 7);
        var ids = HostValue.longs(VECTOR, 3, 1, 0, 2);
        var off = List.of(data, ids, HostValue.copyOf(MODE, new byte[]{0}));
        var on = List.of(data, ids, HostValue.copyOf(MODE, new byte[]{1}));
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider));
             var ab = Execution.on(runtime).load(plainFirst).compileInference();
             var ba = Execution.on(runtime).load(dropoutFirst).compileInference()) {
            float[] inference = {7, 3, 2, 5, 7, 3, 2, 5};
            assertArrayEquals(inference, ab.run(off).getFirst().toFloatArray());
            assertArrayEquals(inference, ba.run(off).getFirst().toFloatArray());
            assertEquals(-1L, START.data().mismatch(ab.snapshot().data(RNG)));
            assertEquals(-1L, START.data().mismatch(ba.snapshot().data(RNG)));

            // Key 42, counter 7 and p=0.5 keep lanes 0 and 2, with scale 2.
            assertArrayEquals(new float[]{7, 3, 2, 5, 14, 0, 4, 0}, ab.run(on).getFirst().toFloatArray());
            assertArrayEquals(new float[]{14, 0, 4, 0, 7, 3, 2, 5}, ba.run(on).getFirst().toFloatArray());
            var next = HostValue.longs(START.descriptor().shape(), 42, 11);
            assertEquals(-1L, next.data().mismatch(ab.snapshot().data(RNG)));
            assertEquals(-1L, next.data().mismatch(ba.snapshot().data(RNG)));
        }
    }

    private static ModelArtifact sourceGraph(boolean dropoutFirst) {
        var x = Tensor.input(DataType.FLOAT32, VECTOR);
        var ids = Tensor.input(IDS);
        var mode = Tensor.input(MODE);
        var rng = Tensor.input(START.descriptor());
        var a = x.gather(ids, 0);
        var dropout = RandomOps.dropoutWithMode(a, Tensor.scalar(ScalarValue.float32(.5f)), mode,
                GraphRngState.fromTensor(rng), Optional.empty());
        var b = dropout.output();
        var result = dropoutFirst ? Tensor.concat(0, b, a) : Tensor.concat(0, a, b);
        var schema = new StateSchema(List.of(new StateEntry(RNG, StateRole.RNG, rng.descriptor())));
        var request = CaptureRequest.forward(List.of(result)).withInputs(List.of(x, ids, mode, rng));
        var graph = StateCapture.capture(request, schema, Map.of(RNG, rng), Map.of(RNG, dropout.nextState().tensor()));
        return new ModelArtifact(new ModelProgram(graph, Optional.empty(), Map.of()),
                StateSnapshot.of(schema, Map.of(RNG, START.toByteArray())));
    }

    private ModelArtifact roundTrip(ModelArtifact artifact, String name) throws IOException {
        Path file = directory.resolve(name);
        Artifacts.save(file, artifact);
        return Artifacts.load(file);
    }

    private static void assertWiring(ModelArtifact artifact, boolean dropoutFirst) {
        var captured = artifact.program().inference().graph();
        var graph = captured.graph();
        var a = node(graph, new IndexOperation.Gather(0)).outputs().getFirst();
        var dropout = node(graph, new StructuredOperation.DropoutWithMode(Optional.empty()));
        var b = dropout.outputs().getFirst();
        assertEquals(a, dropout.inputs().getFirst());
        assertNotEquals(a, b);
        var concat = node(graph, new IndexOperation.Concat(0));
        assertEquals(dropoutFirst ? List.of(b, a) : List.of(a, b), concat.inputs());
        assertEquals(concat.outputs().getFirst(), captured.forwardOutputs().getFirst());
    }

    private static GraphNode node(Graph graph, Operation operation) {
        var primitive = new GraphOperation.Primitive(operation);
        return graph.nodes().stream().filter(n -> n.operation().equals(primitive)).findFirst().orElseThrow();
    }

    @Test
    void nnInferenceExportStoresTheSameConcatOperandsForBothBranchOrders() throws IOException {
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"))) {
            var execution = Execution.on(runtime);
            var ab = saveNnInference(execution, false);
            var ba = saveNnInference(execution, true);
            var a = node(ab, new IndexOperation.Gather(0)).outputs().getFirst();
            assertEquals(List.of(a, a), node(ab, new IndexOperation.Concat(0)).inputs());
            assertEquals(ab, ba);
        }
    }

    private Graph saveNnInference(Execution execution, boolean dropoutFirst) throws IOException {
        var fork = Model.builder().inputExact(new TensorDescriptor(DataType.FLOAT32, VECTOR))
                .input("ids", IDS).gather("ids", 0).fork("pair");
        if (dropoutFirst) {
            fork.branch("drop", branch -> branch.dropout(.5)).branch("plain", branch -> branch.identity());
        } else {
            fork.branch("plain", branch -> branch.identity()).branch("drop", branch -> branch.dropout(.5));
        }
        var model = fork.concat(0).build();
        Path path = directory.resolve(dropoutFirst ? "nn-dropout-first.synmodel" : "nn-plain-first.synmodel");
        try (var session = execution.inference(model).compile()) {
            session.save(path);
        }
        return Artifacts.load(path).program().inference().graph().graph();
    }
}
