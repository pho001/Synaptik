package io.github.pho001.synaptik.execution;

import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelPreparation;
import io.github.pho001.synaptik.artifact.ModelRevision;
import io.github.pho001.synaptik.graph.capture.CapturedGraph;
import io.github.pho001.synaptik.graph.capture.StatefulGraph;
import io.github.pho001.synaptik.graph.ir.Graph;
import io.github.pho001.synaptik.graph.ir.ValueId;
import io.github.pho001.synaptik.nn.model.AuthoredPorts;
import io.github.pho001.synaptik.nn.model.LayerInfo;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.DynamicDimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import java.io.IOException;
import java.nio.file.Path;
import java.util.List;
import java.util.Optional;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;

class NativeModelPortsRoundTripTest {
    @ParameterizedTest
    @ValueSource(strings = {"xla", "iree"})
    void swapsNamedResultsOfIdenticalTypeAndReconnectsOnlyOneGather(String backend, @TempDir Path temp) throws Exception {
        var data = HostValue.floats(Shape.of(2, 3), 1, 2, 4, 8, 16, 32);
        var alternate = HostValue.floats(data.descriptor().shape(), 3, 5, 7, 9, 11, 13);
        var indices = HostValue.longs(Shape.of(3), 2, 0, 1);
        var inputs = List.of(data, indices, alternate);
        var model = Model.builder().inputExact(data.descriptor())
                .input("ids", indices.descriptor()).input("alternate", alternate.descriptor())
                .named("firstGather").gather("ids", 1).named("secondGather").gather("ids", 1).build();
        var initial = ModelPreparation.inference(model, model.initialState());
        var original = save(temp.resolve("published.synmodel"), publish(initial, "firstGather", "secondGather"));
        var before = original.program().source().orElseThrow();
        assertGathers(before, result(before, "firstGather"));
        var revision = ModelRevision.open(original);
        var reconnected = revision.withOperand(use(before, "secondGather").useId().orElseThrow(), 0,
                new ModelStructure.Anchor(List.of(), input(before, "alternate"))).build(true).artifact();
        var edited = save(temp.resolve("reordered.synmodel"), publish(reconnected, "secondGather", "firstGather"));
        var after = edited.program().source().orElseThrow();
        assertGathers(after, input(after, "alternate"));
        assertEquals(use(before, "firstGather").useId(), use(after, "firstGather").useId());
        assertEquals(use(before, "secondGather").useId(), use(after, "secondGather").useId());
        assertEquals(List.of("firstGather", "secondGather"), original.program().outputNames());
        assertEquals(List.of("secondGather", "firstGather"), edited.program().outputNames());

        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
             var prior = Execution.on(runtime).load(original).compileInference();
             var next = Execution.on(runtime).load(edited).compileInference()) {
            var oldValues = prior.run(inputs);
            var newValues = next.run(inputs);
            var first = new float[]{4, 1, 2, 32, 8, 16};
            assertArrayEquals(first, oldValues.getFirst().toFloatArray());
            assertArrayEquals(new float[]{2, 4, 1, 16, 32, 8}, oldValues.getLast().toFloatArray());
            assertArrayEquals(new float[]{7, 3, 5, 13, 9, 11}, newValues.getFirst().toFloatArray());
            assertArrayEquals(first, newValues.getLast().toFloatArray());
        }
    }

    @ParameterizedTest
    @ValueSource(strings = {"xla", "iree"})
    void reopensAnEditedSymbolicReshapeWithoutFixingItsExtent(String backend, @TempDir Path temp) throws Exception {
        var count = new DynamicDimension("count");
        var two = new StaticDimension(2);
        var shape = Shape.ofDimensions(two, count);
        var changed = Shape.ofDimensions(count, two);
        var model = Model.builder().inputExact(new TensorDescriptor(DataType.INT64, shape))
                .named("reshape").reshape(shape).build();
        var original = save(temp.resolve("symbolic.synmodel"), ModelPreparation.inference(model, model.initialState()));
        var id = use(original.program().source().orElseThrow(), "reshape").useId().orElseThrow();
        var updated = ModelRevision.open(original).withTransformShape(id, changed).build(true).artifact();
        var reopened = save(temp.resolve("symbolic-edited.synmodel"), updated);
        var reshape = use(reopened.program().source().orElseThrow(), "reshape");
        assertEquals(id, reshape.useId().orElseThrow());
        assertEquals(List.of(new TensorDescriptor(DataType.INT64, changed)), reshape.layer().outputs());

        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
             var session = Execution.on(runtime).load(reopened).compileInference()) {
            for (int n : new int[]{3, 5}) {
                var values = new long[n * 2];
                for (int i = 0; i < values.length; i++) values[i] = 9007199254740993L + i;
                var output = session.run(List.of(HostValue.longs(Shape.of(2, n), values))).getFirst();
                assertEquals(Shape.of(n, 2), output.descriptor().shape());
                assertArrayEquals(values, output.toLongArray());
            }
        }
    }

    private static ModelArtifact publish(ModelArtifact artifact, String first, String second) {
        var source = artifact.program().source().orElseThrow();
        var outputs = List.of(result(source, first), result(source, second));
        var before = source.graph();
        // Both prior computations stay unchanged; only the declared root publishes their values.
        var graph = new Graph(before.values(), before.nodes(), before.inputs(), outputs);
        var computation = new StatefulGraph(new CapturedGraph(graph, outputs, List.of()), source.computation().schema(), List.of(), 2);
        var root = source.structure();
        var layer = root.layer();
        var boundary = new LayerInfo(layer.name(), layer.kind(), layer.inputs(),
                outputs.stream().map(id -> graph.value(id).descriptor()).toList(), layer.stateNames());
        var tree = new ModelStructure(boundary, root.children(), root.attributes(), root.useId(), root.stateUses(), Optional.empty());
        var renamed = new Model.Source(computation, tree, source.precision(), source.inputs(), List.of(first, second),
                source.modeInputIndex(), source.stateSlots());
        return ModelPreparation.inference(Model.fromSource(renamed, artifact.state()), artifact.state());
    }

    private static void assertGathers(Model.Source source, ValueId secondData) {
        var ports = new AuthoredPorts(source.graph());
        var indices = input(source, "ids");
        assertEquals(List.of(input(source, "input"), indices), ports.inputs(use(source, "firstGather")));
        assertEquals(List.of(secondData, indices), ports.inputs(use(source, "secondGather")));
    }

    private static ValueId input(Model.Source source, String name) {
        var port = source.inputs().stream().filter(input -> input.name().equals(name)).findFirst().orElseThrow();
        return source.graph().inputs().get(port.graphInputIndex());
    }

    private static ModelStructure use(Model.Source source, String name) {
        return source.structure().children().stream().filter(use -> use.layer().name().equals(name)).findFirst().orElseThrow();
    }

    private static ValueId result(Model.Source source, String name) {
        return use(source, name).anchor().orElseThrow().result();
    }

    private static ModelArtifact save(Path file, ModelArtifact artifact) throws IOException {
        Artifacts.save(file, artifact);
        return Artifacts.load(file);
    }
}
