package io.github.pho001.synaptik.execution;

import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelPreparation;
import io.github.pho001.synaptik.artifact.ModelRevision;
import io.github.pho001.synaptik.graph.ir.GraphOperation;
import io.github.pho001.synaptik.nn.layers.control.ControlFlow;
import io.github.pho001.synaptik.nn.model.AuthoredPorts;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.operation.Conv1dAttrs;
import io.github.pho001.synaptik.tensor.operation.Conv2dAttrs;
import io.github.pho001.synaptik.tensor.operation.Conv3dAttrs;
import io.github.pho001.synaptik.tensor.operation.SpatialOperation.PoolPadding;
import io.github.pho001.synaptik.tensor.operation.SpatialOperation.TransposedConvolution;
import io.github.pho001.synaptik.tensor.shape.DynamicDimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import java.io.IOException;
import java.nio.file.Path;
import java.util.ArrayDeque;
import java.util.List;
import java.util.Map;
import java.util.Set;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertInstanceOf;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class AuthoredConvolutionExecutionTest {
    @ParameterizedTest
    @ValueSource(strings = {"xla", "iree"})
    void revisesBiaslessGroupedConvolutionAcrossSpatialAxesInALoadedScan(String backend, @TempDir Path temp)
            throws IOException {
        var input = HostValue.floats(Shape.of(1, 1, 2, 4, 4),
                1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16,
                -2, 3, 1, -4, 5, -1, 4, 2, 0, 6, -3, 8, 9, -2, 7, 5);
        var frame = input.descriptor().withShape(Shape.of(1, 2, 4, 4));
        var step = Model.builder().inputExact(frame).named("filter")
                .conv2d(2, 2, 2, new Conv2dAttrs(2, 1, 0, 0, 1, 1, 2), false).build();
        var model = ControlFlow.scan("frames", step, 0, List.of(input.descriptor()), 0, false);
        var name = "frames/step/filter";
        var weightName = name + "/weight";
        var weight = HostValue.floats(Shape.of(2, 1, 2, 2), 1, -1, 0, 2, 0, 2, -1, 1);
        var initial = model.initialState(Map.of(weightName, weight.toByteArray()));
        var original = saveAndReopen(temp.resolve("grouped.synmodel"), ModelPreparation.inference(model, initial));
        var revision = ModelRevision.open(original);
        var use = use(revision.definition(), name);
        var id = use.useId().orElseThrow();
        var roles = List.of(new ModelStructure.StateUse("weight", weightName));
        assertEquals(roles, use.stateUses());
        assertScanDataInlet(original, use);

        var edited = saveAndReopen(temp.resolve("grouped-stride.synmodel"),
                revision.withConvolutionStride(id, 1, 2).build(true).artifact());
        var reopened = use(ModelRevision.open(edited).definition(), name);
        assertEquals(use.useId(), reopened.useId());
        assertEquals(roles, reopened.stateUses());
        assertScanDataInlet(edited, reopened);
        assertStatePreserved(model, initial, original, edited, weightName);

        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend))) {
            var execution = Execution.on(runtime);
            // Rows 0 and 2 with three columns become three rows with columns 0 and 2.
            assertPrediction(execution, original, input, Shape.of(1, 1, 2, 2, 3),
                    11, 13, 15, 27, 29, 31, 0, 7, -10, 1, 3, 14);
            assertPrediction(execution, edited, input, Shape.of(1, 1, 2, 3, 2),
                    11, 15, 19, 23, 27, 31, 0, -10, 4, 15, 1, 14);
        }
    }

    @ParameterizedTest
    @ValueSource(strings = {"xla", "iree"})
    void revisesGroupedTransposeStrideWithoutChangingTheInputFirstWeightsOrAsymmetricCrop(String backend,
                                                                                          @TempDir Path temp)
            throws IOException {
        var input = HostValue.floats(Shape.of(1, 4, 2), 1, 3, 2, 4, 5, 7, 6, 8);
        var geometry = new TransposedConvolution(List.of(new TransposedConvolution.Axis(2, 1, 1, 0, 1, -1, 2)),
                PoolPadding.EXPLICIT, 2, true);
        var model = Model.builder().inputExact(input.descriptor()).named("up").convTranspose(2, geometry).build();
        var weight = HostValue.floats(Shape.of(4, 1, 2), 2, 5, 7, 11, 13, 17, 19, 23);
        var bias = HostValue.floats(Shape.of(2), .25f, -.5f);
        var initial = model.initialState(Map.of("up/weight", weight.toByteArray(), "up/bias", bias.toByteArray()));
        var original = saveAndReopen(temp.resolve("transpose.synmodel"), ModelPreparation.inference(model, initial));
        assertEquals(weight.descriptor(), original.state().schema().entry("up/weight").descriptor());
        var revision = ModelRevision.open(original);
        var use = use(revision.definition(), "up");
        var id = use.useId().orElseThrow();
        var roles = List.of(new ModelStructure.StateUse("weight", "up/weight"),
                new ModelStructure.StateUse("bias", "up/bias"));
        assertEquals(roles, use.stateUses());
        assertRootDataInlet(original, use);
        // Output padding 1 remains valid at stride 3, but not at stride 1 with dilation 1.
        assertThrows(IllegalArgumentException.class, () -> revision.withConvolutionStride(id, 1).build(true));

        var edited = saveAndReopen(temp.resolve("transpose-stride.synmodel"),
                revision.withConvolutionStride(id, 3).build(true).artifact());
        var reopened = use(ModelRevision.open(edited).definition(), "up");
        assertEquals(use.useId(), reopened.useId());
        assertEquals(roles, reopened.stateUses());
        assertRootDataInlet(edited, reopened);
        assertStatePreserved(model, initial, original, edited, "up/weight", "up/bias");

        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend))) {
            var execution = Execution.on(runtime);
            // Leading crop drops the first tap; output padding leaves the last position bias-only.
            assertPrediction(execution, original, input, Shape.of(1, 2, 4),
                    27.25f, 34.25f, 59.25f, .25f, 222.5f, 242.5f, 302.5f, -.5f);
            assertPrediction(execution, edited, input, Shape.of(1, 2, 5),
                    27.25f, .25f, 34.25f, 59.25f, .25f, 222.5f, -.5f, 242.5f, 302.5f, -.5f);
        }
    }

    @ParameterizedTest
    @ValueSource(ints = {1, 3})
    void editsRemainingSpatialRanksAndRecreatesSeededGroupedFilters(int rank, @TempDir Path temp) throws IOException {
        var shape = rank == 1 ? Shape.of(1, 4, 5) : Shape.of(1, 4, 3, 5, 5);
        var input = new TensorDescriptor(DataType.FLOAT32, shape);
        var builder = Model.builder().inputExact(input).seed(7331).named("filter");
        var model = (rank == 1 ? builder.conv1d(6, 2, new Conv1dAttrs(1, 0, 1, 2), true)
                : builder.conv3d(6, 1, 2, 2, new Conv3dAttrs(1, 1, 1, 0, 0, 0, 1, 1, 1, 2), true)).build();
        var initial = model.initialState();
        var original = saveAndReopen(temp.resolve("filter.synmodel"), ModelPreparation.inference(model, initial));
        var revision = ModelRevision.open(original);
        var filter = use(revision.definition(), "filter");
        var strides = rank == 1 ? new long[]{2} : new long[]{2, 2, 3};
        var edited = saveAndReopen(temp.resolve("filter-stride.synmodel"),
                revision.withConvolutionStride(filter.useId().orElseThrow(), strides).build(true).artifact());
        var reopened = ModelRevision.open(edited);
        var editedFilter = use(reopened.definition(), "filter");
        var expected = rank == 1 ? Shape.of(1, 6, 2) : Shape.of(1, 6, 2, 2, 2);
        assertEquals(List.of(input.withShape(expected)), editedFilter.layer().outputs());
        assertEquals(filter.useId(), editedFilter.useId());
        var fresh = reopened.build(false);
        assertEquals(List.of("filter/bias", "filter/weight"), fresh.initialized().stream().map(entry -> entry.name()).toList());
        assertStatePreserved(model, initial, edited, fresh.artifact(), "filter/weight", "filter/bias");
    }

    @Test
    void refusesToMoveASymbolicExtentIntoTransposeChannelsBeforeSaving(@TempDir Path temp) throws IOException {
        var one = new StaticDimension(1);
        var width = new DynamicDimension("width");
        var input = new TensorDescriptor(DataType.FLOAT32, Shape.ofDimensions(one, new StaticDimension(4), width));
        var geometry = new TransposedConvolution(List.of(new TransposedConvolution.Axis(1, 1, 0, 0, 0, -1, 1)),
                PoolPadding.EXPLICIT, 2, false);
        var model = Model.builder().inputExact(input).named("layout").permute(0, 1, 2)
                .named("up").convTranspose(2, geometry).build();
        var artifact = saveAndReopen(temp.resolve("symbolic-transpose.synmodel"), ModelPreparation.inference(model, model.initialState()));
        var revision = ModelRevision.open(artifact);
        var layout = use(revision.definition(), "layout").useId().orElseThrow();

        var failure = assertThrows(IllegalArgumentException.class, () -> revision.withTransformAxes(layout, 1, 2, 0));
        assertTrue(failure.getMessage().contains("fixed input channels"), failure::getMessage);
        var allowed = revision.withTransformAxes(layout, 2, 1, 0).build(true).artifact();
        var output = use(ModelRevision.open(allowed).definition(), "up").layer().outputs().getFirst();
        assertEquals(Shape.ofDimensions(width, new StaticDimension(2), one), output.shape());
        assertEquals(-1L, artifact.state().data("up/weight").mismatch(allowed.state().data("up/weight")));
    }

    private static void assertScanDataInlet(ModelArtifact artifact, ModelStructure use) {
        var source = artifact.program().source().orElseThrow();
        var path = use.anchor().orElseThrow().region();
        assertEquals(1, path.size());
        var scope = path.getFirst();
        assertEquals("body", scope.regionName());
        var scan = assertInstanceOf(GraphOperation.Scan.class, source.graph().node(scope.enclosingNode()).operation());
        var body = scan.body().graph();
        // An imported Sequential can name the frame through an enclosing inlet alias.
        var ports = new AuthoredPorts(body);
        var operands = ports.inputs(use);
        assertEquals(1, operands.size());
        var frame = operands.getFirst();
        while (ports.producer(frame) != null && ports.producer(frame).operation() instanceof GraphOperation.Alias)
            frame = ports.producer(frame).inputs().getFirst();
        assertEquals(body.inputs().getFirst(), frame);
    }

    private static void assertRootDataInlet(ModelArtifact artifact, ModelStructure use) {
        var source = artifact.program().source().orElseThrow();
        assertTrue(use.anchor().orElseThrow().region().isEmpty());
        var data = source.graph().inputs().get(source.inputs().getFirst().graphInputIndex());
        assertEquals(List.of(data), new AuthoredPorts(source.graph()).inputs(use));
    }

    private static void assertStatePreserved(Model model, StateSnapshot initial, ModelArtifact original,
                                             ModelArtifact edited, String... names) {
        var slots = model.source().orElseThrow().stateSlots();
        assertEquals(Set.of(names), slots.keySet());
        for (var artifact : List.of(original, edited)) {
            assertEquals(initial.schema(), artifact.state().schema());
            // Slot equality includes the owner UUID, independently of the payload bytes.
            assertEquals(slots, artifact.program().source().orElseThrow().stateSlots());
            for (var name : names) assertEquals(-1L, initial.data(name).mismatch(artifact.state().data(name)), name);
        }
    }

    private static ModelStructure use(ModelStructure root, String name) {
        var pending = new ArrayDeque<ModelStructure>();
        pending.add(root);
        while (!pending.isEmpty()) {
            var use = pending.removeFirst();
            if (use.layer().name().equals(name)) return use;
            pending.addAll(use.children());
        }
        throw new AssertionError("Missing convolution use: " + name);
    }

    private static ModelArtifact saveAndReopen(Path path, ModelArtifact artifact) throws IOException {
        Artifacts.save(path, artifact);
        return Artifacts.load(path);
    }

    private static void assertPrediction(Execution execution, ModelArtifact artifact, HostValue input,
                                         Shape shape, float... values) {
        try (var session = execution.load(artifact).compileInference()) {
            var outputs = session.run(List.of(input));
            assertEquals(1, outputs.size());
            var output = outputs.getFirst();
            assertEquals(new TensorDescriptor(DataType.FLOAT32, shape), output.descriptor());
            assertArrayEquals(values, output.toFloatArray());
        }
    }
}
