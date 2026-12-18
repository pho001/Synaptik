package io.github.pho001.synaptik.execution;

import io.github.pho001.synaptik.artifact.ArtifactMigration;
import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelPreparation;
import io.github.pho001.synaptik.artifact.ModelProgram;
import io.github.pho001.synaptik.artifact.ModelRevision;
import io.github.pho001.synaptik.graph.capture.CaptureRequest;
import io.github.pho001.synaptik.graph.capture.StateCapture;
import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.model.ForwardMode;
import io.github.pho001.synaptik.nn.model.ForwardResult;
import io.github.pho001.synaptik.nn.model.LayerInfo;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.GraphRngState;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.ElementwiseOperation;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.training.Sgd;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.concurrent.atomic.AtomicInteger;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class ModelArtifactCapabilitiesExecutionTest {
    @ParameterizedTest
    @ValueSource(strings = {"xla", "iree"})
    void editsOnlyTheGatherNextToAnOpaqueStatefulCallback(String backend, @TempDir Path temp) throws Exception {
        var input = HostValue.floats(Shape.of(3, 3), 1, 2, 5, 7, 11, 13, 17, 19, 23);
        var indices = HostValue.longs(Shape.of(3), 2, 0, 2);
        var offset = HostValue.floats(Shape.scalar(), 10);
        var slot = "offset/value";
        var schema = new StateSchema(List.of(new StateEntry(slot, StateRole.BUFFER, offset.descriptor())));
        var calls = new AtomicInteger();
        var model = Model.builder().inputExact(input.descriptor()).input("ids", indices.descriptor())
                .named("encoder").linear(3, false)
                .named("opaque").then(schema, Map.of(slot, Tensor.input(offset.descriptor())), (value, state) -> {
                    calls.incrementAndGet();
                    return value.add(state.get(slot));
                })
                .named("select").gather("ids", 1).named("head").linear(1, false).build();
        var state = model.initialState(Map.of(slot, offset.toByteArray(),
                "encoder/weight", HostValue.floats(Shape.of(3, 3), 1, 0, 0, 0, 1, 0, 0, 0, 1).toByteArray(),
                "head/weight", HostValue.floats(Shape.of(1, 3), 1, 0, 2).toByteArray()));
        var original = save(temp.resolve("opaque.synmodel"), ModelPreparation.inference(model, state));
        int authoredCalls = calls.get();
        var opened = ModelRevision.open(original);
        var opaque = use(opened, "opaque");
        assertEquals("Opaque", opaque.layer().kind());
        assertTrue(opaque.children().isEmpty());
        assertThrows(IllegalArgumentException.class, () -> opened.withActivationParameter(opaque.useId().orElseThrow(), .5));
        var edited = save(temp.resolve("neighbor-axis.synmodel"),
                opened.withGatherAxis(use(opened, "select").useId().orElseThrow(), 0).build(true).artifact());
        var reopened = ModelRevision.open(edited);
        assertEquals("0", use(reopened, "select").attributes().get("axis"));
        assertEquals(opaque, use(reopened, "opaque"));
        assertEquals(opened.authoredSource().orElseThrow().stateSlots(), reopened.authoredSource().orElseThrow().stateSlots());
        for (var entry : state.schema().entries())
            assertEquals(-1L, state.data(entry.name()).mismatch(edited.state().data(entry.name())), entry.name());

        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
             var prior = Execution.on(runtime).load(original).compileInference();
             var next = Execution.on(runtime).load(edited).compileInference()) {
            var batch = List.of(input, indices);
            assertArrayEquals(new float[]{45, 69, 99}, prior.run(batch).getFirst().toFloatArray());
            assertArrayEquals(new float[]{93, 41, 93}, next.run(batch).getFirst().toFloatArray());
        }
        assertEquals(authoredCalls, calls.get(), "opening or editing the saved graph must not consult Java authoring code");
    }

    @ParameterizedTest
    @ValueSource(strings = {"xla", "iree"})
    void runsAndSelectsPublicationsFromAGraphWithoutAnNnDefinition(String backend, @TempDir Path temp) throws IOException {
        var input = HostValue.longs(Shape.of(2), 3, 11);
        var x = Tensor.input(input.descriptor());
        var schema = new StateSchema(List.of());
        var graph = StateCapture.capture(CaptureRequest.forward(List.of(x.neg(), x.add(ScalarValue.int64(5))))
                .withInputs(List.of(x)), schema, Map.of(), Map.of());
        var program = new ModelProgram(graph, Optional.empty(), Map.of())
                .withPortNames(List.of("samples"), List.of("negative", "shifted"));
        var before = save(temp.resolve("raw-graph.synmodel"), new ModelArtifact(program, StateSnapshot.of(schema, Map.of())));
        var revision = ModelRevision.open(before);
        assertTrue(revision.authoredSource().isEmpty());
        assertEquals("Captured", revision.definition().layer().kind());
        assertTrue(revision.importDiagnostic().contains("captured inference"));
        var root = revision.definition();
        var attrs = new HashMap<>(root.attributes());
        attrs.put("output/0", "captured:1");
        var selected = revision.withDefinition(new ModelStructure(root.layer(), root.children(), attrs)).build(true);
        var after = save(temp.resolve("raw-graph-republished.synmodel"), selected.artifact());
        assertEquals(List.of("samples"), after.program().inputNames());
        assertEquals(List.of("negative", "shifted"), after.program().outputNames());
        assertTrue(after.program().structure().isEmpty(), "a captured view is not stored as an NN hierarchy");
        var reopened = ModelRevision.open(after);
        assertEquals("Captured", reopened.definition().layer().kind());
        var error = assertThrows(IllegalStateException.class, () -> reopened.build(true)
                .prepareTraining(0, input.descriptor(), (prediction, truth) -> prediction.sub(truth).abs(), new Sgd(.1), true));
        assertTrue(error.getMessage().contains("NN definition"), error::getMessage);
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
             var original = Execution.on(runtime).load(before).compileInference();
             var republished = Execution.on(runtime).load(after).compileInference()) {
            var initial = original.run(List.of(input));
            assertArrayEquals(new long[]{-3, -11}, initial.getFirst().toLongArray());
            assertArrayEquals(new long[]{8, 16}, initial.getLast().toLongArray());
            var both = republished.run(List.of(input));
            assertArrayEquals(new long[]{8, 16}, both.getFirst().toLongArray());
            assertArrayEquals(new long[]{8, 16}, both.getLast().toLongArray());
        }
    }

    @ParameterizedTest
    @ValueSource(strings = {"xla", "iree"})
    void duplicatesAPublicationWithoutChangingThePrivateRngUpdate(String backend, @TempDir Path temp) throws IOException {
        var rng = Tensor.input(DataType.INT64, Shape.of(2));
        var draw = GraphRngState.fromTensor(rng).uniform(Shape.of(3), DataType.FLOAT32);
        var schema = new StateSchema(List.of(new StateEntry("rng", StateRole.RNG, rng.descriptor())));
        var graph = StateCapture.capture(CaptureRequest.forward(List.of(draw.output())).withInputs(List.of(rng)),
                schema, Map.of("rng", rng), Map.of("rng", draw.nextState().tensor()));
        var state = StateSnapshot.of(schema, Map.of("rng", HostValue.longs(Shape.of(2), 8, 13).toByteArray()));
        var program = new ModelProgram(graph, Optional.empty(), Map.of()).withPortNames(List.of(), List.of("output_1"));
        var before = save(temp.resolve("rng.synmodel"), new ModelArtifact(program, state));
        var revision = ModelRevision.open(before);
        var root = revision.definition();
        var layer = root.layer();
        var duplicated = new ModelStructure(new LayerInfo(layer.name(), layer.kind(), layer.inputs(),
                List.of(layer.outputs().getFirst(), layer.outputs().getFirst()), layer.stateNames()),
                List.of(), Map.of("output/0", "captured:0", "output/1", "captured:0"));
        var after = save(temp.resolve("rng-projected.synmodel"), revision.withDefinition(duplicated).build(true).artifact());
        assertEquals(List.of("output_1", "output_2"), after.program().outputNames());
        assertEquals(2, after.program().inference().forwardOutputCount());
        assertEquals(2, after.program().inference().bindings().getFirst().updateIndex().orElseThrow());
        var shrunk = save(temp.resolve("rng-shrunk.synmodel"),
                ModelRevision.open(after).withDefinition(root).build(true).artifact());
        assertEquals(List.of("output_1"), shrunk.program().outputNames());
        assertEquals(1, shrunk.program().inference().bindings().getFirst().updateIndex().orElseThrow());
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
             var original = Execution.on(runtime).load(before).compileInference();
             var projected = Execution.on(runtime).load(after).compileInference();
             var restored = Execution.on(runtime).load(shrunk).compileInference()) {
            var drawn = original.run(List.of()).getFirst().toFloatArray();
            var outputs = projected.run(List.of());
            assertArrayEquals(drawn, outputs.getFirst().toFloatArray());
            assertArrayEquals(drawn, outputs.getLast().toFloatArray());
            assertArrayEquals(drawn, restored.run(List.of()).getFirst().toFloatArray());
            var advanced = original.snapshot().data("rng");
            assertEquals(-1L, advanced.mismatch(projected.snapshot().data("rng")));
            assertEquals(-1L, advanced.mismatch(restored.snapshot().data("rng")));
            assertTrue(state.data("rng").mismatch(advanced) >= 0, "the inference advanced its RNG");
        }
    }

    @ParameterizedTest
    @ValueSource(strings = {"xla", "iree"})
    void insertsAndReopensAStatelessLayerOnOneWiredPublication(String backend, @TempDir Path temp) throws IOException {
        var input = HostValue.floats(Shape.of(1, 2), -4, 5);
        var signature = List.of(input.descriptor());
        var draft = ModelRevision.create(signature, PrecisionPolicy.FLOAT32);
        var projection = new ModelStructure(new LayerInfo("projection", "Linear", signature, signature, List.of()),
                List.of(), Map.of("input/0", "in:0", "outFeatures", "2", "bias", "false"));
        var wired = new ModelStructure(new LayerInfo("model", "Wired", signature,
                List.of(input.descriptor(), input.descriptor()), List.of()), List.of(projection),
                Map.of("precision", "FLOAT32", "output/0", "out:0:projection", "output/1", "out:0:projection"));
        var frozen = draft.withDefinition(wired).build(false).artifact();
        var weight = HostValue.floats(Shape.of(2, 2), 1, 0, 0, 1).toByteArray();
        var state = StateSnapshot.of(frozen.state().schema(), Map.of("projection/weight", weight));
        var program = frozen.program().withPortNames(List.of("features"), List.of("raw", "adjusted"));
        var original = save(temp.resolve("wired.synmodel"), ArtifactMigration.promoteDefinition(new ModelArtifact(program, state)));
        var revision = ModelRevision.open(original);
        var layer = Model.builder().inputExact(input.descriptor()).named("adjust").leakyRelu(.25).build();
        var stateful = Model.builder().inputExact(input.descriptor()).named("extra").linear(2).build();
        var refusal = assertThrows(IllegalArgumentException.class, () -> revision.withLayerAtPublication(1, stateful));
        assertTrue(refusal.getMessage().contains("stateless"), refusal::getMessage);
        var inserted = save(temp.resolve("inserted.synmodel"), revision.withLayerAtPublication(1, layer).build(true).artifact());
        var reopened = ModelRevision.open(inserted);
        var use = reopened.definition().children().stream().filter(child -> child.layer().name().equals("adjust"))
                .findFirst().orElseThrow().useId().orElseThrow();
        var changed = save(temp.resolve("edited.synmodel"), reopened.withActivationParameter(use, .5).build(true).artifact());
        assertEquals(List.of("raw", "adjusted"), changed.program().outputNames());
        assertArrayEquals(weight, changed.state().data("projection/weight").toArray(java.lang.foreign.ValueLayout.JAVA_BYTE));
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
             var first = Execution.on(runtime).load(inserted).compileInference();
             var second = Execution.on(runtime).load(changed).compileInference()) {
            var initial = first.run(List.of(input));
            assertArrayEquals(new float[]{-4, 5}, initial.getFirst().toFloatArray());
            assertArrayEquals(new float[]{-1, 5}, initial.getLast().toFloatArray());
            var edited = second.run(List.of(input));
            assertArrayEquals(new float[]{-4, 5}, edited.getFirst().toFloatArray());
            assertArrayEquals(new float[]{-2, 5}, edited.getLast().toFloatArray());
        }
    }

    @ParameterizedTest
    @ValueSource(strings = {"xla", "iree"})
    void removesAWiredBlockAndReconnectsAllConsumersWithOnlyLiveState(String backend, @TempDir Path temp) throws IOException {
        var input = HostValue.floats(Shape.of(1, 2), -2, 3);
        var signature = List.of(input.descriptor());
        var builder = ModelRevision.create(signature, PrecisionPolicy.FLOAT32);
        var kept = new ModelStructure(new LayerInfo("keep", "Linear", signature, signature, List.of()), List.of(),
                Map.of("input/0", "in:0", "outFeatures", "2", "bias", "false"));
        var removed = new ModelStructure(new LayerInfo("remove", "Linear", signature, signature, List.of()), List.of(),
                Map.of("input/0", "out:0:keep", "outFeatures", "2", "bias", "false"));
        var consumer = new ModelStructure(new LayerInfo("positive", "ReLU", signature, signature, List.of()), List.of(),
                Map.of("input/0", "out:0:remove"));
        var root = new ModelStructure(new LayerInfo("model", "Wired", signature,
                List.of(input.descriptor(), input.descriptor(), input.descriptor()), List.of()), List.of(kept, removed, consumer),
                Map.of("precision", "FLOAT32", "output/0", "out:0:keep", "output/1", "out:0:remove", "output/2", "out:0:positive"));
        var frozen = builder.withDefinition(root).build(false).artifact();
        var values = Map.of("keep/weight", HostValue.floats(Shape.of(2, 2), 2, 0, 0, 3).toByteArray(),
                "remove/weight", HostValue.floats(Shape.of(2, 2), -1, 0, 0, 2).toByteArray());
        var originalState = StateSnapshot.of(frozen.state().schema(), values);
        var outputNames = List.of("features", "scores", "positive");
        var named = frozen.program().withPortNames(List.of("input"), outputNames);
        var original = save(temp.resolve("wired.synmodel"), ArtifactMigration.promoteDefinition(new ModelArtifact(named, originalState)));
        var revision = ModelRevision.open(original);
        var use = revision.definition().children().stream().filter(child -> child.layer().name().equals("remove"))
                .findFirst().orElseThrow().useId().orElseThrow();
        var saved = save(temp.resolve("removed.synmodel"), revision.withoutUse(use).build(true).artifact());
        var surviving = saved.program().source().orElseThrow().structure().children();
        assertTrue(surviving.stream().noneMatch(child -> child.useId().filter(use::equals).isPresent()));
        assertEquals(List.of("keep/weight"), saved.state().schema().entries().stream().map(StateEntry::name).toList());
        assertEquals(-1L, saved.state().data("keep/weight").mismatch(original.state().data("keep/weight")));
        assertEquals(outputNames, saved.program().outputNames());
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
             var before = Execution.on(runtime).load(original).compileInference();
             var after = Execution.on(runtime).load(saved).compileInference()) {
            var previous = before.run(List.of(input));
            assertArrayEquals(new float[]{4, 18}, previous.get(1).toFloatArray());
            assertArrayEquals(new float[]{4, 18}, previous.get(2).toFloatArray());
            var result = after.run(List.of(input));
            assertArrayEquals(previous.getFirst().toFloatArray(), result.getFirst().toFloatArray());
            assertArrayEquals(new float[]{-4, 9}, result.get(1).toFloatArray());
            assertArrayEquals(new float[]{0, 9}, result.get(2).toFloatArray());
        }
    }

    @ParameterizedTest
    @ValueSource(strings = {"xla", "iree"})
    void runsJavaTrainingOnACallerSuppliedActivationButRefusesToExportThatPhase(
            String backend, @TempDir Path temp) throws IOException {
        var input = HostValue.floats(Shape.of(2), -3, 7);
        var weight = Tensor.input(DataType.FLOAT32, Shape.scalar());
        var schema = new StateSchema(List.of(new StateEntry("weight", StateRole.PARAMETER, weight.descriptor())));
        var model = Model.define(PrecisionPolicy.FLOAT32, List.of(input.descriptor()), schema, Map.of("weight", weight),
                (inputs, state, mode) -> {
                    var x = inputs.getFirst();
                    if (mode == ForwardMode.TRAINING) {
                        // The training calibration is defined for caller-composed magnitudes only.
                        // The exported phase would receive an unbound input, not that composition.
                        x.provenance().filter(p -> p.producer().operation() instanceof ElementwiseOperation.Abs)
                                .orElseThrow(() -> new UnsupportedOperationException(
                                        "training calibration requires a caller-supplied Abs activation"));
                        x = x.neg();
                    }
                    return ForwardResult.of(x.mul(state.get("weight")));
                });
        assertTrue(model.source().isEmpty());
        var weightBytes = HostValue.floats(Shape.scalar(), 3);
        var snapshot = model.initialState(Map.of("weight", weightBytes.toByteArray()));
        var inference = save(temp.resolve("inference.synmodel"), ModelPreparation.inference(model, snapshot));
        assertTrue(ModelRevision.open(inference).authoredSource().isEmpty());
        assertTrue(inference.program().training().isEmpty());
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
             var savedInference = Execution.on(runtime).load(inference).compileInference()) {
            var data = Tensor.input(input.descriptor());
            var training = model.forward(data.abs(), ForwardMode.TRAINING).output();
            var javaResult = Execution.on(runtime).compute(List.of(training), Map.of(data, input, weight, weightBytes));
            assertArrayEquals(new float[]{-9, -21}, javaResult.getFirst().toFloatArray());
            assertArrayEquals(new float[]{9, 21}, savedInference.run(List.of(HostValue.floats(Shape.of(2), 3, 7)))
                    .getFirst().toFloatArray());
        }
        var target = temp.resolve("training.synmodel");
        var objective = new ModelPreparation.Objective(0, input.descriptor(),
                (prediction, truth) -> prediction.sub(truth).abs().mean(), Map.of());
        var error = assertThrows(UnsupportedOperationException.class, () -> Artifacts.save(target,
                ModelPreparation.training(model, snapshot, objective, Optional.empty(), new Sgd(.1), false, Optional.empty())));
        assertEquals("training calibration requires a caller-supplied Abs activation", error.getMessage());
        assertTrue(Files.notExists(target), "an unsupported training phase must not publish a file");
    }

    private static ModelStructure use(ModelRevision revision, String name) {
        return revision.definition().children().stream().filter(child -> child.layer().name().equals(name)).findFirst().orElseThrow();
    }

    private static ModelArtifact save(Path file, ModelArtifact artifact) throws IOException {
        Artifacts.save(file, artifact);
        return Artifacts.load(file);
    }
}
