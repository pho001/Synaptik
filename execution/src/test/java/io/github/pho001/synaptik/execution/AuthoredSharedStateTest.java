package io.github.pho001.synaptik.execution;

import io.github.pho001.synaptik.artifact.ArtifactLimits;
import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelPreparation;
import io.github.pho001.synaptik.artifact.ModelRevision;
import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.layers.control.Merging;
import io.github.pho001.synaptik.nn.model.AuthoredPorts;
import io.github.pho001.synaptik.nn.model.ForwardMode;
import io.github.pho001.synaptik.nn.model.ForwardResult;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.training.optimizer.Sgd;
import java.io.IOException;
import java.nio.file.Path;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.Set;
import java.util.stream.Stream;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

import static org.junit.jupiter.api.Assertions.*;

class AuthoredSharedStateTest {
    private static final String TABLE = "tokens/weight";
    private static final String BIAS = "head/bias";
    private static final Shape MATRIX = Shape.of(1, 2);
    private static final TensorDescriptor SCALAR = new TensorDescriptor(DataType.FLOAT32, Shape.scalar());

    @ParameterizedTest
    @ValueSource(strings = {"xla", "iree"})
    void gradientFromEachBranchReachesTheSameCanonicalWeightAfterOpening(String backend, @TempDir Path temp) throws Exception {
        var gain = gain();
        var shared = branchPair(gain, gain);
        var independent = branchPair(gain(), gain());
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend))) {
            var execution = Execution.on(runtime);
            for (var model : List.of(shared, independent)) {
                var values = new HashMap<String, byte[]>();
                model.parameters().forEach(name -> values.put(name, HostValue.floats(Shape.of(1, 1), 4).toByteArray()));
                var saved = roundTrip(temp.resolve((model == shared ? "shared" : "independent") + ".synmodel"),
                        ModelPreparation.inference(model, model.initialState(values)));
                var reopened = reopen(saved);
                var source = reopened.source().orElseThrow();
                var affine = uses(source.structure()).filter(use -> use.layer().kind().equals("Linear")).toList();
                assertEquals(2, affine.size());
                assertNotEquals(affine.getFirst().useId().orElseThrow(), affine.getLast().useId().orElseThrow());
                assertNotEquals(affine.getFirst().anchor().orElseThrow(), affine.getLast().anchor().orElseThrow());
                var left = affine.getFirst().stateUses().getFirst();
                var right = affine.getLast().stateUses().getFirst();
                assertEquals("weight", left.role());
                assertEquals("weight", right.role());
                assertEquals(model == shared, left.slot().equals(right.slot()));
                assertEquals(model == shared, source.stateSlots().get(left.slot()).ownerId()
                        .equals(source.stateSlots().get(right.slot()).ownerId()));
                assertEquals(model == shared ? List.of(left.slot()) : List.of(left.slot(), right.slot()), reopened.parameters());

                var inputs = symbols(reopened);
                var bindings = bind(reopened, saved.state(), inputs, List.of(HostValue.floats(MATRIX, 2, 3)));
                var output = reopened.forward(inputs, ForwardMode.TRAINING).output();
                var targets = reopened.parameters().stream().map(reopened.stateInputs()::get).toList();
                var gradient = execution.backward(output.sum(), targets, bindings);
                assertArrayEquals(new float[]{20}, gradient.objective().toFloatArray());
                if (model == shared) {
                    assertArrayEquals(new float[]{5}, gradient.gradients().getFirst().toFloatArray());
                } else {
                    assertArrayEquals(new float[]{2}, gradient.gradients().getFirst().toFloatArray());
                    assertArrayEquals(new float[]{3}, gradient.gradients().getLast().toFloatArray());
                }
            }
        }
        var wide = Model.builder().input(DataType.FLOAT32, 1, 64).seed(17)
                .named("left").linear(64).named("right").linear(64).build();
        var savedWide = roundTrip(temp.resolve("two-linears.synmodel"), ModelPreparation.inference(wide, wide.initialState()));
        var source = savedWide.program().source().orElseThrow();
        assertEquals(List.of("left/bias", "left/weight", "right/bias", "right/weight"), reopen(savedWide).parameters());
        assertNotEquals(source.stateSlots().get("left/weight").ownerId(), source.stateSlots().get("right/weight").ownerId());
        assertNotEquals(-1L, savedWide.state().data("left/weight").mismatch(savedWide.state().data("right/weight")));
    }

    @ParameterizedTest
    @ValueSource(strings = {"xla", "iree"})
    void sequentialAndBranchUseTheLatestBufferInEachExplicitForward(String backend, @TempDir Path temp) throws Exception {
        var shared = Tensor.input(SCALAR);
        var writer = Model.define(PrecisionPolicy.FLOAT32, List.of(SCALAR),
                new StateSchema(List.of(new StateEntry("write", StateRole.BUFFER, SCALAR))), Map.of("write", shared),
                (inputs, state, mode) -> new ForwardResult(List.of(state.get("write")),
                        mode == ForwardMode.TRAINING ? Map.of("write", inputs.getFirst()) : Map.of()));
        var reader = Model.define(PrecisionPolicy.FLOAT32, List.of(SCALAR),
                new StateSchema(List.of(new StateEntry("read", StateRole.BUFFER, SCALAR))), Map.of("read", shared),
                (inputs, state, mode) -> ForwardResult.of(state.get("read")));
        var sequential = Model.builder().inputExact(SCALAR).then("writer", writer).then("reader", reader).build();
        var branches = Merging.stack("pair", 0, List.of(new Merging.Branch("writer", writer), new Merging.Branch("reader", reader)));
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend))) {
            var execution = Execution.on(runtime);
            for (var model : List.of(sequential, branches)) {
                var name = model.schema().entries().getFirst().name();
                var initial = model.initialState(Map.of(name, HostValue.floats(Shape.scalar(), 5).toByteArray()));
                var saved = roundTrip(temp.resolve((model == sequential ? "sequence" : "branches") + ".synmodel"),
                        ModelPreparation.inference(model, initial));
                var reopened = reopen(saved);
                var roles = uses(reopened.structure()).flatMap(use -> use.stateUses().stream()).toList();
                assertEquals(List.of(new ModelStructure.StateUse("write", name), new ModelStructure.StateUse("read", name)), roles);
                assertEquals(1, reopened.schema().entries().size());
                assertEquals(-1L, initial.data(name).mismatch(saved.state().data(name)));
                var input = symbols(reopened);
                for (int previous : List.of(5, 7)) {
                    var bindings = bind(reopened, saved.state(), input, List.of(HostValue.floats(Shape.scalar(), 6)));
                    // The alternate caller state is not the value from the opened file.
                    bindings.put(reopened.stateInputs().get(name), HostValue.floats(Shape.scalar(), previous));
                    var inference = reopened.forward(input, ForwardMode.INFERENCE);
                    assertTrue(inference.updates().isEmpty());
                    assertArrayEquals(model == sequential ? new float[]{previous} : new float[]{previous, previous},
                            execution.compute(List.of(inference.output()), bindings).getFirst().toFloatArray());
                    var training = reopened.forward(input, ForwardMode.TRAINING);
                    assertEquals(Set.of(name), training.updates().keySet());
                    var actual = execution.compute(List.of(training.output(), training.updates().get(name)), bindings);
                    assertArrayEquals(model == sequential ? new float[]{6} : new float[]{previous, 6}, actual.getFirst().toFloatArray());
                    assertArrayEquals(new float[]{6}, actual.getLast().toFloatArray());
                }
            }
        }
    }

    @ParameterizedTest
    @ValueSource(strings = {"xla", "iree"})
    void explicitlyRetainedFrozenTableSurvivesFreshHeadAndRemoval(String backend, @TempDir Path temp) throws Exception {
        var tokens = new TensorDescriptor(DataType.INT64, Shape.of(2));
        var table = Tensor.input(DataType.FLOAT32, Shape.of(3, 2));
        var bias = Tensor.input(DataType.FLOAT32, Shape.of(3));
        var embedding = Model.define(PrecisionPolicy.FLOAT32, List.of(tokens),
                new StateSchema(List.of(new StateEntry("weight", StateRole.PARAMETER, table.descriptor()))),
                Map.of("weight", table), (inputs, state, mode) ->
                        ForwardResult.of(state.get("weight").embedding(inputs.getFirst()))).withTrainableParameters(List.of());
        var model = Model.builder().inputExact(tokens).then("tokens", embedding).named("head").linear(table, bias).build();
        var snapshot = model.initialState(Map.of(TABLE, HostValue.floats(Shape.of(3, 2), 1, 2, -3, 4, 2, 0).toByteArray(),
                BIAS, HostValue.floats(Shape.of(3), .25f, -.5f, .75f).toByteArray()));
        assertEquals(List.of(BIAS, TABLE), model.parameters());
        assertEquals(List.of(BIAS), model.trainableParameters());
        var prepared = ModelPreparation.training(model, snapshot, new ModelPreparation.Objective(0, model.outputDescriptor(),
                (prediction, target) -> { var error = prediction.sub(target); return error.mul(error).mean(); }, Map.of()),
                Optional.empty(), new Sgd(.05, .5, 0), false, Optional.empty());
        var ids = HostValue.longs(tokens.shape(), 0, 2);
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend))) {
            var execution = Execution.on(runtime);
            StateSnapshot learned;
            try (var training = execution.load(prepared).compileTraining()) {
                training.run(List.of(ids, HostValue.floats(Shape.of(2, 3), new float[6])));
                learned = training.snapshot();
            }
            assertEquals(-1L, snapshot.data(TABLE).mismatch(learned.data(TABLE)));
            assertNotEquals(-1L, snapshot.data(BIAS).mismatch(learned.data(BIAS)));
            var base = roundTrip(temp.resolve("frozen-trained.synmodel"), new ModelArtifact(prepared.program(), learned));
            var opened = reopen(base);
            assertEquals(List.of(BIAS, TABLE), opened.parameters());
            assertEquals(List.of(BIAS), opened.trainableParameters());
            assertEquals(List.of(BIAS), base.program().training().orElseThrow().parameters());
            var tokenUse = use(opened.structure(), "tokens");
            var head = use(opened.structure(), "head");
            assertEquals(List.of(new ModelStructure.StateUse("weight", TABLE)), tokenUse.stateUses());
            assertEquals(List.of(new ModelStructure.StateUse("weight", TABLE), new ModelStructure.StateUse("bias", BIAS)), head.stateUses());
            var original = opened.source().orElseThrow();
            var canonical = original.stateSlots().get(TABLE);
            assertFalse(canonical.trainable());
            assertNotEquals(canonical.ownerId(), original.stateSlots().get(BIAS).ownerId());

            var revision = ModelRevision.open(base);
            assertThrows(IllegalArgumentException.class, () -> revision.withLinearHead(head.useId().orElseThrow(), 3, 713));
            var replaced = revision.withLinearHead(head.useId().orElseThrow(), 3, 713, Set.of("weight")).build(true);
            assertEquals(List.of(TABLE), replaced.retained().stream().map(StateEntry::name).toList());
            assertEquals(List.of(BIAS), replaced.initialized().stream().map(StateEntry::name).toList());
            var cold = roundTrip(temp.resolve("replacement.synmodel"), replaced.artifact());
            var coldModel = reopen(cold);
            var newHead = use(coldModel.structure(), "head");
            assertNotEquals(head.useId(), newHead.useId());
            assertEquals(tokenUse.useId(), use(coldModel.structure(), "tokens").useId());
            assertEquals(head.stateUses(), newHead.stateUses());
            assertEquals(canonical, coldModel.source().orElseThrow().stateSlots().get(TABLE));
            assertEquals(List.of(BIAS), coldModel.trainableParameters());
            assertTrue(cold.program().training().isEmpty());
            assertEquals(-1L, learned.data(TABLE).mismatch(cold.state().data(TABLE)));
            assertArrayEquals(new float[3], bytesAsFloats(cold.state(), BIAS));
            assertNotEquals(-1L, learned.data(BIAS).mismatch(cold.state().data(BIAS)));
            assertArrayEquals(new float[]{5, 5, 2, 2, -6, 4}, predict(execution, cold, ids).toFloatArray());

            var bypass = ModelRevision.open(cold).withoutUse(newHead.useId().orElseThrow(),
                    use(coldModel.structure(), "tokens").anchor().orElseThrow()).build(true);
            var retained = roundTrip(temp.resolve("without-head.synmodel"), bypass.artifact());
            var remaining = reopen(retained);
            assertEquals(List.of(TABLE), remaining.parameters());
            assertTrue(remaining.trainableParameters().isEmpty());
            assertEquals(canonical, remaining.source().orElseThrow().stateSlots().get(TABLE));
            assertEquals(-1L, learned.data(TABLE).mismatch(retained.state().data(TABLE)));
            assertArrayEquals(new float[]{1, 2, 2, 0}, predict(execution, retained, ids).toFloatArray());
        }
    }

    @Test
    void aRecipeForStatePublishedDirectlyFollowsItsCanonicalSlotIntoANestedModel(@TempDir Path temp) throws Exception {
        var model = Model.builder().input(DataType.FLOAT32, 2, 2).seed(913).identity().named("head").linear(2, false).build();
        var initial = model.initialState();
        String weight = "head/weight";
        var changed = model.initialState(Map.of(weight, HostValue.floats(Shape.of(2, 2), 1, 2, 3, 4).toByteArray()));
        var opened = roundTrip(temp.resolve("affine.synmodel"), ModelPreparation.inference(model, changed));
        var revision = ModelRevision.open(opened);
        var source = revision.authoredSource().orElseThrow();
        var formal = source.computation().bindings().get(source.computation().schema().indexOf(weight)).inputIndex();
        var direct = new ModelStructure.Anchor(List.of(), source.graph().inputs().get(formal));
        var bypass = revision.withoutUse(use(revision.definition(), "head").useId().orElseThrow(), direct).build(true);
        var saved = roundTrip(temp.resolve("public-state.synmodel"), bypass.artifact());
        assertEquals(-1L, changed.data(weight).mismatch(saved.state().data(weight)));

        var wrapped = Model.builder().inputExact(model.inputDescriptors().getFirst()).then("nested", reopen(saved)).build();
        var nested = roundTrip(temp.resolve("nested-state.synmodel"), ModelPreparation.inference(wrapped, wrapped.initialState()));
        var fresh = ModelRevision.open(nested).build(false);
        assertEquals(List.of("nested/" + weight), fresh.initialized().stream().map(StateEntry::name).toList());
        assertEquals(-1L, initial.data(weight).mismatch(fresh.artifact().state().data("nested/" + weight)));

        var identity = Model.builder().inputExact(model.inputDescriptors().getFirst()).identity().build();
        var sum = Merging.add("sum", List.of(new Merging.Branch("state", reopen(saved)), new Merging.Branch("input", identity)));
        var merged = roundTrip(temp.resolve("merged-state.synmodel"), ModelPreparation.inference(sum, sum.initialState()));
        var mergedRevision = ModelRevision.open(merged);
        var mergedSource = mergedRevision.authoredSource().orElseThrow();
        var path = "sum/state/" + weight;
        var index = mergedSource.computation().schema().indexOf(path);
        var weightInput = mergedSource.graph().inputs().get(mergedSource.computation().bindings().get(index).inputIndex());
        var branch = use(mergedSource.structure(), "sum/state");
        var groupResult = branch.children().getFirst().anchor().orElseThrow().result();
        var branchResult = branch.anchor().orElseThrow().result();
        var ports = new AuthoredPorts(mergedSource.graph());
        assertEquals(branchResult, ports.inputs(use(mergedSource.structure(), "sum/merge")).getFirst());
        assertEquals(List.of(groupResult), ports.producer(branchResult).inputs());
        assertEquals(List.of(weightInput), ports.producer(groupResult).inputs());
        assertEquals(-1L, initial.data(weight).mismatch(mergedRevision.build(false).artifact().state().data(path)));

        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"))) {
            var execution = Execution.on(runtime);
            assertArrayEquals(new float[]{1, 2, 3, 4}, predict(execution, nested,
                    HostValue.floats(Shape.of(2, 2), new float[4])).toFloatArray());
            assertArrayEquals(new float[]{3, 4, 5, 6}, predict(execution, merged,
                    HostValue.floats(Shape.of(2, 2), 2, 2, 2, 2)).toFloatArray());
        }
    }

    @Test
    void reopeningAMergePreservesTheExplicitOptimizerOrder(@TempDir Path temp) throws Exception {
        var input = new TensorDescriptor(DataType.FLOAT32, MATRIX);
        var name = "p".repeat(600);
        var head = Model.builder().inputExact(input).named(name).linear(2).build();
        var other = Model.builder().inputExact(input).named("projection").linear(2, false).build();
        var merged = Merging.add("sum", List.of(new Merging.Branch("head", head), new Merging.Branch("other", other)));
        var weight = "sum/head/" + name + "/weight";
        var bias = "sum/head/" + name + "/bias";
        var otherWeight = "sum/other/projection/weight";
        var selected = List.of(otherWeight, weight, bias);
        assertEquals(List.of(bias, weight, otherWeight), merged.schema().entries().stream().map(StateEntry::name).toList());
        var model = merged.withTrainableParameters(selected);
        var values = model.initialState();
        var defaults = ArtifactLimits.defaults();
        var limits = new ArtifactLimits(defaults.maxFileBytes(), defaults.maxObjects(), defaults.maxCollectionElements(),
                1024, defaults.maxTotalStringBytes(), defaults.maxDepth(), defaults.maxRank(), defaults.stateLimits());
        var path = temp.resolve("optimizer-order.synmodel");
        Artifacts.save(path, ModelPreparation.inference(model, values), limits);
        var reopened = reopen(Artifacts.load(path, limits));
        var objective = new ModelPreparation.Objective(0, input,
                (prediction, target) -> prediction.sub(target).sum(), Map.of());

        for (var candidate : List.of(model, reopened)) {
            assertEquals(selected, candidate.trainableParameters());
            var prepared = ModelPreparation.training(candidate, values, objective, Optional.empty(),
                    new Sgd(.1, .5, 0), false, Optional.empty());
            assertEquals(selected, prepared.program().training().orElseThrow().parameters());
        }
    }

    @Test
    void rejectedMergeIsNotCapturedAgainAsAnOpaqueCallback() {
        var input = new TensorDescriptor(DataType.FLOAT32, MATRIX);
        var buffer = Tensor.input(SCALAR);
        var observer = Model.define(PrecisionPolicy.FLOAT32, List.of(input),
                new StateSchema(List.of(new StateEntry("unused", StateRole.BUFFER, SCALAR))), Map.of("unused", buffer),
                (values, state, mode) -> {
                    var value = values.getFirst();
                    return ForwardResult.of(value.provenance().isPresent() ? value.neg() : value);
                });
        var identity = Model.builder().inputExact(input).identity().build();
        var standalone = Merging.add("sum", List.of(new Merging.Branch("plain", identity),
                new Merging.Branch("observer", observer)));
        var fluent = Model.builder().inputExact(input).fork("sum").branch("plain", identity).branch("observer", observer).add().build();
        var nested = Model.builder().inputExact(input).then("nested", standalone).build();
        var leaf = Tensor.input(input);
        var expression = leaf.neg();
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"))) {
            var execution = Execution.on(runtime);
            for (var model : List.of(standalone, fluent, nested)) {
                assertTrue(model.source().isEmpty(), "a provenance-sensitive merge must remain a Java definition");
                assertArrayEquals(new float[]{0, 0}, execution.compute(model.forward(expression),
                        Map.of(leaf, HostValue.floats(MATRIX, 2, -3))).toFloatArray());
            }
        }
    }

    private static Model gain() { return Model.builder().input(DataType.FLOAT32, 1, 1).named("gain").linear(1, false).build(); }

    private static Model branchPair(Model left, Model right) {
        return Merging.add("sum", List.of(
                new Merging.Branch("left", Model.builder().input(DataType.FLOAT32, 1, 2)
                        .sliceAxis(1, 0, 1, 1).then("multiply", left).build()),
                new Merging.Branch("right", Model.builder().input(DataType.FLOAT32, 1, 2)
                        .sliceAxis(1, 1, 2, 1).then("multiply", right).build())));
    }

    private static ModelArtifact roundTrip(Path path, ModelArtifact artifact) throws IOException {
        Artifacts.save(path, artifact);
        return Artifacts.load(path);
    }

    private static Model reopen(ModelArtifact artifact) {
        var source = artifact.program().source().orElseThrow();
        return Model.fromSource(source, artifact.state().project(source.computation().schema()));
    }

    private static List<Tensor> symbols(Model model) { return model.inputDescriptors().stream().map(Tensor::input).toList(); }

    private static HashMap<Tensor, HostValue> bind(Model model, StateSnapshot state, List<Tensor> symbols, List<HostValue> values) {
        var bindings = new HashMap<Tensor, HostValue>();
        for (int i = 0; i < symbols.size(); i++) bindings.put(symbols.get(i), values.get(i));
        for (var entry : model.schema().entries())
            bindings.put(model.stateInputs().get(entry.name()), HostValue.copyOf(entry.descriptor(), state.data(entry.name())));
        return bindings;
    }

    private static float[] bytesAsFloats(StateSnapshot state, String name) {
        return HostValue.copyOf(state.schema().entry(name).descriptor(), state.data(name)).toFloatArray();
    }

    private static HostValue predict(Execution execution, ModelArtifact artifact, HostValue input) {
        try (var session = execution.load(artifact).compileInference()) { return session.run(List.of(input)).getFirst(); }
    }

    private static Stream<ModelStructure> uses(ModelStructure root) {
        return Stream.concat(Stream.of(root), root.children().stream().flatMap(AuthoredSharedStateTest::uses));
    }

    private static ModelStructure use(ModelStructure root, String name) {
        return uses(root).filter(use -> use.layer().name().equals(name)).findFirst().orElseThrow();
    }
}
