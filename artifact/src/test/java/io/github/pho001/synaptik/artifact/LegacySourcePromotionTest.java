package io.github.pho001.synaptik.artifact;

import io.github.pho001.synaptik.artifact.internal.LegacyV22Fixture;
import io.github.pho001.synaptik.graph.capture.CapturedGraph;
import io.github.pho001.synaptik.graph.capture.StatefulGraph;
import io.github.pho001.synaptik.graph.ir.Graph;
import io.github.pho001.synaptik.graph.ir.GraphNode;
import io.github.pho001.synaptik.graph.ir.GraphOperation;
import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.initialization.InitializationRecipe;
import io.github.pho001.synaptik.nn.initialization.InitializationRole;
import io.github.pho001.synaptik.nn.initialization.InitializationSettings;
import io.github.pho001.synaptik.nn.initialization.Initializers;
import io.github.pho001.synaptik.nn.internal.LayerState;
import io.github.pho001.synaptik.nn.internal.WiredPlan;
import io.github.pho001.synaptik.nn.layers.transformer.Positions;
import io.github.pho001.synaptik.nn.model.AuthoredPorts;
import io.github.pho001.synaptik.nn.model.ForwardResult;
import io.github.pho001.synaptik.nn.model.LayerInfo;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.Operation;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.training.Sgd;
import java.io.IOException;
import java.lang.foreign.ValueLayout;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.OptionalLong;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

import static org.junit.jupiter.api.Assertions.*;

class LegacySourcePromotionTest {
    @TempDir Path directory;

    @Test void promotesShippedToneWithoutReplacingItsExecutionAndSupportsEditingAfterReopen() throws IOException {
        var archive = archivedToneFile();
        var saved = ArtifactMigration.load(archive);
        assertTrue(saved.program().structure().isPresent());
        var refusal = assertThrows(IllegalArgumentException.class, () -> ModelRevision.open(saved));
        assertTrue(refusal.getMessage().contains("ArtifactMigration"), refusal::getMessage);
        var promoted = ArtifactMigration.promoteDefinition(saved);
        assertEquals(saved.program().inference(), promoted.program().inference());
        assertTrue(ModelRevision.open(promoted).authoredSource().isPresent());
        var first = directory.resolve("promoted.synmodel");
        ArtifactMigration.migrate(archive, first);
        var reopened = Artifacts.load(first);
        assertTrue(reopened.program().structure().isEmpty());
        assertEquals(saved.program().inference(), reopened.program().inference());
        assertEquals(saved.program().inputNames(), reopened.program().inputNames());
        assertEquals(saved.program().outputNames(), reopened.program().outputNames());
        var revision = ModelRevision.open(reopened);
        var source = revision.authoredSource().orElseThrow();
        var activation = source.structure().children().stream()
                .filter(use -> use.layer().kind().equalsIgnoreCase("tanh")).findFirst().orElseThrow();
        var id = activation.useId().orElseThrow();
        var second = directory.resolve("edited.synmodel");
        Artifacts.save(second, revision.withUseName(id, "calibration").build(true).artifact());
        var edited = Artifacts.load(second);
        var editedSource = ModelRevision.open(edited).authoredSource().orElseThrow();
        assertEquals("calibration", editedSource.structure().children().stream()
                .filter(use -> use.useId().equals(Optional.of(id))).findFirst().orElseThrow().layer().name());
        assertEquals(source.stateSlots(), editedSource.stateSlots());
        assertEquals(saved.program().inference(), edited.program().inference());
        assertEquals(saved.state().schema(), edited.state().schema());
        for (var entry : saved.state().schema().entries())
            assertEquals(-1L, saved.state().data(entry.name()).mismatch(edited.state().data(entry.name())), entry.name());
    }

    @Test void promotesAV5DefinitionWithoutReplacingItsFrozenGraph() throws IOException {
        var source = directory.resolve("relu-v5.synmodel");
        try (var fixture = getClass().getResourceAsStream("/legacy/nn-relu.synmodel")) {
            assertNotNull(fixture);
            Files.copy(fixture, source);
        }
        assertEquals(5, ByteBuffer.wrap(Files.readAllBytes(source)).getInt(Long.BYTES));
        var admitted = ArtifactMigration.load(source);
        assertTrue(admitted.program().source().isEmpty());
        var legacyGate = admitted.program().structure().orElseThrow().layer();
        assertEquals("gate", legacyGate.name());

        var converted = directory.resolve("relu-v23.synmodel");
        ArtifactMigration.migrate(source, converted);
        var reopened = Artifacts.load(converted);
        assertTrue(reopened.program().structure().isEmpty());
        assertEquals(admitted.program().inference(), reopened.program().inference());
        var revision = ModelRevision.open(reopened);
        var authored = revision.authoredSource().orElseThrow();
        var gate = authored.structure().children().getFirst();
        assertEquals(legacyGate, gate.layer());
        assertTrue(gate.useId().isPresent());
    }

    @ParameterizedTest
    @ValueSource(doubles = {0, .125})
    void preservesLegacyInitializerPoliciesAndTheirSlotSeedsOnColdBuild(double spread) throws IOException {
        var ids = new TensorDescriptor(DataType.INT64, Shape.of(2));
        var direct = Model.builder().input(ids).seed(42)
                .weights(Initializers.kaimingReluUniform()).biases(Initializers.uniform(.125, .75))
                .weights("embedding", (in, out) -> Initializers.normal(.25, spread))
                .named("embedding").embedding(3, 2).named("head").linear(1).build();
        var trained = direct.initialState(Map.of("embedding/weight", new byte[6 * Float.BYTES]));
        var captured = ModelPreparation.inference(direct, trained);
        var root = direct.structure();
        var rootAttributes = new LinkedHashMap<>(root.attributes());
        rootAttributes.put("initialization.seed", "42");
        rootAttributes.put("initialization.weights", "kaiming-uniform");
        rootAttributes.put("initialization.biases", "uniform 0.125 0.75");
        var embedding = root.children().getFirst();
        var embeddingAttributes = new LinkedHashMap<>(embedding.attributes());
        embeddingAttributes.put("initialization.weights", "normal 0.25 " + spread);
        var declaration = new ModelStructure(root.layer(), List.of(new ModelStructure(embedding.layer(),
                embedding.children(), embeddingAttributes), root.children().getLast()), rootAttributes);
        var historical = directory.resolve("initialized-v22.synmodel");
        LegacyV22Fixture.save(historical, withHierarchy(captured, declaration));
        var expected = direct.initialState();

        var migrated = directory.resolve("initialized-v23.synmodel");
        ArtifactMigration.migrate(historical, migrated);
        var artifact = Artifacts.load(migrated);
        assertSnapshot(trained, artifact.state());
        assertEquals(captured.program().inference(), artifact.program().inference());
        var revision = ModelRevision.open(artifact);
        assertSnapshot(expected, revision.build(false).artifact().state());

        var use = revision.definition().children().getFirst().useId().orElseThrow();
        assertEquals(OptionalLong.of(42), revision.initializationSettings().seed());
        assertEquals(Optional.of(InitializationRecipe.of(InitializationRecipe.Kind.KAIMING_UNIFORM)),
                revision.initializationSettings().weights());
        assertEquals(Optional.of(InitializationRecipe.uniform(.125, .75)), revision.initializationSettings().biases());
        assertEquals(Optional.of(InitializationRecipe.normal(.25, spread)),
                revision.initializationOverride(use, InitializationRole.WEIGHT));
        var override = InitializationRecipe.uniform(-.75, -.25);
        var edited = revision.withInitializationOverride(use, InitializationRole.WEIGHT, Optional.of(override));
        var destination = directory.resolve("edited-initializer-v23.synmodel");
        Artifacts.save(destination, edited.build(true).artifact());
        var reopened = ModelRevision.open(Artifacts.load(destination));
        assertEquals(Optional.of(override), reopened.initializationOverride(use, InitializationRole.WEIGHT));
        var fresh = reopened.build(false).artifact().state();
        var slot = expected.schema().entry("embedding/weight");
        assertArrayEquals(override.bind().initialize(slot, direct.initializations().get(slot.name()).seed()),
                fresh.data(slot.name()).toArray(ValueLayout.JAVA_BYTE));
        for (String unchanged : List.of("head/weight", "head/bias"))
            assertEquals(-1L, expected.data(unchanged).mismatch(fresh.data(unchanged)), unchanged);
    }

    @Test void migratedDefaultsApplyToNewLayersAndGlorotTracksBothResizedAxes() throws IOException {
        var input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 3));
        var model = Model.builder().inputExact(input).seed(59).weights((fanIn, fanOut) -> Initializers.constant(.5))
                .weights("projection", Initializers.glorotNormal()).named("projection").linear(4, false).build();
        var root = model.structure();
        var projection = root.children().getFirst();
        var options = new LinkedHashMap<>(projection.attributes());
        options.put("initialization.weights", "glorot-normal");
        var attributes = new LinkedHashMap<>(root.attributes());
        attributes.put("initialization.seed", "59");
        attributes.put("initialization.weights", "constant 0.5");
        var legacy = new ModelStructure(root.layer(), List.of(new ModelStructure(projection.layer(), projection.children(),
                options)), attributes);
        var original = model.initialState();
        var prior = directory.resolve("glorot-v22.synmodel");
        LegacyV22Fixture.save(prior, withHierarchy(ModelPreparation.inference(model, original), legacy));
        var current = directory.resolve("glorot-v23.synmodel");
        ArtifactMigration.migrate(prior, current);
        var revision = ModelRevision.open(Artifacts.load(current));
        var use = revision.definition().children().getFirst().useId().orElseThrow();
        assertSnapshot(original, revision.build(false).artifact().state());
        assertEquals(Optional.of(InitializationRecipe.constant(.5)), revision.initializationSettings().weights());
        assertEquals(Optional.of(InitializationRecipe.of(InitializationRecipe.Kind.GLOROT_NORMAL)),
                revision.initializationOverride(use, InitializationRole.WEIGHT));

        var block = Model.builder().inputExact(model.outputDescriptor()).named("after").linear(2, false).build();
        var appended = revision.withBlockAtPublication(0, "after", block, 0, List.of()).build(true).artifact();
        assertArrayEquals(new float[]{.5f, .5f, .5f, .5f, .5f, .5f, .5f, .5f},
                appended.state().data("after/weight").toArray(ValueLayout.JAVA_FLOAT_UNALIGNED));

        String name = "projection/weight";
        long seed = model.initializations().get(name).seed();
        var retyped = revision.withInputShapes(List.of(Shape.of(2, 5)));
        var inputResized = retyped.build(true).artifact().state();
        var inputWeight = inputResized.schema().entry(name);
        assertEquals(Shape.of(4, 5), inputWeight.descriptor().shape());
        assertArrayEquals(Initializers.glorotNormal(5, 4).initialize(inputWeight, seed),
                inputResized.data(name).toArray(ValueLayout.JAVA_BYTE));

        var resized = retyped.withLinearWidth(use, 6).build(true).artifact();
        var resizedPath = directory.resolve("resized-glorot-v23.synmodel");
        Artifacts.save(resizedPath, resized);
        var cold = ModelRevision.open(Artifacts.load(resizedPath)).build(false).artifact().state();
        var resizedWeight = cold.schema().entry(name);
        assertEquals(Shape.of(6, 5), resizedWeight.descriptor().shape());
        assertArrayEquals(Initializers.glorotNormal(5, 6).initialize(resizedWeight, seed),
                cold.data(name).toArray(ValueLayout.JAVA_BYTE));
        assertSnapshot(resized.state(), cold);
    }

    @ParameterizedTest
    @ValueSource(booleans = {false, true})
    void clearingMigratedOverridesRestoresDefaultsWithoutChangingCheckpoint(boolean rootBias) throws IOException {
        var input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 3));
        var builder = Model.builder().inputExact(input).seed(17);
        if (rootBias) builder.biases(Initializers.constant(.5));
        var model = builder.weights("projection", (in, out) -> Initializers.constant(-.25))
                .biases("projection", Initializers.ones()).named("projection").linear(2).build();
        var weight = "projection/weight";
        var bias = "projection/bias";
        var trained = model.initialState(Map.of(weight, new byte[6 * Float.BYTES],
                bias, ByteBuffer.allocate(2 * Float.BYTES).order(ByteOrder.nativeOrder()).putFloat(7).putFloat(-2).array()));
        var root = model.structure();
        var projection = root.children().getFirst();
        var options = new LinkedHashMap<>(projection.attributes());
        options.put("initialization.weights", "constant -0.25");
        options.put("initialization.biases", "ones");
        var attributes = new LinkedHashMap<>(root.attributes());
        attributes.put("initialization.seed", "17");
        if (rootBias) attributes.put("initialization.biases", "constant 0.5");
        var legacy = new ModelStructure(root.layer(), List.of(new ModelStructure(projection.layer(), projection.children(),
                options)), attributes);
        var historical = directory.resolve("overrides-v22.synmodel");
        LegacyV22Fixture.save(historical, withHierarchy(ModelPreparation.inference(model, trained), legacy));
        var migrated = directory.resolve("overrides-v23.synmodel");
        ArtifactMigration.migrate(historical, migrated);
        var revision = ModelRevision.open(Artifacts.load(migrated));
        var use = revision.definition().children().getFirst().useId().orElseThrow();
        assertSnapshot(model.initialState(), revision.build(false).artifact().state());

        var cleared = revision.withInitializationOverride(use, InitializationRole.WEIGHT, Optional.empty())
                .withInitializationOverride(use, InitializationRole.BIAS, Optional.empty());
        var destination = directory.resolve("cleared-overrides-v23.synmodel");
        Artifacts.save(destination, cleared.build(true).artifact());
        var saved = Artifacts.load(destination);
        assertSnapshot(trained, saved.state());
        var reopened = ModelRevision.open(saved);
        assertTrue(reopened.initializationOverride(use, InitializationRole.WEIGHT).isEmpty());
        assertTrue(reopened.initializationOverride(use, InitializationRole.BIAS).isEmpty());
        var fresh = reopened.build(false).artifact().state();
        var expectedWeight = Initializers.glorotUniform(3, 2).initialize(fresh.schema().entry(weight),
                model.initializations().get(weight).seed());
        assertArrayEquals(expectedWeight, fresh.data(weight).toArray(ValueLayout.JAVA_BYTE));
        float inheritedBias = rootBias ? .5f : 0f;
        assertArrayEquals(new float[]{inheritedBias, inheritedBias}, fresh.data(bias).toArray(ValueLayout.JAVA_FLOAT_UNALIGNED));

        if (rootBias) {
            var settings = reopened.initializationSettings();
            var defaults = reopened.withInitializationSettings(new InitializationSettings(settings.seed(),
                    settings.weights(), Optional.empty())).build(false).artifact().state();
            assertArrayEquals(new float[]{0, 0}, defaults.data(bias).toArray(ValueLayout.JAVA_FLOAT_UNALIGNED));
        }
    }

    @ParameterizedTest
    @ValueSource(booleans = {false, true})
    void reusedMigratedBlockKeepsScopedRecipesAndSeedsAfterDiskReopen(boolean sdk) throws IOException {
        var input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 3));
        var model = Model.builder().inputExact(input).seed(43).weights((in, out) -> Initializers.constant(.5))
                .biases("inner", Initializers.uniform(-.75, -.25)).named("inner").linear(2).build();
        var learnedBias = ByteBuffer.allocate(2 * Float.BYTES).order(ByteOrder.nativeOrder()).putFloat(7).putFloat(7).array();
        var trained = model.initialState(Map.of("inner/weight", new byte[6 * Float.BYTES], "inner/bias", learnedBias));
        var root = model.structure();
        var layer = root.children().getFirst();
        var local = new LinkedHashMap<>(layer.attributes());
        local.put("initialization.biases", "uniform -0.75 -0.25");
        var options = new LinkedHashMap<>(root.attributes());
        options.put("initialization.seed", "43");
        options.put("initialization.weights", "constant 0.5");
        options.put("initialization.biases", "uniform 0.125 0.75");
        var legacy = new ModelStructure(root.layer(), List.of(new ModelStructure(layer.layer(), layer.children(), local)), options);
        var historical = directory.resolve("block-v22.synmodel");
        LegacyV22Fixture.save(historical, withHierarchy(ModelPreparation.inference(model, trained), legacy));
        var migrated = directory.resolve("block-v23.synmodel");
        ArtifactMigration.migrate(historical, migrated);
        var imported = ModelRevision.open(Artifacts.load(migrated));
        var added = Model.builder().inputExact(model.outputDescriptor()).named("later").linear(3).build();
        var expanded = imported.withBlockAtPublication(0, "later", added, 0, List.of()).build(true).artifact();
        var reusable = directory.resolve("reusable-v23.synmodel");
        Artifacts.save(reusable, expanded);
        var revision = ModelRevision.open(Artifacts.load(reusable));
        var expected = revision.build(false).artifact().state();
        var block = revision.build(true).model().orElseThrow();

        ModelArtifact composed;
        String prefix;
        if (sdk) {
            var enclosing = Model.builder().inputExact(input).then("reused", block).build();
            composed = ModelPreparation.inference(enclosing, enclosing.initialState());
            prefix = "reused/";
        } else {
            var enclosing = ModelRevision.createNative(List.of(input), PrecisionPolicy.FLOAT32)
                    .withBlockAtPublication(0, "reused", block, 0, List.of());
            assertSnapshot(expected, enclosing.build(false).artifact().state());
            composed = enclosing.build(true).artifact();
            prefix = "";
        }
        assertArrayEquals(learnedBias, composed.state().data(prefix + "inner/bias").toArray(ValueLayout.JAVA_BYTE));
        var destination = directory.resolve("composed-v23.synmodel");
        Artifacts.save(destination, composed);
        var saved = Artifacts.load(destination);
        var fresh = ModelRevision.open(saved).build(false).artifact().state();
        assertArrayEquals(learnedBias, saved.state().data(prefix + "inner/bias").toArray(ValueLayout.JAVA_BYTE));
        for (float value : fresh.data(prefix + "inner/bias").toArray(ValueLayout.JAVA_FLOAT_UNALIGNED))
            assertTrue(value >= -.75f && value <= -.25f);
        for (var entry : expected.schema().entries()) {
            var name = entry.name();
            assertEquals(-1L, expanded.state().data(name).mismatch(saved.state().data(prefix + name)), name);
            assertEquals(-1L, expected.data(name).mismatch(fresh.data(prefix + name)), name);
        }
        for (var weight : List.of("inner/weight", "later/weight"))
            assertArrayEquals(new float[]{.5f, .5f, .5f, .5f, .5f, .5f},
                    fresh.data(prefix + weight).toArray(ValueLayout.JAVA_FLOAT_UNALIGNED), weight);
    }

    private static void assertSnapshot(StateSnapshot expected, StateSnapshot actual) {
        assertEquals(expected.schema(), actual.schema());
        for (var entry : expected.schema().entries())
            assertEquals(-1L, expected.data(entry.name()).mismatch(actual.data(entry.name())), entry.name());
    }

    @ParameterizedTest
    @ValueSource(booleans = {false, true})
    void retypesAPromotedScaleShiftWithAnImplicitScalar(boolean omitOffset) throws IOException {
        var input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 3));
        float scale = omitOffset ? 2f : 1f;
        float offset = omitOffset ? 0f : -3f;
        var layer = new LayerInfo("forecast", "ScaleShift", List.of(input), List.of(input), List.of());
        var declaration = new ModelStructure(layer, List.of(), omitOffset ? Map.of("scale", "2") : Map.of("offset", "-3"));
        var legacy = scaleShift(input, scale, offset).withInspection(List.of(layer), declaration);
        var saved = ModelPreparation.inference(legacy, legacy.initialState());
        assertEquals(declaration, legacy.structure());
        assertTrue(saved.program().structure().isEmpty());
        assertTrue(saved.program().source().isEmpty());
        var capturedPath = directory.resolve("raw-scale-shift.synmodel");
        Artifacts.save(capturedPath, saved);
        assertEquals("Captured", ModelRevision.open(Artifacts.load(capturedPath)).definition().layer().kind());

        var promoted = ArtifactMigration.promoteDefinition(withHierarchy(saved, declaration));
        var path = directory.resolve("scale-shift.synmodel");
        Artifacts.save(path, promoted);

        var shape = Shape.of(5, 3);
        var resized = ModelRevision.open(Artifacts.load(path)).withInputShapes(List.of(shape)).build(true).artifact();
        var expected = scaleShift(input.withShape(shape), scale, offset);
        assertEquals(ModelPreparation.inference(expected, expected.initialState()).program().inference(), resized.program().inference());
    }

    private static Model scaleShift(TensorDescriptor input, float scale, float offset) {
        return Model.define(PrecisionPolicy.FLOAT32, List.of(input), new StateSchema(List.of()), Map.of(),
                (inputs, bindings, mode) -> ForwardResult.of(inputs.getFirst().mul(ScalarValue.float32(scale))
                        .add(ScalarValue.float32(offset))));
    }

    @Test void doesNotBlessAWellTypedHierarchyThatDoesNotMatchTheFrozenGraph() throws IOException {
        var saved = archivedTone();
        var program = saved.program();
        var tree = program.structure().orElseThrow();
        var children = new ArrayList<>(tree.children());
        var tanh = children.get(1);
        var layer = tanh.layer();
        var falseLayer = new LayerInfo(layer.name(), "ReLU", layer.inputs(), layer.outputs(), layer.stateNames());
        children.set(1, new ModelStructure(falseLayer, tanh.children(), tanh.attributes()));
        var mislabeled = new ModelStructure(tree.layer(), children, tree.attributes());
        var source = directory.resolve("mislabeled.synmodel");
        LegacyV22Fixture.save(source, withHierarchy(saved, mislabeled));
        var destination = directory.resolve("not-promoted.synmodel");
        var before = Artifacts.versionToken(source);
        var failure = assertThrows(IOException.class, () -> ArtifactMigration.migrate(source, destination));
        assertTrue(failure.getMessage().contains("does not reproduce the saved inference"), failure::getMessage);
        assertFalse(Files.exists(destination));
        assertEquals(before, Artifacts.versionToken(source));
    }

    @Test void convertsTheDefaultJavaPlaceholderButDoesNotDiscardAnExplicitCustomDeclaration() throws IOException {
        var frozen = archivedTone();
        var root = frozen.program().structure().orElseThrow().layer();
        var names = frozen.program().inference().schema().entries().stream().map(StateEntry::name).toList();
        var placeholder = new LayerInfo("model", "Custom", root.inputs(), root.outputs(), names);
        var source = directory.resolve("opaque-v22.synmodel");
        LegacyV22Fixture.save(source, withHierarchy(frozen, new ModelStructure(placeholder, List.of(), Map.of())));
        var destination = directory.resolve("captured.synmodel");
        ArtifactMigration.migrate(source, destination);
        var converted = Artifacts.load(destination);
        assertEquals(frozen.program().inference(), converted.program().inference());
        assertEquals(frozen.program().inputNames(), converted.program().inputNames());
        assertEquals(frozen.program().outputNames(), converted.program().outputNames());
        assertTrue(converted.program().structure().isEmpty());
        assertTrue(converted.program().source().isEmpty());
        assertEquals("Captured", ModelRevision.open(converted).definition().layer().kind());
        assertEquals(frozen.state().schema(), converted.state().schema());
        for (var entry : frozen.state().schema().entries())
            assertEquals(-1L, frozen.state().data(entry.name()).mismatch(converted.state().data(entry.name())), entry.name());

        var subset = new LayerInfo("model", "Custom", root.inputs(), root.outputs(), List.of(names.getFirst()));
        var reordered = new LayerInfo("model", "Custom", root.inputs(), root.outputs(), names.reversed());
        for (var explicit : List.of(new ModelStructure(placeholder, List.of(), Map.of("description", "A caller's declaration")),
                new ModelStructure(subset, List.of(), Map.of()), new ModelStructure(reordered, List.of(), Map.of()))) {
            LegacyV22Fixture.save(source, withHierarchy(frozen, explicit));
            var notConverted = directory.resolve("explicit.synmodel");
            var refusal = assertThrows(IOException.class, () -> ArtifactMigration.migrate(source, notConverted));
            assertTrue(refusal.getMessage().contains("Unsupported NN declaration Custom"), refusal::getMessage);
            assertFalse(Files.exists(notConverted));
        }
    }

    @Test void convertsAnOpaqueTrainingArtifactWithoutLosingItsOptimizerState() throws IOException {
        var scalar = new TensorDescriptor(DataType.FLOAT32, Shape.scalar());
        var schema = new StateSchema(List.of(new StateEntry("weight", StateRole.PARAMETER, scalar)));
        var raw = Model.define(PrecisionPolicy.FLOAT32, List.of(scalar), schema, Map.of("weight", Tensor.input(scalar)),
                (inputs, state, mode) -> ForwardResult.of(inputs.getFirst().mul(state.get("weight"))));
        var values = StateSnapshot.of(schema, Map.of("weight",
                ByteBuffer.allocate(Float.BYTES).order(ByteOrder.nativeOrder()).putFloat(2.5f).array()));
        var objective = new ModelPreparation.Objective(0, scalar, Tensor::sub, Map.of());
        var trained = ModelPreparation.training(raw, values, objective, Optional.empty(), new Sgd(.125, .75, 0),
                false, Optional.empty());
        var momentumSlot = "optimizer/sgd/momentum/weight";
        var momentum = ByteBuffer.allocate(Float.BYTES).order(ByteOrder.nativeOrder()).putFloat(-.625f).array();
        var snapshot = StateSnapshot.read(trained.state().schema(), (entry, output) ->
                output.write(entry.name().equals(momentumSlot) ? momentum
                        : trained.state().data(entry.name()).toArray(ValueLayout.JAVA_BYTE)));
        var old = withHierarchy(new ModelArtifact(trained.program(), snapshot), raw.structure());
        var source = directory.resolve("opaque-training-v22.synmodel");
        var target = directory.resolve("captured-training.synmodel");
        LegacyV22Fixture.save(source, old);
        ArtifactMigration.migrate(source, target);
        var converted = Artifacts.load(target);
        assertEquals(trained.program(), converted.program());
        assertEquals("Captured", ModelRevision.open(converted).definition().layer().kind());
        assertArrayEquals(momentum, converted.state().data(momentumSlot).toArray(ValueLayout.JAVA_BYTE));
    }

    @Test void preservesPublicAliasesThatAreNotCanonicalStatePaths() throws IOException {
        var saved = archivedTone();
        var inputNames = List.of("/features");
        var outputNames = List.of("scores/");
        var renamed = new ModelArtifact(saved.program().withPortNames(inputNames, outputNames), saved.state());
        var file = directory.resolve("promoted-aliased.synmodel");
        Artifacts.save(file, ArtifactMigration.promoteDefinition(renamed));
        var reopened = Artifacts.load(file);
        assertEquals(inputNames, reopened.program().inputNames());
        assertEquals(outputNames, reopened.program().outputNames());
        var authored = ModelRevision.open(reopened).authoredSource().orElseThrow();
        assertEquals(inputNames, authored.inputs().stream().map(Model.DataInput::name).toList());
        assertEquals(outputNames, authored.outputNames());
    }

    @Test void reportsAnOutOfRangeLegacyLayerArgumentAsInvalidInput() throws IOException {
        var saved = archivedTone();
        var program = saved.program();
        var layer = program.structure().orElseThrow().layer();
        var invalid = new ModelStructure(new LayerInfo(layer.name(), "Repeat", layer.inputs(), layer.outputs(), layer.stateNames()),
                List.of(), Map.of("count", "2147483648", "sharing", "shared"));
        var refusal = assertThrows(IOException.class, () -> ArtifactMigration.promoteDefinition(withHierarchy(saved, invalid)));
        assertInstanceOf(ArithmeticException.class, refusal.getCause());
    }

    @ParameterizedTest
    @ValueSource(ints = {1, 2})
    void preservesAnEditableWiredLinearAtThePublicBoundary(int outputCount) throws IOException {
        var input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 2));
        var child = Model.builder().inputExact(input).named("projection").linear(2).build();
        var publications = Collections.nCopies(outputCount, new WiredPlan.Port(0, 0));
        var wired = wired("model", input, child, "projection", publications);
        var saved = ModelPreparation.inference(wired, wired.initialState());

        var options = new LinkedHashMap<String, String>();
        for (int i = 0; i < outputCount; i++) options.put("output/" + i, "out:0:projection");
        var leaf = new ModelStructure(child.layers().getFirst(), List.of(),
                Map.of("input/0", "in:0", "outFeatures", "2", "bias", "true"));
        var tree = new ModelStructure(wired.structure().layer(), List.of(leaf), options);
        var archived = new ModelArtifact(new ModelProgram(saved.program().inference(), Optional.empty(), Map.of(),
                Optional.empty(), Optional.of(tree)), saved.state());
        var revision = ModelRevision.open(ArtifactMigration.promoteDefinition(archived));
        var head = revision.definition().children().getFirst();
        assertEquals("Linear", head.layer().kind());
        assertEquals("projection", head.layer().name());
        var useId = head.useId().orElseThrow();
        assertTrue(revision.isTerminalLinear(useId));
        var outputs = Collections.nCopies(outputCount, new ValueType.Tensor(new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 4))));
        var edited = revision.withLinearHead(useId, 4, 17).build(true).artifact();
        assertEquals(outputs, edited.program().outputTypes());

        var path = directory.resolve("resized-wired.synmodel");
        Artifacts.save(path, revision.withLinearWidth(useId, 4).build(true).artifact());
        var reopened = Artifacts.load(path);
        assertEquals(List.of(new ValueType.Tensor(input)), reopened.program().inputTypes());
        assertEquals(outputs, reopened.program().outputTypes());
        assertEquals(Optional.of(useId), reopened.program().source().orElseThrow().structure().children().getFirst().useId());
    }

    @Test void keepsAWiredReshapeLiteralUntilSingletonInsertionIsRequested() throws IOException {
        var input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 3));
        var target = input.withShape(Shape.of(2, 1, 3));
        var child = Model.builder().inputExact(input).named("forecast").reshape(target.shape()).build();
        var wired = wired("model", input, child, "forecast", List.of(new WiredPlan.Port(0, 0)));
        var saved = ModelPreparation.inference(wired, wired.initialState());
        var leaf = new ModelStructure(child.layers().getFirst(), List.of(),
                Map.of("input/0", "in:0", "shape", "[2,1,3]"));
        var tree = new ModelStructure(wired.structure().layer(), List.of(leaf), Map.of("output/0", "out:0:forecast"));
        var promoted = ArtifactMigration.promoteDefinition(withHierarchy(saved, tree));
        var revision = ModelRevision.open(promoted);
        var useId = revision.definition().children().getFirst().useId().orElseThrow();
        var newInputs = List.of(Shape.of(3, 2));

        var literal = revision.withInputShapes(newInputs).build(true).artifact();
        assertEquals(List.of(new ValueType.Tensor(target)), literal.program().outputTypes());
        assertThrows(IllegalArgumentException.class, () -> revision.withSingletonInsertion(useId, 2));

        var inserted = revision.withSingletonInsertion(useId, -2).withInputShapes(newInputs).build(true).artifact();
        assertEquals(List.of(new ValueType.Tensor(input.withShape(Shape.of(3, 1, 2)))), inserted.program().outputTypes());
        assertEquals(Optional.of(useId), inserted.program().source().orElseThrow().structure().children().getFirst().useId());
    }

    @Test void refusesADeclaredBlockWithoutAnInput() throws IOException {
        var saved = archivedTone();
        var program = saved.program();
        var layer = program.structure().orElseThrow().layer();
        var orphan = new ModelStructure(new LayerInfo("orphan", "Sequential", List.of(), layer.outputs(), List.of()),
                List.of(), Map.of());
        var wired = new ModelStructure(new LayerInfo(layer.name(), "Wired", layer.inputs(), layer.outputs(), layer.stateNames()),
                List.of(orphan), Map.of("output/0", "out:0:orphan"));
        var refusal = assertThrows(IOException.class, () -> ArtifactMigration.promoteDefinition(withHierarchy(saved, wired)));
        assertTrue(refusal.getMessage().contains("Connect an input to orphan"), refusal::getMessage);
    }

    @ParameterizedTest
    @ValueSource(strings = {"CrossAttention", "Gather", "Pad", "ConvTranspose"})
    void refusesAMissingRequiredOperandOrSettingWithTheLayerName(String kind) throws IOException {
        var saved = archivedTone();
        var layer = saved.program().structure().orElseThrow().layer();
        var inputs = switch (kind) {
            case "Pad" -> List.<TensorDescriptor>of();
            case "ConvTranspose" -> List.of(new TensorDescriptor(DataType.FLOAT32, Shape.of(1, 2, 4)));
            default -> layer.inputs();
        };
        var settings = switch (kind) {
            case "ConvTranspose" -> Map.of("axis.0.stride", "1", "axis.0.dilation", "1", "axis.0.before", "0",
                    "axis.0.after", "0", "axis.0.outputPadding", "0", "axis.0.outputSize", "4", "axis.0.kernel", "1",
                    "outChannels", "2");
            case "Pad" -> Map.of("before", "0,0", "after", "0,0");
            default -> Map.<String, String>of();
        };
        var declaration = new ModelStructure(new LayerInfo("invalid-layer", kind, inputs,
                layer.outputs(), List.of()), List.of(), settings);
        var tree = kind.equals("CrossAttention") ? declaration : new ModelStructure(layer, List.of(declaration), Map.of());
        var refusal = assertThrows(IOException.class, () -> ArtifactMigration.promoteDefinition(withHierarchy(saved, tree)));
        assertTrue(refusal.getMessage().contains("invalid-layer"), refusal::getMessage);
        String missing = switch (kind) {
            case "Gather" -> "indices";
            case "Pad" -> "declared input";
            case "ConvTranspose" -> "padding mode";
            default -> "key and value";
        };
        assertTrue(refusal.getMessage().contains(missing), refusal::getMessage);
    }

    @Test void refusesAnExponentialExpansionFromSeventeenSharedDeclarations() throws IOException {
        var saved = archivedTone();
        var layer = saved.program().structure().orElseThrow().layer();
        var shared = new ModelStructure(layer, List.of(), Map.of());
        for (int i = 1; i < 17; i++) shared = new ModelStructure(layer, List.of(shared, shared), Map.of());
        var path = directory.resolve("shared-v22.synmodel");
        LegacyV22Fixture.save(path, withHierarchy(saved, shared));

        var admitted = ArtifactMigration.load(path);
        var failure = assertThrows(IOException.class, () -> ArtifactMigration.promoteDefinition(admitted));
        assertTrue(failure.getMessage().contains("expanded layer limit"), failure::getMessage);
    }

    @ParameterizedTest
    @ValueSource(booleans = {false, true})
    void refusesTheExpandedBodyOfNestedSharedRepeats(boolean recordConfiguration) throws IOException {
        var saved = archivedTone();
        var layer = saved.program().structure().orElseThrow().layer();
        var repeat = new LayerInfo(layer.name(), "Repeat", layer.inputs(), layer.outputs(), layer.stateNames());
        var attributes = recordConfiguration ? Map.of("configuration", "Repeat[count=300, sharing=shared]")
                : Map.of("sharing", "shared", "count", "300");
        var inner = new ModelStructure(repeat, List.of(new ModelStructure(layer, List.of(), Map.of())), attributes);
        var outer = new ModelStructure(repeat, List.of(inner), attributes);

        var refusal = assertThrows(IOException.class, () -> ArtifactMigration.promoteDefinition(withHierarchy(saved, outer)));
        assertTrue(refusal.getMessage().contains("expanded layer limit"), refusal::getMessage);
    }

    @ParameterizedTest
    @ValueSource(booleans = {false, true})
    void refusesMissingOutputChannelsInARecordedConvolution(boolean ranked) throws IOException {
        var saved = archivedTone();
        var layer = saved.program().structure().orElseThrow().layer();
        var input = new TensorDescriptor(DataType.FLOAT32, Shape.of(1, 2, 4));
        var output = new TensorDescriptor(DataType.FLOAT32, ranked ? Shape.of(4) : Shape.unranked());
        var geometry = "TransposedConvolution[axes=[Axis[stride=1, dilation=1, before=0, after=0, "
                + "outputPadding=0, outputSize=4, kernel=1]], padding=VALID, groups=1, bias=true]";
        var child = new ModelStructure(new LayerInfo("invalid-convolution", "ConvTranspose", List.of(input),
                List.of(output), List.of()), List.of(), Map.of("configuration", geometry));
        var hierarchy = new ModelStructure(layer, List.of(child), Map.of());
        var refusal = assertThrows(IOException.class, () -> ArtifactMigration.promoteDefinition(withHierarchy(saved, hierarchy)));
        assertTrue(refusal.getMessage().contains("invalid-convolution needs a channel axis on its output"), refusal::getMessage);
    }

    @Test void returnsCheckedRefusalWhenAPublicAliasExceedsTheReceiptEncodingBudget() throws IOException {
        var saved = archivedTone();
        var defaults = ArtifactLimits.defaults();
        int aliasBytes = defaults.maxStringBytes() + 1;
        var wide = new ArtifactLimits(defaults.maxFileBytes(), defaults.maxObjects(), defaults.maxCollectionElements(),
                aliasBytes, defaults.maxTotalStringBytes(), defaults.maxDepth(), defaults.maxRank(), defaults.stateLimits());
        var named = new ModelArtifact(saved.program().withPortNames(List.of("x".repeat(aliasBytes)),
                saved.program().outputNames()), saved.state());
        var file = directory.resolve("large-alias-v22.synmodel");
        Files.write(file, LegacyV22Fixture.encode(named, wide));
        try (var in = Files.newInputStream(file)) {
            var admitted = ArtifactMigration.readFrom(in, Files.size(file), wide);
            var refusal = assertThrows(IOException.class, () -> ArtifactMigration.promoteDefinition(admitted));
            assertTrue(refusal.getMessage().contains("string"), refusal::getMessage);
        }
    }

    @Test void reportsAnOutOfBoundsAxisAsInvalidLegacyInput() throws IOException {
        var saved = archivedTone();
        var layer = saved.program().structure().orElseThrow().layer();
        var select = new ModelStructure(new LayerInfo("invalid-select", "Select", layer.inputs(), layer.outputs(), List.of()),
                List.of(), Map.of("axis", Integer.toString(layer.inputs().getFirst().shape().rank()), "index", "0"));
        var hierarchy = new ModelStructure(layer, List.of(select), Map.of());

        var refusal = assertThrows(IOException.class, () -> ArtifactMigration.promoteDefinition(withHierarchy(saved, hierarchy)));
        assertInstanceOf(IndexOutOfBoundsException.class, refusal.getCause());
    }

    @Test void refusesScanCountsThatExceedTheRecordedInputs() throws IOException {
        var saved = archivedTone();
        var program = saved.program();
        var layer = program.structure().orElseThrow().layer();
        var identity = new ModelStructure(new LayerInfo(layer.name() + "/step/body", "Sequential", layer.inputs(),
                layer.inputs(), List.of()), List.of(), Map.of("exactInput", "true"));
        var scan = new ModelStructure(new LayerInfo(layer.name(), "Scan", layer.inputs(), layer.outputs(), List.of()),
                List.of(identity), Map.of("carryCount", "0", "sequenceCount", "2"));
        var refusal = assertThrows(IOException.class, () -> ArtifactMigration.promoteDefinition(withHierarchy(saved, scan)));
        assertTrue(refusal.getMessage().contains("Scan carry and sequence counts"), refusal::getMessage);
    }

    @ParameterizedTest
    @ValueSource(ints = {2, 3})
    void resizesBothPortsOfANestedWiredBoundaryWhenOneIsPublished(int inputWidth) throws IOException {
        var input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, inputWidth));
        var child = Model.builder().inputExact(input).named("projection").linear(2).build();
        var inner = wired("inner", input, child, "projection", List.of(new WiredPlan.Port(0, 0), new WiredPlan.Port(0, 0)));
        var outer = wired("outer", input, inner, "inner", List.of(new WiredPlan.Port(0, 1)));
        var revision = ModelRevision.open(ModelPreparation.inference(outer, outer.initialState()));
        var projection = revision.definition().children().getFirst().children().getFirst().useId().orElseThrow();

        assertTrue(revision.isTerminalLinear(projection));
        var edited = revision.withLinearHead(projection, 4, 17).build(true).artifact();
        var output = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 4));
        assertEquals(List.of(new ValueType.Tensor(output)), edited.program().outputTypes());
        assertEquals(List.of(output, output),
                edited.program().source().orElseThrow().structure().children().getFirst().layer().outputs());

        var path = directory.resolve("resized-nested-wired.synmodel");
        Artifacts.save(path, revision.withLinearWidth(projection, 4).build(true).artifact());
        var reopened = Artifacts.load(path);
        var scope = reopened.program().source().orElseThrow().structure().children().getFirst();
        assertEquals(List.of(input), scope.layer().inputs());
        assertEquals(List.of(output, output), scope.layer().outputs());
        assertEquals(List.of(new ValueType.Tensor(input)), reopened.program().inputTypes());
        assertEquals(List.of(new ValueType.Tensor(output)), reopened.program().outputTypes());
        assertEquals(Optional.of(projection), scope.children().getFirst().useId());
    }

    @Test void reconnectingAPublicationRetypesOnlyTheTerminalMarker() throws IOException {
        var wide = new TensorDescriptor(DataType.FLOAT32, Shape.of(1, 4));
        var narrow = wide.withShape(Shape.of(1, 2));
        var branch = Model.builder().input(wide).named("first").identity().named("second").identity().build();
        var state = new LayerState(PrecisionPolicy.FLOAT32);
        state.add(branch);
        var plan = new WiredPlan("model", List.of(new WiredPlan.Block("branch", branch, List.of(new WiredPlan.Port(-1, 0)))),
                List.of(new WiredPlan.Port(0, 0)), state);
        var model = state.model(List.of(wide, narrow), plan);
        var artifact = ModelPreparation.inference(model, model.initialState());
        var revision = ModelRevision.open(artifact);
        var before = revision.authoredSource().orElseThrow();
        var forward = new ModelStructure.Anchor(List.of(), before.graph().inputs().get(before.inputs().get(1).graphInputIndex()));
        var path = directory.resolve("rewired-output.synmodel");
        Artifacts.save(path, revision.withPublication(0, forward).build(true).artifact());
        var after = Artifacts.load(path).program().source().orElseThrow();
        assertEquals(List.of(narrow), after.structure().layer().outputs());
        assertEquals(before.structure().children().getFirst(), after.structure().children().getFirst());
    }

    @Test void refusesToReconnectASharedPublicationAlias() {
        var input = new TensorDescriptor(DataType.FLOAT32, Shape.of(1, 2));
        var branch = Model.builder().input(input).named("activation").relu().build();
        var port = new WiredPlan.Port(0, 0);
        var model = wired("model", input, branch, "activation", List.of(port, port));
        var source = model.source().orElseThrow();
        var graph = source.graph();
        var publication = source.computation().graph().forwardOutputs().getFirst();
        var aliased = new Graph(graph.values(), graph.nodes(), graph.inputs(), List.of(publication));
        var computation = new StatefulGraph(new CapturedGraph(aliased, List.of(publication, publication), List.of()),
                model.schema(), source.computation().bindings(), 2);
        var shared = new Model.Source(computation, source.structure(), source.precision(), source.inputs(), source.outputNames(),
                source.modeInputIndex(), source.stateSlots());

        var loaded = Model.fromSource(shared, model.initialState());
        var revision = ModelRevision.open(ModelPreparation.inference(loaded, loaded.initialState()));
        var from = new ModelStructure.Anchor(List.of(), graph.inputs().get(source.inputs().getFirst().graphInputIndex()));
        var error = assertThrows(IllegalArgumentException.class, () -> revision.withPublication(0, from));
        assertTrue(error.getMessage().contains("independent publication alias"), error::getMessage);
    }

    @Test void refusesLayersThatWouldBypassOrCoerceThePublicationOperand() throws IOException {
        var input = new TensorDescriptor(DataType.FLOAT32, Shape.of(1, 2));
        var state = new LayerState(PrecisionPolicy.FLOAT64);
        var model = state.model(List.of(input), new WiredPlan("model", List.of(), List.of(new WiredPlan.Port(-1, 0)), state));
        var original = ModelPreparation.inference(model, model.initialState());
        var revision = ModelRevision.open(original);
        var constant = Model.builder().inputExact(input).precision(PrecisionPolicy.FLOAT64).named("constant")
                .full(input.shape(), ScalarValue.float32(0)).build();
        var castInput = Model.builder().input(input).precision(PrecisionPolicy.FLOAT64).named("cast-inlet").identity().build();
        var incompatible = Model.builder().inputExact(input.withShape(Shape.of(1, 3))).precision(PrecisionPolicy.FLOAT64)
                .named("other-size").identity().build();
        for (var layer : List.of(constant, castInput, incompatible)) {
            var refusal = assertThrows(IllegalArgumentException.class, () -> revision.withLayerAtPublication(0, layer));
            assertTrue(refusal.getMessage().contains("inlet"), refusal::getMessage);
        }
    }

    @Test void refusesAnApparentlyConnectedLayerThatIgnoresOrBypassesItsInlet() throws IOException {
        var input = new TensorDescriptor(DataType.FLOAT32, Shape.of(1, 2));
        var state = new LayerState(PrecisionPolicy.FLOAT32);
        var model = state.model(List.of(input), new WiredPlan("model", List.of(), List.of(new WiredPlan.Port(-1, 0)), state));
        var revision = ModelRevision.open(ModelPreparation.inference(model, model.initialState()));

        var block = Model.builder().inputExact(input).named("activation").leakyRelu(.25).build();
        var source = block.source().orElseThrow();
        var graph = source.graph();
        var activation = source.structure().children().getFirst();
        var result = activation.anchor().orElseThrow().result();
        var producer = new AuthoredPorts(graph).producer(result);
        var nodes = new ArrayList<>(graph.nodes());
        nodes.set(producer.id().value(), new GraphNode(producer.id(),
                new GraphOperation.Primitive(new Operation.Full(input.shape(), ScalarValue.float32(0))),
                List.of(), producer.outputs()));
        var disconnected = withNodes(block, nodes);

        var inlet = activation.children().getFirst().anchor().orElseThrow().result();
        var formal = graph.inputs().getFirst();
        var usesInlet = graph.nodes().stream().filter(node -> node.inputs().contains(inlet)).findFirst().orElseThrow();
        var bypass = new ArrayList<>(graph.nodes());
        bypass.set(usesInlet.id().value(), new GraphNode(usesInlet.id(), usesInlet.operation(),
                usesInlet.inputs().stream().map(value -> value.equals(inlet) ? formal : value).toList(), usesInlet.outputs()));
        for (var forged : List.of(disconnected, withNodes(block, bypass))) {
            var error = assertThrows(IllegalArgumentException.class, () -> revision.withLayerAtPublication(0, forged));
            assertTrue(error.getMessage().contains("without bypassing it"), error::getMessage);
        }
    }

    private static Model withNodes(Model block, List<GraphNode> nodes) {
        var source = block.source().orElseThrow();
        var graph = source.graph();
        var changed = new Graph(graph.values(), nodes, graph.inputs(), graph.outputs());
        var computation = new StatefulGraph(new CapturedGraph(changed, source.computation().graph().forwardOutputs(), List.of()),
                block.schema(), source.computation().bindings(), 1);
        return Model.fromSource(new Model.Source(computation, source.structure(), source.precision(), source.inputs(),
                source.outputNames(), source.modeInputIndex(), source.stateSlots()), block.initialState());
    }

    @Test void insertsAStandaloneRotaryLayerRatherThanItsScopeInput() throws IOException {
        var input = new TensorDescriptor(DataType.FLOAT32, Shape.of(1, 1, 2, 2));
        var state = new LayerState(PrecisionPolicy.FLOAT32);
        var model = state.model(List.of(input), new WiredPlan("model", List.of(), List.of(new WiredPlan.Port(-1, 0)), state));
        var revision = ModelRevision.open(ModelPreparation.inference(model, model.initialState()));
        var rotary = Positions.rotaryModel("rotate", input, false, false, 10_000, PrecisionPolicy.FLOAT32);
        var path = directory.resolve("wired-rotary.synmodel");
        Artifacts.save(path, revision.withLayerAtPublication(0, rotary).build(true).artifact());
        var reopened = ModelRevision.open(Artifacts.load(path));
        var use = reopened.definition().children().stream().filter(child -> child.layer().name().equals("rotate")).findFirst().orElseThrow();
        assertEquals("RotaryPositions", use.layer().kind());
        var retuned = reopened.withRotaryBase(use.useId().orElseThrow(), 100).build(true).artifact();
        assertEquals(List.of(new ValueType.Tensor(input)), retuned.program().outputTypes());
    }

    @Test void removalOfOneDropoutKeepsTheOtherRngAndItsPrivateUpdate() throws IOException {
        var model = Model.builder().input(DataType.FLOAT32, 1, 2)
                .named("discarded").dropout(.2).named("kept").dropout(.4).build();
        var original = ModelPreparation.inference(model, model.initialState());
        var revision = ModelRevision.open(original);
        var id = revision.definition().children().getFirst().useId().orElseThrow();
        assertTrue(revision.canRemoveUse(id));
        var target = directory.resolve("without-first-dropout.synmodel");
        Artifacts.save(target, revision.withoutUse(id).build(true).artifact());
        var saved = Artifacts.load(target);
        var source = saved.program().source().orElseThrow();
        assertEquals(List.of("kept/rng"), source.computation().schema().entries().stream().map(entry -> entry.name()).toList());
        assertEquals(-1L, original.state().data("kept/rng").mismatch(saved.state().data("kept/rng")));
        var binding = source.computation().bindings().getFirst();
        assertEquals(1, binding.updateIndex().orElseThrow(), "the remaining update follows the public result");
        assertNotEquals(source.modeInputIndex().orElseThrow(), binding.inputIndex());
        var retained = source.structure().children().getFirst();
        assertEquals(revision.authoredSource().orElseThrow().structure().children().getLast().useId(), retained.useId());
        var edited = ModelRevision.open(saved).withDropoutProbability(retained.useId().orElseThrow(), .5).build(true).artifact();
        assertEquals(-1L, saved.state().data("kept/rng").mismatch(edited.state().data("kept/rng")));
    }

    @Test void removesAnExactNestedWiredBlockWithoutDroppingThePublicOutput() throws IOException {
        var input = new TensorDescriptor(DataType.FLOAT32, Shape.of(1, 2));
        var child = Model.builder().inputExact(input).named("activation").relu().build();
        var publication = List.of(new WiredPlan.Port(0, 0));
        var inner = wired("inner", input, child, "activation", publication);
        var model = wired("outer", input, inner, "wrapped", publication);
        var original = ModelPreparation.inference(model, model.initialState());
        var revision = ModelRevision.open(ArtifactMigration.promoteDefinition(original));
        var block = revision.definition().children().stream().filter(c -> c.layer().name().equals("wrapped"))
                .findFirst().orElseThrow();
        var revised = revision.withoutUse(block.useId().orElseThrow()).build(true).artifact();
        var source = revised.program().source().orElseThrow();
        assertEquals(original.program().outputNames(), source.outputNames());
        var modelInput = source.graph().inputs().get(source.inputs().getFirst().graphInputIndex());
        var result = source.computation().graph().forwardOutputs().getFirst();
        var ports = new AuthoredPorts(source.graph());
        for (var node = ports.producer(result); node != null; node = ports.producer(result)) {
            assertInstanceOf(GraphOperation.Alias.class, node.operation());
            result = node.inputs().getFirst();
        }
        assertEquals(modelInput, result);
    }

    @Test void expandsASingleAnchoredWiredPublicationWithoutChainingTheAliases() throws IOException {
        var input = new TensorDescriptor(DataType.FLOAT32, Shape.of(1, 2));
        var child = Model.builder().inputExact(input).named("activation").relu().build();
        var original = wired("model", input, child, "activation", List.of(new WiredPlan.Port(0, 0)));
        var revision = ModelRevision.open(ModelPreparation.inference(original, original.initialState()));
        var from = revision.authoredSource().orElseThrow().structure().anchor().orElseThrow();
        var expanded = revision.withOutput("copy", from);
        var path = directory.resolve("expanded-output.synmodel");
        Artifacts.save(path, expanded.build(true).artifact());
        var reopened = ModelRevision.open(Artifacts.load(path));
        assertEquals(List.of(0, 1), reopened.editablePublications());
        var source = reopened.authoredSource().orElseThrow();
        assertTrue(source.structure().anchor().isEmpty());
        var outputs = source.computation().graph().forwardOutputs();
        var ports = new AuthoredPorts(source.graph());
        assertEquals(ports.producer(outputs.getFirst()).inputs(), ports.producer(outputs.getLast()).inputs());
    }

    @Test void removesDetachedChildrenWithTheirWiredBlock() throws IOException {
        var input = new TensorDescriptor(DataType.FLOAT32, Shape.of(1, 2));
        var detached = Model.builder().inputExact(input).named("unused").linear(2).build();
        var inner = wired("inner", input, detached, "unused", List.of(new WiredPlan.Port(-1, 0)));
        var outer = wired("outer", input, inner, "wrapped", List.of(new WiredPlan.Port(0, 0)));
        for (var model : List.of(inner, outer)) {
            var original = ModelPreparation.inference(model, model.initialState());
            var revision = ModelRevision.open(original);
            var block = revision.definition().children().getFirst();
            assertFalse(original.state().schema().entries().isEmpty());
            assertTrue(revision.canRemoveUse(block.useId().orElseThrow()));
            var saved = revision.withoutUse(block.useId().orElseThrow()).build(true).artifact();
            assertEquals(List.of(), saved.state().schema().entries());
            var graph = saved.program().source().orElseThrow().graph();
            assertTrue(graph.nodes().stream().allMatch(node -> node.operation() instanceof GraphOperation.Alias));
        }
    }

    @Test void refusesRemovingAWiredBlockWhileAnotherPublicationReadsItsInternalResult() throws IOException {
        var input = new TensorDescriptor(DataType.FLOAT32, Shape.of(1, 2));
        var child = Model.builder().inputExact(input).named("activation").relu().build();
        var inner = wired("inner", input, child, "activation", List.of(new WiredPlan.Port(0, 0)));
        var model = wired("outer", input, inner, "wrapped", List.of(new WiredPlan.Port(0, 0), new WiredPlan.Port(-1, 0)));
        var revision = ModelRevision.open(ModelPreparation.inference(model, model.initialState()));
        var block = revision.definition().children().getFirst();
        var descendant = block.children().stream().filter(c -> !c.layer().kind().startsWith("Scope"))
                .findFirst().orElseThrow();
        var shared = revision.withPublication(1, descendant.anchor().orElseThrow());
        var blockId = block.useId().orElseThrow();
        assertFalse(shared.canRemoveUse(blockId));
        var error = assertThrows(IllegalArgumentException.class, () -> shared.withoutUse(blockId));
        assertTrue(error.getMessage().contains("an internal result is still in use"), error::getMessage);
    }

    @Test void refusesRemovingABlockThatWouldChangeTheConsumedDescriptor() throws IOException {
        var model = Model.builder().input(DataType.FLOAT32, 1, 2).named("wider").linear(4).build();
        var revision = ModelRevision.open(ModelPreparation.inference(model, model.initialState()));
        var id = revision.definition().children().getFirst().useId().orElseThrow();
        assertFalse(revision.canRemoveUse(id));
        var refused = assertThrows(IllegalArgumentException.class, () -> revision.withoutUse(id));
        assertTrue(refused.getMessage().contains("exact output descriptor"), refused::getMessage);
    }

    private static ModelArtifact withHierarchy(ModelArtifact saved, ModelStructure structure) {
        var program = saved.program();
        var modified = new ModelProgram(program.tensorInference(), program.training(), program.dimensions(),
                program.evaluation(), Optional.of(structure), program.portNames(), program.metadata(),
                program.inputDefaults(), program.annotations(), program.structuredInference(), program.statefulTraining());
        return new ModelArtifact(modified, saved.state(), saved.storedValues());
    }

    private static Model wired(String name, TensorDescriptor input, Model child, String blockName,
                               List<WiredPlan.Port> outputs) {
        var state = new LayerState(PrecisionPolicy.FLOAT32);
        state.add(child);
        var block = new WiredPlan.Block(blockName, child, List.of(new WiredPlan.Port(-1, 0)));
        return state.model(List.of(input), new WiredPlan(name, List.of(block), outputs, state));
    }

    private ModelArtifact archivedTone() throws IOException { return ArtifactMigration.load(archivedToneFile()); }

    private Path archivedToneFile() throws IOException {
        var path = directory.resolve("tone-v22.synmodel");
        try (var fixture = getClass().getResourceAsStream("/legacy/tone-classifier-v22.synmodel")) {
            assertNotNull(fixture);
            Files.copy(fixture, path);
        }
        return path;
    }
}
