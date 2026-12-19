package io.github.pho001.synaptik.artifact;

import io.github.pho001.synaptik.graph.capture.StatefulGraph;
import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.initialization.InitializationRecipe;
import io.github.pho001.synaptik.nn.initialization.InitializationSettings;
import io.github.pho001.synaptik.nn.initialization.Initializers;
import io.github.pho001.synaptik.nn.internal.NamedSeed;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.operation.Conv1dAttrs;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.training.optimizer.Sgd;
import java.io.IOException;
import java.lang.foreign.ValueLayout;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.OptionalLong;
import java.util.Set;
import java.util.UUID;
import java.util.stream.Stream;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import static io.github.pho001.synaptik.nn.initialization.InitializationRecipe.Kind.GLOROT_NORMAL;
import static io.github.pho001.synaptik.nn.initialization.InitializationRecipe.Kind.KAIMING_UNIFORM;
import static io.github.pho001.synaptik.nn.initialization.InitializationRole.BIAS;
import static io.github.pho001.synaptik.nn.initialization.InitializationRole.WEIGHT;
import static org.junit.jupiter.api.Assertions.*;

class AuthoredInitializationTest {
    private static final TensorDescriptor DATA = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 3));

    @TempDir Path directory;

    @Test void initializesExistingAndFutureDraftSlotsWithCurrentNamedRecipes() {
        var first = append(draft(), "first");
        var weights = InitializationRecipe.uniform(-.25, .75);
        var biases = InitializationRecipe.normal(2, 0);
        var settings = policy(14, weights, biases);
        var configured = append(first.withInitializationSettings(settings), "second");
        var independent = append(append(draft().withInitializationSettings(settings), "first"), "second");
        var values = configured.build(true).artifact().state();
        assertValues(values, configured.build(false).artifact().state());
        assertValues(values, independent.build(true).artifact().state());
        assertNotEquals(-1L, values.data("first/weight").mismatch(values.data("second/weight")));
        assertNotEquals(-1L, values.data("first/weight").mismatch(configured.withInitializationSettings(
                policy(15, weights, biases)).build(true).artifact().state().data("first/weight")));
        for (String name : List.of("first", "second")) {
            assertFilled(values, name + "/bias", 2);
            for (float value : values.data(name + "/weight").toArray(ValueLayout.JAVA_FLOAT_UNALIGNED))
                assertTrue(value >= -.25 && value <= .75);
        }
        var original = first.build(true).artifact().state();
        assertValues(original, configured.withInitializationSettings(InitializationSettings.empty())
                .build(true).artifact().state().project(original.schema()));
    }

    @Test void recipeChangesWithoutARootSeedRetainEachPortableSeed() {
        var model = Model.builder().inputExact(DATA).seed(61).named("first").linear(3, false)
                .named("second").linear(3, false).build();
        var revision = ModelRevision.open(ModelPreparation.inference(model, model.initialState()));
        var weights = InitializationRecipe.normal(1, .2);
        var secondWeights = InitializationRecipe.uniform(-.6, .8);
        var second = use(revision, "second").useId().orElseThrow();
        var values = revision.withInitializationSettings(new InitializationSettings(OptionalLong.empty(), Optional.of(weights), Optional.empty()))
                .withInitializationOverride(second, WEIGHT, Optional.of(secondWeights)).build(false).artifact().state();
        var firstEntry = values.schema().entry("first/weight");
        var secondEntry = values.schema().entry("second/weight");
        assertArrayEquals(Initializers.normal(1, .2).initialize(firstEntry, model.initializations().get(firstEntry.name()).seed()),
                values.data(firstEntry.name()).toArray(ValueLayout.JAVA_BYTE));
        assertArrayEquals(Initializers.uniform(-.6, .8).initialize(secondEntry, model.initializations().get(secondEntry.name()).seed()),
                values.data(secondEntry.name()).toArray(ValueLayout.JAVA_BYTE));
    }

    @Test void resetsOverridesToInheritanceAndDoesNotTransferDeletedLayerSettings() {
        var settings = policy(7, InitializationRecipe.constant(3), InitializationRecipe.constant(4));
        var revision = append(append(draft().withInitializationSettings(settings), "first"), "second");
        var id = use(revision, "first").useId().orElseThrow();
        var changed = revision.withInitializationOverride(id, WEIGHT, Optional.of(InitializationRecipe.constant(9)));
        var values = changed.build(true).artifact().state();
        assertFilled(values, "first/weight", 9);
        assertFilled(values, "first/bias", 4);
        assertFilled(values, "second/weight", 3);
        assertFilled(values, "second/bias", 4);
        var reset = changed.withInitializationOverride(id, WEIGHT, Optional.empty());
        assertValues(revision.build(true).artifact().state(), reset.build(true).artifact().state());

        var readded = append(changed.withoutUse(id), "first");
        assertNotEquals(id, use(readded, "first").useId().orElseThrow());
        assertFilled(readded.build(true).artifact().state(), "first/weight", 3);
    }

    @Test void rejectsConflictingOverridesOfOneSharedParameter() {
        var block = Model.builder().inputExact(DATA).named("dense").linear(3, false).build();
        var model = Model.builder().inputExact(DATA).then("left", block).then("right", block).build();
        var revision = ModelRevision.open(ModelPreparation.inference(model, model.initialState()));
        var left = use(revision, "left/dense").useId().orElseThrow();
        var right = use(revision, "right/dense").useId().orElseThrow();
        var recipe = Optional.of(InitializationRecipe.constant(4));
        var configured = revision.withInitializationOverride(left, WEIGHT, recipe);
        var error = assertThrows(IllegalArgumentException.class, () -> configured.withInitializationOverride(right, WEIGHT,
                Optional.of(InitializationRecipe.constant(8))));
        assertTrue(error.getMessage().contains("left/dense/weight"));
        assertFilled(configured.withInitializationOverride(right, WEIGHT, recipe).build(false).artifact().state(),
                "left/dense/weight", 4);
    }

    @Test void rejectsSharingRepeatStateWithDifferentPersistedOverrides() throws IOException {
        var draft = append(draft(), "linear");
        var linear = use(draft, "linear").useId().orElseThrow();
        var independent = draft.withRepeatedUses(List.of(linear), "stack", new ModelRevision.RepeatSettings(2, false));
        var repeat = use(independent, "stack");
        var first = repeat.children().getFirst().children().getFirst().useId().orElseThrow();
        var second = repeat.children().get(1).children().getFirst().useId().orElseThrow();
        var configured = independent.withInitializationOverride(first, WEIGHT, Optional.of(InitializationRecipe.constant(4)))
                .withInitializationOverride(second, WEIGHT, Optional.of(InitializationRecipe.constant(8)));
        var artifact = roundTrip("repeat-with-overrides", configured.build(true).artifact());
        var reopened = ModelRevision.open(artifact);
        var repeatId = repeat.useId().orElseThrow();
        var error = assertThrows(IllegalArgumentException.class,
                () -> reopened.withRepeatSettings(repeatId, new ModelRevision.RepeatSettings(2, true)));
        assertTrue(error.getMessage().contains("Conflicting initialization overrides for shared state: linear/weight"));
    }

    @Test void retainsSavedPhasesAndAllStateWhenSavingSettingsAndReseedsOnlyColdBuilds() throws IOException {
        var model = Model.builder().inputExact(DATA).seed(3).named("norm").batchNorm(-1)
                .named("projection").linear(3).named("drop1").dropout(.2).named("drop2").dropout(.2).build();
        var prior = model.initialState(Map.of("projection/weight", floats(11, 12, 13, 14, 15, 16, 17, 18, 19),
                "norm/runningMean", floats(10, -5, 6), "drop1/rng", longs(91, 23), "drop2/rng", longs(93, 25)));
        var objective = new ModelPreparation.Objective(0, model.outputDescriptor(), (prediction, target) -> {
            var error = prediction.sub(target);
            return error.mul(error).mean();
        }, Map.of());
        var original = ModelPreparation.training(model, prior, objective, Optional.empty(), new Sgd(.03125), false,
                Optional.empty()).withRunSection(new RunSection(new byte[] {1, 5, 10}));
        var source = original.program().source().orElseThrow();
        var revision = ModelRevision.open(original);
        var projection = use(revision, "projection").useId().orElseThrow();
        var settings = policy(89, InitializationRecipe.of(GLOROT_NORMAL), InitializationRecipe.constant(5));
        var saved = revision.withInitializationSettings(settings)
                .withInitializationOverride(projection, BIAS, Optional.of(InitializationRecipe.constant(2))).build(true);
        assertTrue(saved.initialized().isEmpty());
        assertEquals(original.program().tensorInference(), saved.artifact().program().tensorInference());
        assertEquals(original.program().training(), saved.artifact().program().training());
        assertEquals(original.program().phaseOrigins(), saved.artifact().program().phaseOrigins());
        assertEquals(original.program().portNames(), saved.artifact().program().portNames());
        assertEquals(original.runSection(), saved.artifact().runSection());
        assertValues(original.state(), saved.artifact().state());
        var reopened = ModelRevision.open(roundTrip("configured", saved.artifact()));
        var reopenedSource = reopened.authoredSource().orElseThrow();
        assertEquals(source.stateSlots(), reopenedSource.stateSlots());
        assertEquals(source.computation(), reopenedSource.computation());
        assertEquals(settings, reopened.initializationSettings());
        assertEquals(Optional.of(InitializationRecipe.constant(2)), reopened.initializationOverride(projection, BIAS));
        var cold = reopened.build(false).artifact().state();
        assertFilled(cold, "projection/bias", 2);
        assertFilled(cold, "norm/bias", 5);
        assertFilled(cold, "norm/scale", 1);
        assertFilled(cold, "norm/runningMean", 0);
        var word = ValueLayout.JAVA_LONG_UNALIGNED;
        assertEquals(0, cold.data("drop1/rng").getAtIndex(word, 1));
        assertEquals(0, cold.data("drop2/rng").getAtIndex(word, 1));
        assertNotEquals(cold.data("drop1/rng").get(word, 0), cold.data("drop2/rng").get(word, 0));
        assertNotEquals(91, cold.data("drop1/rng").get(word, 0));
        assertValues(cold, reopened.build(false).artifact().state());
    }

    @Test void usesTheDeclaredWeightRoleInsteadOfTheCanonicalName() {
        var model = Model.builder().inputExact(DATA).named("layer").linear(3, false).build();
        var source = model.source().orElseThrow();
        var previous = source.computation().schema().entries().getFirst();
        String name = "matrixState";
        var schema = new StateSchema(List.of(new StateEntry(name, StateRole.PARAMETER, previous.descriptor())));
        var original = source.computation();
        var renamed = new Model.Source(new StatefulGraph(original.graph(), schema, original.bindings(), original.forwardOutputCount()),
                source.structure().rebase("", Map.of(previous.name(), name)), source.precision(), source.inputs(), source.outputNames(),
                source.modeInputIndex(), Map.of(name, source.stateSlots().get(previous.name())));
        var state = StateSnapshot.copyOf(schema, Map.of(name, model.initialState().data(previous.name())));
        var revision = ModelRevision.open(ModelPreparation.inference(Model.fromSource(renamed, state), state));
        var layer = use(revision, "layer").useId().orElseThrow();
        assertEquals(Set.of(WEIGHT), revision.initializationRoles(layer));
        assertFilled(revision.withInitializationOverride(layer, WEIGHT, Optional.of(InitializationRecipe.constant(6)))
                .build(false).artifact().state(), name, 6);
    }

    @Test void rootDefaultInitializesAParameterThatOutlivesItsDeclaringLayer() throws IOException {
        var input = new TensorDescriptor(DataType.FLOAT32, Shape.of(3, 3));
        var model = Model.builder().inputExact(input).seed(109).named("projection").linear(3, false).build();
        var initial = model.initialState();
        var revision = ModelRevision.open(ModelPreparation.inference(model, initial));
        var source = revision.authoredSource().orElseThrow();
        var weightInput = source.computation().bindings().getFirst().inputIndex();
        var removed = revision.withoutUse(use(revision, "projection").useId().orElseThrow(),
                new ModelStructure.Anchor(List.of(), source.graph().inputs().get(weightInput)));
        var reopened = ModelRevision.open(roundTrip("direct-parameter", removed.build(true).artifact()));
        var configured = reopened.withInitializationSettings(new InitializationSettings(OptionalLong.empty(),
                Optional.of(InitializationRecipe.constant(9)), Optional.empty()));
        assertValues(initial, configured.build(true).artifact().state());
        assertFilled(configured.build(false).artifact().state(), "projection/weight", 9);
        var fans = new InitializationSettings(OptionalLong.empty(), Optional.of(InitializationRecipe.of(GLOROT_NORMAL)), Optional.empty());
        var error = assertThrows(IllegalArgumentException.class, () -> reopened.withInitializationSettings(fans).build(false));
        assertTrue(error.getMessage().contains("requires known weight fans for projection/weight"));
    }

    @Test void bindsGroupedConvolutionFansFromItsAuthoredGeometry() {
        var input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 4, 8));
        var model = Model.builder().inputExact(input).named("conv").conv1d(6, 3, new Conv1dAttrs(1, 0, 1, 2), false).build();
        var revision = ModelRevision.open(ModelPreparation.inference(model, model.initialState()));
        long seed = 13;
        var values = revision.withInitializationSettings(policy(seed, InitializationRecipe.of(KAIMING_UNIFORM), null))
                .build(false).artifact().state();
        var entry = values.schema().entry("conv/weight");
        assertArrayEquals(Initializers.kaimingReluUniform(6).initialize(entry, NamedSeed.derive(entry.name(), seed)),
                values.data(entry.name()).toArray(ValueLayout.JAVA_BYTE));
    }

    @Test void roundTripsFluentRecurrentColdRecipesAndChangesTheirNamedSeeds() throws IOException {
        var sequence = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 2, 3));
        var model = Model.builder().inputExact(sequence).seed(53).named("recurrent").lstm(4).build();
        var initial = model.initialState();
        var revision = ModelRevision.open(roundTrip("recurrent", ModelPreparation.inference(model, initial)));
        assertValues(initial, revision.build(false).artifact().state());
        var seed = new InitializationSettings(OptionalLong.of(0), Optional.empty(), Optional.empty());
        var revised = revision.withInitializationSettings(seed).build(false).artifact().state();
        assertNotEquals(-1L, initial.data("recurrent/inputWeight").mismatch(revised.data("recurrent/inputWeight")));
        assertFilled(revised, "recurrent/bias", 0);
    }

    @Test void reseedsNonportableDraftInitializersWithoutPersistingTheirCallbacks() throws IOException {
        String name = "custom/weight";
        long originalSeed = 7;
        var block = Model.builder().inputExact(DATA).named("custom").linear(3, false).build()
                .withInitialization(name, (entry, seed) -> Initializers.constant(seed == originalSeed ? 17
                        : seed - NamedSeed.derive(name, 0)).initialize(entry, seed), originalSeed);
        var draft = draft().withBlockAtPublication(0, "custom", block, 0, List.of());
        assertFilled(draft.build(true).artifact().state(), name, 17);
        var recipeOnly = new InitializationSettings(OptionalLong.empty(),
                Optional.of(InitializationRecipe.normal(0, .3)), Optional.empty());
        var built = draft.withInitializationSettings(recipeOnly).build(true).artifact();
        var replaced = built.state();
        assertArrayEquals(Initializers.normal(0, .3).initialize(replaced.schema().entry(name), originalSeed),
                replaced.data(name).toArray(ValueLayout.JAVA_BYTE));
        var reopenedReplacement = ModelRevision.open(roundTrip("replaced-callback", built));
        assertValues(replaced, reopenedReplacement.build(false).artifact().state());

        var useId = use(draft, "custom").useId().orElseThrow();
        var resizedBeforeSave = draft.withInitializationSettings(recipeOnly).withLinearWidth(useId, 5).build(true).artifact().state();
        var resizedAfterSave = reopenedReplacement.withLinearWidth(useId, 5).build(true).artifact().state();
        var resizedEntry = resizedBeforeSave.schema().entry(name);
        assertEquals(Shape.of(5, 3), resizedEntry.descriptor().shape());
        assertArrayEquals(Initializers.normal(0, .3).initialize(resizedEntry, originalSeed),
                resizedBeforeSave.data(name).toArray(ValueLayout.JAVA_BYTE));
        assertValues(resizedBeforeSave, resizedAfterSave);

        long freshSeed = 21;
        var replacementBlock = block.withInitialization(name, Initializers.zeros(), freshSeed);
        var removed = reopenedReplacement.withoutUse(use(reopenedReplacement, "custom").useId().orElseThrow());
        var readded = removed.withBlockAtPublication(0, "custom", replacementBlock, 0, List.of()).build(true).artifact().state();
        assertArrayEquals(Initializers.normal(0, .3).initialize(readded.schema().entry(name), freshSeed),
                readded.data(name).toArray(ValueLayout.JAVA_BYTE));
        var seededReplacement = draft.withInitializationSettings(policy(42, recipeOnly.weights().orElseThrow(), null))
                .build(true).artifact();
        var reset = ModelRevision.open(roundTrip("reseeded-replacement", seededReplacement)).withInitializationSettings(recipeOnly);
        assertValues(replaced, reset.build(false).artifact().state());
        var artifact = draft.withInitializationSettings(policy(42, null, null)).build(true).artifact();
        assertFilled(artifact.state(), name, 42);
        assertFilled(draft.withInitializationSettings(policy(43, null, null)).build(true).artifact().state(), name, 43);
        var reopened = ModelRevision.open(artifact);
        assertThrows(IllegalArgumentException.class, () -> reopened.build(false));
        var configured = reopened.withInitializationSettings(policy(42, InitializationRecipe.constant(19), null));
        assertFilled(configured.build(true).artifact().state(), name, 42);
        assertFilled(configured.build(false).artifact().state(), name, 19);
    }

    @Test void explicitlyConfiguredWeightDoesNotEvaluateTheReplacedColdInitializer() {
        var block = Model.builder().inputExact(DATA).named("external").linear(3, false).build()
                .withInitialization("external/weight", (entry, seed) -> {
                    throw new AssertionError("overridden initializer must not run");
                }, 7);
        var revision = draft().withInitializationSettings(policy(42, InitializationRecipe.constant(23), null))
                .withBlockAtPublication(0, "external", block, 0, List.of());
        assertFilled(revision.build(true).artifact().state(), "external/weight", 23);
    }

    @Test void rejectsMalformedRecipesAndFanAwareBiasBeforeBuilding() {
        for (String value : List.of("normal", "normal 0 -1", "normal 0 NaN", "uniform 2 1", "uniform 2 Infinity", "constant 1 2",
                "glorot-normal 0", "unsupported"))
            assertThrows(IllegalArgumentException.class, () -> InitializationRecipe.parse(value), value);
        var recipe = InitializationRecipe.of(GLOROT_NORMAL);
        assertThrows(IllegalArgumentException.class, () -> policy(0, null, recipe));
        var revision = append(draft(), "first");
        UUID layer = use(revision, "first").useId().orElseThrow();
        assertThrows(IllegalArgumentException.class, () -> revision.withInitializationOverride(layer, BIAS, Optional.of(recipe)));
    }

    private static InitializationSettings policy(long seed, InitializationRecipe weight, InitializationRecipe bias) {
        return new InitializationSettings(OptionalLong.of(seed), Optional.ofNullable(weight), Optional.ofNullable(bias));
    }

    private static ModelRevision draft() {
        return ModelRevision.createNative(List.of(DATA), PrecisionPolicy.FLOAT32);
    }

    private static ModelRevision append(ModelRevision revision, String name) {
        var block = Model.builder().inputExact(DATA).named(name).linear(3).build();
        return revision.withBlockAtPublication(0, name, block, 0, List.of());
    }

    private static ModelStructure use(ModelRevision revision, String name) {
        return uses(revision.definition()).filter(use -> use.layer().name().equals(name)).findFirst().orElseThrow();
    }

    private static Stream<ModelStructure> uses(ModelStructure root) {
        return Stream.concat(Stream.of(root), root.children().stream().flatMap(AuthoredInitializationTest::uses));
    }

    private ModelArtifact roundTrip(String name, ModelArtifact artifact) throws IOException {
        var file = directory.resolve(name + ".synmodel");
        Artifacts.save(file, artifact);
        return Artifacts.load(file);
    }

    private static void assertFilled(StateSnapshot state, String name, float expected) {
        for (float value : state.data(name).toArray(ValueLayout.JAVA_FLOAT_UNALIGNED)) assertEquals(expected, value, name);
    }

    private static void assertValues(StateSnapshot expected, StateSnapshot actual) {
        assertEquals(expected.schema(), actual.schema());
        for (var entry : expected.schema().entries())
            assertEquals(-1L, expected.data(entry.name()).mismatch(actual.data(entry.name())), entry.name());
    }

    private static byte[] floats(float... values) {
        var buffer = ByteBuffer.allocate(Float.BYTES * values.length).order(ByteOrder.nativeOrder());
        for (float value : values) buffer.putFloat(value);
        return buffer.array();
    }

    private static byte[] longs(long... values) {
        var buffer = ByteBuffer.allocate(Long.BYTES * values.length).order(ByteOrder.nativeOrder());
        for (long value : values) buffer.putLong(value);
        return buffer.array();
    }
}
