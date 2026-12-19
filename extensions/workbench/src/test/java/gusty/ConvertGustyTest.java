package gusty;

import io.github.pho001.synaptik.artifact.*;
import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.graph.capture.CaptureRequest;
import io.github.pho001.synaptik.graph.capture.StateCapture;
import io.github.pho001.synaptik.graph.ir.GraphOperation;
import io.github.pho001.synaptik.graph.ir.ValueId;
import io.github.pho001.synaptik.nn.model.*;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.LossReduction;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.training.optimizer.AdamW;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;
import static org.junit.jupiter.api.Assertions.*;

class ConvertGustyTest {
    @Test void convertedFilesReopenWithTheirWiringAndWeightsAndPrepareForTraining(@TempDir Path temp) throws IOException {
        var source = temp.resolve("original.synmodel");
        var legacy = legacyGusty();
        var saved = ConvertGusty.convertLegacy(legacy, 1);
        Artifacts.save(source, saved);
        for (int batch : List.of(1, 4)) {
            var target = temp.resolve("batch-" + batch + ".synmodel");
            ConvertGusty.main(new String[]{source.toString(), target.toString(), Integer.toString(batch)});
            var converted = Artifacts.load(target);
            var revision = ModelRevision.open(converted);
            assertEquals("Wired", revision.definition().layer().kind());
            var authored = revision.authoredSource().orElseThrow();
            assertTrue(authored.structure().children().stream().anyMatch(use -> use.layer().kind().equals("Expm1")));
            var join = use(authored, "head/concat");
            var outlet = use(authored, "nwpOutlook/input").anchor().orElseThrow().result();
            var ports = new AuthoredPorts(authored.graph());
            assertEquals(unalias(ports, outlet), unalias(ports, ports.inputs(join).get(2)));
            var originalState = legacy.model().state();
            assertEquals(originalState.schema(), converted.state().schema());
            for (var entry : originalState.schema().entries())
                assertEquals(-1, originalState.data(entry.name()).mismatch(converted.state().data(entry.name())));
            var built = revision.build(true);
            var model = built.model().orElseThrow();
            assertEquals(Shape.of(batch, 1, 3), model.outputDescriptor().shape());
            assertTrue(built.prepareTraining(0, model.outputDescriptor(),
                    (prediction, truth) -> prediction.meanSquaredError(truth, LossReduction.NONE),
                    new AdamW(.001, .9, .999, 1e-8, .01)).program().training().isPresent());
        }
        assertThrows(IOException.class, () -> ConvertGusty.main(new String[]{source.toString(), source.toString()}));
        assertEquals(saved.program(), Artifacts.load(source).program());
        var existing = temp.resolve("batch-1.synmodel");
        var version = Artifacts.versionToken(existing);
        assertThrows(IOException.class, () -> ConvertGusty.main(new String[]{source.toString(), existing.toString(), "4"}));
        assertEquals(version, Artifacts.versionToken(existing));
    }

    @Test void upgradesAnEarlyWiredExportAndResizesItsBatch() throws IOException {
        var converted = ConvertGusty.convertLegacy(earlyWired("reshape", Map.of("shape", "Shape[1, 1, 3]")), 2);
        assertTrue(converted.program().source().isPresent());
        assertEquals(Shape.of(2, 1, 3), ModelRevision.open(converted).build(true).model().orElseThrow().outputDescriptor().shape());
    }

    @Test void resizesAnAlreadyAuthoredArchiveWithoutReplacingItsDefinitionOrState() throws IOException {
        var original = ConvertGusty.convertLegacy(legacyGusty(), 2);
        var archive = new ArtifactMigration.Archive(original, Optional.empty());
        var resized = ConvertGusty.convertLegacy(archive, 3);

        var definition = resized.program().source().orElseThrow();
        assertEquals(Shape.of(3, 1, 3), definition.structure().layer().outputs().getFirst().shape());
        var head = "head/concat";
        assertEquals(use(original.program().source().orElseThrow(), head).useId(), use(definition, head).useId());
        assertEquals(original.state().schema(), resized.state().schema());
        for (var entry : original.state().schema().entries())
            assertEquals(-1L, original.state().data(entry.name()).mismatch(resized.state().data(entry.name())), entry.name());
    }

    @Test void refusesAnEarlyForecastWithAFalseReshapeDeclaration() {
        var wrong = earlyWired("reshape", Map.of("shape", "Shape[1, 3, 1]"));
        var refusal = assertThrows(IOException.class, () -> ConvertGusty.convertLegacy(wrong, 2));
        assertTrue(refusal.getMessage().contains("does not reproduce the saved inference"), refusal::getMessage);
    }

    @ParameterizedTest
    @ValueSource(ints = {1, 2})
    void refusesAnInsertionThatOnlyLooksLikeTheBatchAxisAtSizeOne(int batch) {
        var input = earlyWired("expandDims", Map.of("axis", "0"));
        var refusal = assertThrows(IllegalArgumentException.class, () -> ConvertGusty.convertLegacy(input, batch));
        assertTrue(refusal.getMessage().contains("head/forecast") && refusal.getMessage().contains("axis"), refusal::getMessage);
    }

    private static ArtifactMigration.Archive earlyWired(String forecastKind, Map<String, String> options) {
        var legacy = legacyGusty(forecastKind.equals("expandDims"));
        var root = legacy.hierarchy().orElseThrow();
        var leaves = root.children().getFirst().children();
        var layer = root.layer();
        var savedForecast = leaves.get(4).layer();
        var forecast = new ModelStructure(new LayerInfo(savedForecast.name(), forecastKind, savedForecast.inputs(),
                savedForecast.outputs(), savedForecast.stateNames()), List.of(), options);
        var children = List.of(
                wired(leaves.get(0), "in:0"), wired(leaves.get(1), "in:1"), wired(leaves.get(2), "in:2"),
                new ModelStructure(new LayerInfo("head/concat", "Concat", layer.inputs(), leaves.get(3).layer().inputs(), List.of()),
                        List.of(), Map.of("axis", "1", "input/0", "out:0:station/input",
                                "input/1", "out:0:nwpHistory/input", "input/2", "out:0:nwpOutlook/input")),
                wired(leaves.get(3), "out:0:head/concat"), wired(forecast, "out:0:head/projection"),
                new ModelStructure(new LayerInfo("inverse", "InverseLogStandardization", layer.outputs(), layer.outputs(), List.of()),
                        List.of(), Map.of("scale", ".5", "offset", "1", "input/0", "out:0:head/forecast")));
        var old = new ModelStructure(new LayerInfo(layer.name(), "Wired", layer.inputs(), layer.outputs(), layer.stateNames()),
                children, Map.of("output/0", "out:0:inverse"));
        return new ArtifactMigration.Archive(legacy.model(), Optional.of(old));
    }

    @Test void retainsRealArchivedForecastWeightsAndPredictionsWhileResizingAnAuthoredCopy(@TempDir Path temp) throws Exception {
        var archive = Path.of("src/test/resources/legacy/gusty-forecast-v5.synmodel");
        var saved = ArtifactMigration.load(archive).model();
        var authored = temp.resolve("authored.synmodel");
        var resized = temp.resolve("resized.synmodel");
        var refusedLegacy = assertThrows(IOException.class,
                () -> ConvertGusty.main(new String[]{archive.toString(), authored.toString(), "2"}));
        assertTrue(refusedLegacy.getMessage().contains("V5"), refusedLegacy::getMessage);
        assertFalse(Files.exists(authored));
        ConvertGusty.main(new String[]{"--legacy", archive.toString(), authored.toString(), "2"});
        var refusedCurrent = assertThrows(IOException.class,
                () -> ConvertGusty.main(new String[]{"--legacy", authored.toString(), resized.toString(), "3"}));
        assertTrue(refusedCurrent.getMessage().contains("V23"), refusedCurrent::getMessage);
        assertFalse(Files.exists(resized));
        ConvertGusty.main(new String[]{authored.toString(), resized.toString(), "3"});
        var tooSmall = temp.resolve("batch-one.synmodel");
        var refusal = assertThrows(IllegalArgumentException.class,
                () -> ConvertGusty.main(new String[]{authored.toString(), tooSmall.toString(), "1"}));
        assertTrue(refusal.getMessage().contains("batchNormTraining"), refusal::getMessage);
        assertFalse(Files.exists(tooSmall));
        var reopened = Artifacts.load(resized);
        assertTrue(reopened.program().source().isPresent());
        assertEquals(saved.program().inputNames(), reopened.program().inputNames());
        assertEquals(saved.program().outputNames(), reopened.program().outputNames());
        assertEquals(saved.state().schema(), reopened.state().schema());
        for (var entry : saved.state().schema().entries())
            assertEquals(-1L, saved.state().data(entry.name()).mismatch(reopened.state().data(entry.name())), entry.name());
        try (var runtime = Runtimes.open();
             var before = Execution.on(runtime).load(saved).compileInference();
             var after = Execution.on(runtime).load(reopened).compileInference()) {
            // Pulse each branch in a distinct example. The historical batch has a leading unpulsed row.
            var expected = before.run(forecastInputs(saved, 1)).getFirst().toFloatArray();
            var actual = after.run(forecastInputs(reopened, 0)).getFirst().toFloatArray();
            int row = expected.length / 4;
            assertEquals(3 * row, actual.length);
            assertArrayEquals(Arrays.copyOfRange(expected, row, expected.length), actual, 1e-5f);
        }
    }

    private static List<HostValue> forecastInputs(ModelArtifact artifact, int firstPulsedRow) {
        var types = artifact.program().inputTypes();
        return List.of(pulse(types.get(0), firstPulsedRow, 1), pulse(types.get(1), firstPulsedRow + 1, -2),
                pulse(types.get(2), firstPulsedRow + 2, 3));
    }

    private static HostValue pulse(ValueType type, int row, float value) {
        var shape = ((ValueType.Tensor) type).descriptor().shape();
        int steps = Math.toIntExact(shape.dimension(1).staticSize().orElseThrow());
        int features = Math.toIntExact(shape.dimension(2).staticSize().orElseThrow());
        var values = new float[Math.toIntExact(shape.elementCount())];
        values[((row + 1) * steps - 1) * features] = value;
        return HostValue.floats(shape, values);
    }

    private static ModelStructure use(Model.Source source, String name) {
        return source.structure().children().stream().filter(use -> use.layer().name().equals(name)).findFirst().orElseThrow();
    }

    private static ValueId unalias(AuthoredPorts ports, ValueId value) {
        for (var node = ports.producer(value); node != null && node.operation() instanceof GraphOperation.Alias;
             node = ports.producer(value)) value = node.inputs().getFirst();
        return value;
    }

    private static ModelStructure wired(ModelStructure node, String source) {
        var attributes = new LinkedHashMap<>(node.attributes());
        attributes.put("input/0", source);
        return new ModelStructure(node.layer(), node.children(), attributes);
    }

    @Test void aMissingBranchFailsConversionWithoutGivingTheFrozenGraphAnAuthoredDefinition() {
        var saved = legacyGusty();
        var root = saved.hierarchy().orElseThrow();
        var gusty = root.children().getFirst();
        var missingStation = new ModelStructure(gusty.layer(), gusty.children().subList(1, gusty.children().size()),
                gusty.attributes());
        var incomplete = new ModelStructure(root.layer(), List.of(missingStation, root.children().getLast()), root.attributes());
        var input = new ArtifactMigration.Archive(saved.model(), Optional.of(incomplete));
        assertTrue(ModelRevision.open(input.model()).authoredSource().isEmpty());
        assertTrue(assertThrows(IllegalArgumentException.class, () -> ConvertGusty.convertLegacy(input, 4))
                .getMessage().contains("Missing Gusty branch: station"));
    }

    // Small saved-format fixture: the three branch wires and the output transform are implicit.
    private static ArtifactMigration.Archive legacyGusty() { return legacyGusty(false); }

    private static ArtifactMigration.Archive legacyGusty(boolean expandsBatchAxis) {
        var feature = new TensorDescriptor(DataType.FLOAT32, Shape.of(1, 1));
        var inputs = List.of(feature, feature, feature);
        var headBuilder = Model.builder().input(DataType.FLOAT32, 1, 3).named("head/projection").linear(3)
                .named("head/forecast");
        var head = (expandsBatchAxis ? headBuilder.expandDims(0) : headBuilder.reshape(1, 1, 3)).build();
        var children = new ArrayList<ModelStructure>();
        for (String branch : List.of("station", "nwpHistory", "nwpOutlook")) {
            var port = List.of(feature);
            var identity = new LayerInfo(branch + "/input", "identity", port, port, List.of());
            children.add(new ModelStructure(identity, List.of(), Map.of()));
        }
        children.add(new ModelStructure(head.layers().getFirst(), List.of(), Map.of("outFeatures", "3", "bias", "true")));
        children.add(new ModelStructure(head.layers().getLast(), List.of(), expandsBatchAxis
                ? Map.of("axis", "0") : Map.of("shape", "Shape[1, 1, 3]")));
        var model = Model.define(head.precision(), inputs, head.schema(), head.stateInputs(), head.initializations(),
                (values, state, mode) -> {
                    var joined = Tensor.concat(1, values.toArray(Tensor[]::new));
                    var forecast = head.forward(List.of(joined), state, mode).outputs().getFirst();
                    return ForwardResult.of(forecast.mul(ScalarValue.float32(0.5f)).add(ScalarValue.float32(1)).expm1());
                });
        var outputs = model.outputDescriptors();
        var legacy = new ModelStructure(new LayerInfo("forecast", "Gusty", inputs, outputs, head.parameters()), children, Map.of());
        var transform = new ModelStructure(new LayerInfo("inverse", "Transform", outputs, outputs, List.of()), List.of(), Map.of());
        var root = new ModelStructure(new LayerInfo("model", "Sequential", inputs, outputs, head.parameters()), List.of(legacy, transform), Map.of());
        return artifact(model, root);
    }

    private static ArtifactMigration.Archive artifact(Model model, ModelStructure legacy) {
        var data = model.inputDescriptors().stream().map(Tensor::input).toList();
        var inputs = new ArrayList<>(data);
        model.schema().entries().forEach(entry -> inputs.add(model.stateInputs().get(entry.name())));
        var graph = StateCapture.capture(CaptureRequest.forward(model.forward(data)).withInputs(inputs),
                model.schema(), model.stateInputs(), Map.of());
        var frozen = new ModelArtifact(new ModelProgram(graph, Optional.empty(), Map.of()), model.initialState());
        return new ArtifactMigration.Archive(frozen, Optional.of(legacy));
    }
}
