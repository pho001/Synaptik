package io.github.pho001.synaptik.extensions.studio;

import io.github.pho001.synaptik.artifact.Artifacts;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import static io.github.pho001.synaptik.extensions.studio.ModelInspectionFixture.*;
import static org.junit.jupiter.api.Assertions.*;

class ModelInspectorTest {
    @TempDir Path directory;

    @Test void openingRequiresMatchingCurrentFormatsAndRejectsUnknownOrTruncatedFiles() throws Exception {
        var file = directory.resolve("network.synmodel");
        Artifacts.save(file, capturedModel());
        var opened = ArtifactInspection.open(file);
        assertEquals(file, opened.options().model());
        assertNull(opened.options().run());
        assertEquals(WEIGHT, opened.document().model().state().schema().entries().getFirst().name());
        var wrongSuffix = directory.resolve("wrong-extension.onnx");
        Files.copy(file, wrongSuffix);
        assertThrows(IOException.class, () -> ArtifactInspection.open(wrongSuffix));
        var oldName = directory.resolve("old-name.model");
        Files.copy(file, oldName);
        assertThrows(IOException.class, () -> ArtifactInspection.open(oldName));
        var legacy = Path.of(getClass().getResource("/legacy/run-v4.synrun").toURI());
        var renamed = Files.copy(legacy, directory.resolve("renamed-legacy.synmodel"));
        assertThrows(IOException.class, () -> ArtifactInspection.open(renamed));
        var checkpoint = ExperimentFixture.checkpoint(directory);
        var run = ArtifactInspection.open(checkpoint);
        assertEquals(checkpoint, run.options().run());
        assertNotNull(run.document().run());
        Files.writeString(file, "not a native artifact");
        assertThrows(IOException.class, () -> ArtifactInspection.open(file));
        Files.write(file, new byte[]{1, 2, 3});
        assertThrows(IOException.class, () -> ArtifactInspection.open(file));
        Files.delete(file);
        assertThrows(IOException.class, () -> ArtifactInspection.open(file));
    }

    @Test void refusesAContinuationAttachedToDifferentWeights() throws Exception {
        var original = Artifacts.load(ExperimentFixture.checkpoint(directory));
        var state = original.state();
        var values = new java.util.HashMap<String, java.lang.foreign.MemorySegment>();
        state.schema().entries().forEach(entry -> values.put(entry.name(), state.data(entry.name())));
        values.put("weight", java.lang.foreign.MemorySegment.ofArray(new double[]{9}));
        var changed = new io.github.pho001.synaptik.artifact.ModelArtifact(original.program(),
                io.github.pho001.synaptik.state.StateSnapshot.copyOf(state.schema(), values));
        var stale = directory.resolve("stale.synmodel");
        Artifacts.save(stale, changed.withRunSection(original.runSection().orElseThrow()));
        assertThrows(IOException.class, () -> ArtifactInspection.open(stale));
        assertThrows(IOException.class, () -> RunPreparation.open(CliOptions.parse("resume", "--run", stale.toString())));
    }

    @Test void opensAuthoredHierarchyWithoutLegacyStructure() throws Exception {
        var model = io.github.pho001.synaptik.nn.model.Model.builder().input(F32)
                .named("encoder").dropout(.2).named("decoder").dropout(.4).build();
        var artifact = io.github.pho001.synaptik.artifact.ModelPreparation.inference(model, model.initialState());
        var path = directory.resolve("authored.synmodel");
        Artifacts.save(path, artifact);
        var opened = ArtifactInspection.open(path);
        assertTrue(opened.document().model().program().structure().isEmpty());
        var inspector = new ModelInspector(opened.document(), ViewOptions.defaults());
        inspector.search("decoder");
        inspector.handle(key(TuiConsole.Kind.END), 5);
        assertEquals("decoder", inspector.tree().selectedStructure().layer().name());
        assertTrue(inspector.details().lines().contains("Name: decoder"));
        assertTrue(opened.document().model().state().schema().entries().stream()
                .anyMatch(entry -> entry.name().equals("decoder/rng")));
    }

    @Test void ioSignatureShowsPublicInferencePortsAndExcludesBoundState() {
        var signature = capturedDocument("model").signature();
        assertEquals(1, signature.stream().filter(line -> line.startsWith("input_")).count());
        assertEquals(1, signature.stream().filter(line -> line.startsWith("output_")).count());
        assertTrue(signature.contains("input_0: " + F32));
        assertTrue(signature.contains("output_0: " + F32));
        assertTrue(signature.contains("Bound state: 1 entries (shown in State)"));
        assertFalse(signature.stream().anyMatch(line -> line.contains(WEIGHT)));
    }

    @Test void tabsRetainTreeSelectionAndFoldingAndDetailsFollowSelection() {
        var inspector = inspector();
        assertEquals(ModelInspector.Tab.STRUCTURE, inspector.tab());
        var rootDetails = inspector.details();
        assertSame(rootDetails, inspector.details());
        inspector.handle(key(TuiConsole.Kind.DOWN), 8);
        assertTrue(inspector.details().lines().contains("Name: shared"));
        assertNotEquals(rootDetails.key(), inspector.details().key());
        inspector.handle(key(TuiConsole.Kind.DOWN), 8);
        inspector.handle(character(' '), 8);
        int selected = inspector.tree().selectedIdentity();
        int visible = inspector.tree().visibleNodes().size();
        assertTrue(visible > 3);
        inspector.handle(character('3'), 8);
        assertEquals(ModelInspector.Tab.STATE, inspector.tab());
        assertEquals(WEIGHT, inspector.selectedState().name());
        inspector.handle(key(TuiConsole.Kind.BACK_TAB), 8);
        assertEquals(ModelInspector.Tab.IO, inspector.tab());
        inspector.handle(character('1'), 8);
        assertEquals(selected, inspector.tree().selectedIdentity());
        assertEquals(visible, inspector.tree().visibleNodes().size());
        assertEquals("gate/repeat", inspector.tree().selectedStructure().layer().name());
    }

    @Test void searchingRevealsNestedMatchesAndDistinguishesEmptyResultsFromMissingMetadata() {
        var inspector = inspector();
        inspector.search("NESTEDOUTPUT");
        assertTrue(inspector.tree().visibleNodes().size() > 2);
        inspector.handle(key(TuiConsole.Kind.END), 4);
        assertTrue(inspector.details().lines().stream().anyMatch(line -> line.startsWith("Name: ") && line.endsWith("nestedOutput")));
        inspector.search("missing");
        assertEquals(-1, inspector.tree().selectedIdentity());
        assertTrue(text(inspector.frame(80, 15, "", true)).contains("No matching blocks."));
        assertFalse(text(inspector.frame(80, 15, "", true)).contains("was not stored"));
        assertEquals(List.of("No matching blocks."), inspector.details().lines());
        inspector.search("");
        assertFalse(inspector.tree().visibleNodes().isEmpty());
        var absent = new ModelInspector(capturedDocument("captured"), ViewOptions.defaults());
        assertTrue(text(absent.frame(100, 18, "", true)).contains("NN hierarchy metadata was not stored"));
    }

    @Test void stateAndGraphFiltersAreIndependentAndCanBeCleared() {
        var inspector = inspector();
        inspector.handle(character('3'), 8);
        inspector.search("WEIGHT");
        assertEquals(1, inspector.states().size());
        inspector.search("absent");
        assertNull(inspector.selectedState());
        assertTrue(inspector.details().lines().contains("No matching state tensors."));
        inspector.handle(character('5'), 8);
        inspector.search("INFERENCE");
        assertNotNull(inspector.selectedGraph());
        inspector.search("training");
        assertNull(inspector.selectedGraph());
        inspector.search("");
        assertEquals("inference", inspector.selectedGraph().path());
        inspector.handle(character('3'), 8);
        assertEquals("absent", inspector.query());
        inspector.search("");
        assertNotNull(inspector.selectedState());
        for (int i = 0; i <= io.github.pho001.synaptik.tensor.dtype.DataType.values().length; i++) inspector.cycleDtype();
        assertEquals(1, inspector.states().size());
    }

    @Test void everyTabFitsEveryViewportAndSanitizesDocumentTitles() {
        var inspector = new ModelInspector(authoredDocument("/tmp/界a\u0301\033[2J\u202e"), ViewOptions.defaults());
        for (char tab = '1'; tab <= '5'; tab++) {
            inspector.handle(character(tab), 5);
            for (int columns : new int[]{0, 1, 2, 5, 25, 60, 100, 160}) {
                for (int rows : new int[]{0, 1, 2, 3, 4, 5, 15, 30}) {
                    var frame = inspector.frame(columns, rows, "", true);
                    assertEquals(rows, frame.lines().size());
                    for (var line : frame.lines()) {
                        assertTrue(line.columnLength() <= Math.max(0, columns - 1), columns + "x" + rows + ": " + line);
                        assertFalse(line.toString().contains("\033"));
                        assertFalse(line.toString().contains("\u202e"));
                    }
                }
            }
        }
    }

    @Test void longAndDeepStructuresStayBoundedWithInheritedControlScopeColors() {
        var tree = new NnStructureTree(structure());
        tree.search(WEIGHT); // Expand every declared block.
        var lines = tree.lines(80, 20);
        assertTrue(lines.getFirst().toString().contains("FLOAT32 Shape[2, 3]"));
        assertFalse(lines.getFirst().toString().contains("TensorDescriptor"));
        assertEquals(TuiTheme.scopeSurface(TuiTheme.Role.NETWORK), lines.get(1).styleAt(0));
        assertEquals(TuiTheme.scopeSurface(TuiTheme.Role.CONDITIONAL), lines.get(2).styleAt(0));
        assertEquals(lines.get(2).styleAt(0), lines.get(3).styleAt(0));
        assertEquals(TuiTheme.scopeSurface(TuiTheme.Role.LOOP), lines.get(5).styleAt(0));
        assertEquals(TuiTheme.scopeSurface(TuiTheme.Role.SCAN), lines.get(6).styleAt(0));
        assertEquals(lines.get(6).styleAt(0), lines.get(7).styleAt(0));
        var root = block("leaf", "Dense");
        for (int i = 0; i < 20_000; i++) root = block("node" + i, "Sequential", root);
        var deep = new NnStructureTree(root);
        deep.search("leaf");
        deep.handle(key(TuiConsole.Kind.END), 6);
        assertEquals(6, deep.lines(40, 6).size());
        assertTrue(deep.lines(40, 6).stream().allMatch(line -> line.columnLength() == 40));
        assertTrue(deep.top() > 19_000);
    }

    private static ModelInspector inspector() { return new ModelInspector(authoredDocument("test.model"), ViewOptions.defaults()); }
    private static TuiConsole.Key key(TuiConsole.Kind kind) { return new TuiConsole.Key(kind, 0); }
    private static TuiConsole.Key character(char value) { return new TuiConsole.Key(TuiConsole.Kind.CHARACTER, value); }
    private static String text(TuiFrame frame) { return String.join("\n", frame.lines()); }
}
