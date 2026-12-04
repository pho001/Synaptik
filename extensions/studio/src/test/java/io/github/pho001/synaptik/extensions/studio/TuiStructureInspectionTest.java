package io.github.pho001.synaptik.extensions.studio;

import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelProgram;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.execution.StateSlice;
import io.github.pho001.synaptik.graph.capture.CapturedGraph;
import io.github.pho001.synaptik.graph.capture.StateBinding;
import io.github.pho001.synaptik.graph.capture.StatefulGraph;
import io.github.pho001.synaptik.graph.ir.Graph;
import io.github.pho001.synaptik.graph.ir.GraphValue;
import io.github.pho001.synaptik.graph.ir.ValueId;
import io.github.pho001.synaptik.nn.model.LayerInfo;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.io.ByteArrayOutputStream;
import java.io.PipedInputStream;
import java.io.PipedOutputStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.OptionalInt;
import java.util.OptionalLong;
import java.util.concurrent.CompletableFuture;
import org.jline.terminal.Size;
import org.jline.terminal.impl.ExternalTerminal;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.Timeout;
import org.junit.jupiter.api.io.TempDir;
import static org.junit.jupiter.api.Assertions.*;

/** Real JLine input/rendering with detached artifact state; no native execution or device ownership. */
@Timeout(15)
class TuiStructureInspectionTest {
    private static final TensorDescriptor F32 = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 3));
    @TempDir Path directory;
    private record Read(String name, long offset, int count) {}

    @Test void persistedPresentMetadataOpensTreeAndDetailsWithoutReadingState() throws Exception {
        var model = model(true);
        Path file = directory.resolve("structure.synmodel");
        Artifacts.save(file, model);
        var document = ArtifactInspection.load(file, null);
        assertTrue(document.model().program().structure().isPresent());
        assertTrue(String.join("\n", document.summary()).contains("declared NN hierarchy metadata"));
        var reads = new ArrayList<Read>();
        String output = inspect(document, "\rqq", reads, "saved state");
        assertTrue(output.contains("Structure"));
        assertTrue(java.util.regex.Pattern.compile("Type +Model").matcher(output).find());
        assertTrue(output.contains("Weights (1)"));
        assertTrue(output.contains("shared/weight"));
        assertTrue(reads.isEmpty());
    }

    @Test void stateValuesUseTheSuppliedSavedOrLiveReaderOnlyAfterExplicitRequest() throws Exception {
        var document = ArtifactInspection.from(model(true), null, "detached preflight model");
        for (String source : List.of("saved state", "live committed state")) {
            var reads = new ArrayList<Read>();
            String output = inspect(document, "s\r" + "\033[C".repeat(8) + "qq", reads, source);
            assertEquals(List.of(new Read("shared/weight", 0, 6)), reads);
            assertTrue(output.contains("Referenced canonical state / Enter requests values"));
            assertTrue(output.contains("shared/weight"));
            assertTrue(output.contains(source));
            assertTrue(output.contains("detached read complete"));
            assertTrue(java.util.regex.Pattern.compile(source.startsWith("live") ? "\\[1, 2\\] +42\\.5" : "\\[1, 2\\] +0\\.0").matcher(output).find());
            if (source.startsWith("live")) assertTrue(java.util.regex.Pattern.compile("Version +17").matcher(output).find());
        }
    }

    @Test void absentMetadataShowsHonestNoticeAndOriginalIrRemainsNavigable() throws Exception {
        Path file = directory.resolve("raw.synmodel");
        Artifacts.save(file, model(false));
        var document = ArtifactInspection.load(file, null);
        assertTrue(document.model().program().structure().isEmpty());
        assertTrue(String.join("\n", document.summary()).contains("NN hierarchy metadata is unavailable"));
        var reads = new ArrayList<Read>();
        String output = inspect(document, "5\r\r" + "\033[C".repeat(8) + "qqq", reads, "saved state");
        assertTrue(output.contains("NN hierarchy metadata was not stored"));
        assertTrue(output.contains("Graph properties"));
        assertTrue(output.contains("inference"));
        assertTrue(output.contains("shared/weight"));
        assertTrue(reads.isEmpty());
    }

    @Test void migratedRunDoesNotInventNnMetadata() throws Exception {
        Path legacy = Path.of(getClass().getResource("/legacy/run-v4.synrun").toURI());
        Path migrated = directory.resolve("migrated.synrun");
        io.github.pho001.synaptik.execution.run.RunCheckpoints.save(migrated,
                io.github.pho001.synaptik.execution.run.RunCheckpoints.load(legacy));
        var document = ArtifactInspection.load(null, migrated);
        assertNotNull(document.run());
        assertTrue(document.model().program().structure().isEmpty());
        assertFalse(document.roots().isEmpty());
        var reads = new ArrayList<Read>();
        String output = inspect(document, "q", reads, "saved checkpoint state");
        assertTrue(output.contains("NN hierarchy metadata was not stored"));
        assertTrue(String.join("\n", document.summary()).contains("NN hierarchy metadata is unavailable"));
        assertTrue(reads.isEmpty());
    }

    private static String inspect(ArtifactInspection document, String script, List<Read> reads, String source) throws Exception {
        var output = new ByteArrayOutputStream();
        try (var input = new PipedInputStream(8192); var keys = new PipedOutputStream(input)) {
            var terminal = new ExternalTerminal("structure-test", "xterm", input, output, StandardCharsets.UTF_8);
            terminal.setSize(Size.of(120, 32));
            try (var console = TuiConsole.acquire(terminal)) {
                var navigation = new TuiNavigation();
                console.setWorkspace(new StudioWorkspace(navigation));
                keys.write(script.getBytes(StandardCharsets.UTF_8));
                keys.flush();
                try (var location = navigation.enter(TuiNavigation.Task.INSPECT, TuiNavigation.Stage.CONTENT)) {
                    new ModelScreen(console, new ModelInspector(document, ViewOptions.defaults()), (name, offset, count) -> {
                        reads.add(new Read(name, offset, count));
                        if (source.startsWith("live")) {
                            var values = new float[count];
                            java.util.Arrays.fill(values, 42.5f);
                            return CompletableFuture.completedFuture(new StateSlice(name,
                                    document.model().state().schema().entry(name).descriptor(), offset,
                                    HostValue.floats(Shape.of(count), values), OptionalLong.of(17)));
                        }
                        return CompletableFuture.completedFuture(StateSlice.from(document.model().state(), name, offset, count));
                    }, source, null, null).show();
                    assertSame(location.location(), navigation.current());
                }
            }
        }
        return output.toString(StandardCharsets.UTF_8);
    }

    private static ModelArtifact model(boolean structured) {
        var schema = new StateSchema(List.of(new StateEntry("shared/weight", StateRole.PARAMETER, F32)));
        var input = new ValueId(0);
        var weight = new ValueId(1);
        var graph = new Graph(List.of(new GraphValue(input, F32), new GraphValue(weight, F32)), List.of(),
                List.of(input, weight), List.of(input));
        var inference = new StatefulGraph(new CapturedGraph(graph, graph.outputs(), List.of()), schema,
                List.of(new StateBinding(1, OptionalInt.empty())), 1);
        var dense = new ModelStructure(new LayerInfo("dense", "Dense", List.of(F32), List.of(F32),
                List.of("shared/weight")), List.of(), Map.of("bias", "false"));
        var structure = new ModelStructure(new LayerInfo("model", "Model", List.of(F32), List.of(F32),
                List.of("shared/weight")), List.of(dense, dense), Map.of());
        var program = new ModelProgram(inference, Optional.empty(), Map.of(), Optional.empty(),
                structured ? Optional.of(structure) : Optional.empty());
        return new ModelArtifact(program, StateSnapshot.of(schema, Map.of("shared/weight", new byte[24])));
    }
}
