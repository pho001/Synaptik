package io.github.pho001.synaptik.extensions.studio;

import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.execution.run.TrainingBatch;
import io.github.pho001.synaptik.execution.run.data.BatchFiles;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelProgram;
import io.github.pho001.synaptik.artifact.TrainingProgram;
import io.github.pho001.synaptik.graph.capture.CapturedGraph;
import io.github.pho001.synaptik.graph.capture.StateBinding;
import io.github.pho001.synaptik.graph.capture.StatefulGraph;
import io.github.pho001.synaptik.graph.ir.Graph;
import io.github.pho001.synaptik.graph.ir.GraphValue;
import io.github.pho001.synaptik.graph.ir.ValueId;
import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.training.Sgd;
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.PipedInputStream;
import java.io.PipedOutputStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.OptionalInt;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicInteger;
import org.jline.terminal.Size;
import org.jline.terminal.impl.ExternalTerminal;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.Timeout;
import org.junit.jupiter.api.io.TempDir;
import static org.junit.jupiter.api.Assertions.*;

@Timeout(10)
class DataWorkspaceTest {
    @TempDir Path directory;

    @Test void tabSwitchingSearchAndRenderingUseTheDetachedPreviewAfterFilesDisappear() throws Exception {
        var data = data("numbers.batch");
        var inspector = DataInspector.load(options(data), false);
        assertTrue(inspector.preview().schema().stream().anyMatch(line -> line.contains("INT64")));
        assertTrue(inspector.preview().values().contains("[0] = 9007199254740993"));
        assertFalse(inspector.preview().source().stream().anyMatch(line -> line.contains("= 9007199254740993")));
        Files.delete(data);
        for (char tab = '1'; tab <= '4'; tab++) {
            inspector.handle(character(tab), 5);
            inspector.search("input");
            inspector.frame(100, 20, "", true);
            inspector.details();
            inspector.search("");
        }
        assertThrows(IOException.class, () -> DataInspector.load(options(data), false));
        assertThrows(UnsupportedOperationException.class, () -> inspector.preview().schema().clear());
    }

    @Test void textPipelineKeepsRawSamplesSeparateFromTransformedValuesAndSchema() throws Exception {
        Files.writeString(directory.resolve("vocabulary.txt"), "alpha\nbeta\n");
        Files.writeString(directory.resolve("sample.txt"), "alpha unknown beta");
        Files.writeString(directory.resolve("rows.tsv"), "sample.txt\t7\n");
        Path config = Files.writeString(directory.resolve("text.properties"),
                "reader=text\nmanifest=rows.tsv\nbatch.size=1\nbatch.last=REQUIRE_FULL\n"
                        + "target.dtype=INT64\ntarget.shape=\ntext.vocabulary=vocabulary.txt\ntext.length=4\n"
                        + "text.padding=LEFT\ntext.truncate=RIGHT\ntext.mask=true\ntext.lengths=true\n");
        var inspector = DataInspector.load(CliOptions.parse("preview", "--pipeline", config.toString(), "--limit", "2"), false);
        var preview = inspector.preview();
        assertTrue(String.join("\n", preview.schema()).contains("token IDs"));
        assertTrue(String.join("\n", preview.schema()).contains("token mask"));
        assertTrue(String.join("\n", preview.values()).contains("labels/targets"));
        assertFalse(String.join("\n", preview.values()).contains("alpha unknown"));
        assertTrue(String.join("\n", preview.pipeline()).contains("raw text: \"alpha unknown beta\""));
        assertTrue(String.join("\n", preview.pipeline()).contains("not current-batch membership"));
    }

    @Test void failedOrCancelledReplacementKeepsTheLastPreviewAndRefreshRetainsItsTab() throws Exception {
        var first = DataInspector.load(options(data("first.batch")), false);
        var second = DataInspector.load(options(data("second.batch")), false);
        var refreshes = new AtomicInteger();
        try (var io = new TerminalIo()) {
            io.send("2\033OQ\033[15~\033[15~q");
            var result = new DataScreen(io.console, first, current -> null, current -> {
                assertSame(first, current);
                if (refreshes.incrementAndGet() == 1) throw new IOException("source no longer available");
                return second;
            }).show();
            assertSame(second, result);
            assertEquals(DataInspector.Tab.SCHEMA, result.tab());
            assertEquals(2, refreshes.get());
            assertTrue(io.output().contains("source no longer available"));
        }
    }

    @Test void liveContextActionsStayInstalledAndInterruptRestoresSelectionDetails() throws Exception {
        var first = DataInspector.load(options(data("first.batch")), false);
        try (var io = new TerminalIo()) {
            var calls = new AtomicInteger();
            TuiConsole.Actions owner = calls::incrementAndGet;
            io.console.setActions(owner);
            var details = new StudioWorkspace.Details(() -> new StudioWorkspace.DetailContent("parent", "Parent", List.of("parent")));
            io.workspace.setDetails(details);
            io.send("\033OS\003");
            assertThrows(TuiScreens.Interrupted.class, () -> new DataScreen(io.console, first, null, null).show());
            assertEquals(1, calls.get());
            assertSame(owner, io.console.setActions(null));
            assertSame(details, io.workspace.setDetails(null));
        }
    }

    @Test void allTabsFitSmallAndLargeTerminalsWithUnicodeAndLongMetadata() throws Exception {
        var inspector = DataInspector.load(options(data("界a\u0301.batch")), false);
        for (char tab = '1'; tab <= '4'; tab++) {
            inspector.handle(character(tab), 2);
            inspector.handle(new TuiConsole.Key(TuiConsole.Kind.END, 0), 2);
            for (int columns : new int[]{0, 1, 2, 10, 40, 80, 160}) for (int rows : new int[]{0, 1, 2, 3, 4, 8, 24}) {
                var frame = inspector.frame(columns, rows, "Error:\033[2J", true);
                assertEquals(rows, frame.lines().size());
                for (var line : frame.lines()) {
                    assertTrue(line.columnLength() <= Math.max(0, columns - 1));
                    assertFalse(line.toString().contains("\033"));
                }
            }
        }
    }

    @Test void configurationPreviewUsesTheExistingOptionsAndReturnsWithoutStartingAnything() throws Exception {
        var editor = new ConfigurationEditor(new TuiForm("train", CliOptions.parse("train", "--model", "model", "--data", "data", "--epochs", "2")));
        var previewed = new CompletableFuture<CliOptions>();
        try (var io = new TerminalIo()) {
            TuiConsole.Actions original = () -> fail("Actions must be disabled in configuration");
            io.console.setActions(original);
            var result = new CompletableFuture<CliOptions>();
            var thread = Thread.ofPlatform().start(() -> {
                try { result.complete(new ConfigurationScreen(io.console, editor, previewed::complete).show("Ready")); }
                catch (Throwable failure) { result.completeExceptionally(failure); }
            });
            try {
                io.await("SYNAPTIK / train", 0);
                io.send("\033OR");
                assertEquals("preview", previewed.get(3, TimeUnit.SECONDS).command());
                assertEquals(Path.of("data"), previewed.get().data());
                io.send("\033");
                assertNull(result.get(3, TimeUnit.SECONDS));
                assertSame(original, io.console.setActions(null));
                assertEquals("2", editor.form().fieldValue("epochs"));
            } finally { if (thread.isAlive()) { io.send("\003"); thread.join(1000); } }
        }
    }

    @Test void setupCheckFailureLeavesTheConfigurationOpenAndKeepsEdits() throws Exception {
        var missing = directory.resolve("missing-model");
        var editor = new ConfigurationEditor(new TuiForm("train", CliOptions.parse("train", "--model", missing.toString(), "--data", "data", "--epochs", "3")));
        try (var io = new TerminalIo()) {
            var result = new CompletableFuture<CliOptions>();
            var thread = Thread.ofPlatform().start(() -> {
                try { result.complete(new ConfigurationScreen(io.console, editor, options -> fail()).show("Ready")); }
                catch (Throwable failure) { result.completeExceptionally(failure); }
            });
            try {
                io.await("SYNAPTIK / train", 0);
                io.send("\033[15~");
                io.await("Error:", 0);
                assertFalse(result.isDone());
                assertEquals("3", editor.form().fieldValue("epochs"));
                io.send("\033");
                assertNull(result.get(3, TimeUnit.SECONDS));
            } finally { if (thread.isAlive()) { io.send("\003"); thread.join(1000); } }
        }
    }

    @Test void setupCheckShowsTheFrozenOptimizerAndReturnsWithoutNativeExecution() throws Exception {
        Path model = directory.resolve("training.synmodel"), batches = directory.resolve("train.batch");
        Artifacts.save(model, trainingModel());
        BatchFiles.save(batches, List.of(new TrainingBatch(List.of(HostValue.doubles(Shape.scalar(), 2)), 1)));
        var editor = new ConfigurationEditor(new TuiForm("train", CliOptions.parse("train", "--model", model.toString(), "--data", batches.toString(), "--epochs", "2")));
        try (var io = new TerminalIo()) {
            var result = new CompletableFuture<CliOptions>();
            var thread = Thread.ofPlatform().start(() -> {
                try { result.complete(new ConfigurationScreen(io.console, editor, options -> fail()).show("Ready")); }
                catch (Throwable failure) { result.completeExceptionally(failure); }
            });
            try {
                io.await("SYNAPTIK / train", 0); io.send("\033[15~");
                io.await("SETUP CHECK / no native runtime opened", 0);
                io.await("Optimizer (frozen)", 0);
                int mark = io.output().length(); io.send("q");
                io.await("Cold setup check passed", mark);
                assertFalse(result.isDone());
                io.send("\033"); assertNull(result.get(3, TimeUnit.SECONDS));
                assertEquals("", editor.error());
            } finally { if (thread.isAlive()) { io.send("\003"); thread.join(1000); } }
        }
    }

    private static ModelArtifact trainingModel() {
        var descriptor = new TensorDescriptor(DataType.FLOAT64, Shape.scalar());
        var schema = new StateSchema(List.of(new StateEntry("weight", StateRole.PARAMETER, descriptor)));
        var weight = new ValueId(0); var loss = new ValueId(1);
        var graph = new Graph(List.of(new GraphValue(weight, descriptor), new GraphValue(loss, descriptor)),
                List.of(), List.of(weight, loss), List.of(loss));
        var captured = new StatefulGraph(new CapturedGraph(graph, List.of(loss), List.of()), schema,
                List.of(new StateBinding(0, OptionalInt.empty())), 1);
        var training = new TrainingProgram(captured, schema, new Sgd(.01), List.of("weight"), Optional.empty());
        return new ModelArtifact(new ModelProgram(captured, Optional.of(training), Map.of()),
                StateSnapshot.of(schema, Map.of("weight", new byte[8])));
    }

    private Path data(String name) throws IOException {
        Path path = directory.resolve(name);
        BatchFiles.save(path, List.of(new TrainingBatch(List.of(HostValue.longs(Shape.of(2), 9007199254740993L, 17)), 2)));
        return path;
    }
    private static CliOptions options(Path path) { return CliOptions.parse("preview", "--data", path.toString(), "--limit", "1"); }
    private static TuiConsole.Key character(char value) { return new TuiConsole.Key(TuiConsole.Kind.CHARACTER, value); }

    private static final class TerminalIo implements AutoCloseable {
        final PipedOutputStream keys = new PipedOutputStream();
        final ByteArrayOutputStream bytes = new ByteArrayOutputStream();
        final TuiConsole console;
        final StudioWorkspace workspace;
        TerminalIo() throws IOException {
            var terminal = new ExternalTerminal("data-workspace-test", "xterm-256color", new PipedInputStream(keys), bytes, StandardCharsets.UTF_8);
            terminal.setSize(Size.of(150, 32));
            console = TuiConsole.acquire(terminal);
            workspace = new StudioWorkspace(new TuiNavigation());
            console.setWorkspace(workspace);
        }
        void send(String value) throws IOException { keys.write(value.getBytes(StandardCharsets.UTF_8)); keys.flush(); }
        String output() { return bytes.toString(StandardCharsets.UTF_8); }
        void await(String text, int after) throws Exception {
            long deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(3);
            while (!output().substring(Math.min(after, output().length())).contains(text)) {
                if (System.nanoTime() >= deadline) fail("Missing terminal output: " + text + "\n" + output());
                Thread.sleep(5);
            }
        }
        @Override public void close() throws IOException { console.close(); keys.close(); }
    }
}
