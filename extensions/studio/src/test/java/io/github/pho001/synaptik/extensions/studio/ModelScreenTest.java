package io.github.pho001.synaptik.extensions.studio;

import io.github.pho001.synaptik.artifact.ModelPreparation;
import io.github.pho001.synaptik.execution.StateSlice;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.PipedInputStream;
import java.io.PipedOutputStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicInteger;
import org.jline.terminal.Size;
import org.jline.terminal.impl.ExternalTerminal;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.Timeout;
import static io.github.pho001.synaptik.extensions.studio.ModelInspectionFixture.*;
import static org.junit.jupiter.api.Assertions.*;

/** Real key loops over detached graphs; browsing never creates a numerical owner. */
@Timeout(10)
class ModelScreenTest {
    private static final String F2 = "\033OQ";
    private record Read(String name, long offset, int count) {}

    @Test void foldingTabsAndBlockDetailsDoNotReadState() throws Exception {
        try (var io = new TerminalIo()) {
            var model = inspector("first.model");
            var reads = new ArrayList<Read>();
            io.send("\033[B\rqq");
            assertSame(model, io.screen(model, reads, null, null).show());
            assertTrue(io.output().contains("Node properties"));
            assertEquals("dense", model.tree().selectedStructure().layer().name());
            io.send("2351q");
            io.screen(model, reads, null, null).show();
            assertEquals("dense", model.tree().selectedStructure().layer().name());
            assertTrue(reads.isEmpty());
        }
    }

    @Test void explicitValuesUseTheBoundedReaderForSavedAndLiveModels() throws Exception {
        for (String source : List.of("saved state", "live committed state")) {
            try (var io = new TerminalIo()) {
                var model = inspector("first.model");
                var reads = new ArrayList<Read>();
                io.send("3\rqq");
                new ModelScreen(io.console, model, (name, offset, count) -> {
                    reads.add(new Read(name, offset, count));
                    return CompletableFuture.completedFuture(StateSlice.from(model.document().model().state(), name, offset, count));
                }, source, null, null).show();
                assertEquals(List.of(new Read(WEIGHT, 0, 6)), reads);
                assertTrue(io.output().contains(source));
                assertTrue(io.output().contains("detached read complete"));
            }
        }
    }

    @Test void explicitCliStateRequestRunsOnlyOnceWhenReturningToTheSameModel() throws Exception {
        try (var io = new TerminalIo()) {
            var options = CliOptions.parse("inspect", "--model", "model", "--state", WEIGHT, "--offset", "2", "--limit", "2");
            var model = new ModelInspector(document("first.model"), options);
            var reads = new ArrayList<Read>();
            io.send("qq");
            io.screen(model, reads, null, null).show();
            assertEquals(List.of(new Read(WEIGHT, 2, 2)), reads);
            io.send("q");
            io.screen(model, reads, null, null).show();
            assertEquals(1, reads.size());
        }
    }

    @Test void openingFailureAndCancellationKeepTheCurrentModelAndSuccessReplacesIt() throws Exception {
        try (var io = new TerminalIo()) {
            var first = inspector("first.model");
            var second = inspector("second.model");
            var attempts = new AtomicInteger();
            io.send(F2 + F2 + F2 + "q");
            var result = io.screen(first, new ArrayList<>(), current -> {
                assertSame(first, current);
                return switch (attempts.incrementAndGet()) {
                    case 1 -> throw new IOException("damaged artifact");
                    case 2 -> null;
                    default -> second;
                };
            }, null).show();
            assertSame(second, result);
            assertEquals(3, attempts.get());
            assertTrue(io.output().contains("damaged artifact"));
            assertTrue(io.output().contains("second.model"));
        }
    }

    @Test void inputEditorAvailabilityFollowsTheDocumentOpenedFromAnotherTab() throws Exception {
        var model = Model.builder().input(DataType.FLOAT32, 1, 2).linear(2).build();
        var authored = ArtifactInspection.publishedModel(Path.of("authored.synmodel"),
                ModelPreparation.inference(model, model.initialState()), "version").document();
        for (boolean openAuthored : List.of(true, false)) {
            try (var io = new TerminalIo()) {
                var nativeInspector = new ModelInspector(authored, ViewOptions.defaults());
                var legacyInspector = inspector("legacy");
                var first = openAuthored ? legacyInspector : nativeInspector;
                var next = openAuthored ? nativeInspector : legacyInspector;
                first.tab(ModelInspector.Tab.SUMMARY);
                next.tab(ModelInspector.Tab.DIAGRAM);
                var screen = io.screen(first, new ArrayList<>(), current -> next, null);
                var result = new CompletableFuture<ModelInspector>();
                var owner = Thread.ofPlatform().start(() -> {
                    try {
                        result.complete(screen.show(port -> fail("No input action was requested"), null));
                    } catch (Throwable failure) { result.completeExceptionally(failure); }
                });
                try {
                    io.send(F2);
                    long deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(7);
                    String action = openAuthored ? "[Enter] details" : "[Enter] input actions";
                    for (;;) {
                        String frame = io.output();
                        if (frame.contains("Selected N0") && frame.contains(action)) break;
                        if (result.isDone() || System.nanoTime() >= deadline) fail("Missing " + action + "\n" + frame);
                        Thread.sleep(5);
                    }
                } finally {
                    io.send("q");
                    owner.join(2_000);
                }
                assertSame(next, result.get(1, TimeUnit.SECONDS));
            }
        }
    }

    @Test void contextReplacementWaitsForChildViewsAndRestoresTheCallersHandlers() throws Exception {
        try (var io = new TerminalIo()) {
            var first = inspector("first.model");
            var second = inspector("second.model");
            var reads = new ArrayList<Read>();
            TuiConsole.Actions original = () -> fail("Old handler must remain inactive inside Model");
            io.console.setActions(original);
            var details = new StudioWorkspace.Details(() -> new StudioWorkspace.DetailContent("parent", "Parent", List.of("parent")));
            io.workspace.setDetails(details);
            // Open values, request a replacement through F4, refresh old values, then leave the child and Model.
            io.send("3\r\033OSvqq");
            assertSame(second, io.screen(first, reads, null, current -> {
                assertSame(first, current);
                return second;
            }).show());
            assertEquals(List.of(new Read(WEIGHT, 0, 6), new Read(WEIGHT, 0, 6)), reads);
            assertSame(original, io.console.setActions(null));
            assertSame(details, io.workspace.setDetails(null));
        }
    }

    @Test void interruptionRestoresHandlersAndPropagatesToTheOwner() throws Exception {
        try (var io = new TerminalIo()) {
            TuiConsole.Actions original = () -> {};
            io.console.setActions(original);
            io.send("\003");
            assertThrows(TuiScreens.Interrupted.class,
                    () -> io.screen(inspector("first"), new ArrayList<>(), null, current -> null).show());
            assertSame(original, io.console.setActions(null));
        }
    }

    private static ModelInspector inspector(String name) { return new ModelInspector(document(name), ViewOptions.defaults()); }
    private static final class TerminalIo implements AutoCloseable {
        final PipedOutputStream keys = new PipedOutputStream();
        final ByteArrayOutputStream bytes = new ByteArrayOutputStream();
        final TuiConsole console;
        final StudioWorkspace workspace;
        TerminalIo() throws IOException {
            var terminal = new ExternalTerminal("model-test", "xterm-256color", new PipedInputStream(keys), bytes, StandardCharsets.UTF_8);
            terminal.setSize(Size.of(150, 32));
            console = TuiConsole.acquire(terminal);
            workspace = new StudioWorkspace(new TuiNavigation());
            console.setWorkspace(workspace);
        }
        ModelScreen screen(ModelInspector model, List<Read> reads, ModelScreen.Open opener, ModelScreen.Open actions) {
            return new ModelScreen(console, model, (name, offset, count) -> {
                reads.add(new Read(name, offset, count));
                return CompletableFuture.completedFuture(StateSlice.from(model.document().model().state(), name, offset, count));
            }, "stored state", opener, actions);
        }
        void send(String value) throws IOException { keys.write(value.getBytes(StandardCharsets.UTF_8)); keys.flush(); }
        String output() { return bytes.toString(StandardCharsets.UTF_8); }
        @Override public void close() throws IOException { console.close(); keys.close(); }
    }
}
