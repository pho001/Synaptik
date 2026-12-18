package io.github.pho001.synaptik.extensions.studio;

import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.PipedInputStream;
import java.io.PipedOutputStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Path;
import java.util.List;
import java.util.concurrent.Callable;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.function.BooleanSupplier;
import org.jline.terminal.Size;
import org.jline.terminal.impl.ExternalTerminal;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.Timeout;
import static org.junit.jupiter.api.Assertions.*;

@Timeout(15)
class RunInteractionTest {
    @Test void loadedCheckpointStartsThePreparedRunOnlyOnceAndCannotReplaceAnActiveRun() throws Exception {
        var options = CliOptions.parse("resume", "--run", "loaded.synmodel");
        try (var io = new TerminalIo(options, (form, notice) -> fail("Prepared training must use its existing owner"))) {
            io.run.ready = true; io.run.snapshot = null; io.screen.managed();
            io.send("\rcq");
            assertEquals(0, io.screen.show());
            assertEquals(List.of("start", "confirm"), io.run.commands);
            assertTrue(io.output().contains("Enter Resume from training snapshot"));
            assertTrue(io.output().contains("Stop it before restoring"));
        }
    }

    @Test void completedCheckpointActionUsesTheLoadedSourceFromTheKeyboardAndActionsMenu() throws Exception {
        for (boolean saved : List.of(false, true)) for (boolean menu : List.of(false, true)) {
            var configured = new java.util.ArrayList<TuiForm>();
            var options = CliOptions.parse("resume", "--run", "loaded.synmodel");
            try (var io = new TerminalIo(options, (form, notice) -> configured.add(form))) {
                io.run.done = true; io.screen.managed();
                if (saved) io.run.automaticExports = List.of(new RunExport(1, 'w', Path.of("newer.synmodel"), RunExport.Status.SAVED, "saved"));
                io.send(menu ? "\033OS\033[F\rqq" : "cq");
                assertEquals(0, io.screen.show());
                assertEquals(1, configured.size());
                assertEquals("resume", configured.getFirst().command());
                assertEquals("loaded.synmodel", configured.getFirst().fieldValue("run"));
                assertEquals(List.of("start", "cleanup"), io.run.commands);
            }
        }
    }

    @Test void liveAndFinalTabNavigationDoesNotSendTrainingCommands() throws Exception {
        try (var io = new TerminalIo(false)) {
            io.run.done = true;
            io.send("23451q");
            assertEquals(0, io.screen.show());
            assertEquals(List.of("start", "stop", "cleanup"), io.run.commands);
            assertNotNull(io.screen.report());
            assertEquals(RunWorkspace.Tab.OVERVIEW, io.screen.report().tab());
            assertTrue(io.output().contains("> Training"));
            io.send("rnq");
            var configured = new java.util.ArrayList<Boolean>();
            new RunReportScreen(io.console, io.screen.report(), (report, restore) -> configured.add(restore),
                    report -> fail("Training has no prediction output")).show();
            assertEquals(List.of(true, false), configured);
            assertEquals(List.of("start", "stop", "cleanup"), io.run.commands);
        }
    }

    @Test void preflightTabsAndEscNeverConfirmCompilation() throws Exception {
        try (var io = new TerminalIo(false)) {
            io.run.ready = true; io.run.snapshot = null; io.run.finishOnStop = true;
            io.send("\t235q");
            assertEquals(0, io.screen.show());
            assertFalse(io.run.commands.contains("confirm"));
            assertNotNull(io.screen.report());
            assertTrue(String.join("\n", io.screen.report().content(100)).contains("Detached run summary"));
        }
    }

    @Test void predictionActionsExposeStopAndOutputWithoutTrainingPauseOrCheckpointControls() throws Exception {
        try (var io = new TerminalIo(true)) {
            io.run.snapshot = null; io.run.prediction = new PredictionProgress(0, 2, 0, 2, false);
            io.run.finishOnStop = true;
            io.send("\033OS\rqq");
            assertEquals(0, io.screen.show());
            assertTrue(io.output().contains("PREDICTION ACTIONS"));
            assertFalse(io.output().contains("Pause current run"));
            assertFalse(io.output().contains("Save training snapshot"));
            assertEquals(List.of("start", "stop", "stop", "cleanup"), io.run.commands);
        }
    }

    @Test void savedOutputIsPreviewedOnlyOnExplicitRequestAfterSuccessfulCompletion() throws Exception {
        try (var io = new TerminalIo(true)) {
            io.run.done = true; io.run.snapshot = null;
            io.run.prediction = new PredictionProgress(2, 2, 2, 2, true);
            var report = new RunWorkspace(io.options); report.update(new RunController(io.run, false).view());
            var previews = new AtomicInteger();
            io.send("2341vq");
            new RunReportScreen(io.console, report, (value, restore) -> fail(), value -> previews.incrementAndGet()).show();
            assertEquals(1, previews.get()); assertTrue(io.run.commands.isEmpty());
            io.run.code = 1; report.update(new RunController(io.run, false).view());
            io.send("vq");
            new RunReportScreen(io.console, report, (value, restore) -> fail(), value -> previews.incrementAndGet()).show();
            assertEquals(1, previews.get());
            assertTrue(io.output().contains("No successfully completed output"));
        }
    }

    @Test void pendingExportAndStopAreServicedWhileModelOrFullScreenHelpHasFocus() throws Exception {
        for (String child : List.of("model", "help", "theme")) {
            try (var io = new TerminalIo(false)) {
                io.run.inspection = ModelInspectionFixture.authoredDocument("fixture.synmodel");
                io.run.finishOnStop = true;
                TuiConsole.Actions originalActions = () -> fail("Caller actions are inactive during a run");
                Runnable originalPoll = () -> fail("Caller polling is inactive during a run");
                io.console.setActions(originalActions); io.console.setPoll(originalPoll);
                var result = io.start(io.screen::show);
                io.await("TRAINING / Training run", 0);
                io.send("w"); io.await("Save training snapshot now", 0);
                int mark = io.output().length();
                io.send("checkpoint.synmodel\r" + "s" + (child.equals("help") ? "\033OP" : child.equals("theme") ? "\033[18~" : "t"));
                io.await(child.equals("help") ? "KEYBOARD SHORTCUTS" : child.equals("theme") ? "APPEARANCE / Theme" : "MODEL FILE · fixture.synmodel", mark);
                assertFalse(io.run.commands.contains("stop"), "stop must wait for the pending export");
                io.run.saves.getFirst().result().complete(Path.of("checkpoint.synmodel"));
                io.until(() -> io.run.done);
                assertFalse(result.isDone(), "the nested view remains open until explicitly closed");
                io.send("qq");
                assertEquals(0, result.get(3, TimeUnit.SECONDS));
                assertEquals(List.of("start", "save w", "stop", "stop", "cleanup"), io.run.commands);
                assertEquals(RunExport.Status.SAVED, io.screen.report().view().exports().getFirst().status());
                assertSame(originalActions, io.console.setActions(null));
                assertSame(originalPoll, io.console.setPoll(null));
            }
        }
    }

    @Test void interruptsStillWaitForCleanupAndKeepExit130WhenExportFails() throws Exception {
        try (var io = new TerminalIo(false)) {
            io.run.finishOnStop = true;
            var result = io.start(io.screen::show);
            io.await("TRAINING / Training run", 0);
            io.send("w"); io.await("Save training snapshot now", 0);
            io.send("checkpoint.synmodel\r");
            io.until(() -> !io.run.saves.isEmpty());
            io.run.saves.getFirst().result().completeExceptionally(new IllegalStateException("owner closing"));
            io.send("\003");
            assertEquals(130, result.get(3, TimeUnit.SECONDS));
            assertTrue(io.run.commands.contains("cleanup"));
            assertEquals(130, io.screen.report().view().exitCode());
        }
    }

    private static final class TerminalIo implements AutoCloseable {
        final PipedOutputStream keys = new PipedOutputStream();
        final ByteArrayOutputStream bytes = new ByteArrayOutputStream();
        final TuiNavigation navigation = new TuiNavigation();
        final TuiNavigation.Scope location;
        final TuiConsole console;
        final FakeRunSession run = new FakeRunSession();
        final CliOptions options;
        final TuiRunScreen screen;
        Thread owner;
        TerminalIo(boolean prediction) throws IOException {
            this(prediction ? CliOptions.parse("predict", "--model", "model", "--data", "data", "--output", "output")
                    : CliOptions.parse("train", "--model", "model", "--data", "data", "--epochs", "2"), (form, notice) -> fail());
        }
        TerminalIo(CliOptions options, TuiRunScreen.OpenConfigured configured) throws IOException {
            this.options = options;
            location = navigation.enter(TuiNavigation.Task.fromCommand(options.command()), TuiNavigation.Stage.CONTENT);
            var terminal = new ExternalTerminal("run-interaction-test", "xterm-256color", new PipedInputStream(keys), bytes, StandardCharsets.UTF_8);
            terminal.setSize(Size.of(150, 32)); console = TuiConsole.acquire(terminal);
            console.setWorkspace(new StudioWorkspace(navigation));
            screen = new TuiRunScreen(console, navigation, run, options, configured);
        }
        CompletableFuture<Integer> start(Callable<Integer> work) {
            var result = new CompletableFuture<Integer>();
            owner = Thread.ofPlatform().start(() -> {
                try { result.complete(work.call()); }
                catch (Throwable failure) { result.completeExceptionally(failure); }
            });
            return result;
        }
        void send(String value) throws IOException { keys.write(value.getBytes(StandardCharsets.UTF_8)); keys.flush(); }
        String output() { return bytes.toString(StandardCharsets.UTF_8); }
        void until(BooleanSupplier condition) throws Exception {
            long deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(3);
            while (!condition.getAsBoolean()) {
                if (System.nanoTime() >= deadline) fail("Timed out; output:\n" + output());
                Thread.sleep(5);
            }
        }
        void await(String text, int after) throws Exception { until(() -> output().substring(Math.min(after, output().length())).contains(text)); }
        @Override public void close() throws IOException {
            if (owner != null && owner.isAlive()) {
                send("\003");
                try { owner.join(1000); } catch (InterruptedException interrupted) { Thread.currentThread().interrupt(); throw new IOException(interrupted); }
            }
            console.close(); keys.close(); location.close();
        }
    }
}
