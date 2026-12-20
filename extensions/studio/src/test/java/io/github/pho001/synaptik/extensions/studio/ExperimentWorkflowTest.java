package io.github.pho001.synaptik.extensions.studio;

import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.execution.run.RunFiles;
import io.github.pho001.synaptik.execution.run.data.TrainingBatch;
import io.github.pho001.synaptik.execution.run.data.BatchFiles;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.io.*;
import java.lang.foreign.ValueLayout;
import java.nio.charset.StandardCharsets;
import java.nio.file.*;
import java.util.List;
import java.util.concurrent.*;
import org.jline.terminal.Size;
import org.jline.terminal.impl.ExternalTerminal;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.Timeout;
import org.junit.jupiter.api.io.TempDir;
import static org.junit.jupiter.api.Assertions.*;

/** Exercises project creation, actual training, explicit result adoption, fine-tuning and moved-project Resume. */
@Timeout(180)
class ExperimentWorkflowTest {
    @TempDir Path directory;
    private static final String DOWN = "\033[B";

    @Test void completeExperimentFlowKeepsItsBaselineDataVersionsAndAcceptedSnapshotCoherent() throws Exception {
        Path model = directory.resolve("untrained.synmodel"); Artifacts.save(model, ExperimentFixture.model());
        Path train = ExperimentFixture.batches(directory.resolve("train"), 3), fineData = ExperimentFixture.batches(directory.resolve("fine"), 8);
        Path incompatible = directory.resolve("incompatible.synbatches");
        BatchFiles.save(incompatible, List.of(new TrainingBatch(List.of(
                HostValue.floats(Shape.of(1, 1), 1), HostValue.floats(Shape.of(1, 1), 0)), 1)));
        byte[] originalTrain = Files.readAllBytes(train), originalFine = Files.readAllBytes(fineData);
        Path root = directory.resolve("my-model"); var project = new Experiment(root);
        Path first;
        try (var io = new Session(CliOptions.parse("inspect", "--model", model.toString()))) {
            io.await("Selected N0", 0);
            io.action("Create experiment directory", "New experiment directory / model name");
            io.send("\025" + root + "\r", "CREATE EXPERIMENT / new files");
            io.send("\r", "Experiment created:");
            assertEquals(project.baseline(), project.active());
            io.send("\r", "DATA / Shared");
            io.send(DOWN + incompatible, incompatible.getFileName().toString());
            io.go("Training plan", "New training plan");
            io.send("\0252\r\r", "TRAINING: Input 1 descriptor");
            assertFalse(Files.exists(root.resolve("data/v001")), "the signature must be checked before attaching a data version");
            assertTrue(io.started.isEmpty(), "a cold data mismatch must keep the editable plan");
            io.send("\033", "New training plan");
            io.go("Data", "DATA / Shared");
            io.send("\025" + train, train.toString());
            io.go("Training plan", "New training plan");
            io.send("\r", "PREPARE EXPERIMENT DATA / new files");
            io.send("\r", "PREFLIGHT READY");
            assertEquals(1, io.started.size()); assertNull(io.started.getFirst().worker.snapshot());
            assertEquals(root.resolve("data/v001/training.synbatches"), io.started.getFirst().options.data());
            io.send("\r", "TRAINING FINISHED / choose active snapshot");
            assertEquals(project.baseline(), project.active(), "finishing does not silently replace the active model");
            io.send("\033", "Training result retained.");
            io.go("Overview", "epochs | awaiting acceptance");
            io.awaitPattern("Completed epochs +2 / 2", 0);
            io.send("\r", "TRAINING FINISHED / choose active snapshot");
            Path outside = directory.resolve("exported.synmodel");
            io.send(DOWN + "\r", "Export result copy");
            io.send("\025" + outside + "\r", "Exported training snapshot copy:");
            assertEquals(2, SnapshotFiles.epochs(RunFiles.load(outside)));
            assertThrows(IOException.class, () -> new Experiment(root).use(outside));
            assertEquals(project.baseline(), project.active());
            io.send("\r", "TRAINING FINISHED / choose active snapshot");
            io.send("\r", "Active training snapshot updated:");
            first = project.active(); assertTrue(first.getFileName().toString().endsWith("_training-snapshot_epoch-0002.synmodel"));
            byte[] firstBytes = Files.readAllBytes(first);
            io.go("Training plan", "Continue from training snapshot");
            io.send("\0259\r", "> [ Review & resume... ]");
            io.action("Fine-tune with new data", "FINE-TUNING / optimizer state");
            io.send("\r", "Unsaved training plan");
            io.send("\r", "Continue from training snapshot");
            io.awaitPattern("Target epochs +9", 0);
            io.action("Fine-tune with new data", "FINE-TUNING / optimizer state");
            io.send("\r", "Unsaved training plan");
            io.send(DOWN + "\r", "DATA / Shared");
            assertFalse(Files.exists(root.resolve("snapshots/fine-tuning-001")));
            assertEquals(first, project.active());
            io.send(DOWN + fineData, fineData.toString());
            io.go("Training plan", "Fine-tuning with new data");
            io.send("\0251\r\r", "FINE-TUNING / review new files");
            io.send("\r", "PREFLIGHT READY");
            assertEquals(2, io.started.size()); assertEquals("train", io.started.getLast().options.command());
            assertNull(io.started.getLast().options.run()); assertEquals(1, io.started.getLast().options.epochs());
            assertEquals(root.resolve("data/v002/training.synbatches"), io.started.getLast().options.data());
            assertEquals(first, project.active());
            io.send("\r", "TRAINING FINISHED / choose active snapshot");
            io.send("\r", "Active training snapshot updated:");
            Path fine = project.active(); assertNotEquals(first, fine);
            assertTrue(fine.startsWith(root.resolve("snapshots/fine-tuning-001")));
            var checkpoint = RunFiles.load(fine);
            assertEquals(1, SnapshotFiles.epochs(checkpoint));
            assertEquals("data/v002", checkpoint.configuration().get("experiment.dataset"));
            assertEquals(root.relativize(first).toString(), checkpoint.configuration().get("experiment.parent"));
            assertEquals(2, checkpoint.metrics().learningRate().orElseThrow().updates(), "optimizer counters start fresh for fine-tuning");
            assertArrayEquals(firstBytes, Files.readAllBytes(first));
            io.go("Model", "Selected N0");
            io.action("Open experiment snapshot", "EXPERIMENT SNAPSHOTS");
            io.send("/" + first.getFileName() + "\r\r", "Open for this session");
            io.send("\r", "Selected N0");
            io.await(first.getFileName().toString(), 0);
            assertEquals(fine, project.active());
            io.action("Open experiment snapshot", "EXPERIMENT SNAPSHOTS");
            io.send("/" + fine.getFileName() + "\r\r", "Selected N0");
            io.go("Overview", "fine-tuning-001");
            io.send("q\033[C\r"); assertEquals(0, io.done.get(10, TimeUnit.SECONDS));
        }
        assertArrayEquals(originalTrain, Files.readAllBytes(train)); assertArrayEquals(originalFine, Files.readAllBytes(fineData));
        Files.delete(train); Files.delete(fineData); Files.delete(model);
        Path moved = directory.resolve("moved-model"); Files.move(root, moved); project = new Experiment(moved);
        Path accepted = project.active(); var saved = TrainingConfiguration.load(accepted);
        Path inputs = directory.resolve("inputs"), predictions = directory.resolve("predictions");
        BatchFiles.save(inputs, List.of(new TrainingBatch(List.of(HostValue.doubles(Shape.of(1, 1), 3)), 1)));
        var predict = finish(CliOptions.parse("predict", "--model", accepted.toString(), "--data", inputs.toString(), "--output", predictions.toString()));
        assertEquals(0, predict.exitCode());
        try (var values = BatchFiles.open(predictions)) {
            double weight = saved.model().state().data("weight").get(ValueLayout.JAVA_DOUBLE_UNALIGNED, 0);
            assertEquals(weight * 3, values.peek().inputs().getFirst().toDoubleArray()[0], 1e-12);
        }
        var resumed = finish(CliOptions.parse("resume", "--run", accepted.toString(), "--epochs", "2"));
        assertEquals(0, resumed.exitCode()); assertEquals(4, resumed.snapshot().progress().completedBatches());
        assertEquals(4, resumed.snapshot().metrics().learningRate().orElseThrow().updates());
        assertFalse(Files.exists(moved.resolve("data/v003")));
        assertEquals(accepted, project.active(), "a background/headless save does not change the accepted active snapshot");
    }
    private static Workflow finish(CliOptions options) throws Exception {
        var worker = new Workflow(options); worker.start();
        try {
            long deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(15);
            while (!worker.done()) { if (System.nanoTime() > deadline) fail("Worker did not finish: " + worker.status()); Thread.sleep(5); }
            assertEquals(0, worker.exitCode(), worker.status()); return worker;
        } finally { worker.stop(); worker.awaitCleanup(); }
    }
    private record Started(CliOptions options, Workflow worker) {}
    private static final class Session implements AutoCloseable {
        final PipedOutputStream keys = new PipedOutputStream(); final ByteArrayOutputStream bytes = new ByteArrayOutputStream();
        final List<Started> started = new CopyOnWriteArrayList<>(); final CompletableFuture<Integer> done = new CompletableFuture<>(); final Thread owner;
        Session(CliOptions options) throws IOException {
            var terminal = new ExternalTerminal("experiment-workflow", "xterm-256color", new PipedInputStream(keys), bytes, StandardCharsets.UTF_8); terminal.setSize(Size.of(180, 42));
            owner = Thread.ofPlatform().start(() -> {
                try (var console = TuiConsole.acquire(terminal)) {
                    int code = new TuiApplication(console, (next, confirm) -> { var worker = new Workflow(next, confirm); started.add(new Started(next, worker)); return worker; }).run(options);
                    done.complete(code);
                } catch (Throwable failure) { done.completeExceptionally(failure); }
            });
        }
        String output() { return bytes.toString(StandardCharsets.UTF_8); }
        void send(String value) throws IOException { keys.write(value.getBytes(StandardCharsets.UTF_8)); keys.flush(); }
        void send(String value, String expected) throws Exception { int mark = output().length(); send(value); await(expected, mark); }
        void action(String label, String expected) throws Exception { send("\033OS/" + label + "\r\r", expected); }
        void go(String label, String expected) throws Exception { action("Go to " + label, expected); }
        void awaitPattern(String expression, int after) throws Exception { awaitMatch(expression, after, true); }
        void await(String expected, int after) throws Exception { awaitMatch(expected, after, false); }
        void awaitMatch(String expected, int after, boolean pattern) throws Exception {
            long deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(expected.contains("TRAINING FINISHED") ? 60 : 10);
            for (;;) {
                String current = output().substring(Math.min(after, output().length()));
                if (pattern ? java.util.regex.Pattern.compile(expected).matcher(current).find() : current.contains(expected)) return;
                if (done.isDone()) { done.get(); fail("Studio closed before " + expected); }
                if (System.nanoTime() > deadline) fail("Missing " + expected + "\n" + current.substring(Math.max(0, current.length() - 12000)));
                Thread.sleep(5);
            }
        }
        @Override public void close() throws Exception {
            if (owner.isAlive()) { if (!done.isDone()) send("\003"); owner.join(15000); }
            for (var entry : started) { entry.worker.stop(); entry.worker.awaitCleanup(); }
            keys.close(); assertFalse(owner.isAlive());
        }
    }
}
