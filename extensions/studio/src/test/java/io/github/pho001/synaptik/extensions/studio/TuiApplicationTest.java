package io.github.pho001.synaptik.extensions.studio;

import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.execution.run.TrainingBatch;
import io.github.pho001.synaptik.execution.run.RunPhase;
import io.github.pho001.synaptik.execution.run.RunSnapshot;
import io.github.pho001.synaptik.execution.run.data.BatchFiles;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelProgram;
import io.github.pho001.synaptik.artifact.StructuredGraph;
import io.github.pho001.synaptik.artifact.StructuredOps;
import io.github.pho001.synaptik.artifact.ValueType;
import io.github.pho001.synaptik.extensions.onnx.Onnx;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.PipedInputStream;
import java.io.PipedOutputStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.TimeUnit;
import org.jline.terminal.Size;
import org.jline.terminal.impl.ExternalTerminal;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.Timeout;
import org.junit.jupiter.api.io.TempDir;
import static org.junit.jupiter.api.Assertions.*;

/** Drives the unified Studio shell, shared drafts and application-owned run lifetime. */
@Timeout(15)
class TuiApplicationTest {
    private static final String DOWN = "\033[B", F6 = "\033[17~", BACK_F6 = "\033[17;2~";
    @TempDir Path directory;

    @Test void onnxImportIsVisibleOnAShortTerminalWithoutScrolling() throws Exception {
        try (var io = new Session(Size.of(80, 14), null, null)) {
            io.await("EXPERIMENT / Overview", 0);
            io.await("Import ONNX...", 0);
            int after = io.output().length();
            io.send("\033OS");
            io.await("STUDIO ACTIONS", after);
            io.await("Import ONNX...", after);
        }
    }

    @Test void theFirstStartupActionCanImportExternalOnnxWeights() throws Exception {
        var source = directory.resolve("external.ONNX");
        var original = ModelInspectionFixture.weightedModel(6);
        Onnx.write(source, original, Onnx.WeightStorage.EXTERNAL);
        try (var io = new Session(Size.of(80, 12), null, null)) {
            io.await("Open…", 0);
            io.send("\r", "ONNX .onnx");
            io.send(DOWN + "\r", "Directory or exact file path");
            io.send("\025" + directory + "\r", "external.ONNX");
            io.send("/external.ONNX\r\r", "Save imported ONNX as a new .synmodel");
            io.send("\r", "[model] external.synmodel");
            var imported = StudioArtifact.loadModel(directory.resolve("external.synmodel"));
            assertTrue(imported.program().training().isEmpty());
            assertSameWeights(original, imported);
            assertTrue(io.started.isEmpty());
        }
    }

    @Test void studioImportsAndExportsOnnxWithOriginalPortNames() throws Exception {
        var original = ModelInspectionFixture.capturedModel();
        var named = new ModelArtifact(original.program().withPortNames(List.of("features"), List.of("prediction")),
                original.state());
        var source = directory.resolve("source.ONNX");
        Onnx.write(source, named);
        Files.createDirectory(directory.resolve("a-folder"));
        Files.createFile(directory.resolve("b-notes.txt"));
        Files.createFile(directory.resolve("c-weights.synmodel"));
        byte[] before = Files.readAllBytes(source);
        try (var io = new Session(null, null)) {
            io.await("EXPERIMENT / Overview", 0);
            io.send("\033OS/Import ONNX\r\r", "Import ONNX file");
            io.send(directory.resolve("missing.onnx") + "\r", "Choose a regular ONNX file");
            int after = io.output().length();
            io.send("\033OQ", "source.ONNX");
            String picker = io.output().substring(after);
            assertTrue(picker.contains("OPEN ONNX MODEL /"));
            assertTrue(picker.contains("[dir] a-folder"));
            assertFalse(picker.contains("b-notes.txt"));
            assertFalse(picker.contains("c-weights.synmodel"));
            io.send("/source.ONNX\r\r", source.toRealPath().toString());
            io.send("\r", "Save imported ONNX as a new .synmodel");
            io.send("\r", "Selected N0");
            var imported = StudioArtifact.loadModel(directory.resolve("source.synmodel"));
            assertEquals(named.program().portNames(), imported.program().portNames());
            io.send("2", "features");

            io.go("Overview", "EXPERIMENT / Overview");
            io.send("\r", "PREDICT / Input and output");
            io.go("Overview", "EXPERIMENT / Overview");
            io.send("\033OS/Save or export active file\r\r", "SAVE / choose file type");
            io.send("/Export ONNX\r\r\r", "Export ONNX to .onnx");
            io.send("\r", "Saved ONNX export");
            var exported = Onnx.read(directory.resolve("source-export.onnx"));
            assertEquals(named.program().portNames(), exported.program().portNames());

            Path existing = directory.resolve("existing.onnx");
            byte[] previousExport = {1, 2, 3};
            Files.write(existing, previousExport);
            io.go("Model", "features");
            io.send("\033OS/Save or export active file\r\r", "SAVE / choose file type");
            io.send("/Export ONNX\r\r\r", "Export ONNX to .onnx");
            io.send("\025" + existing + "\r", "Replace existing file");
            io.send("\r", "Export ONNX to .onnx");
            assertArrayEquals(previousExport, Files.readAllBytes(existing));
            io.send("\r", "Replace existing file");
            io.send(DOWN + "\r", "Saved ONNX export");
            assertEquals(named.program().portNames(), Onnx.read(existing).program().portNames());
            assertArrayEquals(before, Files.readAllBytes(source));
            try (var files = Files.list(directory)) {
                assertFalse(files.anyMatch(path -> path.toString().endsWith(".bin")), "Small AUTO exports must stand alone");
            }
            assertTrue(io.started.isEmpty());
            io.send("\033\004");
            assertEquals(0, io.done.get(3, TimeUnit.SECONDS));
        }
    }

    @Test void studioRequiresInferenceProjectionEvenWhenTheSynaptikDomainIsAllowed() throws Exception {
        Path model = directory.resolve("trained.synmodel");
        Path destination = directory.resolve("trained-export.onnx");
        Artifacts.save(model, ExperimentFixture.model());
        try (var io = new Session(Size.of(320, 36), CliOptions.parse("inspect", "--model", model.toString()), null)) {
            io.await(model.getFileName().toString(), 0);
            for (String profile : List.of("\r", DOWN + "\r")) {
                chooseOnnxProfile(io, profile);
                io.send("\r", "cannot preserve frozen optimizer training and evaluation");
                assertFalse(Files.exists(destination));
                io.send("\033");
            }
            chooseOnnxProfile(io, DOWN + DOWN + "\r");
            io.send("\r", "Omitted: frozen optimizer training, evaluation");
            var exported = Onnx.read(destination);
            assertTrue(exported.program().training().isEmpty());
            assertTrue(exported.program().evaluation().isEmpty());
            io.send("\033OS/Save or export active file\r\r", "SAVE / choose file type");
            io.send("/Inference export\r\r", "Export inference export to .synmodel");
            io.send("\r", "Omitted: frozen optimizer training, evaluation");
            var projected = Artifacts.load(directory.resolve("trained-inference.synmodel"));
            assertTrue(projected.program().training().isEmpty());
            assertTrue(projected.program().evaluation().isEmpty());
            var original = Artifacts.load(model);
            assertEquals(original.program().portNames(), projected.program().portNames());
            assertTrue(original.program().evaluation().isPresent());
            assertTrue(io.started.isEmpty());
        }
    }

    @Test void studioRequiresTheSynaptikDomainEvenWhenInferenceOnlyIsSelected() throws Exception {
        var scalar = new ValueType.Tensor(new TensorDescriptor(DataType.FLOAT32, Shape.scalar()));
        var map = new ValueType.Associative(ValueType.KeyType.INT64, scalar);
        var maps = new StructuredGraph.Port("maps", new ValueType.Sequence(map));
        var position = new StructuredGraph.Port("position",
                new ValueType.Tensor(new TensorDescriptor(DataType.INT64, Shape.scalar())));
        var select = StructuredOps.sequenceAt("selected", maps, position);
        var schema = new StateSchema(List.of());
        var block = new StructuredGraph.Block(List.of(maps, position), List.of(select), select.outputs());
        var original = new ModelArtifact(ModelProgram.structured(new StructuredGraph(block, schema)), StateSnapshot.of(schema, Map.of()));
        Path model = directory.resolve("maps.synmodel");
        Path destination = directory.resolve("maps-export.onnx");
        Artifacts.save(model, original);
        try (var io = new Session(CliOptions.parse("inspect", "--model", model.toString()), null)) {
            io.await(model.getFileName().toString(), 0);
            for (String profile : List.of("\r", DOWN + DOWN + "\r")) {
                chooseOnnxProfile(io, profile);
                io.send("\r", "requires explicit permission to export the Synaptik domain");
                assertFalse(Files.exists(destination));
                io.send("\033");
            }
            chooseOnnxProfile(io, DOWN + "\r");
            io.send("\r", "Saved ONNX export");
            assertEquals(original.program().portNames(), Onnx.read(destination).program().portNames());
            assertTrue(io.started.isEmpty());
        }
    }

    private static void chooseOnnxProfile(Session io, String keys) throws Exception {
        io.send("\033OS/Save or export active file\r\r", "SAVE / choose file type");
        io.send("/Export ONNX\r\r", "ONNX EXPORT / Choose domain and scope");
        io.send(keys, "Export ONNX to .onnx");
    }

    @Test void studioImportsOnnxAndShowsStructuredPortTypesWithoutCompiling() throws Exception {
        var tensor = new ValueType.Tensor(new TensorDescriptor(DataType.FLOAT32, Shape.of(1)));
        var type = new ValueType.OptionalValue(new ValueType.Sequence(tensor));
        var input = new StructuredGraph.Port("sample", type);
        var output = new StructuredGraph.Port("result", type);
        var strings = new ValueType.SparseSpecial(new ValueType.Text(Shape.of(2, 3)));
        var sparse = new StructuredGraph.Port("strings", strings);
        var schema = new StateSchema(List.of());
        var copy = new StructuredGraph.Builtin(StructuredGraph.Kind.IDENTITY, List.of("sample"), List.of(output), 0, false);
        var graph = new StructuredGraph(new StructuredGraph.Block(List.of(input, sparse), List.of(copy), List.of(output, sparse)), schema);
        var model = new ModelArtifact(ModelProgram.structured(graph), StateSnapshot.of(schema, Map.of()));
        var source = directory.resolve("structured.onnx");
        Onnx.write(source, model);
        try (var io = new Session(null, null)) {
            io.await("EXPERIMENT / Overview", 0);
            io.send("\033OS/Import ONNX\r\r", "Import ONNX file");
            io.send(source + "\r", "Save imported ONNX as a new .synmodel");
            io.send("\r", "Optional<Sequence<");
            io.await("Sparse<STRING", 0);
            var restored = StudioArtifact.loadModel(directory.resolve("structured.synmodel"));
            var inputs = restored.program().structuredInference().orElseThrow().root().inputs();
            assertEquals(type, inputs.getFirst().type());
            assertEquals(strings, inputs.get(1).type());
            assertTrue(io.started.isEmpty());
        }
    }

    @Test void missingOnnxSidecarReportsItsPathAndLetsTheUserEditTheSource() throws Exception {
        var model = ModelInspectionFixture.weightedModel(6);
        Path incomplete = directory.resolve("incomplete.onnx"), complete = directory.resolve("complete.onnx");
        Onnx.write(incomplete, model, Onnx.WeightStorage.EXTERNAL);
        Path missing = onlySidecar(directory);
        Files.delete(missing);
        Onnx.write(complete, model);
        try (var io = new Session(Size.of(240, 36), null, null)) {
            io.await("EXPERIMENT / Overview", 0);
            io.send("\033OS/Import ONNX\r\r", "Import ONNX file");
            io.send(incomplete + "\r", missing.getFileName().toString());
            assertFalse(Files.exists(directory.resolve("incomplete.synmodel")));
            io.send("\025" + complete + "\r", "Save imported ONNX as a new .synmodel");
            io.send("\r", "[model] complete.synmodel");
            assertSameWeights(model, StudioArtifact.loadModel(directory.resolve("complete.synmodel")));
            assertTrue(io.started.isEmpty());
        }
    }

    @Test void studioExportsLargeOnnxToASiblingSidecar() throws Exception {
        int elements = 4 * 1024 * 1024 + 1; // More than 16 MiB of FLOAT32 weights.
        var original = ModelInspectionFixture.weightedModel(elements);
        Path model = directory.resolve("large.synmodel");
        Artifacts.save(model, original);
        Path destination = directory.resolve("exports/large.onnx");
        try (var io = new Session(CliOptions.parse("inspect", "--model", model.toString()), null)) {
            io.await("Selected N0", 0);
            io.send("\033OS/Save or export active file\r\r", "SAVE / choose file type");
            io.send("/Export ONNX\r\r\r", "Export ONNX to .onnx");
            io.send("\025" + destination + "\r", "Saved ONNX export");
            assertTrue(Files.isRegularFile(destination));
            assertTrue(Files.size(destination) < 16 * 1024 * 1024);
            assertEquals((long) elements * Float.BYTES, Files.size(onlySidecar(destination.getParent())));
            assertSameWeights(original, Onnx.read(destination));
            var collision = assertThrows(IOException.class,
                    () -> SnapshotFiles.saveNewOnnx(destination, original, Onnx.ExportOptions.DEFAULT));
            assertEquals("ONNX export already exists: " + destination, collision.getMessage());
            try (var files = Files.list(destination.getParent())) {
                assertEquals(2, files.count(), "Only the published graph and sidecar should remain");
            }
            assertTrue(io.started.isEmpty());
        }
    }

    private static Path onlySidecar(Path directory) throws IOException {
        try (var files = Files.list(directory)) {
            var sidecars = files.filter(path -> path.toString().endsWith(".bin")).toList();
            assertEquals(1, sidecars.size());
            return sidecars.getFirst();
        }
    }

    private static void assertSameWeights(ModelArtifact original, ModelArtifact actual) {
        assertEquals(1, actual.state().schema().entries().size());
        var state = actual.state().schema().entries().getFirst();
        assertEquals(original.state().schema().entries().getFirst().descriptor(), state.descriptor());
        assertEquals(-1L, original.state().data(ModelInspectionFixture.WEIGHT).mismatch(actual.state().data(state.name())));
    }

    @Test void cancellingAFailedOnnxImportReturnsToTheSameModelTab() throws Exception {
        var file = directory.resolve("current.synmodel");
        var original = ModelInspectionFixture.capturedModel();
        Artifacts.save(file, new ModelArtifact(original.program().withPortNames(List.of("original_features"), List.of("result")),
                original.state()));
        try (var io = new Session(CliOptions.parse("inspect", "--model", file.toString()), null)) {
            io.await("Selected N0", 0);
            io.send("2", "original_features");
            io.send("\033OS/Import ONNX\r\r", "Import ONNX file");
            io.send(directory.resolve("bad.onnx") + "\r", "Choose a regular ONNX file");
            io.send("\033", "original_features");
            assertFalse(Files.exists(directory.resolve("bad.synmodel")));
        }
    }

    @Test void switchingModelsRequiresAnExplicitDecisionAboutTheTrainingDraft() throws Exception {
        var original = directory.resolve("current.synmodel");
        var replacement = directory.resolve("replacement.synmodel");
        Artifacts.save(original, ExperimentFixture.model());
        Artifacts.save(replacement, ModelInspectionFixture.capturedModel());
        try (var io = new Session(CliOptions.parse("inspect", "--model", original.toString()), null)) {
            io.await("Selected N0", 0);
            io.go("Training plan", "New training plan");
            int after = io.output().length();
            io.send("\0259\r");
            io.awaitPattern("Target epochs +9", after);
            io.send("\033OS/Open model file\r\r", "OPEN MODEL FILE");
            io.send("/replacement.synmodel\r\r", "Unsaved workspace settings");
            after = io.output().length();
            io.send("\r");
            io.awaitPattern("Target epochs +9", after);
            io.send("\033OS/Open model file\r\r", "OPEN MODEL FILE");
            io.send("/replacement.synmodel\r\r", "Unsaved workspace settings");
            io.send(DOWN + "\r", "[model] replacement.synmodel");
            io.go("Overview", "Inference model opened. Open Predict to run it.");
            assertTrue(io.started.isEmpty());
        }
    }

    @Test @Timeout(45) void rebenchmarkFromDeviceSavesAProfileWithoutStartingTrainingOrChangingTheModel() throws Exception {
        Path model = directory.resolve("model.synmodel"), data = ExperimentFixture.batches(directory.resolve("train.synbatches"), 3);
        io.github.pho001.synaptik.artifact.Artifacts.save(model, ExperimentFixture.model());
        byte[] beforeModel = Files.readAllBytes(model), beforeData = Files.readAllBytes(data);
        try (var io = new Session(CliOptions.parse("inspect", "--model", model.toString()), null)) {
            io.await("Selected N0", 0);
            io.go("Data", "DATA / Shared");
            io.send(DOWN + data);
            io.go("Training plan", "New training plan");
            io.send("\t\t\t ", "Device type"); // Auto -> CPU; Compiler remains Auto.
            int after = io.output().length(); io.send("\033[A".repeat(3) + "\r");
            io.await("Optimization complete. Profile selected for this plan", after, 30);
            assertTrue(io.started.isEmpty());
            assertArrayEquals(beforeModel, Files.readAllBytes(model)); assertArrayEquals(beforeData, Files.readAllBytes(data));
            try (var files = Files.list(directory.resolve(".synaptik/optimization-profiles"))) { assertEquals(1, files.count()); }
            io.send(DOWN + "\r", "DEVICE / Selected profile");
            io.await("Candidate comparison", 0); io.await("Measured batch time", 0);
            io.send("\033\033\004"); assertEquals(0, io.done.get(3, TimeUnit.SECONDS));
        }
    }

    @Test void checkpointCompilerRequiresExplicitUnlockWithoutStartingAWorkerAndPredictInheritsSavedSettings() throws Exception {
        Path file = ExperimentFixture.checkpoint(directory);
        var saved = io.github.pho001.synaptik.execution.run.RunFiles.load(file);
        var configuration = new java.util.TreeMap<>(saved.configuration());
        configuration.put("runtime.provider", "iree");
        io.github.pho001.synaptik.execution.run.RunFiles.save(file, saved.withConfiguration(configuration));
        byte[] before = Files.readAllBytes(file);
        try (var io = new Session(CliOptions.parse("inspect", "--run", file.toString()), null)) {
            io.await("Selected N0", 0);
            io.go("Overview", "IREE / CPU / device 0");
            io.go("Training plan", "Continue from training snapshot");
            io.send("\t\t\t" + DOWN.repeat(3), "Available compilers");
            int after = io.output().length();
            io.send(" ");
            io.send("\033[A".repeat(7) + "\r", "Execution settings unlocked");
            io.send(DOWN.repeat(3) + " ");
            io.awaitPattern("Compiler +XLA", after);
            io.go("Overview", "XLA / CPU / device 0");
            io.go("Predict", "PREDICT / Input");
            io.send("\t\t" + DOWN.repeat(3), "Available compilers");
            io.awaitPattern("Compiler +IREE", after);
            assertTrue(io.started.isEmpty(), "browsing and changing compilers is cold");
            assertArrayEquals(before, Files.readAllBytes(file));
            io.send("\033\004"); assertEquals(0, io.done.get(3, TimeUnit.SECONDS));
        }
    }

    @Test void quittingRequiresConfirmationAndTheDialogConsumesWorkspaceShortcuts() throws Exception {
        try (var io = new Session(null, null)) {
            io.await("EXPERIMENT / Overview", 0);
            io.send("q", "Quit application?");
            io.send("1\r", "EXPERIMENT / Overview");
            assertFalse(io.done.isDone());
            io.send("q\033[C\r");
            assertEquals(0, io.done.get(3, TimeUnit.SECONDS));
        }
    }
    @Test void endOfInputAndInterruptCleanUpTheActiveOwner() throws Exception {
        for (boolean interrupt : List.of(false, true)) {
            var run = new FakeRunSession(); run.finishOnStop = true;
            try (var io = new Session(CliOptions.parse("train", "--model", "model", "--data", "data", "--epochs", "1"), run)) {
                io.await("TRAINING / Training run", 0);
                if (interrupt) io.send("\003"); else io.send("\004");
                if (interrupt) {
                    var failure = assertThrows(java.util.concurrent.ExecutionException.class, () -> io.done.get(3, TimeUnit.SECONDS));
                    assertInstanceOf(TuiScreens.Interrupted.class, failure.getCause());
                } else assertEquals(0, io.done.get(3, TimeUnit.SECONDS));
                assertTrue(run.commands.contains("stop")); assertTrue(run.commands.contains("cleanup"));
            }
        }
    }
    @Test void sourceAndEpochDraftsAreSharedAcrossSectionsAndEnterInAFieldNeverStartsARun() throws Exception {
        try (var io = new Session(null, null)) {
            io.go("Data", "DATA / Shared");
            io.send(DOWN + "draft.synbatch\r", "draft.synbatch");
            io.go("Training plan", "New training plan");
            io.send("\0259\r", "9");
            assertFalse(io.done.isDone());
            io.go("Overview", "Data sources");
            io.awaitPattern("Training +draft\\.synbatch", 0);
            io.awaitPattern("Target epochs +9", 0);
            io.go("Data", "draft.synbatch");
            io.go("Training plan", "New training plan");
            io.awaitPattern("Target epochs +9", 0);
            io.send("\033q\033[C\r", "Unsaved workspace settings");
            io.send(DOWN + "\r"); assertEquals(0, io.done.get(3, TimeUnit.SECONDS));
        }
    }

    @Test void trainingPlanSavesTheConfiguredDraftAndOpensPreflightDirectly() throws Exception {
        var run = new FakeRunSession();
        run.ready = true;
        run.finishOnStop = true;
        var destination = directory.resolve("trained-definition.synmodel");
        var data = ExperimentFixture.batches(directory.resolve("training.synbatches"), 3);
        try (var io = new Session(null, run)) {
            io.await("EXPERIMENT / Overview", 0);
            io.send("\033OS/New Model\r\r", "MODEL BUILDER / input data type");
            io.send("\r", "Input shape");
            io.send("\r", "Preflight passed");
            io.send("a", "Add a layer");
            io.send("\r", "Preflight passed");
            io.send("t", "Choose a loss for the new training program");
            io.send("\r", "Initialize a new optimizer");
            io.send("\r", "Learning rate");
            io.send("\r", "New AdamW program ready");
            io.go("Data", "DATA / Shared");
            io.send(DOWN + data, "training.synbatches");
            io.go("Training plan", "Save model & review training...");
            io.send("\0259\r\r", "Save new version as .synmodel");
            assertFalse(Files.exists(destination));
            io.send("\025" + destination + "\r", "PREFLIGHT READY");
            assertEquals(List.of("start"), run.commands);
            assertEquals(1, io.started.size());
            assertEquals(destination, io.started.getFirst().model());
            assertEquals(data, io.started.getFirst().data());
            assertEquals(9, io.started.getFirst().epochs());
            var saved = StudioArtifact.loadModel(destination);
            assertTrue(saved.program().source().isPresent());
            assertTrue(saved.program().training().isPresent());
        }
    }
    @Test void sidebarIsReachableInsideAFormAndShiftF6CyclesInReverse() throws Exception {
        try (var io = new Session(null, null)) {
            io.go("Data", "DATA / Shared");
            // Content -> navigation, preserving local Tab for the Data editor.
            io.send(BACK_F6 + DOWN + "\r", "New training plan");
            io.send("\t", "Outputs");
            io.send(F6 + F6 + DOWN + "\r", "PREDICT / Input");
            io.send("\033\004"); assertEquals(0, io.done.get(3, TimeUnit.SECONDS));
        }
    }
    @Test void leftArrowNavigatesFromOverviewAndFormsAndRightReturnsWithoutOpeningTheHighlightedSection() throws Exception {
        try (var io = new Session(null, null)) {
            io.await("EXPERIMENT / Overview", 0);
            io.send("\033[D", "|  Navigation  |");
            io.send(DOWN.repeat(2) + "\033[C", "|  Content  |");
            io.send("\033[D" + DOWN.repeat(2) + "\r", "DATA / Shared");
            io.await("Batch file", 0);
            io.send("\033[D" + DOWN + "\r", "New training plan");
            io.send("\033[D\033[D", "|  Navigation  |");
            io.send(DOWN + "\r", "PREDICT / Input");
            assertTrue(io.started.isEmpty());
            io.send("\033\004"); assertEquals(0, io.done.get(3, TimeUnit.SECONDS));
        }
    }
    @Test void arrowNavigationLeavesAPreparedRunAliveAndReturningDoesNotStartOrRestartIt() throws Exception {
        var run = new FakeRunSession(); run.ready = true; run.snapshot = null; run.finishOnStop = true;
        try (var io = new Session(trainingOptions(), run)) {
            io.await("PREFLIGHT READY", 0);
            io.send("\033[D\033[A\r", "DATA / Shared");
            io.send("\033[D" + DOWN + "\r", "PREFLIGHT READY");
            assertEquals(List.of("start"), run.commands);
            assertEquals(1, io.started.size());
        }
    }
    @Test void navigationAndEscapeDoNotStopOrRestartAnExecutionAndCommandsWorkAfterReturning() throws Exception {
        var run = new FakeRunSession(); run.ready = true; run.finishOnStop = true;
        try (var io = new Session(CliOptions.parse("train", "--model", "model", "--data", "data", "--epochs", "1"), run)) {
            io.await("PREFLIGHT READY", 0);
            io.send("\r", "Start confirmed");
            io.go("Data", "DATA / Shared");
            assertEquals(List.of("start", "confirm"), run.commands);
            io.go("Training progress", "TRAINING / Training run");
            io.send("pr", "Continue requested");
            io.send("\033", "EXPERIMENT / Overview");
            assertEquals(List.of("start", "confirm", "pause", "resume"), run.commands);
            io.go("Training progress", "TRAINING / Training run");
            io.send("s", "resources closed");
            io.send("\033\004"); assertEquals(0, io.done.get(3, TimeUnit.SECONDS));
            assertEquals(1, run.commands.stream().filter("start"::equals).count());
            assertEquals("cleanup", run.commands.getLast());
        }
    }
    @Test void readyOverviewOpensPreflightAndOnlyTheReviewedStartConfirmsTheRun() throws Exception {
        var run = new FakeRunSession(); run.ready = true; run.snapshot = null; run.finishOnStop = true;
        try (var io = new Session(trainingOptions(), run)) {
            io.await("PREFLIGHT READY", 0);
            io.send("\033", "> [ Review preflight ]");
            io.await("Training has not started", 0);
            assertFalse(io.output().contains("Enter confirms compilation and start"));
            assertFalse(io.output().contains("Enter opens the final report"));
            assertEquals(List.of("start"), run.commands);
            io.send("\r", "TRAINING / Training run");
            assertEquals(List.of("start"), run.commands);
            io.send("\r", "Start confirmed");
            assertEquals(List.of("start", "confirm"), run.commands);
        }
    }
    @Test void runningPausedAndCompletedOverviewActionsAlwaysOpenProgressWithoutCreatingAnotherRun() throws Exception {
        for (var phase : List.of(RunPhase.RUNNING, RunPhase.PAUSED)) {
            var run = new FakeRunSession(); run.finishOnStop = true;
            var previous = run.snapshot;
            run.snapshot = new RunSnapshot(phase, previous.options(), previous.epoch(), previous.position(),
                    previous.batchesPerEpoch(), previous.examplesPerEpoch(), previous.progress(), previous.failure(), previous.metrics());
            run.done = phase == RunPhase.COMPLETED;
            try (var io = new Session(trainingOptions(), run)) {
                io.await("TRAINING / Training run", 0);
                io.send("\033", "> [ View training progress ]");
                io.send("\r", "TRAINING / Training run");
                assertEquals(List.of("start"), run.commands);
            }
        }
    }
    @Test void selectingTrainingWhileItsPlanIsOpenReturnsToThePreparedRunWithoutStartingIt() throws Exception {
        var run = new FakeRunSession(); run.ready = true; run.snapshot = null; run.finishOnStop = true;
        try (var io = new Session(trainingOptions(), run)) {
            io.await("PREFLIGHT READY", 0);
            io.go("Training plan", "New training plan");
            io.send(BACK_F6 + "\r", "TRAINING / Training run");
            assertEquals(List.of("start"), run.commands);
            io.go("Training plan", "New training plan");
            io.go("Training progress", "TRAINING / Training run");
            assertEquals(List.of("start"), run.commands);
            io.go("Overview", "> [ Review preflight ]");
        }
    }
    private static CliOptions trainingOptions() { return CliOptions.parse("train", "--model", "model", "--data", "data", "--epochs", "1"); }
    @Test void deferredAndFailedResultSavesKeepTheActiveArtifactAndDiscardDoesNotDeleteFiles() throws Exception {
        Path loaded = ExperimentFixture.checkpoint(directory); byte[] original = Files.readAllBytes(loaded);
        var run = new FakeRunSession(); run.ready = true; run.snapshot = null; run.finishOnStop = true;
        run.inspection = ArtifactInspection.load(null, loaded);
        try (var io = new Session(CliOptions.parse("resume", "--run", loaded.toString()), run)) {
            io.await("PREFLIGHT READY", 0); io.send("\r", "Start confirmed");
            var fake = new FakeRunSession().snapshot;
            run.snapshot = new RunSnapshot(RunPhase.COMPLETED, fake.options(), fake.epoch(), fake.position(), fake.batchesPerEpoch(), fake.examplesPerEpoch(), fake.progress(), fake.failure(), fake.metrics());
            run.completedCheckpoint = run.inspection.run(); run.done = true;
            io.await("TRAINING FINISHED / choose active snapshot", 0);
            io.send("\033", "Training result retained.");
            io.go("Overview", "epochs | awaiting acceptance");
            assertNotNull(run.completedCheckpoint); assertArrayEquals(original, Files.readAllBytes(loaded));
            io.send("\r", "TRAINING FINISHED / choose active snapshot");
            io.send("\r", "Save and use training snapshot / creates a new file");
            io.send("\025" + loaded + "\r", "Artifact changed on disk;");
            assertNotNull(run.completedCheckpoint); assertArrayEquals(original, Files.readAllBytes(loaded));
            io.send("\033", "EXPERIMENT / Overview");
            io.send("q", "Quit application?");
            io.send("\033[C\r", "TRAINING FINISHED / choose active snapshot");
            io.send("\033", "EXPERIMENT / Overview");
            assertFalse(io.done.isDone(), "ordinary quit cannot silently discard an unsaved result");
            io.send("\r", "TRAINING FINISHED / choose active snapshot");
            io.send(DOWN.repeat(4) + "\r", "Discard the unapplied result?");
            io.send(DOWN + "\r", "Unapplied result discarded.");
            assertNull(run.completedCheckpoint); assertArrayEquals(original, Files.readAllBytes(loaded));
            assertEquals(1, io.started.size());
            io.send("\033\004"); assertEquals(0, io.done.get(3, TimeUnit.SECONDS));
        }
    }
    @Test void loadedCheckpointResumesFromOverviewThroughEditedEpochsAndExplicitPreflightConfirmation() throws Exception {
        Path loaded = configuredCheckpoint();
        byte[] before = Files.readAllBytes(loaded);
        long target = io.github.pho001.synaptik.execution.run.RunFiles.load(loaded).options().epochs() + 3;
        var run = new FakeRunSession(); run.ready = true; run.snapshot = null; run.finishOnStop = true;
        try (var io = new Session(CliOptions.parse("inspect", "--run", loaded.toString()), run)) {
            io.await("Selected N0", 0);
            io.go("Overview", "> [ Open resume plan ]");
            io.send("\r", "Continue from training snapshot");
            io.send("\0250\r", "> [ Review & resume... ]");
            assertTrue(io.started.isEmpty(), "committing the field only selects the action");
            io.send("\r", "Error:");
            assertTrue(io.started.isEmpty(), "an invalid epoch target cannot submit a run");
            io.send("\025" + target + "\r", "> [ Review & resume... ]");
            assertTrue(io.started.isEmpty());
            io.send("\r", "PREFLIGHT READY");
            assertEquals(1, io.started.size());
            var options = io.started.getFirst();
            assertEquals("resume", options.command()); assertEquals(loaded, options.run());
            assertEquals(target, options.epochs());
            assertEquals(directory.resolve("training.synbatches"), options.data());
            assertEquals(directory.resolve("validation.synbatches"), options.validationData());
            assertNotEquals(loaded, options.checkpoint());
            assertEquals(List.of("start"), run.commands, "preflight must await confirmation");
            io.send("\r", "Start confirmed");
            assertEquals(List.of("start", "confirm"), run.commands);
            assertArrayEquals(before, Files.readAllBytes(loaded));
        }
    }
    @Test void resumePlanDescribesTheSavedProgramInsteadOfAnUnrelatedNewDraft() throws Exception {
        Path checkpoint = configuredCheckpoint();
        try (var io = new Session(CliOptions.parse("inspect", "--run", checkpoint.toString()), new FakeRunSession())) {
            io.await("Selected N0", 0);
            io.send("\033OS/New Model\r\r", "MODEL BUILDER / input data type");
            io.send("\r", "Input shape");
            io.send("\r", "Preflight passed");
            io.send("a", "Add a layer");
            io.send("\r", "Preflight passed");
            int mark = io.output().length();
            io.go("Training plan", "Continue from training snapshot");
            io.await("Captured program · AdamW", mark);
            io.await("Saved weights, optimizer and data position from the selected snapshot", mark);
            String resume = io.output().substring(mark);
            assertFalse(resume.contains("Configure training program..."));
            assertFalse(resume.contains("Edit training program..."));
            assertTrue(io.started.isEmpty());
        }
    }

    @Test void submittingAnEditedPreflightReplacesOnlyTheUnstartedOwnerAndKeepsAStartedOwnerAlive() throws Exception {
        Path loaded = configuredCheckpoint();
        var prepared = new FakeRunSession(); prepared.ready = true; prepared.snapshot = null; prepared.finishOnStop = true;
        prepared.inspection = ArtifactInspection.load(null, loaded);
        var replacement = new FakeRunSession(); replacement.ready = true; replacement.snapshot = null; replacement.finishOnStop = true;
        long target = prepared.inspection.run().options().epochs() + 3;
        try (var io = new Session(CliOptions.parse("resume", "--run", loaded.toString()), prepared, replacement)) {
            io.await("PREFLIGHT READY", 0);
            io.send("e", "Continue from training snapshot");
            io.send("\025" + target + "\r", "> [ Review & resume... ]");
            assertEquals(List.of("start", "stop", "cleanup"), prepared.commands);
            io.go("Overview", "Review the updated plan");
            assertEquals(1, io.started.size(), "navigation must not launch stale inputs");
            io.go("Training plan", "Continue from training snapshot");
            io.send("\r", "PREFLIGHT READY");
            assertEquals(List.of("start", "stop", "cleanup"), prepared.commands);
            assertEquals(2, io.started.size()); assertEquals(target, io.started.getLast().epochs());
            assertEquals(loaded, io.started.getLast().run());
            assertEquals(List.of("start"), replacement.commands);
            io.send("\r", "Start confirmed");
            io.send("e", "Continue from training snapshot");
            io.send("\r", "Training is active");
            assertEquals(2, io.started.size());
            assertEquals(List.of("start", "confirm"), replacement.commands);
        }
    }
    private Path configuredCheckpoint() throws Exception {
        Path model = directory.resolve("model.synmodel");
        Artifacts.save(model, ExperimentFixture.model());
        var train = ExperimentFixture.batches(directory.resolve("training.synbatches"), 1);
        var validation = ExperimentFixture.batches(directory.resolve("validation.synbatches"), 3);
        Path loaded = directory.resolve("loaded.synmodel");
        var options = CliOptions.parse("train", "--model", model.toString(), "--data", train.toString(),
                "--validation-data", validation.toString(), "--epochs", "2");
        try (var prepared = RunPreparation.open(options)) {
            var progress = new io.github.pho001.synaptik.execution.run.RunProgress(0, 0, 0, java.util.OptionalDouble.empty(), 0, 0);
            var start = new io.github.pho001.synaptik.execution.run.RunCheckpoint(
                    prepared.model(), prepared.runOptions(), prepared.source().snapshot(), progress).metrics();
            var metrics = new io.github.pho001.synaptik.execution.run.RunMetrics(start.stage(), start.training(),
                    java.util.Optional.of(new io.github.pho001.synaptik.execution.run.ValidationProgress(0, 2, 2, 0, 0,
                            io.github.pho001.synaptik.execution.run.MetricProgress.empty(java.util.List.of("loss")))),
                    start.lastEpoch(), start.monitor(), start.learningRate(), start.plateau(), start.accumulation(), start.lossHistory());
            io.github.pho001.synaptik.execution.run.RunFiles.save(loaded, new io.github.pho001.synaptik.execution.run.RunCheckpoint(
                    prepared.model(), prepared.runOptions(), prepared.source().snapshot(), progress, metrics,
                    java.util.Optional.of(prepared.validation().snapshot()), prepared.configuration()));
        }
        return loaded;
    }
    @Test void explicitLoadedCheckpointIsNotReplacedByTheLatestRunExportWhenOpeningItsPlan() throws Exception {
        Path loaded = directory.resolve("loaded.synmodel"), newer = directory.resolve("newer.synmodel");
        Files.copy(ExperimentFixture.checkpoint(directory), loaded);
        Files.copy(loaded, newer);
        byte[] before = Files.readAllBytes(loaded);
        var run = new FakeRunSession(); run.done = true;
        run.automaticExports = List.of(new RunExport(1, 'w', newer, RunExport.Status.SAVED, "saved"));
        try (var io = new Session(CliOptions.parse("resume", "--run", loaded.toString()), run)) {
            io.await("c Resume training snapshot", 0);
            io.send("c", "Resume from training snapshot. Review target epochs");
            io.await("Artifact: loaded.synmodel", 0);
            assertFalse(io.output().contains("Artifact: newer.synmodel"));
            assertEquals(1, run.commands.stream().filter("start"::equals).count());
            assertFalse(run.commands.contains("resume")); assertFalse(run.commands.contains("confirm"));
            assertArrayEquals(before, Files.readAllBytes(loaded));
            io.send("\033\004"); assertEquals(0, io.done.get(3, TimeUnit.SECONDS));
        }
    }
    @Test void previewsAreIndependentAndReopeningTheSamePreviewRetainsItsValues() throws Exception {
        Path file = directory.resolve("data.synbatch");
        BatchFiles.save(file, List.of(new TrainingBatch(List.of(HostValue.longs(Shape.of(1), 9007199254740993L)), 1)));
        try (var io = new Session(CliOptions.parse("preview", "--data", file.toString()), null)) {
            io.await("DATA / Shared", 0);
            io.send("\033[A".repeat(5) + "\r", "DATA PREVIEW / data.synbatch");
            io.send("3", "9007199254740993");
            io.send("q", "DATA / Shared");
            Files.delete(file);
            io.send("\r", "9007199254740993");
            io.send("q\033\004"); assertEquals(0, io.done.get(3, TimeUnit.SECONDS));
        }
    }
    @Test void modelOpensDirectlyInADiagramAndTabReturnsToStructureWithoutReopeningTheArtifact() throws Exception {
        Path file = directory.resolve("model.synmodel");
        var graph = io.github.pho001.synaptik.nn.model.Model.builder().input(ModelInspectionFixture.F32)
                .named("project").linear(3, false).build();
        Artifacts.save(file, io.github.pho001.synaptik.artifact.ModelPreparation.inference(graph, graph.initialState()));
        try (var io = new Session(CliOptions.parse("inspect", "--model", file.toString()), null)) {
            io.await("Selected N0", 0);
            Files.delete(file);
            io.send("\t", "MODEL FILE · model.synmodel");
            io.go("Data", "DATA / Shared");
            io.go("Model", "MODEL FILE · model.synmodel");
            io.send("\033\004"); assertEquals(0, io.done.get(3, TimeUnit.SECONDS));
        }
    }
    @Test void creatingPhysicalSetsReportsNewFilesAndUpdatesBothSharedSourcePaths() throws Exception {
        Path file = directory.resolve("source.synbatch");
        var batches = java.util.stream.IntStream.range(0, 5).mapToObj(i -> new TrainingBatch(List.of(
                HostValue.longs(Shape.of(2,1), i*2,i*2+1), HostValue.longs(Shape.of(2), i*2,i*2+1)), 2)).toList();
        BatchFiles.save(file, batches); byte[] original = Files.readAllBytes(file);
        try (var io = new Session(CliOptions.parse("preview", "--data", file.toString()), null)) {
            io.await("DATA / Shared", 0);
            io.send("\033[A".repeat(3) + "\r", "Create physical training and validation sets");
            io.send(DOWN.repeat(5) + "\r", "REVIEW NEW DATA FILES");
            io.send("q", "Create these new data files?");
            io.send("\r", "Data files created");
            Path training = directory.resolve("split-80-20/train/data.synbatch");
            Path validation = directory.resolve("split-80-20/validation/data.synbatch");
            assertTrue(Files.isRegularFile(training)); assertTrue(Files.isRegularFile(validation));
            assertArrayEquals(original, Files.readAllBytes(file));
            io.await("Created 2 new files", 0);
            io.go("Training plan", "Validation source");
            io.send("\033\004"); assertEquals(0, io.done.get(3, TimeUnit.SECONDS));
        }
    }
    @Test void ordinaryQuitWaitsForAnAlreadyRequestedExportBeforeStoppingTheOwner() throws Exception {
        var run = new FakeRunSession(); run.finishOnStop = true;
        try (var io = new Session(CliOptions.parse("train", "--model", "model", "--data", "data", "--epochs", "1"), run)) {
            io.await("TRAINING / Training run", 0);
            io.send("w", "Save training snapshot now");
            io.send("checkpoint.synmodel\r", "Requested training snapshot");
            io.send("\033q\033[C\r", "Waiting for pending exports");
            assertFalse(io.done.isDone()); assertFalse(run.commands.contains("stop"));
            run.saves.getFirst().result().complete(Path.of("checkpoint.synmodel"));
            assertEquals(0, io.done.get(3, TimeUnit.SECONDS));
            assertEquals("cleanup", run.commands.getLast());
        }
    }
    @Test void failedOwnerStartStillJoinsCleanup() throws Exception {
        var run = new FakeRunSession(); run.startFailure = new IllegalStateException("cannot start worker");
        try (var io = new Session(CliOptions.parse("train", "--model", "model", "--data", "data", "--epochs", "1"), run)) {
            var failure = assertThrows(java.util.concurrent.ExecutionException.class, () -> io.done.get(3, TimeUnit.SECONDS));
            assertSame(run.startFailure, failure.getCause());
            assertEquals(List.of("start", "stop", "cleanup"), run.commands);
        }
    }
    private static final class Session implements AutoCloseable {
        final PipedOutputStream keys = new PipedOutputStream();
        final ByteArrayOutputStream bytes = new ByteArrayOutputStream();
        final CompletableFuture<Integer> done = new CompletableFuture<>();
        final List<CliOptions> started = new java.util.concurrent.CopyOnWriteArrayList<>();
        final Thread owner;
        Session(CliOptions initial, FakeRunSession run, FakeRunSession... nextRuns) throws IOException {
            this(Size.of(180, 36), initial, run, nextRuns);
        }
        Session(Size size, CliOptions initial, FakeRunSession run, FakeRunSession... nextRuns) throws IOException {
            var terminal = new ExternalTerminal("unified-studio-test", "xterm-256color", new PipedInputStream(keys), bytes, StandardCharsets.UTF_8);
            terminal.setSize(size);
            owner = Thread.ofPlatform().start(() -> {
                try (var console = TuiConsole.acquire(terminal)) {
                    done.complete(new TuiApplication(console, (options, confirm) -> {
                        if (run == null) throw new AssertionError("Editing or inspection must not create an owner");
                        int index = started.size(); started.add(options);
                        return index == 0 ? run : nextRuns[index - 1];
                    }).run(initial));
                } catch (Throwable failure) { done.completeExceptionally(failure); }
            });
        }
        String output() { return bytes.toString(StandardCharsets.UTF_8); }
        void send(String value) throws IOException { keys.write(value.getBytes(StandardCharsets.UTF_8)); keys.flush(); }
        void send(String value, String expected) throws Exception { int after = output().length(); send(value); await(expected, after); }
        void go(String label, String expected) throws Exception { send("\033OS/Go to " + label + "\r\r", expected); }
        void awaitPattern(String pattern, int after) throws Exception {
            long deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(4);
            while (!java.util.regex.Pattern.compile(pattern).matcher(output().substring(Math.min(after, output().length()))).find()) {
                if (done.isDone()) { done.get(); fail("UI closed before " + pattern); }
                if (System.nanoTime() >= deadline) fail("Missing property: " + pattern);
                Thread.sleep(5);
            }
        }
        void await(String expected, int after) throws Exception {
            await(expected, after, 4);
        }
        void await(String expected, int after, long timeoutSeconds) throws Exception {
            long deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(timeoutSeconds);
            while (!output().substring(Math.min(after, output().length())).contains(expected)) {
                if (done.isDone()) { done.get(); fail("UI closed before " + expected); }
                if (System.nanoTime() >= deadline) fail("Missing output: " + expected + "\n" + output().substring(Math.max(after, output().length() - 16000)));
                Thread.sleep(5);
            }
        }
        @Override public void close() throws Exception { if (owner.isAlive()) { if (!done.isDone()) send("\003"); owner.join(3000); } keys.close(); assertFalse(owner.isAlive()); }
    }
}
