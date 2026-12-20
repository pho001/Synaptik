package io.github.pho001.synaptik.extensions.studio;

import io.github.pho001.synaptik.artifact.*;
import io.github.pho001.synaptik.execution.profiling.RuntimeOptimization;
import io.github.pho001.synaptik.execution.profiling.RuntimeTransition;
import io.github.pho001.synaptik.execution.run.*;
import io.github.pho001.synaptik.runtime.*;
import java.nio.file.*;
import java.util.*;
import java.util.concurrent.*;
import java.util.concurrent.atomic.AtomicBoolean;
import org.junit.jupiter.api.*;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.api.parallel.ResourceLock;
import org.junit.jupiter.api.parallel.Resources;
import static org.junit.jupiter.api.Assertions.*;

@Timeout(90)
@ResourceLock(Resources.SYSTEM_PROPERTIES)
class RuntimeOptimizationTest {
    @TempDir Path directory;
    private static final String METALJAX_LIBRARY = "synaptik.xla.metaljax.library";
    private static final String METALJAX_SHA256 = "synaptik.xla.metaljax.sha256";
    private String previousLibrary, previousDigest;

    @BeforeEach void useUnconfiguredMetalCatalogue() {
        previousLibrary = System.clearProperty(METALJAX_LIBRARY);
        previousDigest = System.clearProperty(METALJAX_SHA256);
    }

    @AfterEach void restoreMetalConfiguration() {
        if (previousLibrary != null) System.setProperty(METALJAX_LIBRARY, previousLibrary);
        if (previousDigest != null) System.setProperty(METALJAX_SHA256, previousDigest);
    }

    @Test void publicCatalogDescribesTargetsAndRealCompilerParametersCold() {
        var catalog = Runtimes.catalog();
        assertEquals(List.of("iree", "xla"), catalog.stream().map(RuntimeDescriptor::id).toList());
        for (var provider : catalog) {
            assertFalse(provider.version().isBlank());
            assertTrue(provider.targets().stream().anyMatch(target -> target.deviceClass().equals("cpu")));
        }
        assertTrue(catalog.stream().filter(p -> p.id().equals("iree")).findFirst().orElseThrow().targets()
                .stream().allMatch(RuntimeDescriptor.Target::supportsAutotuning));
        assertFalse(catalog.stream().filter(p -> p.id().equals("xla")).findFirst().orElseThrow().targets()
                .stream().filter(t -> t.deviceClass().equals("gpu")).findFirst().orElseThrow().supportsAutotuning());
    }

    @Test void autoSearchMeasuresBothCompilersAndTunedProfilesWithoutChangingModelOrSourceAndResumeReusesIt() throws Exception {
        Path modelFile = directory.resolve("model.synmodel"), data = ExperimentFixture.batches(directory.resolve("data.synbatches"), 3);
        var model = ExperimentFixture.model(); Artifacts.save(modelFile, model);
        byte[] modelBytes = Files.readAllBytes(modelFile), dataBytes = Files.readAllBytes(data);
        var request = CliOptions.parse("train", "--model", modelFile.toString(), "--data", data.toString(), "--epochs", "1",
                "--runtime", "auto", "--backend", "cpu", "--autotune", "on", "--tuning-budget", "90",
                "--checkpoint", directory.resolve("first.synmodel").toString());
        RuntimeOptimization.Result tuned;
        try (var prepared = RunPreparation.open(request)) {
            var before = prepared.source().snapshot();
            tuned = TuiOptimization.select(request, prepared, () -> false, message -> {});
            assertEquals(before, prepared.source().snapshot(), "benchmarking uses an independent source");
            var attempts = tuned.profile().attempts();
            assertEquals(5, attempts.size());
            long fastest = Long.MAX_VALUE;
            for (var attempt : attempts) {
                assertEquals(RuntimeOptimization.Outcome.MEASURED, attempt.outcome(), attempt.toString());
                fastest = Math.min(fastest, attempt.medianBatchNanos().orElseThrow());
            }
            assertEquals(fastest, tuned.profile().medianBatchNanos().orElseThrow());
            assertEquals("cpu", tuned.selected().deviceType());
            assertTrue(Set.of("iree", "xla").contains(tuned.selected().provider()));
            assertTrue(tuned.selected().options().containsKey("optimization-level"));
            var cached = TuiOptimization.select(request, prepared, () -> false, message -> {});
            assertTrue(cached.cached()); assertEquals(tuned.profile(), cached.profile());
        }
        assertArrayEquals(modelBytes, Files.readAllBytes(modelFile)); assertArrayEquals(dataBytes, Files.readAllBytes(data));
        var first = complete(request);
        assertEquals("Using saved profile", first.optimizationStatus());
        var saved = RunFiles.load(request.checkpoint());
        assertEquals("auto", saved.configuration().get("runtime.provider"));
        assertEquals("cpu", saved.configuration().get("runtime.backend"));
        assertEquals(tuned.profile(), RuntimeOptimization.savedProfile(saved.configuration()).orElseThrow());
        assertEquals(2, saved.progress().completedBatches(), "benchmark steps are not counted as training");
        assertEquals("2", saved.configuration().get("optimization.version"));
        var olderProfile = new TreeMap<>(saved.configuration());
        olderProfile.put("optimization.version", "1");
        Path older = directory.resolve("older-profile.synmodel");
        RunFiles.save(older, saved.withConfiguration(olderProfile));
        try (var prepared = RunPreparation.open(CliOptions.parse("resume", "--run", older.toString(), "--epochs", "2"))) {
            var cursor = prepared.source().snapshot();
            var failure = assertThrows(IllegalArgumentException.class, () -> TuiOptimization.select(
                    prepared.options(), prepared, () -> false, message -> fail("Restore must not benchmark: " + message)));
            assertTrue(failure.getMessage().contains("Rebenchmark / retune"));
            assertEquals(cursor, prepared.source().snapshot());
        }
        Path resumedFile = directory.resolve("resumed.synmodel");
        var resumed = complete(CliOptions.parse("resume", "--run", request.checkpoint().toString(), "--epochs", "2", "--checkpoint", resumedFile.toString()));
        assertEquals("Using saved profile", resumed.optimizationStatus());
        var resumedSaved = RunFiles.load(resumedFile);
        assertEquals(4, resumedSaved.progress().completedBatches());
        assertEquals(saved.configuration().get("optimization.fingerprint"), resumedSaved.configuration().get("optimization.fingerprint"));
        Path directFile = directory.resolve("uninterrupted.synmodel");
        complete(CliOptions.parse("train", "--model", modelFile.toString(), "--data", data.toString(), "--epochs", "2", "--checkpoint", directFile.toString())
                .withRuntimeOptions(tuned.selected()));
        var direct = RunFiles.load(directFile);
        for (var entry : direct.model().state().schema().entries())
            assertEquals(-1, direct.model().state().data(entry.name()).mismatch(resumedSaved.model().state().data(entry.name())), entry.name());
        assertArrayEquals(modelBytes, Files.readAllBytes(modelFile)); assertArrayEquals(dataBytes, Files.readAllBytes(data));
    }

    @Test void inspectsEveryCandidateInALargeSavedProfile() throws Exception {
        var checkpoint = RunFiles.load(ExperimentFixture.checkpoint(directory));
        var stored = new TreeMap<>(checkpoint.configuration());
        stored.putAll(Map.of(
                "optimization.version", "2",
                "optimization.selected.provider", "xla",
                "optimization.selected.device", "cpu",
                "optimization.selected.ordinal", "0",
                "optimization.selected.profile", "LLVM O3",
                "optimization.selected.device-name", "cpu:0",
                "optimization.selected.median-ns", "3500000",
                "optimization.selected.compile-ns", "10000000",
                "optimization.candidate.count", "129"));
        stored.putAll(Map.of(
                "optimization.candidate.0.target", "XLA / CPU / LLVM O3",
                "optimization.candidate.0.status", "Measured",
                "optimization.candidate.0.compile-ns", "10000000",
                "optimization.candidate.0.median-ns", "3500000",
                "optimization.candidate.0.elapsed-ns", "20000000",
                "optimization.candidate.0.parameters", "{optimization-level=3}"));
        for (int i = 1; i < 129; i++) {
            stored.put("optimization.candidate." + i + ".target", "XLA / CPU / Profile " + i);
            stored.put("optimization.candidate." + i + ".status", "Skipped: tuning budget exhausted");
        }

        Path file = directory.resolve("large-profile.synmodel");
        RunFiles.save(file, checkpoint.withConfiguration(stored));
        var opened = ArtifactInspection.open(file);
        var form = TuiForm.forArtifact("resume", opened.options(), opened.document());
        var lines = form.optimizationDetails(true);
        assertTrue(lines.contains("Measured batch time: 3.500 ms"), lines.toString());
        assertTrue(lines.contains("XLA / CPU / LLVM O3: Measured | 3.500 ms"), lines.toString());
        assertEquals(128, lines.stream().filter(line -> line.endsWith(": Skipped: tuning budget exhausted")).count());
        assertTrue(lines.contains("XLA / CPU / Profile 128: Skipped: tuning budget exhausted"), lines.toString());
    }

    @Test void cancellationAndUnavailableExplicitGpuNeverChangeSourcesOrProduceProfiles() throws Exception {
        var checkpoint = ExperimentFixture.checkpoint(directory);
        var base = CliOptions.parse("resume", "--run", checkpoint.toString(), "--runtime", "auto", "--backend", "cpu", "--autotune", "on");
        try (var prepared = RunPreparation.open(base)) {
            var options = prepared.options(); var before = prepared.source().snapshot(); var cancel = new AtomicBoolean();
            assertThrows(CancellationException.class, () -> TuiOptimization.select(options, prepared, cancel::get, message -> cancel.set(true)));
            assertEquals(before, prepared.source().snapshot());
        }
        var gpu = CliOptions.parse("resume", "--run", checkpoint.toString(), "--runtime", "not-installed", "--backend", "gpu");
        try (var prepared = RunPreparation.open(gpu)) {
            var failure = assertThrows(IllegalArgumentException.class, () -> TuiOptimization.select(prepared.options(), prepared, () -> false, message -> {}));
            assertTrue(failure.getMessage().contains("No installed compiler supports device type gpu"));
        }
    }

    @Test void studioDefaultsToAutoAndResumesAnExplicitTargetWithoutMeasurements() throws Exception {
        var form = new TuiForm("train");
        assertEquals("auto", form.fieldValue("runtime")); assertEquals("auto", form.fieldValue("backend")); assertEquals("auto", form.fieldValue("autotune"));
        Path checkpoint = ExperimentFixture.checkpoint(directory);
        var opened = ArtifactInspection.open(checkpoint);
        try (var prepared = RunPreparation.open(CliOptions.parse("resume", "--run", checkpoint.toString()))) {
            var result = TuiOptimization.select(prepared.options(), prepared, () -> false,
                    message -> fail("Restore must not benchmark: " + message));
            assertFalse(result.cached());
            assertEquals(RuntimeConfiguration.cpu("xla"), result.selected());
            assertTrue(result.profile().medianBatchNanos().isEmpty());
        }
        var restored = TuiForm.forArtifact("resume", opened.options(), opened.document());
        assertEquals("xla", restored.fieldValue("runtime")); assertEquals("cpu", restored.fieldValue("backend"));
        assertTrue(restored.executionSettingsLocked());
        var editor = new ConfigurationEditor(restored); editor.select(ConfigurationEditor.Section.RUNTIME);
        assertTrue(editor.fields().contains("$actionExecution"));
        for (String field : List.of("runtime", "backend", "autotune", "tuning-budget", "device")) {
            for (int i = 0; i < 80 && !editor.selectedName().equals(field); i++) editor.handle(new TuiConsole.Key(TuiConsole.Kind.DOWN, 0), 20);
            assertEquals(field, editor.selectedName());
            String before = restored.fieldValue(field);
            editor.handle(new TuiConsole.Key(TuiConsole.Kind.CHARACTER, ' '), 20); editor.selectedValue("changed");
            assertEquals(before, restored.fieldValue(field));
        }
        restored.unlockExecutionSettings(); assertFalse(restored.executionSettingsLocked());
        assertFalse(editor.fields().contains("$actionExecution"));
    }

    @Test void resumeNeverSilentlyReplacesAnIncompatibleProfileAndExplicitBackendChangesAreVerifiedAndSaved() throws Exception {
        Path modelFile = directory.resolve("model.synmodel"), data = ExperimentFixture.batches(directory.resolve("data.synbatches"), 3);
        Artifacts.save(modelFile, ExperimentFixture.model());
        Path first = directory.resolve("first.synmodel");
        complete(CliOptions.parse("train", "--model", modelFile.toString(), "--data", data.toString(), "--epochs", "1",
                "--runtime", "xla", "--backend", "cpu", "--checkpoint", first.toString()));
        var saved = RunFiles.load(first); var invalid = new TreeMap<>(saved.configuration());
        invalid.put("optimization.fingerprint", "different-machine-or-compiler");
        Path stale = directory.resolve("stale.synmodel"); RunFiles.save(stale, saved.withConfiguration(invalid));
        var resume = CliOptions.parse("resume", "--run", stale.toString(), "--epochs", "2");
        try (var prepared = RunPreparation.open(resume)) {
            var cursor = prepared.source().snapshot();
            assertTrue(assertThrows(IllegalArgumentException.class, () -> TuiOptimization.select(prepared.options(), prepared, () -> false, message -> {}))
                    .getMessage().contains("Saved profile unavailable"));
            assertEquals(cursor, prepared.source().snapshot());
        }
        byte[] unchanged = Files.readAllBytes(first), dataUnchanged = Files.readAllBytes(data);
        Path switched = directory.resolve("iree.synmodel");
        complete(CliOptions.parse("resume", "--run", first.toString(), "--epochs", "2", "--runtime", "iree", "--backend", "cpu", "--checkpoint", switched.toString()));
        var next = RunFiles.load(switched);
        assertEquals(RuntimeTransition.Status.VERIFIED, RuntimeTransition.savedResult(next.configuration()).orElseThrow().status());
        var lines = TuiOptimization.describeTransition(next.configuration());
        assertTrue(lines.contains("Verification: Verified against previous backend"));
        assertTrue(lines.stream().anyMatch(line -> line.startsWith("Maximum absolute error: ")));
        var unavailable = new HashMap<>(next.configuration());
        unavailable.put("execution.transition.status", RuntimeTransition.Status.REFERENCE_UNAVAILABLE.name());
        unavailable.remove("execution.transition.max-absolute-error");
        unavailable.put("execution.transition.reference", "offline");
        var skipped = TuiOptimization.describeTransition(unavailable);
        assertTrue(skipped.contains("Verification: Target verified; reference unavailable"));
        assertTrue(skipped.contains("Reference unavailable: offline"));
        assertFalse(skipped.stream().anyMatch(line -> line.startsWith("Maximum absolute error: ")));
        assertEquals("xla", next.configuration().get("execution.transition.previous.provider"));
        assertEquals("iree", next.configuration().get("execution.transition.selected.provider"));
        assertEquals(4, next.progress().completedBatches());
        assertArrayEquals(unchanged, Files.readAllBytes(first)); assertArrayEquals(dataUnchanged, Files.readAllBytes(data));
        Path back = directory.resolve("xla-again.synmodel");
        complete(CliOptions.parse("resume", "--run", switched.toString(), "--epochs", "3", "--runtime", "xla", "--backend", "cpu", "--checkpoint", back.toString()));
        var last = RunFiles.load(back);
        assertEquals("iree", last.configuration().get("execution.transition.previous.provider"));
        assertEquals("xla", last.configuration().get("execution.transition.selected.provider"));
        assertEquals(6, last.progress().completedBatches());
        Path direct = directory.resolve("uninterrupted.synmodel");
        complete(CliOptions.parse("train", "--model", modelFile.toString(), "--data", data.toString(), "--epochs", "3",
                "--runtime", "xla", "--backend", "cpu", "--checkpoint", direct.toString()));
        var baseline = RunFiles.load(direct);
        for (var entry : baseline.model().state().schema().entries()) {
            var expected = io.github.pho001.synaptik.execution.HostValue.copyOf(entry.descriptor(), baseline.model().state().data(entry.name()));
            var actual = io.github.pho001.synaptik.execution.HostValue.copyOf(entry.descriptor(), last.model().state().data(entry.name()));
            if (entry.descriptor().dataType() == io.github.pho001.synaptik.tensor.dtype.DataType.FLOAT64)
                assertArrayEquals(expected.toDoubleArray(), actual.toDoubleArray(), 1e-8, entry.name());
            else assertArrayEquals(expected.toByteArray(), actual.toByteArray(), entry.name());
        }
    }
    @Test void unsupportedTuningPublishesAFailedStatusInsteadOfLeavingTheUiBenchmarking() throws Exception {
        Path model = directory.resolve("model.synmodel"), data = ExperimentFixture.batches(directory.resolve("train.synbatches"), 3);
        Artifacts.save(model, ExperimentFixture.model());
        String[] args = {"train", "--model", model.toString(), "--data", data.toString(), "--epochs", "1",
                "--runtime", "xla", "--backend", "gpu", "--autotune", "on", "--headless"};
        var options = CliOptions.parse(args);
        var status = new java.util.concurrent.atomic.AtomicReference<String>();
        try (var keys = new java.io.PipedOutputStream(); var input = new java.io.PipedInputStream(keys);
             var terminal = new org.jline.terminal.impl.ExternalTerminal("optimization-status", "xterm-256color", input,
                     new java.io.ByteArrayOutputStream(), java.nio.charset.StandardCharsets.UTF_8)) {
            terminal.setSize(org.jline.terminal.Size.of(100, 28));
            try (var console = TuiConsole.acquire(terminal)) {
                var failure = assertThrows(IllegalArgumentException.class, () -> TuiOptimization.show(console, options, false, status::set));
                assertTrue(failure.getMessage().contains("not supported"));
                assertTrue(status.get().startsWith("Failed:"));
            }
        }
        var errors = new java.io.ByteArrayOutputStream();
        try (var output = new java.io.PrintStream(java.io.OutputStream.nullOutputStream());
             var error = new java.io.PrintStream(errors, false, java.nio.charset.StandardCharsets.UTF_8)) {
            assertNotEquals(0, SynaptikStudio.launch(args, output, error));
        }
        assertTrue(errors.toString(java.nio.charset.StandardCharsets.UTF_8).contains("autotuning is not supported"));
    }
    @Test void validationIsProbedOnAnIndependentCursorAndItsIdentityInvalidatesTheProfile() throws Exception {
        Path model = directory.resolve("model.synmodel"), data = ExperimentFixture.batches(directory.resolve("train.synbatches"), 3);
        Path validation = ExperimentFixture.batches(directory.resolve("validation.synbatches"), 8);
        Path changed = ExperimentFixture.batches(directory.resolve("changed-validation.synbatches"), 12);
        Artifacts.save(model, ExperimentFixture.model());
        var options = CliOptions.parse("train", "--model", model.toString(), "--data", data.toString(), "--epochs", "1",
                "--validation-data", validation.toString(), "--runtime", "auto", "--backend", "cpu");
        RuntimeOptimization.Result first;
        try (var prepared = RunPreparation.open(options)) {
            var before = prepared.validation().snapshot();
            first = TuiOptimization.select(options, prepared, () -> false, message -> {});
            Path file = directory.resolve(".synaptik/optimization-profiles")
                    .resolve(first.configuration().get("optimization.fingerprint") + ".properties");
            var stale = new Properties();
            try (var input = Files.newInputStream(file)) { stale.load(input); }
            stale.setProperty("optimization.fingerprint", "old-profile");
            try (var output = Files.newOutputStream(file)) { stale.store(output, null); }

            var messages = new ArrayList<String>();
            first = TuiOptimization.select(options, prepared, () -> false, messages::add);
            assertFalse(first.cached());
            assertTrue(messages.stream().anyMatch(message -> message.startsWith("Benchmarking ")), messages.toString());
            assertTrue(first.profile().medianBatchNanos().isPresent());
            var reused = TuiOptimization.select(options, prepared, () -> false,
                    message -> assertEquals("Using saved optimization profile", message));
            assertTrue(reused.cached());
            assertEquals(first.profile(), reused.profile());
            assertEquals(before, prepared.validation().snapshot());
        }
        var next = options.withSources(data, null, changed, null).withOptimization(options.optimization(), first.configuration(), true);
        try (var prepared = RunPreparation.open(next)) {
            var before = prepared.validation().snapshot();
            var second = TuiOptimization.select(next, prepared, () -> false, message -> {});
            assertFalse(second.cached()); assertNotEquals(first.configuration().get("optimization.fingerprint"), second.configuration().get("optimization.fingerprint"));
            assertEquals(before, prepared.validation().snapshot());
        }
    }
    private static Workflow complete(CliOptions options) throws Exception {
        var workflow = new Workflow(options); workflow.start();
        try {
            long deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(60);
            while (!workflow.done()) { if (System.nanoTime() > deadline) fail(workflow.status()); Thread.sleep(5); }
            assertEquals(0, workflow.exitCode(), workflow.status() + " " + workflow.details()); return workflow;
        } finally { workflow.stop(); workflow.awaitCleanup(); }
    }
}
