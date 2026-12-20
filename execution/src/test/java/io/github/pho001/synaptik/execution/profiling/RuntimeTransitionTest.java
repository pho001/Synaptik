package io.github.pho001.synaptik.execution.profiling;

import io.github.pho001.synaptik.artifact.*;
import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.execution.run.data.TrainingBatch;
import io.github.pho001.synaptik.graph.capture.CaptureRequest;
import io.github.pho001.synaptik.graph.capture.GraphCapture;
import io.github.pho001.synaptik.graph.specialization.ShapeBindings;
import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.model.*;
import io.github.pho001.synaptik.runtime.*;
import io.github.pho001.synaptik.stablehlo.StableHloLowering;
import io.github.pho001.synaptik.state.*;
import io.github.pho001.synaptik.tensor.*;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.trace.TraceContext;
import io.github.pho001.synaptik.training.*;
import io.github.pho001.synaptik.training.optimizer.AdamW;
import io.github.pho001.synaptik.training.optimizer.Optimizer;
import io.github.pho001.synaptik.training.optimizer.Sgd;
import java.util.*;
import java.util.concurrent.CancellationException;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.Timeout;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.api.parallel.ResourceLock;
import org.junit.jupiter.api.parallel.Resources;
import java.nio.file.*;
import static org.junit.jupiter.api.Assertions.*;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

@Timeout(120)
class RuntimeTransitionTest {
    @TempDir Path directory;

    @Test void diskArtifactsMigrateBothWaysWithSgdAdamwAndPendingGradientsWithoutResetOrDtypeConversion() throws Exception {
        for (var type : List.of(DataType.FLOAT32, DataType.FLOAT64))
            for (String provider : List.of("xla", "iree"))
                for (Optimizer optimizer : List.of(new Sgd(.01, .7, .01), new AdamW(.01, .8, .9, 1e-5, .01))) {
                    var previous = RuntimeConfiguration.cpu(provider);
                    var selected = RuntimeConfiguration.cpu(provider.equals("xla") ? "iree" : "xla");
                    var model = model(type); var inputs = List.of(value(type, .5), value(type, 0));
                    ModelArtifact saved; StateSnapshot expected;
                    try (var runtime = Runtimes.open(previous);
                         var training = Execution.on(runtime).training(model).objective(new TensorDescriptor(type, Shape.scalar()),
                                 (p, y) -> p.sub(y).mul(p.sub(y))).optimizer(optimizer).gradientAccumulation().compile()) {
                        training.run(inputs); training.run(inputs); training.run(inputs, GradientMode.ACCUMULATE);
                        saved = training.artifact();
                        training.run(inputs, GradientMode.ACCUMULATE_AND_STEP); expected = training.snapshot();
                    }
                    Path file = directory.resolve(type + "-" + provider + "-" + optimizer.getClass().getSimpleName() + ".synmodel");
                    Artifacts.save(file, saved); byte[] before = Files.readAllBytes(file);
                    saved = Artifacts.load(file);
                    var workload = new RuntimeOptimization.Workload(saved, List.of(new TrainingBatch(inputs, 1)), true, 4, "fixed");
                    var checked = RuntimeTransition.verify(previous, selected, workload, () -> false, message -> {});
                    assertEquals(RuntimeTransition.Status.VERIFIED, checked.status());
                    assertTrue(checked.maximumAbsoluteError().orElseThrow() >= 0);
                    assertTrue(checked.referenceFailure().isEmpty());
                    assertEquals(checked, RuntimeTransition.savedResult(checked.configuration()).orElseThrow());
                    assertEquals(provider, checked.configuration().get("execution.transition.previous.provider"));
                    assertArrayEquals(before, Files.readAllBytes(file));
                    try (var runtime = Runtimes.open(selected); var resumed = Execution.on(runtime).load(saved).compileTraining()) {
                        for (var entry : saved.state().schema().entries())
                            assertEquals(-1, saved.state().data(entry.name()).mismatch(resumed.snapshot().data(entry.name())), entry.name());
                        assertEquals(1, resumed.accumulationState().pendingBatches());
                        resumed.run(inputs, GradientMode.ACCUMULATE_AND_STEP);
                        var actual = resumed.snapshot(); assertEquals(expected.schema(), actual.schema());
                        for (var entry : expected.schema().entries())
                            RuntimeTransition.compare(entry.name(), entry.descriptor(), expected.data(entry.name()), actual.data(entry.name()));
                        String counter = optimizer instanceof Sgd ? "optimizer/sgd/step" : "optimizer/adamw/step";
                        assertEquals(3, HostValue.copyOf(actual.schema().entry(counter).descriptor(), actual.data(counter)).toLongArray()[0]);
                    }
                }
    }
    @Test void targetFailuresAbortButUnavailableReferenceIsReportedAndCancellationDoesNoWork() {
        ModelArtifact artifact;
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"));
             var session = Execution.on(runtime).training(model(DataType.FLOAT32)).objective(new TensorDescriptor(DataType.FLOAT32, Shape.scalar()),
                     (p, y) -> p.sub(y).mul(p.sub(y))).optimizer(new AdamW(.01, .9, .999, 1e-8, 0)).compile()) { artifact = session.artifact(); }
        var workload = new RuntimeOptimization.Workload(artifact,
                List.of(new TrainingBatch(List.of(value(DataType.FLOAT32, 1), value(DataType.FLOAT32, 0)), 1)), true, 1, "fixed");
        var absent = RuntimeConfiguration.cpu("not-installed"); var target = RuntimeConfiguration.cpu("iree");
        assertThrows(CancellationException.class, () -> RuntimeTransition.verify(absent, absent, workload, () -> true, message -> {}));
        assertThrows(IllegalArgumentException.class, () -> RuntimeTransition.verify(target, absent, workload, () -> false, message -> {}));
        var checked = RuntimeTransition.verify(absent, target, workload, () -> false, message -> {});
        assertEquals(RuntimeTransition.Status.REFERENCE_UNAVAILABLE, checked.status());
        assertTrue(checked.maximumAbsoluteError().isEmpty());
        assertFalse(checked.referenceFailure().orElseThrow().isBlank());
        assertEquals(checked, RuntimeTransition.savedResult(checked.configuration()).orElseThrow());
        var inconsistent = new java.util.HashMap<>(checked.configuration());
        inconsistent.put("execution.transition.max-absolute-error", "0");
        assertThrows(IllegalArgumentException.class, () -> RuntimeTransition.savedResult(inconsistent));
        var invalid = new RuntimeOptimization.Workload(artifact,
                List.of(new TrainingBatch(List.of(value(DataType.FLOAT32, Double.NaN), value(DataType.FLOAT32, 0)), 1)), true, 1, "invalid");
        assertTrue(assertThrows(IllegalArgumentException.class, () -> RuntimeTransition.verify(target, target, invalid, () -> false, message -> {}))
                .getMessage().contains("non-finite"));
    }
    @Test void allFailedBenchmarksReportElapsedTimeAndFailureReason() {
        var model = Model.builder().input(DataType.FLOAT32, 1, 1).relu().build();
        var artifact = ModelPreparation.inference(model, model.initialState());
        var workload = new RuntimeOptimization.Workload(artifact,
                List.of(new TrainingBatch(List.of(HostValue.floats(Shape.of(1, 1), 1)), 1)), false, 1, "fixed");
        var requested = RuntimeConfiguration.cpu("xla").option("workers", "1");
        var settings = new RuntimeOptimization.Settings(RuntimeOptimization.Autotuning.OFF, 1, true);
        var failure = assertThrows(IllegalArgumentException.class,
                () -> RuntimeOptimization.select(requested, settings, workload, Map.of(), null, () -> false, ignored -> {}));
        String message = failure.getMessage();
        assertTrue(message.contains("XLA / CPU") && message.contains("Unsupported XLA runtime option: workers"), message);
        assertTrue(java.util.regex.Pattern.compile("elapsed-ns=\\d+").matcher(message).find(), message);
    }

    @Test void numericalGuardRejectsMaterialDifferencesAndDoesNotRoundIntegerCountersThroughDouble() {
        var close = HostValue.floats(Shape.scalar(), 1.000001f); var exact = HostValue.floats(Shape.scalar(), 1);
        RuntimeTransition.compare("weight", exact.descriptor(), exact.data(), close.data());
        assertThrows(IllegalArgumentException.class, () -> RuntimeTransition.compare("weight", exact.descriptor(), exact.data(), HostValue.floats(Shape.scalar(), 1.1f).data()));
        var left = HostValue.longs(Shape.scalar(), 9007199254740992L); var right = HostValue.longs(Shape.scalar(), 9007199254740993L);
        assertThrows(IllegalArgumentException.class, () -> RuntimeTransition.compare("optimizer/step", left.descriptor(), left.data(), right.data()));
        assertThrows(IllegalArgumentException.class, () -> RuntimeTransition.compare("loss", exact.descriptor(), exact.data(), HostValue.floats(Shape.scalar(), Float.NaN).data()));
    }

    @Test @ResourceLock(Resources.SYSTEM_PROPERTIES)
    void metalAutotuningMeasuresBothRealClientsAndInvalidatesAChangedDigest() throws Exception {
        String library = System.getenv("SYNAPTIK_TEST_METALJAX_LIBRARY");
        String sha256 = System.getenv("SYNAPTIK_TEST_METALJAX_SHA256");
        assumeTrue(library != null && sha256 != null, "No real metaljax library supplied");
        ModelArtifact artifact;
        try (var cpu = Runtimes.open(RuntimeConfiguration.cpu("xla"));
             var session = Execution.on(cpu).training(model(DataType.FLOAT32)).objective(
                     new TensorDescriptor(DataType.FLOAT32, Shape.scalar()), (p, y) -> p.sub(y).mul(p.sub(y)))
                     .optimizer(new Sgd(.01)).gradientAccumulation().compile()) {
            artifact = session.artifact();
        }
        var request = RuntimeConfiguration.metal("xla");
        var settings = new RuntimeOptimization.Settings(RuntimeOptimization.Autotuning.ON, 90, false);
        var one = value(DataType.FLOAT32, 1);
        var two = value(DataType.FLOAT32, 2);
        var zero = value(DataType.FLOAT32, 0);
        var inference = new RuntimeOptimization.Workload(artifact,
                List.of(new TrainingBatch(List.of(one), 1), new TrainingBatch(List.of(two), 1)), false, 1, "metal");
        var training = new RuntimeOptimization.Workload(artifact,
                List.of(new TrainingBatch(List.of(one, zero), 1), new TrainingBatch(List.of(two, zero), 1)), true, 2, "metal");
        String libraryKey = "synaptik.xla.metaljax.library", hashKey = "synaptik.xla.metaljax.sha256";
        String previousLibrary = System.setProperty(libraryKey, library), previousHash = System.setProperty(hashKey, sha256);
        var cache = directory.resolve("metal-profiles");
        try {
            var metaljax = Runtimes.catalog().stream().filter(provider -> provider.id().equals("xla"))
                    .flatMap(provider -> provider.targets().stream()).filter(target -> target.deviceType().equals("metal"))
                    .flatMap(target -> target.profiles().stream()).filter(profile -> profile.name().equals("metaljax"))
                    .findFirst().orElseThrow();
            var x = Tensor.input(two.descriptor());
            var graph = GraphCapture.capture(CaptureRequest.forward(List.of(x.mul(x))).withInputs(List.of(x)));
            var module = StableHloLowering.lower(graph, ShapeBindings.empty(), metaljax.target(), TraceContext.disabled());
            var selectedMetaljax = new RuntimeConfiguration(request.provider(), request.deviceType(),
                    request.deviceOrdinal(), metaljax.parameters());
            try (var runtime = Runtimes.open(selectedMetaljax); var function = runtime.compile(module)) {
                assertEquals(metaljax.target(), runtime.device().target());
                assertArrayEquals(value(DataType.FLOAT32, 4).toByteArray(),
                        function.run(List.of(two.toByteArray())).getFirst());
            }

            var defaults = RuntimeOptimization.select(request, RuntimeOptimization.Settings.defaults(),
                    inference, Map.of(), cache, () -> false, ignored -> {});
            assertEquals(request, defaults.selected(), "Configuring metaljax must not change the default client");
            assertTrue(defaults.profile().attempts().isEmpty());
            assertTrue(defaults.profile().medianBatchNanos().isEmpty());

            var forward = RuntimeOptimization.select(request, settings, inference, Map.of(), cache, () -> false, ignored -> {});
            var backward = RuntimeOptimization.select(request, settings, training, Map.of(), cache, () -> false, ignored -> {});
            assertNotEquals(forward.configuration().get("optimization.fingerprint"),
                    backward.configuration().get("optimization.fingerprint"));
            for (var result : List.of(forward, backward)) {
                assertFalse(result.cached());
                var attempts = result.profile().attempts();
                assertEquals(List.of("XLA / METAL / Graft", "XLA / METAL / metaljax"),
                        attempts.stream().map(RuntimeOptimization.Attempt::target).toList());
                for (var attempt : attempts) {
                    assertEquals(RuntimeOptimization.Outcome.MEASURED, attempt.outcome());
                    assertEquals("XLA CPU parity", attempt.details());
                }
                try (var runtime = Runtimes.open(result.selected())) {
                    String platform = result.selected().options().containsKey("library") ? "metal" : "mtl";
                    assertTrue(platform.equalsIgnoreCase(runtime.device().platform()), runtime.device().toString());
                }
            }
            var cached = RuntimeOptimization.select(request, settings, training, Map.of(), cache, () -> false, ignored -> {});
            assertTrue(cached.cached());
            assertEquals(backward.profile(), cached.profile());

            var nonfinite = new RuntimeOptimization.Workload(artifact,
                    List.of(new TrainingBatch(List.of(value(DataType.FLOAT32, Double.NaN)), 1)), false, 1, "nonfinite");
            var rejected = assertThrows(IllegalArgumentException.class,
                    () -> RuntimeOptimization.select(request, settings, nonfinite, Map.of(), null, () -> false, ignored -> {}));
            assertTrue(rejected.getMessage().contains("No compatible compiler/device"), rejected.getMessage());

            System.setProperty(hashKey, (sha256.startsWith("0") ? "1" : "0") + sha256.substring(1));
            assertThrows(IllegalArgumentException.class,
                    () -> RuntimeOptimization.restore(request, settings, training, backward.configuration()));
            var changed = RuntimeOptimization.select(request, settings, inference, Map.of(), cache, () -> false, ignored -> {});
            assertFalse(changed.cached());
            assertEquals(request, changed.selected());
            var unavailable = changed.profile().attempts().get(1);
            assertEquals(RuntimeOptimization.Outcome.UNAVAILABLE, unavailable.outcome());
            assertTrue(unavailable.medianBatchNanos().isEmpty());
            assertTrue(unavailable.details().contains("SHA-256 mismatch"));
        } finally {
            if (previousLibrary == null) System.clearProperty(libraryKey); else System.setProperty(libraryKey, previousLibrary);
            if (previousHash == null) System.clearProperty(hashKey); else System.setProperty(hashKey, previousHash);
        }
    }
    private static Model model(DataType type) {
        var descriptor = new TensorDescriptor(type, Shape.scalar()); var p = Tensor.input(descriptor);
        var schema = new StateSchema(List.of(new StateEntry("weight", StateRole.PARAMETER, descriptor)));
        return Model.define(type == DataType.FLOAT64 ? PrecisionPolicy.FLOAT64 : PrecisionPolicy.FLOAT32,
                List.of(descriptor), schema, Map.of("weight", p), StateSnapshot.of(schema, Map.of("weight", value(type, 2).toByteArray())),
                (inputs, state, mode) -> ForwardResult.of(inputs.getFirst().mul(state.get("weight"))));
    }
    private static HostValue value(DataType type, double value) {
        return type == DataType.FLOAT64 ? HostValue.doubles(Shape.scalar(), value) : HostValue.floats(Shape.scalar(), (float) value);
    }
}
