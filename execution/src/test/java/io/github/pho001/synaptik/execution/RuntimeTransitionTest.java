package io.github.pho001.synaptik.execution;

import io.github.pho001.synaptik.artifact.*;
import io.github.pho001.synaptik.execution.run.TrainingBatch;
import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.model.*;
import io.github.pho001.synaptik.runtime.*;
import io.github.pho001.synaptik.state.*;
import io.github.pho001.synaptik.tensor.*;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.training.*;
import java.util.*;
import java.util.concurrent.CancellationException;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.Timeout;
import org.junit.jupiter.api.io.TempDir;
import java.nio.file.*;
import static org.junit.jupiter.api.Assertions.*;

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
                    assertEquals("Verified against previous backend", checked.configuration().get("execution.transition.status"));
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
        assertEquals("Target verified; reference unavailable", checked.configuration().get("execution.transition.status"));
        var invalid = new RuntimeOptimization.Workload(artifact,
                List.of(new TrainingBatch(List.of(value(DataType.FLOAT32, Double.NaN), value(DataType.FLOAT32, 0)), 1)), true, 1, "invalid");
        assertTrue(assertThrows(IllegalArgumentException.class, () -> RuntimeTransition.verify(target, target, invalid, () -> false, message -> {}))
                .getMessage().contains("non-finite"));
    }
    @Test void numericalGuardRejectsMaterialDifferencesAndDoesNotRoundIntegerCountersThroughDouble() {
        var close = HostValue.floats(Shape.scalar(), 1.000001f); var exact = HostValue.floats(Shape.scalar(), 1);
        RuntimeTransition.compare("weight", exact.descriptor(), exact.data(), close.data());
        assertThrows(IllegalArgumentException.class, () -> RuntimeTransition.compare("weight", exact.descriptor(), exact.data(), HostValue.floats(Shape.scalar(), 1.1f).data()));
        var left = HostValue.longs(Shape.scalar(), 9007199254740992L); var right = HostValue.longs(Shape.scalar(), 9007199254740993L);
        assertThrows(IllegalArgumentException.class, () -> RuntimeTransition.compare("optimizer/step", left.descriptor(), left.data(), right.data()));
        assertThrows(IllegalArgumentException.class, () -> RuntimeTransition.compare("loss", exact.descriptor(), exact.data(), HostValue.floats(Shape.scalar(), Float.NaN).data()));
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
