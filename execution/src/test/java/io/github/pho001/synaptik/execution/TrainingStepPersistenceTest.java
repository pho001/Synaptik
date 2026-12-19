package io.github.pho001.synaptik.execution;

import io.github.pho001.synaptik.artifact.ArtifactMigration;
import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.metrics.MetricValue;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.training.AccumulationState;
import io.github.pho001.synaptik.training.GradientMode;
import io.github.pho001.synaptik.training.optimizer.Adam;
import io.github.pho001.synaptik.training.optimizer.ParameterGroup;
import io.github.pho001.synaptik.training.optimizer.Sgd;
import io.github.pho001.synaptik.training.schedule.LearningRateSchedule;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.io.IOException;
import java.lang.foreign.MemorySegment;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;

import static java.lang.foreign.ValueLayout.JAVA_DOUBLE_UNALIGNED;
import static java.lang.foreign.ValueLayout.JAVA_LONG_UNALIGNED;
import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

class TrainingStepPersistenceTest {
    private static final Shape MATRIX = Shape.of(1, 1);
    private static final TensorDescriptor F64 = new TensorDescriptor(DataType.FLOAT64, MATRIX);
    private static final String WEIGHT = "projection/weight";
    private static final String BIAS = "projection/bias";

    @TempDir
    Path directory;

    @Test
    void explicitlyMigratedV21FixtureKeepsItsProgramAndPendingUpdate() throws Exception {
        // Pre-cutover SDK c555030a2c wrote this file after ACCUMULATE on [1], target [0].
        var path = directory.resolve("original.synmodel");
        try (var fixture = getClass().getResourceAsStream("training-partial-v21.synmodel")) {
            Files.copy(fixture, path);
        }
        assertThrows(IOException.class, () -> Artifacts.load(path));
        var archive = ArtifactMigration.load(path);
        var legacy = archive.model();
        assertEquals("1f165b3ac717039dcb3d7ff75e1113718ce5617d7e342e50d9af7a532a5b544d",
                ArtifactMigration.profileProgramFingerprint(archive));
        var rewritten = directory.resolve("migrated.synmodel");
        ArtifactMigration.migrate(path, rewritten);
        var frozen = Artifacts.load(rewritten);
        assertEquals(Artifacts.programFingerprint(legacy.program()), Artifacts.programFingerprint(frozen.program()));
        assertState(legacy.state(), frozen.state());

        var model = Model.builder().inputExact(F64).precision(PrecisionPolicy.FLOAT64)
                .named("projection").linear(1, true).build();
        var initial = StateSnapshot.copyOf(model.schema(), Map.of(WEIGHT, value(2).data(),
                BIAS, HostValue.doubles(Shape.of(1), .25).data()));
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"))) {
            var execution = Execution.on(runtime);
            try (var uninterrupted = execution.training(model).initialState(initial)
                         .objective(F64, (prediction, target) -> squared(prediction, target).mean())
                         .metric("squared", (prediction, target) -> MetricValue.mean(squared(prediction, target)))
                         .metric("signed", (prediction, target) -> MetricValue.mean(prediction.sub(target)))
                         .optimizer(new Sgd(.125, .5, 0)).parameterGroup(new ParameterGroup(List.of(WEIGHT),
                                 new Adam(.125, .5, .75, .5, .25)))
                         .learningRate(LearningRateSchedule.warmupCosine(2, 4)).gradientAccumulation().compile();
                 var reopened = execution.load(rewritten).compileTraining();
                 var cleared = execution.load(rewritten).compileTraining();
                 var input = runtime.upload(F64, value(2).data());
                 var target = runtime.upload(F64, value(.5).data())) {
                uninterrupted.run(List.of(value(1), value(0)), GradientMode.ACCUMULATE);
                assertState(uninterrupted.snapshot(), reopened.snapshot());
                assertEquals(new AccumulationState(0, 1), reopened.accumulationState());
                assertEquals(.5, reopened.learningRateState().factor());
                assertEquals(List.of("squared", "signed"), uninterrupted.metricNames());
                assertEquals(uninterrupted.metricNames(), reopened.metricNames());

                try (var expected = uninterrupted.step(List.of(input, target), GradientMode.ACCUMULATE_AND_STEP);
                     var actual = reopened.step(List.of(input, target), GradientMode.ACCUMULATE_AND_STEP)) {
                    var publications = actual.outputs().stream().map(buffer -> buffer.toHost()).toList();
                    assertEquals(expected.outputs().size(), publications.size());
                    for (int i = 0; i < publications.size(); i++) {
                        assertArrayEquals(expected.outputs().get(i).toHost(), publications.get(i), "publication " + i);
                    }
                    assertEquals(14.0625, MemorySegment.ofArray(publications.get(0)).get(JAVA_DOUBLE_UNALIGNED, 0));
                    assertEquals(14.0625, MemorySegment.ofArray(publications.get(1)).get(JAVA_DOUBLE_UNALIGNED, 0));
                    assertEquals(1L, MemorySegment.ofArray(publications.get(2)).get(JAVA_LONG_UNALIGNED, 0));
                    assertEquals(3.75, MemorySegment.ofArray(publications.get(3)).get(JAVA_DOUBLE_UNALIGNED, 0));
                    assertEquals(1L, MemorySegment.ofArray(publications.get(4)).get(JAVA_LONG_UNALIGNED, 0));
                }
                assertEquals(new AccumulationState(1, 0), reopened.accumulationState());
                assertEquals(1, reopened.learningRateState().factor());
                assertState(uninterrupted.snapshot(), reopened.snapshot());

                cleared.zeroGrad();
                assertEquals(new AccumulationState(0, 0), cleared.accumulationState());
                var afterClear = cleared.snapshot();
                for (var entry : afterClear.schema().entries()) {
                    String name = entry.name();
                    if (name.startsWith("training/accumulation/")) {
                        assertEquals(0L, afterClear.data(name).get(JAVA_LONG_UNALIGNED, 0), name);
                    } else {
                        assertEquals(-1, frozen.state().data(name).mismatch(afterClear.data(name)), name);
                    }
                }
            }
        }
    }

    private static HostValue value(double value) { return HostValue.doubles(MATRIX, value); }

    private static Tensor squared(Tensor prediction, Tensor target) {
        var error = prediction.sub(target);
        return error.mul(error);
    }

    private static void assertState(StateSnapshot expected, StateSnapshot actual) {
        assertEquals(expected.schema(), actual.schema());
        for (var entry : expected.schema().entries()) {
            assertEquals(-1, expected.data(entry.name()).mismatch(actual.data(entry.name())), entry.name());
        }
    }
}
