package io.github.pho001.synaptik.artifact.internal;

import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelPreparation;
import io.github.pho001.synaptik.artifact.ModelProgram;
import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.nn.model.ModelBuilder;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.metrics.MetricValue;
import io.github.pho001.synaptik.training.GradientMode;
import io.github.pho001.synaptik.training.Sgd;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.file.Path;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;

import static org.junit.jupiter.api.Assertions.assertEquals;

class AuthoredPhaseExecutionTest {
    private static final Shape MATRIX = Shape.of(1, 1);
    private static final TensorDescriptor F64 = new TensorDescriptor(DataType.FLOAT64, MATRIX);
    private static final String WEIGHT = "projection/weight";
    private static final List<HostValue> BATCH = List.of(HostValue.doubles(MATRIX, 1), HostValue.doubles(MATRIX, 0));
    @TempDir Path directory;

    @ParameterizedTest
    @ValueSource(strings = {"xla", "iree"})
    void differentAdmittedPhasesFromTheSameSourceExecuteTheirOwnLossAndEvaluation(String backend) throws Exception {
        var model = builder().build();
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend))) {
            for (boolean squared : List.of(false, true)) {
                var cold = prepare(model, squared, false);
                var file = directory.resolve(squared ? "mse.synmodel" : "mae.synmodel");
                Artifacts.save(file, cold);
                try (var session = Execution.on(runtime).load(file).compileTraining();
                     var feature = runtime.upload(F64, BATCH.getFirst().data());
                     var target = runtime.upload(F64, BATCH.getLast().data());
                     var evaluation = session.evaluate(List.of(feature, target))) {
                    var total = MemorySegment.ofArray(evaluation.outputs().getFirst().toHost());
                    var count = MemorySegment.ofArray(evaluation.outputs().getLast().toHost());
                    assertEquals(squared ? 4 : 2, total.get(ValueLayout.JAVA_DOUBLE_UNALIGNED, 0));
                    assertEquals(1L, count.get(ValueLayout.JAVA_LONG_UNALIGNED, 0));
                    assertEquals(squared ? 4 : 2, session.run(BATCH).toDoubleArray()[0]);
                    assertEquals(squared ? 1.5 : 1.875, session.modelSnapshot().data(WEIGHT)
                            .get(ValueLayout.JAVA_DOUBLE_UNALIGNED, 0));
                }
            }
        }
    }

    @ParameterizedTest
    @ValueSource(strings = {"xla", "iree"})
    void trainingAndGradientClearCarryAValidSourceOnlyValueAcrossExactStateCommits(String backend) throws Exception {
        var spare = new StateEntry("external/memo", StateRole.BUFFER, new TensorDescriptor(DataType.INT64, Shape.scalar()));
        var authored = builder().named("annotation").then(new StateSchema(List.of(spare)),
                Map.of(spare.name(), Tensor.input(spare.descriptor())), (value, state) -> value).build().source().orElseThrow();
        var prepared = prepare(builder().build(), true, true);
        var active = prepared.program();
        // Construct a wire witness for a sound publisher that omitted an unused declared buffer
        // when compiling phases. Ordinary capture keeps all declarations today.
        var program = new ModelProgram(active.tensorInference(), active.training(), active.dimensions(), active.evaluation(),
                Optional.empty(), active.portNames(), Optional.empty(), List.of(), Optional.empty(), Optional.empty(),
                Optional.empty(), Optional.of(authored), Optional.of(ProgramCodec.phaseOrigins(active, authored)));
        var values = new HashMap<String, MemorySegment>();
        for (var entry : prepared.state().schema().entries()) values.put(entry.name(), prepared.state().data(entry.name()));
        var memo = 0x7ff8_0100_0000_0055L;
        values.put(spare.name(), MemorySegment.ofArray(new long[]{memo}));
        var path = directory.resolve("with-unused-state.synmodel");
        Artifacts.save(path, new ModelArtifact(program, StateSnapshot.copyOf(program.schema(), values)));
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
             var session = Execution.on(runtime).load(path).compileTraining()) {
            session.run(BATCH, GradientMode.ACCUMULATE);
            assertEquals(1L, session.accumulationState().pendingBatches());
            session.zeroGrad();
            assertEquals(0L, session.accumulationState().pendingBatches());
            assertEquals(4, session.run(BATCH).toDoubleArray()[0]);
            assertEquals(1.5, session.modelSnapshot().data(WEIGHT).get(ValueLayout.JAVA_DOUBLE_UNALIGNED, 0));
            session.save(path);
            assertEquals(memo, Artifacts.load(path).state().data(spare.name()).get(ValueLayout.JAVA_LONG_UNALIGNED, 0));
            assertEquals(memo, session.modelSnapshot().data(spare.name()).get(ValueLayout.JAVA_LONG_UNALIGNED, 0));
        }
    }

    private static ModelBuilder builder() {
        return Model.builder().inputExact(F64).precision(PrecisionPolicy.FLOAT64).named("projection").linear(1, false);
    }

    private static ModelArtifact prepare(Model model, boolean squared, boolean accumulate) {
        var initial = model.initialState(Map.of(WEIGHT, HostValue.doubles(MATRIX, 2).toByteArray()));
        var objective = new ModelPreparation.Objective(0, F64,
                (prediction, truth) -> error(prediction, truth, squared).sum(), Map.of());
        var evaluation = new ModelPreparation.Evaluation(0, F64,
                Map.of("error", (prediction, truth) -> MetricValue.mean(error(prediction, truth, squared))));
        return ModelPreparation.training(model, initial, objective, Optional.of(evaluation), new Sgd(.125), accumulate, Optional.empty());
    }

    private static Tensor error(Tensor prediction, Tensor truth, boolean squared) {
        var deviation = prediction.sub(truth);
        return squared ? deviation.mul(deviation) : deviation.abs();
    }
}
