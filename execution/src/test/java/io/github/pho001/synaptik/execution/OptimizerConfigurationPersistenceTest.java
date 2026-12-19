package io.github.pho001.synaptik.execution;

import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.training.optimizer.Adam;
import io.github.pho001.synaptik.training.optimizer.AdamW;
import io.github.pho001.synaptik.training.optimizer.Optimizer;
import io.github.pho001.synaptik.training.optimizer.ParameterGroup;
import io.github.pho001.synaptik.training.optimizer.Sgd;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;

import java.nio.file.Path;
import java.util.List;
import java.util.Map;
import java.util.stream.Stream;

import static java.lang.foreign.ValueLayout.JAVA_DOUBLE_UNALIGNED;
import static java.lang.foreign.ValueLayout.JAVA_LONG_UNALIGNED;
import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;

class OptimizerConfigurationPersistenceTest {
    private static final Shape MATRIX = Shape.of(1, 1);
    private static final Shape VECTOR = Shape.of(1);
    private static final TensorDescriptor F64 = new TensorDescriptor(DataType.FLOAT64, MATRIX);
    private static final String WEIGHT = "projection/weight";
    private static final String BIAS = "projection/bias";
    private static final List<String> PARAMETERS = List.of(BIAS, WEIGHT);

    @TempDir
    Path directory;

    private static Stream<Arguments> configurations() {
        var groupedAdamW = new AdamW(.25, .75, .5, .5, .25);
        var groupedSgd = new Sgd(.25, .5, .125, 0, true);
        // With x=2, target=2 and both parameters initially 1, the loss is 1 and
        // the gradients for weight and bias are 4 and 2, respectively.
        var sgd = new Configuration(new Sgd(.125, .5, .25, .375, false), groupedAdamW, "optimizer/sgd/step",
                .46875, .7375, Map.of("optimizer/sgd/momentum/" + WEIGHT, 4.25,
                        "optimizer/groups/0/adamw/first/" + BIAS, .5,
                        "optimizer/groups/0/adamw/second/" + BIAS, 2.0));
        var adam = new Configuration(new Adam(.125, .5, .75, .25, .5), groupedSgd, "optimizer/adam/step",
                1 - .125 * 4.5 / 4.75, .203125, Map.of("optimizer/adam/first/" + WEIGHT, 2.25,
                        "optimizer/adam/second/" + WEIGHT, 5.0625,
                        "optimizer/groups/0/sgd/momentum/" + BIAS, 2.125));
        var adamW = new Configuration(new AdamW(.0625, .75, .5, .5, .25), groupedSgd, "optimizer/adamw/step",
                .984375 - .0625 * 4 / 4.5, .203125, Map.of("optimizer/adamw/first/" + WEIGHT, 1.0,
                        "optimizer/adamw/second/" + WEIGHT, 8.0,
                        "optimizer/groups/0/sgd/momentum/" + BIAS, 2.125));
        return Stream.of("xla", "iree").flatMap(backend -> Stream.of(sgd, adam, adamW)
                .map(configuration -> Arguments.of(backend, configuration)));
    }

    @ParameterizedTest(name = "{0}: {1}")
    @MethodSource("configurations")
    void currentCheckpointPreservesOptimizerConfigurationAndExactContinuation(String backend,
                                                                               Configuration configuration)
            throws Exception {
        var model = Model.builder().inputExact(F64).precision(PrecisionPolicy.FLOAT64)
                .named("projection").linear(1, true).build();
        var initial = StateSnapshot.copyOf(model.schema(), Map.of(WEIGHT, value(1).data(),
                BIAS, HostValue.doubles(VECTOR, 1).data()));
        var groups = List.of(new ParameterGroup(List.of(BIAS), configuration.grouped()));
        var firstInputs = List.of(value(2), value(2));
        var nextInputs = List.of(value(3), value(-1));
        var runtimeConfig = RuntimeConfiguration.cpu(backend);
        Path checkpoint = directory.resolve("training.synmodel");
        StateSnapshot saved;
        StateSnapshot expectedNext;
        byte[] expectedLoss;
        try (var runtime = Runtimes.open(runtimeConfig);
             var session = Execution.on(runtime).training(model).initialState(initial)
                     .objective(F64, (prediction, target) -> {
                         var error = prediction.sub(target);
                         return error.mul(error).sum();
                     }).parameters(PARAMETERS).optimizer(configuration.optimizer()).parameterGroups(groups).compile()) {
            assertArrayEquals(new double[]{1}, session.run(firstInputs).toDoubleArray());
            saved = session.snapshot();
            session.save(checkpoint);
            expectedLoss = session.run(nextInputs).toByteArray();
            expectedNext = session.snapshot();
        }

        try (var runtime = Runtimes.open(runtimeConfig);
             var resumed = Execution.on(runtime).load(checkpoint).compileTraining()) {
            // Optimizer records compare both the concrete type and every coefficient.
            assertEquals(configuration.optimizer(), resumed.optimizer());
            assertEquals(PARAMETERS, resumed.parameters());
            assertEquals(groups, resumed.parameterGroups());
            var restored = resumed.snapshot();
            assertFirstStep(model, configuration, restored);
            assertState(saved, restored);
            assertArrayEquals(expectedLoss, resumed.run(nextInputs).toByteArray());
            assertState(expectedNext, resumed.snapshot());
        }
    }

    private static void assertFirstStep(Model model, Configuration configuration, StateSnapshot snapshot) {
        var schema = snapshot.schema();
        assertEquals(model.schema().entries().size() + configuration.slots().size() + 1, schema.entries().size());
        for (var entry : model.schema().entries()) {
            assertEquals(entry, schema.entry(entry.name()));
        }
        assertEquals(configuration.weight(), snapshot.data(WEIGHT).get(JAVA_DOUBLE_UNALIGNED, 0), 1e-12);
        assertEquals(configuration.bias(), snapshot.data(BIAS).get(JAVA_DOUBLE_UNALIGNED, 0), 1e-12);
        var counter = schema.entry(configuration.step());
        assertEquals(StateRole.BUFFER, counter.role());
        assertEquals(new TensorDescriptor(DataType.INT64, Shape.scalar()), counter.descriptor());
        assertEquals(1L, snapshot.data(configuration.step()).get(JAVA_LONG_UNALIGNED, 0));
        configuration.slots().forEach((name, expected) -> {
            var entry = schema.entry(name);
            assertEquals(StateRole.BUFFER, entry.role(), name);
            assertEquals(schema.entry(name.endsWith(WEIGHT) ? WEIGHT : BIAS).descriptor(), entry.descriptor(), name);
            assertEquals(expected.doubleValue(), snapshot.data(name).get(JAVA_DOUBLE_UNALIGNED, 0), 1e-12, name);
        });
    }

    private static void assertState(StateSnapshot expected, StateSnapshot actual) {
        assertEquals(expected.schema(), actual.schema());
        for (var entry : expected.schema().entries()) {
            String name = entry.name();
            assertEquals(-1L, expected.data(name).mismatch(actual.data(name)), name);
        }
    }

    private static HostValue value(double value) { return HostValue.doubles(MATRIX, value); }

    private record Configuration(Optimizer optimizer, Optimizer grouped, String step, double weight, double bias,
                                 Map<String, Double> slots) {
        @Override public String toString() { return optimizer.getClass().getSimpleName(); }
    }
}
