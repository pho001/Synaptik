package io.github.pho001.synaptik.extensions.onnx;

import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelProgram;
import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.graph.capture.CaptureRequest;
import io.github.pho001.synaptik.graph.capture.StateCapture;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Shape;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.Optional;

import static io.github.pho001.synaptik.extensions.onnx.FunctionalOptimizers.MomentumMode.NESTEROV;
import static io.github.pho001.synaptik.extensions.onnx.FunctionalOptimizers.MomentumMode.STANDARD;
import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

class FunctionalOptimizersTest {
    private static final Shape SCALAR = Shape.scalar();
    private static final Shape VECTOR = Shape.of(2);
    private static final double RATE = 0.1250000001;
    private static final float EPSILON = 1e-6f;

    @TempDir Path directory;

    @Test void mixedTuplesBroadcastAndApplyEachLawAtZeroAndAtALaterStep() throws Exception {
        var values = List.of(HostValue.doubles(SCALAR, RATE), HostValue.longs(SCALAR, 0),
                HostValue.floats(VECTOR, 3, -1), HostValue.floats(SCALAR, -0.5f),
                HostValue.floats(VECTOR, 0.75f, -0.5f), HostValue.floats(VECTOR, 4, 0.25f),
                HostValue.doubles(VECTOR, -4, 2), HostValue.doubles(SCALAR, 0.75),
                HostValue.doubles(VECTOR, -0.5, 0.3), HostValue.doubles(VECTOR, 2, 0.9));
        var inputs = values.stream().map(value -> Tensor.input(value.descriptor())).toList();
        var rate = inputs.get(0);
        var step = inputs.get(1);
        var history = List.of(new FunctionalOptimizers.Input(inputs.get(2), inputs.get(3), inputs.get(5)),
                new FunctionalOptimizers.Input(inputs.get(6), inputs.get(7), inputs.get(9)));
        var velocity = List.of(new FunctionalOptimizers.Input(inputs.get(2), inputs.get(3), inputs.get(4)),
                new FunctionalOptimizers.Input(inputs.get(6), inputs.get(7), inputs.get(8)));
        var moments = List.of(new FunctionalOptimizers.AdamInput(inputs.get(2), inputs.get(3), inputs.get(4), inputs.get(5)),
                new FunctionalOptimizers.AdamInput(inputs.get(6), inputs.get(7), inputs.get(8), inputs.get(9)));
        var ada = new FunctionalOptimizers.Adagrad(0.25, 0.125, 0.125).apply(rate, step, history);
        var adam = new FunctionalOptimizers.Adam(0.5, 0.75, 0.125, 0.125, 0.25).apply(rate, step, moments);
        var standard = new FunctionalOptimizers.Momentum(0.5, 0.25, 0.125, STANDARD).apply(rate, step, velocity);
        var nesterov = new FunctionalOptimizers.Momentum(0.5, 0.25, 0.125, NESTEROV).apply(rate, step, velocity);
        var outputs = new ArrayList<Tensor>();
        for (int i = 0; i < 2; i++) {
            outputs.addAll(List.of(ada.get(i).parameter(), ada.get(i).history(), adam.get(i).parameter(),
                    adam.get(i).firstMoment(), adam.get(i).secondMoment(), standard.get(i).parameter(),
                    standard.get(i).history(), nesterov.get(i).parameter()));
        }
        // Also publish the Nesterov velocity: changing the direction must not change the history.
        outputs.add(nesterov.get(0).history());
        outputs.add(nesterov.get(1).history());
        var artifact = persisted("mixed", inputs, outputs);
        for (var provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider));
                 var session = Execution.on(runtime).load(artifact).compileInference()) {
                for (long iteration : new long[]{0, 3}) {
                    var arguments = new ArrayList<>(values);
                    arguments.set(1, HostValue.longs(SCALAR, iteration));
                    var result = session.run(arguments);
                    assertMixed(result, 0, DataType.FLOAT32, (float) RATE, iteration,
                            new double[]{3, -1}, -0.5, new double[]{0.75, -0.5}, new double[]{4, 0.25});
                    assertMixed(result, 1, DataType.FLOAT64, RATE, iteration,
                            new double[]{-4, 2}, 0.75, new double[]{-0.5, 0.3}, new double[]{2, 0.9});
                }
            }
        }
    }

    @Test void binary32EpsilonRetainsItsExactValueInDoubleArithmetic() throws Exception {
        var values = List.of(HostValue.floats(SCALAR, 0.125f), HostValue.longs(SCALAR, 0),
                HostValue.doubles(VECTOR, 2, 2), HostValue.doubles(VECTOR, 0, 1e-8), HostValue.doubles(VECTOR, 0, 0));
        var inputs = values.stream().map(value -> Tensor.input(value.descriptor())).toList();
        var ada = new FunctionalOptimizers.Adagrad(0, EPSILON, 0).apply(inputs.get(0), inputs.get(1),
                List.of(new FunctionalOptimizers.Input(inputs.get(2), inputs.get(3), inputs.get(4)))).getFirst();
        var adam = new FunctionalOptimizers.Adam(0.9f, 0.999f, EPSILON, 0, 0).apply(inputs.get(0), inputs.get(1),
                List.of(new FunctionalOptimizers.AdamInput(inputs.get(2), inputs.get(3), inputs.get(4), inputs.get(4)))).getFirst();
        var artifact = persisted("epsilon", inputs, List.of(ada.parameter(), adam.parameter()));
        for (var provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider));
                 var session = Execution.on(runtime).load(artifact).compileInference()) {
                var result = session.run(values);
                double adaExpected = 2 - 0.125 * 1e-8 / (1e-8 + EPSILON);
                double adamExpected = 2 - 0.125 * (1 - (double) 0.9f) * 1e-8 / (Math.sqrt(1 - (double) 0.999f) * 1e-8 + EPSILON);
                assertArrayEquals(new double[]{2, adaExpected}, result.get(0).toDoubleArray(), 1e-13);
                assertArrayEquals(new double[]{2, adamExpected}, result.get(1).toDoubleArray(), 1e-13);
            }
        }
    }

    @Test void rejectsMismatchesWithinTuplesAndNonscalarControls() {
        var fp32 = Tensor.input(DataType.FLOAT32, SCALAR);
        var fp64 = Tensor.input(DataType.FLOAT64, SCALAR);
        var step = Tensor.input(DataType.INT64, SCALAR);
        assertThrows(IllegalArgumentException.class, () -> new FunctionalOptimizers.Input(fp32, fp64, fp32));
        assertThrows(IllegalArgumentException.class, () -> new FunctionalOptimizers.AdamInput(fp64, fp64, fp64, fp32));
        var law = new FunctionalOptimizers.Adagrad(0, EPSILON, 0);
        var inputs = List.of(new FunctionalOptimizers.Input(fp32, fp32, fp32));
        assertThrows(IllegalArgumentException.class, () -> law.apply(Tensor.input(DataType.FLOAT32, VECTOR), step, inputs));
        assertThrows(IllegalArgumentException.class, () -> law.apply(fp32, fp64, inputs));
    }

    private static void assertMixed(List<HostValue> result, int tuple, DataType dtype, double rate, long step,
                                    double[] parameter, double gradient, double[] moment, double[] square) {
        // Independent scalar expectations, in the same named publications as the graph.
        var expected = new double[8][2];
        for (int j = 0; j < 2; j++) {
            double x = parameter[j], g = gradient + x / 8;
            double sum = square[j] + g * g;
            double first = (moment[j] + g) / 2;
            double second = (3 * square[j] + g * g) / 4;
            double bias = step == 0 ? 1 : Math.sqrt(1 - Math.pow(0.75, step)) / (1 - Math.pow(0.5, step));
            double velocity = moment[j] / 2 + (step == 0 ? g : g / 4);
            expected[0][j] = x - rate * g / ((1 + step / 4.0) * (Math.sqrt(sum) + 0.125));
            expected[1][j] = sum;
            expected[2][j] = 0.75 * (x - rate * bias * first / (Math.sqrt(second) + 0.125));
            expected[3][j] = first;
            expected[4][j] = second;
            expected[5][j] = x - rate * velocity;
            expected[6][j] = velocity;
            expected[7][j] = x - rate * (g + velocity / 2);
        }
        for (int i = 0; i < expected.length; i++) assertVector(result.get(8 * tuple + i), dtype, expected[i]);
        assertVector(result.get(16 + tuple), dtype, expected[6]);
    }

    private static void assertVector(HostValue actual, DataType dtype, double[] expected) {
        assertEquals(dtype, actual.descriptor().dataType());
        assertEquals(VECTOR, actual.descriptor().shape());
        if (dtype == DataType.FLOAT32) {
            assertArrayEquals(new float[]{(float) expected[0], (float) expected[1]}, actual.toFloatArray(), 5e-7f);
        } else {
            assertArrayEquals(expected, actual.toDoubleArray(), 1e-13);
        }
    }

    private ModelArtifact persisted(String name, List<Tensor> inputs, List<Tensor> outputs) throws Exception {
        var schema = new StateSchema(List.of());
        var graph = StateCapture.capture(CaptureRequest.forward(outputs).withInputs(inputs), schema, Map.of(), Map.of());
        var artifact = new ModelArtifact(new ModelProgram(graph, Optional.empty(), Map.of()), StateSnapshot.of(schema, Map.of()));
        var path = directory.resolve(name + ".synmodel");
        Artifacts.save(path, artifact);
        return Artifacts.load(path);
    }
}
