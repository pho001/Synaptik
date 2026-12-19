package io.github.pho001.synaptik.execution;

import io.github.pho001.synaptik.training.optimizer.Sgd;
import io.github.pho001.synaptik.xla.XlaBackend;

import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.initialization.InitializationOptions;
import io.github.pho001.synaptik.nn.initialization.Initializers;
import io.github.pho001.synaptik.nn.layers.recurrent.Recurrent;
import io.github.pho001.synaptik.nn.layers.recurrent.RecurrentInitialState;
import io.github.pho001.synaptik.nn.layers.recurrent.RecurrentOptions;
import io.github.pho001.synaptik.nn.layers.recurrent.SequenceLengths;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.nn.model.ModelBuilder;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.operation.RecurrentDirection;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.lang.foreign.ValueLayout;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.function.Supplier;
import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;

class ReusableLayerExecutionTest {
    private static TensorDescriptor descriptor(long... shape) {
        return new TensorDescriptor(DataType.FLOAT64, Shape.of(shape));
    }

    @Test
    void cellsMatchExistingSingleStepSequencesAndGateResetOracleIncludingFullBackward() {
        try (var runtime = XlaBackend.open()) {
            Execution execution = Execution.on(runtime);
            for (int gates : List.of(1, 3, 4)) {
                Model cell = cell(gates, descriptor(1, 2), 2);
                List<Tensor> inputs = cell.inputDescriptors().stream().map(Tensor::input).toList();
                var targets = new ArrayList<>(inputs);
                targets.add(cell.stateInputs().get("cell/inputWeight"));
                targets.add(cell.stateInputs().get("cell/hiddenWeight"));
                targets.add(cell.stateInputs().get("cell/bias"));
                var arrays = new ArrayList<double[]>();
                arrays.add(new double[]{.2, -.35});
                arrays.add(new double[]{.4, -.25});
                if (gates == 4) arrays.add(new double[]{.125, -.3});
                arrays.add(sequence(gates * 4, .07));
                // Off-diagonal hidden coupling distinguishes reset-after from reset-before GRU.
                arrays.add(sequence(gates * 4, -.045));
                arrays.add(sequence(gates * 2, .03));
                Map<Tensor, HostValue> bindings = bind(targets, arrays);
                List<Tensor> outputs = cell.forward(inputs);
                assertEquals(gates == 4 ? 2 : 1, outputs.size());
                int parameters = gates == 4 ? 3 : 2;
                Supplier<double[]> oracle = () -> step(gates, arrays.get(0), arrays.get(1),
                        gates == 4 ? arrays.get(2) : new double[2], arrays.get(parameters),
                        arrays.get(parameters + 1), arrays.get(parameters + 2));
                double[] expected = oracle.get();
                assertArrayEquals(Arrays.copyOfRange(expected, 0, 2), execution.compute(outputs.getFirst(), bindings).toDoubleArray(), 1e-12);
                if (gates == 4) assertArrayEquals(Arrays.copyOfRange(expected, 2, 4), execution.compute(outputs.get(1), bindings).toDoubleArray(), 1e-12);
                Tensor objective = sum(outputs);
                assertGradients(execution, objective, targets, bindings, arrays, oracle);

                var options = new RecurrentOptions(2, RecurrentDirection.FORWARD, RecurrentInitialState.INPUT, SequenceLengths.FULL);
                ModelBuilder builder = Model.builder().input(descriptor(1, 1, 2)).precision(PrecisionPolicy.FLOAT64);
                switch (gates) {
                    case 1 -> builder.rnn(options);
                    case 3 -> builder.gru(options);
                    case 4 -> builder.lstm(options);
                }
                Model sequence = builder.build();
                List<Tensor> sequenceInputs = sequence.inputDescriptors().stream().map(Tensor::input).toList();
                var sequenceTargets = new ArrayList<>(sequenceInputs);
                sequenceTargets.add(sequence.stateInputs().get("layers/0/inputWeight"));
                sequenceTargets.add(sequence.stateInputs().get("layers/0/hiddenWeight"));
                sequenceTargets.add(sequence.stateInputs().get("layers/0/bias"));
                assertArrayEquals(Arrays.copyOfRange(expected, 0, 2), execution.compute(sequence.forward(sequenceInputs).getFirst(),
                        bind(sequenceTargets, arrays)).toDoubleArray(), 1e-12);
            }
        }
    }

    @Test
    void bidirectionalScansAlignValidPrefixesReturnBothFinalStatesAndMaskNonfinitePadding() {
        try (var runtime = XlaBackend.open()) {
            Execution execution = Execution.on(runtime);
            for (int gates : List.of(1, 3, 4)) {
                Model model = bidirectional(gates, RecurrentInitialState.INPUT, SequenceLengths.SHARED_INPUT);
                List<Tensor> inputs = model.inputDescriptors().stream().map(Tensor::input).toList();
                var targets = new ArrayList<Tensor>();
                targets.add(inputs.getFirst());
                targets.addAll(inputs.subList(2, inputs.size()));
                for (String direction : List.of("forward", "reverse")) {
                    for (String parameter : List.of("inputWeight", "hiddenWeight", "bias")) {
                        targets.add(model.stateInputs().get("encoder/" + direction + "/" + parameter));
                    }
                }
                var arrays = new ArrayList<double[]>();
                arrays.add(new double[]{.2, Double.NaN, -.4, Double.POSITIVE_INFINITY, Double.NaN, Double.NaN});
                arrays.add(new double[]{.3, -.2});
                if (gates == 4) arrays.add(new double[]{-.125, .4});
                arrays.add(new double[]{-.35, .25});
                if (gates == 4) arrays.add(new double[]{.5, -.45});
                arrays.add(sequence(gates, .17)); arrays.add(sequence(gates, -.11)); arrays.add(sequence(gates, .035));
                arrays.add(sequence(gates, -.13)); arrays.add(sequence(gates, .09)); arrays.add(sequence(gates, -.025));
                Map<Tensor, HostValue> bindings = bind(targets, arrays);
                bindings.put(inputs.get(1), HostValue.longs(Shape.of(2), 2, 0));
                List<Tensor> outputs = model.forward(inputs);
                assertEquals(gates == 4 ? 5 : 3, outputs.size());
                Supplier<double[]> oracle = () -> bidirectionalOracle(gates, arrays);
                double[] expected = oracle.get();
                int offset = 0;
                for (Tensor output : outputs) {
                    int count = Math.toIntExact(output.descriptor().shape().elementCount());
                    assertArrayEquals(Arrays.copyOfRange(expected, offset, offset + count),
                            execution.compute(output, bindings).toDoubleArray(), 1e-12, "gates=" + gates + " port=" + offset);
                    offset += count;
                }
                assertGradients(execution, sum(outputs), targets, bindings, arrays, oracle);
            }
        }
    }

    @Test
    void implicitZeroInitialStatesMatchExplicitZerosForAllValidBidirectionalFamilies() {
        try (var runtime = XlaBackend.open()) {
            Execution execution = Execution.on(runtime);
            for (int gates : List.of(1, 3, 4)) {
                Model zero = bidirectional(gates, RecurrentInitialState.ZERO, SequenceLengths.FULL);
                Model explicit = bidirectional(gates, RecurrentInitialState.INPUT, SequenceLengths.FULL);
                List<Tensor> zeroInputs = zero.inputDescriptors().stream().map(Tensor::input).toList();
                List<Tensor> explicitInputs = explicit.inputDescriptors().stream().map(Tensor::input).toList();
                var z = new LinkedHashMap<Tensor, HostValue>();
                var e = new LinkedHashMap<Tensor, HostValue>();
                HostValue data = HostValue.doubles(Shape.of(3, 2, 1), .2, -.1, .3, .4, -.2, .5);
                z.put(zeroInputs.getFirst(), data); e.put(explicitInputs.getFirst(), data);
                for (Tensor input : explicitInputs.subList(1, explicitInputs.size())) e.put(input, HostValue.doubles(Shape.of(2, 1), 0, 0));
                for (String name : zero.parameters()) {
                    Tensor a = zero.stateInputs().get(name), b = explicit.stateInputs().get(name);
                    HostValue value = HostValue.doubles(a.descriptor().shape(), sequence(Math.toIntExact(a.descriptor().shape().elementCount()), .07));
                    z.put(a, value); e.put(b, value);
                }
                List<Tensor> zo = zero.forward(zeroInputs), eo = explicit.forward(explicitInputs);
                for (int i = 0; i < zo.size(); i++) assertArrayEquals(execution.compute(zo.get(i), z).toDoubleArray(),
                        execution.compute(eo.get(i), e).toDoubleArray(), 1e-12);
            }
        }
    }

    @Test
    void sharedLinearModelAccumulatesOneParameterGradientAndTrainsWithoutDuplicatingState() {
        var descriptor = descriptor(1, 1);
        Model block = Model.builder().input(descriptor).precision(PrecisionPolicy.FLOAT64).seed(3)
                .weights((in, out) -> Initializers.constant(2)).biases(Initializers.ones())
                .named("projection").linear(1).build();
        Model model = Model.builder().input(descriptor).precision(PrecisionPolicy.FLOAT64)
                .then("first", block).then("second", block).build();
        assertEquals(2, model.parameters().size());
        try (var runtime = XlaBackend.open()) {
            Execution execution = Execution.on(runtime);
            Tensor input = Tensor.input(descriptor);
            Tensor weight = block.stateInputs().get("projection/weight"), bias = block.stateInputs().get("projection/bias");
            var bindings = Map.of(input, HostValue.doubles(Shape.of(1, 1), 3),
                    weight, HostValue.doubles(Shape.of(1, 1), 2), bias, HostValue.doubles(Shape.of(1), 1));
            Tensor output = model.forward(input);
            assertEquals(15, execution.compute(output, bindings).toDoubleArray()[0], 0);
            var gradients = execution.backward(output.sum(), List.of(weight, bias, input), bindings).gradients();
            assertEquals(13, gradients.get(0).toDoubleArray()[0], 0);
            assertEquals(3, gradients.get(1).toDoubleArray()[0], 0);
            assertEquals(4, gradients.get(2).toDoubleArray()[0], 0);
            try (var session = execution.training(model).objective(descriptor, (prediction, target) -> prediction.sub(target).sum())
                    .optimizer(new Sgd(.01)).compile()) {
                assertEquals(15, session.run(List.of(HostValue.doubles(Shape.of(1, 1), 3), HostValue.doubles(Shape.of(1, 1), 0))).toDoubleArray()[0], 1e-12);
                String weightName = model.stateInputs().entrySet().stream().filter(entry -> entry.getValue() == weight).findFirst().orElseThrow().getKey();
                assertEquals(1.87, HostValue.copyOf(descriptor,
                        session.modelSnapshot().data(weightName).toArray(ValueLayout.JAVA_BYTE)).toDoubleArray()[0], 1e-12);
            }
        }
    }

    @Test
    void recurrentCellTrainsThroughRuntimeHiddenInputWithExistingSession() {
        Model model = Recurrent.gruCell("cell", descriptor(1, 2), 2, PrecisionPolicy.FLOAT64,
                new InitializationOptions(1, (in, out) -> Initializers.constant(.2), Initializers.constant(.1)));
        try (var runtime = XlaBackend.open();
             var session = Execution.on(runtime).training(model).objective(descriptor(1, 2),
                     (prediction, target) -> prediction.sub(target).sum()).optimizer(new Sgd(.01)).compile()) {
            byte[] before = session.modelSnapshot().data("cell/inputWeight").toArray(ValueLayout.JAVA_BYTE);
            session.run(List.of(HostValue.doubles(Shape.of(1, 2), .3, -.2),
                    HostValue.doubles(Shape.of(1, 2), .4, -.1), HostValue.doubles(Shape.of(1, 2), 0, 0)));
            assertFalse(Arrays.equals(before, session.modelSnapshot().data("cell/inputWeight").toArray(ValueLayout.JAVA_BYTE)));
        }
    }

    private static Model cell(int gates, TensorDescriptor input, long hidden) {
        return switch (gates) {
            case 1 -> Recurrent.rnnCell("cell", input, hidden, PrecisionPolicy.FLOAT64, InitializationOptions.defaults(3));
            case 3 -> Recurrent.gruCell("cell", input, hidden, PrecisionPolicy.FLOAT64, InitializationOptions.defaults(3));
            case 4 -> Recurrent.lstmCell("cell", input, hidden, PrecisionPolicy.FLOAT64, InitializationOptions.defaults(3));
            default -> throw new IllegalArgumentException();
        };
    }

    private static Model bidirectional(int gates, RecurrentInitialState initial, SequenceLengths lengths) {
        var options = InitializationOptions.defaults(7);
        return switch (gates) {
            case 1 -> Recurrent.bidirectionalRnn("encoder", descriptor(3, 2, 1), 1, initial, lengths, PrecisionPolicy.FLOAT64, options);
            case 3 -> Recurrent.bidirectionalGru("encoder", descriptor(3, 2, 1), 1, initial, lengths, PrecisionPolicy.FLOAT64, options);
            case 4 -> Recurrent.bidirectionalLstm("encoder", descriptor(3, 2, 1), 1, initial, lengths, PrecisionPolicy.FLOAT64, options);
            default -> throw new IllegalArgumentException();
        };
    }

    private static Map<Tensor, HostValue> bind(List<Tensor> targets, List<double[]> arrays) {
        var bindings = new LinkedHashMap<Tensor, HostValue>();
        for (int i = 0; i < targets.size(); i++) bindings.put(targets.get(i), HostValue.doubles(targets.get(i).descriptor().shape(), arrays.get(i)));
        return bindings;
    }

    private static Tensor sum(List<Tensor> outputs) {
        Tensor result = outputs.getFirst().sum();
        for (int i = 1; i < outputs.size(); i++) result = result.add(outputs.get(i).sum());
        return result;
    }

    private static void assertGradients(Execution execution, Tensor objective, List<Tensor> targets,
                                        Map<Tensor, HostValue> bindings, List<double[]> arrays, Supplier<double[]> oracle) {
        var gradients = execution.backward(objective, targets, bindings).gradients();
        for (int i = 0; i < targets.size(); i++) {
            double[] expected = new double[arrays.get(i).length];
            for (int j = 0; j < expected.length; j++) {
                double old = arrays.get(i)[j];
                if (!Double.isFinite(old)) {
                    // Nonfinite padding is semantically absent, so its derivative is exactly zero.
                    expected[j] = 0;
                    continue;
                }
                arrays.get(i)[j] = old + 1e-5;
                double plus = Arrays.stream(oracle.get()).sum();
                arrays.get(i)[j] = old - 1e-5;
                double minus = Arrays.stream(oracle.get()).sum();
                arrays.get(i)[j] = old;
                expected[j] = (plus - minus) / 2e-5;
            }
            assertArrayEquals(expected, gradients.get(i).toDoubleArray(), 3e-9, "gradient target=" + i);
        }
    }

    /** Independent reset-after GRU and IFGO LSTM host arithmetic; h/c are separate arrays. */
    private static double[] step(int gates, double[] x, double[] h, double[] c, double[] w, double[] u, double[] bias) {
        int hidden = h.length, features = x.length;
        double[] a = bias.clone(), b = new double[gates * hidden];
        for (int row = 0; row < a.length; row++) {
            for (int i = 0; i < features; i++) a[row] += w[row * features + i] * x[i];
            for (int i = 0; i < hidden; i++) b[row] += u[row * hidden + i] * h[i];
        }
        double[] result = new double[hidden * (gates == 4 ? 2 : 1)];
        for (int i = 0; i < hidden; i++) {
            if (gates == 1) result[i] = Math.tanh(a[i] + b[i]);
            else if (gates == 3) {
                double reset = sigmoid(a[i] + b[i]), update = sigmoid(a[hidden + i] + b[hidden + i]);
                double candidate = Math.tanh(a[2 * hidden + i] + reset * b[2 * hidden + i]);
                result[i] = candidate + update * (h[i] - candidate);
            } else {
                result[hidden + i] = sigmoid(a[hidden + i] + b[hidden + i]) * c[i]
                        + sigmoid(a[i] + b[i]) * Math.tanh(a[2 * hidden + i] + b[2 * hidden + i]);
                result[i] = sigmoid(a[3 * hidden + i] + b[3 * hidden + i]) * Math.tanh(result[hidden + i]);
            }
        }
        return result;
    }

    private static double[] bidirectionalOracle(int gates, List<double[]> arrays) {
        int states = gates == 4 ? 2 : 1;
        double[] result = new double[12 + 4 * states];
        int parameters = 1 + 2 * states;
        for (int direction = 0; direction < 2; direction++) for (int batch = 0; batch < 2; batch++) {
            double h = arrays.get(1 + direction * states)[batch];
            double c = gates == 4 ? arrays.get(2 + direction * states)[batch] : 0;
            int length = batch == 0 ? 2 : 0;
            for (int index = 0; index < length; index++) {
                int time = direction == 0 ? index : length - 1 - index;
                double[] next = step(gates, new double[]{arrays.get(0)[time * 2 + batch]}, new double[]{h}, new double[]{c},
                        arrays.get(parameters + direction * 3), arrays.get(parameters + direction * 3 + 1), arrays.get(parameters + direction * 3 + 2));
                h = next[0];
                if (gates == 4) c = next[1];
                result[time * 4 + batch * 2 + direction] = h;
            }
            result[12 + direction * states * 2 + batch] = h;
            if (gates == 4) result[12 + direction * states * 2 + 2 + batch] = c;
        }
        return result;
    }

    private static double sigmoid(double x) { return 1 / (1 + Math.exp(-x)); }
    private static double[] sequence(int size, double scale) {
        double[] result = new double[size];
        for (int i = 0; i < size; i++) result[i] = (i % 2 == 0 ? 1 : -1) * (i + 1) * scale;
        return result;
    }
}
