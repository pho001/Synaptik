package io.github.pho001.synaptik.execution;

import io.github.pho001.synaptik.xla.XlaBackend;

import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.initialization.InitializationOptions;
import io.github.pho001.synaptik.nn.initialization.Initializers;
import io.github.pho001.synaptik.nn.layers.transformer.Attention;
import io.github.pho001.synaptik.nn.layers.transformer.FeedForward;
import io.github.pho001.synaptik.nn.model.ForwardMode;
import io.github.pho001.synaptik.nn.model.ForwardResult;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.tensor.GraphRngState;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.shape.DynamicDimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Test;
import static java.lang.foreign.ValueLayout.JAVA_BYTE;
import static org.junit.jupiter.api.Assertions.*;

class FluentTransformerExecutionTest {
    @Test void maskedMultilayerFluentExecutionIsCausalAndSanitizesPaddingBeforeBackward() {
        Model model = Model.builder().input(DataType.FLOAT64, 1, 3, 4)
                .input("valid", descriptor(DataType.BOOL, 1, 3)).seed(71)
                .learnedPositions(8, "valid")
                .transformerEncoder(2, 7, options -> options.causal(true).paddingMask(true).rotary(true), "valid")
                .transformerDecoder(2, 9, options -> options.paddingMask(true), "valid")
                .feedForward(6, FeedForward.Activation.SWIGLU).build();
        List<Tensor> inputs = inputs(model);
        Tensor output = model.forward(inputs).getFirst();
        var gradient = output.mul(output).sum().backward();
        var bindings = state(model);
        bindings.put(inputs.get(0), HostValue.doubles(Shape.of(1, 3, 4),
                .2, -.4, .7, .1, .8, -.2, .4, -.9, Double.NaN, Double.NaN, Double.NaN, Double.NaN));
        bindings.put(inputs.get(1), mask(Shape.of(1, 3), (byte) 1, (byte) 1, (byte) 0));
        try (var runtime = XlaBackend.open()) {
            Execution execution = Execution.on(runtime);
            var roots = new ArrayList<Tensor>();
            roots.add(output); roots.add(gradient.get(inputs.getFirst()));
            for (String name : model.parameters()) roots.add(gradient.get(model.stateInputs().get(name)));
            var actual = execution.compute(roots, bindings);
            for (HostValue value : actual) for (double lane : value.toDoubleArray()) assertTrue(Double.isFinite(lane));
            for (int lane = 8; lane < 12; lane++) {
                assertEquals(0, actual.get(0).toDoubleArray()[lane], 0);
                assertEquals(0, actual.get(1).toDoubleArray()[lane], 0);
            }
            bindings.put(inputs.get(0), HostValue.doubles(Shape.of(1, 3, 4),
                    .2, -.4, .7, .1, -13, 8, 5, 2, Double.NaN, Double.NaN, Double.NaN, Double.NaN));
            double[] changedFuture = execution.compute(output, bindings).toDoubleArray();
            assertArrayEquals(Arrays.copyOf(actual.getFirst().toDoubleArray(), 4), Arrays.copyOf(changedFuture, 4), 1e-12);
            assertFalse(Arrays.equals(Arrays.copyOfRange(actual.getFirst().toDoubleArray(), 4, 8),
                    Arrays.copyOfRange(changedFuture, 4, 8)));
        }
    }

    @Test void namedCrossMemoryHasIndependentLengthsAndTrueNativeGradients() {
        Model model = Model.builder().input(DataType.FLOAT64, 1, 2, 4)
                .input("memory", descriptor(DataType.FLOAT64, 1, 3, 3))
                .input("queryValid", descriptor(DataType.BOOL, 1, 2))
                .input("memoryValid", descriptor(DataType.BOOL, 1, 3)).seed(19)
                .transformerDecoder(2, 7, "memory", options -> options.paddingMask(true), "queryValid", "memoryValid")
                .transformerDecoder(2, 6, "memory", options -> options.paddingMask(true), "queryValid", "memoryValid").build();
        List<Tensor> inputs = inputs(model);
        Tensor output = model.forward(inputs).getFirst();
        Tensor objective = output.mul(output).sum();
        Tensor memoryGradient = objective.backward().get(inputs.get(1));
        var bindings = state(model);
        bindings.put(inputs.get(0), HostValue.doubles(Shape.of(1, 2, 4),
                .3, -.2, .6, -.7, Double.NaN, Double.NaN, Double.NaN, Double.NaN));
        double[] memory = {.2, -.5, .8, -.3, .4, .1, Double.NaN, Double.NaN, Double.NaN};
        bindings.put(inputs.get(1), HostValue.doubles(Shape.of(1, 3, 3), memory));
        bindings.put(inputs.get(2), mask(Shape.of(1, 2), (byte) 1, (byte) 0));
        bindings.put(inputs.get(3), mask(Shape.of(1, 3), (byte) 1, (byte) 1, (byte) 0));
        try (var runtime = XlaBackend.open()) {
            Execution execution = Execution.on(runtime);
            double[] actual = execution.compute(memoryGradient, bindings).toDoubleArray();
            assertTrue(Arrays.stream(actual, 0, 6).anyMatch(value -> Math.abs(value) > 1e-6));
            for (int lane = 0; lane < 6; lane++) {
                double original = memory[lane], epsilon = 1e-5;
                memory[lane] = original + epsilon;
                bindings.put(inputs.get(1), HostValue.doubles(Shape.of(1, 3, 3), memory));
                double plus = execution.compute(objective, bindings).toDoubleArray()[0];
                memory[lane] = original - epsilon;
                bindings.put(inputs.get(1), HostValue.doubles(Shape.of(1, 3, 3), memory));
                double minus = execution.compute(objective, bindings).toDoubleArray()[0];
                memory[lane] = original;
                assertEquals((plus - minus) / (2 * epsilon), actual[lane], 2e-5);
            }
            for (int lane = 6; lane < 9; lane++) assertEquals(0, actual[lane], 0);
            bindings.put(inputs.get(3), mask(Shape.of(1, 3), (byte) 0, (byte) 0, (byte) 0));
            Arrays.fill(memory, Double.NaN);
            bindings.put(inputs.get(1), HostValue.doubles(Shape.of(1, 3, 3), memory));
            var empty = execution.compute(List.of(output, memoryGradient), bindings);
            for (double lane : empty.getFirst().toDoubleArray()) assertTrue(Double.isFinite(lane));
            for (double lane : empty.get(1).toDoubleArray()) assertEquals(0, lane, 0);
            assertTrue(Arrays.stream(empty.getFirst().toDoubleArray(), 0, 4).anyMatch(value -> value != 0));
        }
    }

    @Test void sharedMultiInputStateUsesLatestBufferAndRngWithoutRewritingEarlierActivations() {
        var input = descriptor(DataType.FLOAT64, 32);
        Tensor p = Tensor.input(DataType.FLOAT64, Shape.scalar());
        Tensor offset = Tensor.input(DataType.FLOAT64, Shape.scalar());
        Tensor rng = Tensor.input(DataType.INT64, Shape.of(2));
        var schema = new StateSchema(List.of(new StateEntry("p", StateRole.PARAMETER, p.descriptor()),
                new StateEntry("offset", StateRole.BUFFER, offset.descriptor()),
                new StateEntry("rng", StateRole.RNG, rng.descriptor())));
        Model block = Model.define(PrecisionPolicy.FLOAT64, List.of(input, input), schema,
                Map.of("p", p, "offset", offset, "rng", rng),
                Map.of("p", new Model.Initialization(Initializers.constant(2), 0),
                        "offset", new Model.Initialization(Initializers.constant(1), 0),
                        "rng", new Model.Initialization(Initializers.rng(), 97)),
                (values, state, mode) -> {
                    Tensor value = values.getFirst().mul(state.get("p")).add(state.get("offset")).mul(values.get(1));
                    if (mode == ForwardMode.INFERENCE) return ForwardResult.of(value);
                    var dropped = value.dropout(.5, GraphRngState.fromTensor(state.get("rng")));
                    return new ForwardResult(List.of(dropped.output()), Map.of("rng", dropped.nextState().tensor(),
                            "offset", state.get("offset").add(ScalarValue.float64(1))));
                }).withTrainableParameters(List.of());
        Model model = Model.builder().input(input).input("side", input)
                .then("first", block, "side").then("second", block, "side").build();
        List<Tensor> inputs = inputs(model);
        ForwardResult training = model.forward(inputs, ForwardMode.TRAINING);
        var bindings = state(model);
        double[] x = new double[32], side = new double[32]; Arrays.fill(x, 3); Arrays.fill(side, 2);
        bindings.put(inputs.get(0), HostValue.doubles(Shape.of(32), x));
        bindings.put(inputs.get(1), HostValue.doubles(Shape.of(32), side));
        Tensor derivative = training.output().sum().backward().get(p);
        try (var runtime = XlaBackend.open()) {
            Execution execution = Execution.on(runtime);
            var actual = execution.compute(List.of(training.output(), training.updates().get("first/rng"),
                    training.updates().get("first/offset"), derivative), bindings);
            assertArrayEquals(new long[]{97, 64}, actual.get(1).toLongArray());
            assertArrayEquals(new double[]{3}, actual.get(2).toDoubleArray());
            int survivingBoth = 0, survivingSecondOnly = 0;
            for (double lane : actual.getFirst().toDoubleArray()) {
                // d1=(3*2+1)*2*{0,2}; d2=(d1*2+2)*2*{0,2}.
                assertTrue(lane == 0 || lane == 8 || lane == 232, "unexpected shared-state output " + lane);
                if (lane == 232) survivingBoth++;
                if (lane == 8) survivingSecondOnly++;
            }
            assertTrue(survivingBoth > 0);
            assertTrue(survivingSecondOnly > 0);
            assertEquals(208.0 * survivingBoth, actual.get(3).toDoubleArray()[0], 0);
            ForwardResult inference = model.forward(inputs, ForwardMode.INFERENCE);
            assertTrue(inference.updates().isEmpty());
            for (double lane : execution.compute(inference.output(), bindings).toDoubleArray()) assertEquals(58, lane, 0);
        }
        assertTrue(model.trainableParameters().isEmpty());
        assertEquals(1, model.parameters().size());
    }

    @Test void finalPrecisionAndInitializerConfigurationDriveNativeSwiGluMath() {
        var builder = Model.builder().input(DataType.FLOAT32, 1, 2)
                .named("ff").feedForward(1, options -> options.activation(FeedForward.Activation.SWIGLU));
        Model model = builder.seed(89).precision(PrecisionPolicy.FLOAT64)
                .weights((in, out) -> Initializers.constant(.25)).biases(Initializers.constant(.5))
                .weights("ff", (in, out) -> Initializers.constant(.75)).build();
        Tensor x = Tensor.input(model.inputDescriptors().getFirst());
        Tensor output = model.forward(x);
        var bindings = state(model);
        bindings.put(x, HostValue.floats(Shape.of(1, 2), 1, 2));
        try (var runtime = XlaBackend.open()) {
            double v = 2.75;
            double expected = .75 * v * v / (1 + Math.exp(-v)) + .5;
            assertEquals(DataType.FLOAT64, output.descriptor().dataType());
            assertArrayEquals(new double[]{expected, expected}, Execution.on(runtime).compute(output, bindings).toDoubleArray(), 1e-12);
        }
    }

    @Test void fluentCrossAttentionUsesFinalSeedAndKeepsNamedKeysValuesAndMasksDistinct() {
        var builder = Model.builder().input(DataType.FLOAT64, 1, 2, 1).seed(1)
                .input("keys", descriptor(DataType.FLOAT64, 1, 3, 1))
                .input("values", descriptor(DataType.FLOAT64, 1, 3, 1))
                .input("queryValid", descriptor(DataType.BOOL, 1, 2))
                .input("keyValid", descriptor(DataType.BOOL, 1, 3))
                .named("cross").crossAttention(1, "keys", "values", options -> {
                    double weight = (options.initialization().seed() & 255) / 256.0 + .25;
                    return options.bias(false).mask(Attention.Mask.PADDING).initialization(
                            new InitializationOptions(options.initialization().seed(),
                                    (in, out) -> Initializers.constant(weight), Initializers.zeros()));
                }, "queryValid", "keyValid");
        Model model = builder.seed(97).precision(PrecisionPolicy.FLOAT64).build();
        List<Tensor> inputs = inputs(model);
        Tensor output = model.forward(inputs).getFirst();
        Tensor derivative = output.sum().backward().get(inputs.get(2));
        var bindings = state(model);
        bindings.put(inputs.get(0), HostValue.doubles(Shape.of(1, 2, 1), .3, Double.NaN));
        bindings.put(inputs.get(1), HostValue.doubles(Shape.of(1, 3, 1), .1, .8, Double.NaN));
        bindings.put(inputs.get(2), HostValue.doubles(Shape.of(1, 3, 1), .4, -.2, Double.NaN));
        bindings.put(inputs.get(3), mask(Shape.of(1, 2), (byte) 1, (byte) 0));
        bindings.put(inputs.get(4), mask(Shape.of(1, 3), (byte) 1, (byte) 1, (byte) 0));
        long hash = 0xcbf29ce484222325L;
        for (char c : "cross".toCharArray()) hash = (hash ^ c) * 0x100000001b3L;
        double weight = ((97 + hash) & 255) / 256.0 + .25;
        double probability = 1 / (1 + Math.exp(.3 * (.8 - .1) * weight * weight));
        double expected = weight * weight * (probability * .4 + (1 - probability) * -.2);
        try (var runtime = XlaBackend.open()) {
            var actual = Execution.on(runtime).compute(List.of(output, derivative), bindings);
            assertArrayEquals(new double[]{expected, 0}, actual.getFirst().toDoubleArray(), 1e-12);
            assertArrayEquals(new double[]{weight * weight * probability, weight * weight * (1 - probability), 0},
                    actual.get(1).toDoubleArray(), 1e-12);
        }
    }

    @Test void symbolicNamedMasksSpecializeAcrossBucketsWithoutCapturingPrototypeInputs() {
        var b = new DynamicDimension("B"); var t = new DynamicDimension("T");
        var input = new TensorDescriptor(DataType.FLOAT64, Shape.ofDimensions(b, t, new StaticDimension(4)));
        var valid = new TensorDescriptor(DataType.BOOL, Shape.ofDimensions(b, t));
        Model model = Model.builder().input(input).input("valid", valid).seed(31)
                .learnedPositions(8, "valid")
                .transformerDecoder(2, 7, options -> options.paddingMask(true).rotary(true), "valid").build();
        try (var runtime = XlaBackend.open(); var session = Execution.on(runtime).inference(model).specializationLimit(2).compile()) {
            for (int[] bucket : new int[][]{{1, 2}, {2, 3}, {1, 4}, {1, 2}}) {
                int batch = bucket[0], time = bucket[1];
                double[] data = new double[batch * time * 4]; Arrays.fill(data, .3);
                byte[] mask = new byte[batch * time]; Arrays.fill(mask, (byte) 1);
                for (int n = 0; n < batch; n++) {
                    mask[n * time + time - 1] = 0;
                    Arrays.fill(data, (n * time + time - 1) * 4, (n * time + time) * 4, Double.NaN);
                }
                var output = session.run(List.of(HostValue.doubles(Shape.of(batch, time, 4), data), mask(Shape.of(batch, time), mask))).getFirst();
                assertEquals(Shape.of(batch, time, 4), output.descriptor().shape());
                double[] values = output.toDoubleArray();
                for (double lane : values) assertTrue(Double.isFinite(lane));
                for (int n = 0; n < batch; n++) for (int c = 0; c < 4; c++) assertEquals(0, values[(n * time + time - 1) * 4 + c], 0);
            }
        }
    }

    private static TensorDescriptor descriptor(DataType type, long... shape) { return new TensorDescriptor(type, Shape.of(shape)); }
    private static List<Tensor> inputs(Model model) { return model.inputDescriptors().stream().map(Tensor::input).toList(); }
    private static HostValue mask(Shape shape, byte... values) { return HostValue.copyOf(new TensorDescriptor(DataType.BOOL, shape), values); }
    private static Map<Tensor, HostValue> state(Model model) {
        var initial = model.initialState();
        var bindings = new LinkedHashMap<Tensor, HostValue>();
        for (StateEntry entry : model.schema().entries()) bindings.put(model.stateInputs().get(entry.name()),
                HostValue.copyOf(entry.descriptor(), initial.data(entry.name()).toArray(JAVA_BYTE)));
        return bindings;
    }
}
