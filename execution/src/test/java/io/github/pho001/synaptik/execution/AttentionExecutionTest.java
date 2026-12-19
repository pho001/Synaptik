package io.github.pho001.synaptik.execution;

import io.github.pho001.synaptik.training.optimizer.Sgd;
import io.github.pho001.synaptik.xla.XlaBackend;

import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelPreparation;
import io.github.pho001.synaptik.artifact.ModelRevision;
import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.initialization.InitializationOptions;
import io.github.pho001.synaptik.nn.initialization.Initializers;
import io.github.pho001.synaptik.nn.layers.transformer.Attention;
import io.github.pho001.synaptik.nn.model.ForwardMode;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.BFloat16Bits;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.Float16Bits;
import io.github.pho001.synaptik.tensor.operation.ScaledDotProductAttentionParameters;
import io.github.pho001.synaptik.tensor.ops.AttentionOps;
import io.github.pho001.synaptik.tensor.shape.DynamicDimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.Set;
import java.util.function.Supplier;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;
import org.junit.jupiter.params.provider.ValueSource;
import static java.lang.foreign.ValueLayout.JAVA_BYTE;
import static org.junit.jupiter.api.Assertions.*;

class AttentionExecutionTest {
    @TempDir Path directory;

    @Test
    void scalarSelfAttentionMatchesIndependentOracleAndAllParameterGradients() {
        Model model = Attention.self("a", descriptor(1, 2, 1), options(1).returnWeights(true));
        List<Tensor> inputs = inputs(model);
        var arrays = new ArrayList<double[]>();
        arrays.add(new double[]{.3, -.2});
        var targets = new ArrayList<>(inputs);
        Map<String, double[]> parameters = parameters(model, targets, arrays);
        boolean[] allowed = {true, true, true, true};
        try (var runtime = XlaBackend.open()) {
            Execution execution = Execution.on(runtime);
            var bindings = bind(targets, arrays);
            List<Tensor> outputs = model.forward(inputs);
            Oracle expected = oracle(arrays.getFirst(), arrays.getFirst(), arrays.getFirst(), 2, 2, 1, 1, 1, 1,
                    allowed, null, parameters);
            assertArrayEquals(expected.output(), execution.compute(outputs.getFirst(), bindings).toDoubleArray(), 1e-12);
            assertArrayEquals(expected.weights(), execution.compute(outputs.get(1), bindings).toDoubleArray(), 1e-12);
            finiteDifferences(execution, objective(outputs), targets, arrays, bindings,
                    () -> oracle(arrays.getFirst(), arrays.getFirst(), arrays.getFirst(), 2, 2, 1, 1, 1, 1,
                            allowed, null, parameters));
        }
    }

    @Test
    void crossAttentionGuardsInactiveNanRowsBeforeProjectionsAndAfterBiasIncludingDropoutBackward() {
        boolean[] allowed = {true, true, false, false, false, false,
                false, true, false, false, false, false};
        try (var runtime = XlaBackend.open()) {
            Execution execution = Execution.on(runtime);
            for (double dropout : new double[]{0, .5}) {
                Model model = Attention.cross("a", descriptor(1, 2, 2), descriptor(1, 3, 1), descriptor(1, 3, 2),
                        options(2).mask(Attention.Mask.ATTENTION).dropout(dropout).returnWeights(true));
                List<Tensor> inputs = inputs(model);
                var targets = new ArrayList<>(inputs.subList(0, 3));
                var arrays = new ArrayList<double[]>();
                arrays.add(new double[]{.2, -.1, Double.NaN, Double.NaN});
                arrays.add(new double[]{.3, -.25, Double.NaN});
                arrays.add(new double[]{.4, -.2, .15, .6, Double.NaN, Double.NaN});
                Map<String, double[]> parameters = parameters(model, targets, arrays);
                var bindings = bind(targets, arrays);
                bindings.put(inputs.get(3), mask(inputs.get(3).descriptor(), allowed));
                if (dropout > 0) bindings.put(model.stateInputs().get("a/dropout/rng"), HostValue.longs(Shape.of(2), 193, 0));
                var result = model.forward(inputs, ForwardMode.TRAINING);
                List<Tensor> outputs = result.outputs();
                double[] actualWeights = execution.compute(outputs.get(1), bindings).toDoubleArray();
                double[] scale = null;
                if (dropout > 0) {
                    scale = new double[allowed.length];
                    for (int i = 0; i < scale.length; i++) scale[i] = actualWeights[i] == 0 ? 0 : 2;
                    assertArrayEquals(new long[]{193, 12}, execution.compute(result.updates().get("a/dropout/rng"), bindings).toLongArray());
                }
                final double[] dropped = scale;
                Oracle expected = oracle(arrays.get(0), arrays.get(1), arrays.get(2), 2, 3, 2, 1, 2, 2,
                        allowed, dropped, parameters);
                assertArrayEquals(expected.weights(), actualWeights, 1e-12);
                double[] actual = execution.compute(outputs.getFirst(), bindings).toDoubleArray();
                assertArrayEquals(expected.output(), actual, 1e-12);
                assertEquals(0, actual[2], 0); assertEquals(0, actual[3], 0);
                finiteDifferences(execution, objective(outputs), targets, arrays, bindings,
                        () -> oracle(arrays.get(0), arrays.get(1), arrays.get(2), 2, 3, 2, 1, 2, 2,
                                allowed, dropped, parameters));
            }
        }
    }

    @ParameterizedTest
    @ValueSource(strings = {"xla", "iree"})
    void reopensCrossAttentionAndRewiresOnlyTheNamedValuePort(String provider) throws Exception {
        var query = descriptor(1, 2, 2);
        var memory = descriptor(1, 3, 2);
        var model = Attention.cross("cross", query, memory, memory,
                options(1).bias(false).mask(Attention.Mask.ATTENTION).returnWeights(true));
        var q = value(query, new double[]{0, 0, Double.NaN, Double.NaN});
        var k = value(memory, new double[]{1, 3, 5, 9, Double.NaN, Double.NaN});
        var v = value(memory, new double[]{2, 4, 6, 8, Double.NaN, Double.NaN});
        var allowed = mask(model.inputDescriptors().getLast(), new boolean[]{true, true, false, false, false, false});
        var weights = HostValue.doubles(Shape.of(2, 2), 1, 0, 0, 1).toByteArray();
        var values = new LinkedHashMap<String, byte[]>();
        for (String part : List.of("query", "key", "value", "output")) values.put("cross/" + part + "/weight", weights);
        var snapshot = model.initialState(values);
        assertEquals(values.keySet(), Set.copyOf(model.trainableParameters()));
        var path = directory.resolve("cross-attention.synmodel");
        Artifacts.save(path, ModelPreparation.inference(model, snapshot));
        var revision = ModelRevision.open(Artifacts.load(path));
        var source = revision.authoredSource().orElseThrow();
        assertEquals(List.of("query", "key", "value", "allowed"), source.inputs().stream().map(Model.DataInput::name).toList());
        var use = revision.definition();
        var from = new ModelStructure.Anchor(List.of(), source.graph().inputs().get(source.inputs().get(1).graphInputIndex()));
        var changed = revision.withOperand(use.useId().orElseThrow(), 2, from).build(true).artifact();
        Artifacts.save(path, changed);
        var saved = Artifacts.load(path);
        assertEquals(use.useId(), ModelRevision.open(saved).definition().useId());
        for (var entry : snapshot.schema().entries()) assertEquals(-1L, snapshot.data(entry.name()).mismatch(saved.state().data(entry.name())));

        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
            var execution = Execution.on(runtime);
            try (var session = execution.load(saved).compileInference()) {
                var results = session.run(List.of(q, k, v, allowed));
                assertArrayEquals(new double[]{3, 6, 0, 0}, results.getFirst().toDoubleArray(), 1e-12);
                assertArrayEquals(new double[]{.5, .5, 0, 0, 0, 0}, results.getLast().toDoubleArray(), 1e-12);
            }
            var restored = ModelRevision.open(saved).build(true).model().orElseThrow();
            var leaves = restored.inputDescriptors().stream().map(Tensor::input).toList();
            var bindings = new LinkedHashMap<>(Map.of(leaves.get(0), q, leaves.get(1), k, leaves.get(2), v, leaves.get(3), allowed));
            var targets = new ArrayList<Tensor>();
            targets.add(leaves.getFirst());
            for (var entry : saved.state().schema().entries()) {
                var parameter = restored.stateInputs().get(entry.name());
                targets.add(parameter);
                bindings.put(parameter, HostValue.copyOf(entry.descriptor(), saved.state().data(entry.name())));
            }
            var gradients = execution.backward(restored.forward(leaves).getFirst().sum(), targets, bindings).gradients();
            assertArrayEquals(new double[]{10 / Math.sqrt(2), 15 / Math.sqrt(2), 0, 0},
                    gradients.getFirst().toDoubleArray(), 1e-12);
            for (var gradient : gradients.subList(1, gradients.size()))
                for (double value : gradient.toDoubleArray()) assertTrue(Double.isFinite(value));
        }
    }

    @ParameterizedTest
    @CsvSource({"2,3", "3,2"})
    void rectangularCausalAttentionUsesTheUpperLeftDiagonalForForwardAndBackward(int queries, int keys) {
        var q = Tensor.input(descriptor(queries, 1));
        var k = Tensor.input(descriptor(keys, 1));
        var v = Tensor.input(descriptor(keys, 1));
        var causal = new ScaledDotProductAttentionParameters(Optional.empty(), true);
        var primitive = q.scaledDotProductAttentionWithWeights(k, v, causal);
        var composed = AttentionOps.composition(List.of(q, k, v), causal);

        // Zero scores give uniform weights on visible keys. The third key, if present, is always in the future.
        double[] ones = new double[queries];
        Arrays.fill(ones, 1);
        var bindings = Map.of(q, value(q.descriptor(), ones), k, value(k.descriptor(), new double[keys]),
                v, value(v.descriptor(), keys == 2 ? new double[]{1, 2} : new double[]{1, 2, Double.NaN}));
        double[] output = queries == 2 ? new double[]{1, 1.5} : new double[]{1, 1.5, 1.5};
        double[] weights = queries == 2 ? new double[]{1, 0, 0, .5, .5, 0} : new double[]{1, 0, .5, .5, .5, .5};
        try (var runtime = XlaBackend.open()) {
            var execution = Execution.on(runtime);
            for (var result : List.of(primitive, composed)) {
                var actual = execution.compute(List.of(result.output(), result.weights()), bindings);
                assertArrayEquals(output, actual.getFirst().toDoubleArray(), 1e-12);
                assertArrayEquals(weights, actual.getLast().toDoubleArray(), 1e-12);
            }
            var gradients = execution.backward(primitive.output().sum(), List.of(q, k, v), bindings).gradients();
            assertArrayEquals(new double[queries], gradients.get(0).toDoubleArray(), 1e-12);
            assertArrayEquals(keys == 2 ? new double[]{-.5, .5} : new double[]{-.25, .25, 0},
                    gradients.get(1).toDoubleArray(), 1e-12);
            assertArrayEquals(keys == 2 ? new double[]{2, 1} : new double[]{1.5, .5, 0},
                    gradients.getLast().toDoubleArray(), 1e-12);
        }
    }

    @Test
    void causalCrossAttentionGuardsNanRowsBeforeComputingProjectionWeightGradients() {
        Model model = Attention.cross("a", descriptor(1, 2, 1), descriptor(1, 3, 1), descriptor(1, 3, 1),
                options(1).causal(true).mask(Attention.Mask.ATTENTION).returnWeights(true));
        var inputs = inputs(model);
        var targets = new ArrayList<>(inputs.subList(0, 3));
        var arrays = new ArrayList<double[]>();
        arrays.add(new double[]{Double.NaN, .5});
        arrays.add(new double[]{.25, -.75, Double.NaN});
        arrays.add(new double[]{-.5, .25, Double.NaN});
        var parameters = parameters(model, targets, arrays);
        var bindings = bind(targets, arrays);
        bindings.put(inputs.get(3), mask(inputs.get(3).descriptor(), new boolean[]{false, true, true, true, true, true}));
        // Causality removes the first query's remaining edges and every edge to the third key.
        boolean[] visible = {false, false, false, true, true, false};
        Supplier<Oracle> reference = () -> oracle(arrays.get(0), arrays.get(1), arrays.get(2),
                2, 3, 1, 1, 1, 1, visible, null, parameters);
        var outputs = model.forward(inputs);
        try (var runtime = XlaBackend.open()) {
            var execution = Execution.on(runtime);
            var expected = reference.get();
            var actual = execution.compute(outputs, bindings);
            assertArrayEquals(expected.output(), actual.getFirst().toDoubleArray(), 1e-12);
            assertArrayEquals(expected.weights(), actual.getLast().toDoubleArray(), 1e-12);
            finiteDifferences(execution, objective(outputs), targets, arrays, bindings, reference);
        }
    }

    @Test
    void causalPaddingCannotLeakFutureValuesAndFullyMaskedNanSequencesAreExactlyZero() {
        Model model = Attention.self("a", descriptor(2, 3, 2), options(1).causal(true).mask(Attention.Mask.PADDING));
        List<Tensor> inputs = inputs(model);
        var targets = new ArrayList<Tensor>();
        var arrays = new ArrayList<double[]>();
        parameters(model, targets, arrays);
        var bindings = bind(targets, arrays);
        bindings.put(inputs.get(1), mask(inputs.get(1).descriptor(), new boolean[]{true, true, true, false, false, false}));
        double[] data = {.2, .3, -.1, .5, .4, -.2, Double.NaN, Double.NaN, Double.NaN, Double.NaN, Double.NaN, Double.NaN};
        bindings.put(inputs.getFirst(), HostValue.doubles(Shape.of(2, 3, 2), data));
        try (var runtime = XlaBackend.open()) {
            Execution execution = Execution.on(runtime);
            Tensor output = model.forward(inputs).getFirst();
            double[] before = execution.compute(output, bindings).toDoubleArray();
            assertArrayEquals(new double[6], Arrays.copyOfRange(before, 6, 12), 0);
            data[4] = 800; data[5] = -900;
            bindings.put(inputs.getFirst(), HostValue.doubles(Shape.of(2, 3, 2), data));
            double[] after = execution.compute(output, bindings).toDoubleArray();
            assertArrayEquals(Arrays.copyOf(before, 4), Arrays.copyOf(after, 4), 0);
            assertNotEquals(before[4], after[4]);
            var gradients = execution.backward(output.sum(), List.of(inputs.getFirst()), bindings).gradients().getFirst().toDoubleArray();
            assertArrayEquals(new double[6], Arrays.copyOfRange(gradients, 6, 12), 0);
        }
    }

    @Test
    void probabilityDropoutReturnsTheWeightsActuallyUsedAndInferenceDoesNotConsumeState() {
        Model model = Attention.self("a", descriptor(1, 3, 1), options(1).bias(false).dropout(.5).returnWeights(true));
        List<Tensor> inputs = inputs(model);
        var bindings = new LinkedHashMap<Tensor, HostValue>();
        bindings.put(inputs.getFirst(), HostValue.doubles(Shape.of(1, 3, 1), 1, 2, 3));
        for (String name : model.parameters()) bindings.put(model.stateInputs().get(name), HostValue.doubles(Shape.of(1, 1),
                name.equals("a/query/weight") || name.equals("a/key/weight") ? 0 : 1));
        bindings.put(model.stateInputs().get("a/dropout/rng"), HostValue.longs(Shape.of(2), 73, 0));
        try (var runtime = XlaBackend.open()) {
            Execution execution = Execution.on(runtime);
            var train = model.forward(inputs, ForwardMode.TRAINING);
            double[] weights = execution.compute(train.outputs().get(1), bindings).toDoubleArray();
            double[] expected = new double[3];
            for (int q = 0; q < 3; q++) for (int k = 0; k < 3; k++) {
                assertTrue(weights[q * 3 + k] == 0 || weights[q * 3 + k] == 2.0 / 3);
                expected[q] += weights[q * 3 + k] * (k + 1);
            }
            assertArrayEquals(expected, execution.compute(train.outputs().getFirst(), bindings).toDoubleArray(), 1e-12);
            assertArrayEquals(new long[]{73, 9}, execution.compute(train.updates().get("a/dropout/rng"), bindings).toLongArray());
            var infer = model.forward(inputs, ForwardMode.INFERENCE);
            assertTrue(infer.updates().isEmpty());
            assertArrayEquals(new double[]{2, 2, 2}, execution.compute(infer.outputs().getFirst(), bindings).toDoubleArray(), 1e-12);
            assertArrayEquals(new double[]{1.0/3, 1.0/3, 1.0/3, 1.0/3, 1.0/3, 1.0/3, 1.0/3, 1.0/3, 1.0/3},
                    execution.compute(infer.outputs().get(1), bindings).toDoubleArray(), 1e-12);
            bindings.put(model.stateInputs().get("a/dropout/rng"), HostValue.longs(Shape.of(2), 73, 9));
            assertFalse(Arrays.equals(weights, execution.compute(train.outputs().get(1), bindings).toDoubleArray()));
        }
    }

    @Test void zeroWeightedAttentionEdgesCannotContaminateOutputOrEitherGradient() {
        var weightShape = Shape.of(1, 1, 3, 3);
        var valueShape = Shape.of(1, 1, 3, 2);
        var weights = Tensor.input(DataType.FLOAT32, weightShape);
        var values = Tensor.input(DataType.FLOAT32, valueShape);
        var output = AttentionOps.weightedValuesSkippingZeros(weights, values);
        var gradients = output.sum().backward();
        var bindings = Map.of(weights, HostValue.floats(weightShape, 0, 2, -0.0f, -0.0f, 0, -3, 0, 0, 0),
                values, HostValue.floats(valueShape, Float.NaN, Float.POSITIVE_INFINITY, 3, 5, 7, 11));
        for (String provider : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
            var actual = Execution.on(runtime).compute(List.of(output, gradients.get(weights), gradients.get(values)), bindings);
            assertEquals(Shape.of(1, 1, 3, 2), actual.getFirst().descriptor().shape(), provider);
            assertArrayEquals(new float[]{6, 10, -21, -33, 0, 0}, actual.getFirst().toFloatArray(), 0, provider);
            assertArrayEquals(new float[]{0, 8, 0, 0, 0, 18, 0, 0, 0}, actual.get(1).toFloatArray(), 0, provider);
            assertArrayEquals(new float[]{0, 0, 2, 2, -3, -3}, actual.get(2).toFloatArray(), 0, provider);
        }
    }

    @Test
    void dropoutModelArtifactResumesTrainingWithIdenticalWeightsAndRng() throws Exception {
        Model model = Attention.self("a", descriptor(1, 3, 2), options(1).dropout(.3).mask(Attention.Mask.PADDING));
        List<HostValue> batch = List.of(HostValue.doubles(Shape.of(1, 3, 2), .2, -.1, .5, .3, Double.NaN, Double.NaN),
                mask(model.inputDescriptors().get(1), new boolean[]{true, true, false}), HostValue.doubles(Shape.of(1, 3, 2), new double[6]));
        Path artifact = directory.resolve("attention.synmodel");
        StateSnapshot saved, expected;
        byte[] loss;
        try (var runtime = XlaBackend.open(); var session = Execution.on(runtime).training(model)
                .objective(model.outputDescriptor(), (p, target) -> p.sub(target).mul(p.sub(target)).sum())
                .optimizer(new Sgd(.01)).compile()) {
            session.run(batch);
            saved = session.snapshot();
            session.save(artifact);
            session.run(batch);
            expected = session.snapshot();
            session.restore(saved);
            loss = session.run(batch).toByteArray();
            assertState(expected, session.snapshot());
        }
        try (var runtime = XlaBackend.open(); var resumed = Execution.on(runtime).load(artifact).compileTraining()) {
            assertState(saved, resumed.snapshot());
            assertArrayEquals(loss, resumed.run(batch).toByteArray());
            assertState(expected, resumed.snapshot());
        }
    }

    @Test
    void everyPrecisionPolicyTrainsAndMasksNanPaddingWithoutChangingCanonicalStateType() {
        for (PrecisionPolicy policy : PrecisionPolicy.values()) {
            var descriptor = new TensorDescriptor(policy.parameterType(), Shape.of(1, 2, 2));
            var initialization = new InitializationOptions(3, (in, out) -> Initializers.constant(.25), Initializers.constant(.125));
            Model model = Attention.self("a", descriptor, Attention.Options.defaults(1, policy, 3)
                    .mask(Attention.Mask.PADDING).dropout(.25).initialization(initialization));
            for (String name : model.parameters()) assertEquals(policy.parameterType(), model.stateInputs().get(name).descriptor().dataType());
            TensorDescriptor target = new TensorDescriptor(DataType.FLOAT32, Shape.of(1, 2, 2));
            try (var runtime = XlaBackend.open(); var session = Execution.on(runtime).training(model)
                    .objective(target, (p, y) -> p.cast(DataType.FLOAT32).sub(y).sum()).optimizer(new Sgd(.01)).compile()) {
                HostValue loss = session.run(List.of(value(descriptor, .5, -.25, Double.NaN, Double.NaN),
                        mask(model.inputDescriptors().get(1), new boolean[]{true, false}), HostValue.floats(target.shape(), 0, 0, 0, 0)));
                assertTrue(Float.isFinite(loss.toFloatArray()[0]), policy.name());
                try (var input = runtime.upload(descriptor, value(descriptor, .5, -.25, Double.NaN, Double.NaN).toByteArray());
                     var valid = runtime.upload(model.inputDescriptors().get(1), new byte[]{1, 0});
                     var result = session.infer(List.of(input, valid))) {
                    double[] output = decode(result.outputs().getFirst().toHost(), model.outputDescriptor().dataType());
                    assertEquals(0, output[2], 0); assertEquals(0, output[3], 0);
                    assertTrue(Double.isFinite(output[0]));
                }
            }
        }
    }

    @Test
    void rotaryCausalAttentionSpecializesSymbolicBatchAndTimeAcrossBuckets() {
        var b = new DynamicDimension("B"); var t = new DynamicDimension("T");
        var descriptor = new TensorDescriptor(DataType.FLOAT64, Shape.ofDimensions(b, t, new StaticDimension(2)));
        Model model = Attention.self("a", descriptor, options(1).rotary(true).causal(true).mask(Attention.Mask.PADDING));
        try (var runtime = XlaBackend.open(); var session = Execution.on(runtime).inference(model).specializationLimit(2).compile()) {
            for (int[] bucket : new int[][]{{1, 2}, {2, 3}, {1, 4}, {1, 2}}) {
                int batch = bucket[0], time = bucket[1];
                double[] data = new double[batch * time * 2]; Arrays.fill(data, .25);
                boolean[] valid = new boolean[batch * time]; Arrays.fill(valid, true);
                for (int n = 0; n < batch; n++) {
                    valid[n * time + time - 1] = false;
                    data[(n * time + time - 1) * 2] = Double.NaN;
                    data[(n * time + time - 1) * 2 + 1] = Double.NaN;
                }
                List<HostValue> outputs = session.run(List.of(HostValue.doubles(Shape.of(batch, time, 2), data),
                        mask(new TensorDescriptor(DataType.BOOL, Shape.of(batch, time)), valid)));
                assertEquals(Shape.of(batch, time, 2), outputs.getFirst().descriptor().shape());
                double[] output = outputs.getFirst().toDoubleArray();
                for (int n = 0; n < batch; n++) {
                    assertEquals(0, output[(n * time + time - 1) * 2], 0);
                    assertEquals(0, output[(n * time + time - 1) * 2 + 1], 0);
                }
                for (double lane : output) assertTrue(Double.isFinite(lane));
            }
        }
    }

    private static Attention.Options options(int heads) { return Attention.Options.defaults(heads, PrecisionPolicy.FLOAT64, 7); }
    private static TensorDescriptor descriptor(long... shape) { return new TensorDescriptor(DataType.FLOAT64, Shape.of(shape)); }
    private static List<Tensor> inputs(Model model) { return model.inputDescriptors().stream().map(Tensor::input).toList(); }
    private static Tensor objective(List<Tensor> outputs) { return outputs.getFirst().sum().add(outputs.get(1).mul(outputs.get(1)).sum()); }

    private static Map<String, double[]> parameters(Model model, List<Tensor> targets, List<double[]> arrays) {
        var result = new LinkedHashMap<String, double[]>();
        int parameter = 0;
        for (String name : model.parameters()) {
            Tensor tensor = model.stateInputs().get(name);
            double[] lanes = new double[Math.toIntExact(tensor.descriptor().shape().elementCount())];
            for (int i = 0; i < lanes.length; i++) lanes[i] = .07 * (parameter + 1) - .11 * i;
            targets.add(tensor); arrays.add(lanes); result.put(name, lanes); parameter++;
        }
        return result;
    }
    private static Map<Tensor, HostValue> bind(List<Tensor> targets, List<double[]> arrays) {
        var bindings = new LinkedHashMap<Tensor, HostValue>();
        for (int i = 0; i < targets.size(); i++) bindings.put(targets.get(i), HostValue.doubles(targets.get(i).descriptor().shape(), arrays.get(i)));
        return bindings;
    }
    private static HostValue mask(TensorDescriptor descriptor, boolean[] valid) {
        byte[] bytes = new byte[valid.length]; for (int i = 0; i < bytes.length; i++) bytes[i] = valid[i] ? (byte) 1 : 0;
        return HostValue.copyOf(descriptor, bytes);
    }
    private static void finiteDifferences(Execution execution, Tensor objective, List<Tensor> targets,
                                          List<double[]> arrays, Map<Tensor, HostValue> bindings,
                                          Supplier<Oracle> oracle) {
        var gradients = execution.backward(objective, targets, bindings).gradients();
        for (int i = 0; i < targets.size(); i++) {
            double[] expected = new double[arrays.get(i).length];
            for (int lane = 0; lane < expected.length; lane++) {
                double old = arrays.get(i)[lane];
                if (!Double.isFinite(old)) continue;
                arrays.get(i)[lane] = old + 1e-5; double plus = oracle.get().objective();
                arrays.get(i)[lane] = old - 1e-5; double minus = oracle.get().objective();
                arrays.get(i)[lane] = old; expected[lane] = (plus - minus) / 2e-5;
            }
            assertArrayEquals(expected, gradients.get(i).toDoubleArray(), 3e-8, "target=" + i);
        }
    }

    private record Oracle(double[] output, double[] weights) {
        double objective() { return Arrays.stream(output).sum() + Arrays.stream(weights).map(w -> w * w).sum(); }
    }
    /** Independent dense projections, stable scalar softmax, explicit masked contraction, and final affine. */
    private static Oracle oracle(double[] query, double[] key, double[] value, int queries, int keys,
                                 int width, int keyWidth, int valueWidth, int heads,
                                 boolean[] allowed, double[] dropout, Map<String, double[]> p) {
        boolean[] queryActive = new boolean[queries], keyActive = new boolean[keys];
        for (int h = 0; h < heads; h++) for (int q = 0; q < queries; q++) for (int k = 0; k < keys; k++)
            if (allowed[(h * queries + q) * keys + k]) { queryActive[q] = true; keyActive[k] = true; }
        double[] qv = affine(query, queries, width, width, queryActive, p.get("a/query/weight"), p.get("a/query/bias"));
        double[] kv = affine(key, keys, keyWidth, width, keyActive, p.get("a/key/weight"), p.get("a/key/bias"));
        double[] vv = affine(value, keys, valueWidth, width, keyActive, p.get("a/value/weight"), p.get("a/value/bias"));
        double[] weights = new double[heads * queries * keys], joined = new double[queries * width];
        int depth = width / heads;
        for (int h = 0; h < heads; h++) for (int q = 0; q < queries; q++) {
            double max = Double.NEGATIVE_INFINITY;
            for (int k = 0; k < keys; k++) {
                int edge = (h * queries + q) * keys + k;
                if (!allowed[edge]) continue;
                double score = 0;
                for (int d = 0; d < depth; d++) score += qv[q * width + h * depth + d] * kv[k * width + h * depth + d];
                weights[edge] = score / Math.sqrt(depth); max = Math.max(max, weights[edge]);
            }
            if (!Double.isFinite(max)) continue;
            double denominator = 0;
            for (int k = 0; k < keys; k++) {
                int edge = (h * queries + q) * keys + k;
                if (allowed[edge]) { weights[edge] = Math.exp(weights[edge] - max); denominator += weights[edge]; }
            }
            for (int k = 0; k < keys; k++) {
                int edge = (h * queries + q) * keys + k;
                if (!allowed[edge]) continue;
                weights[edge] /= denominator;
                if (dropout != null) weights[edge] *= dropout[edge];
                for (int d = 0; d < depth; d++) joined[q * width + h * depth + d] += weights[edge] * vv[k * width + h * depth + d];
            }
        }
        double[] output = affine(joined, queries, width, width, queryActive, p.get("a/output/weight"), p.get("a/output/bias"));
        for (int q = 0; q < queries; q++) if (!queryActive[q]) Arrays.fill(output, q * width, (q + 1) * width, 0);
        return new Oracle(output, weights);
    }
    private static double[] affine(double[] input, int rows, int in, int out, boolean[] active, double[] weight, double[] bias) {
        double[] result = new double[rows * out];
        for (int row = 0; row < rows; row++) for (int o = 0; o < out; o++) {
            double sum = bias[o];
            if (active[row]) for (int i = 0; i < in; i++) sum += input[row * in + i] * weight[o * in + i];
            result[row * out + o] = sum;
        }
        return result;
    }
    private static HostValue value(TensorDescriptor descriptor, double... lanes) {
        DataType type = descriptor.dataType();
        ByteBuffer bytes = ByteBuffer.allocate(lanes.length * type.bitWidth() / 8).order(ByteOrder.nativeOrder());
        for (double lane : lanes) switch (type) {
            case FLOAT64 -> bytes.putDouble(lane);
            case FLOAT32 -> bytes.putFloat((float) lane);
            case FLOAT16 -> bytes.putShort(Float16Bits.fromFloat((float) lane));
            case BFLOAT16 -> bytes.putShort(BFloat16Bits.fromFloat((float) lane));
            default -> throw new IllegalArgumentException(type.name());
        }
        return HostValue.copyOf(descriptor, bytes.array());
    }
    private static double[] decode(byte[] bytes, DataType type) {
        ByteBuffer buffer = ByteBuffer.wrap(bytes).order(ByteOrder.nativeOrder());
        double[] result = new double[bytes.length / (type.bitWidth() / 8)];
        for (int i = 0; i < result.length; i++) result[i] = switch (type) {
            case FLOAT64 -> buffer.getDouble();
            case FLOAT32 -> buffer.getFloat();
            case FLOAT16 -> Float16Bits.toFloat(buffer.getShort());
            case BFLOAT16 -> BFloat16Bits.toFloat(buffer.getShort());
            default -> throw new IllegalArgumentException(type.name());
        };
        return result;
    }
    private static void assertState(StateSnapshot expected, StateSnapshot actual) {
        assertEquals(expected.schema(), actual.schema());
        for (var entry : expected.schema().entries()) assertArrayEquals(expected.data(entry.name()).toArray(JAVA_BYTE),
                actual.data(entry.name()).toArray(JAVA_BYTE), entry.name());
    }
}
