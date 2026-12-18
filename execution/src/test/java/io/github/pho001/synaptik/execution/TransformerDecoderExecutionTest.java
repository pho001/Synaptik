package io.github.pho001.synaptik.execution;

import io.github.pho001.synaptik.xla.XlaBackend;

import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelPreparation;
import io.github.pho001.synaptik.artifact.ModelRevision;
import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.layers.transformer.FeedForward;
import io.github.pho001.synaptik.nn.layers.transformer.TransformerDecoder;
import io.github.pho001.synaptik.nn.layers.transformer.TransformerNormalization;
import io.github.pho001.synaptik.nn.model.AuthoredPorts;
import io.github.pho001.synaptik.nn.model.ForwardMode;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.io.DataInputStream;
import java.io.IOException;
import java.lang.foreign.ValueLayout;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;
import static org.junit.jupiter.api.Assertions.*;

class TransformerDecoderExecutionTest {
    @ParameterizedTest
    @ValueSource(strings = {"xla", "iree"})
    void reconnectsDecoderMemoryAfterSavingAndReopeningV23(String backend, @TempDir Path temp) throws IOException {
        var query = new TensorDescriptor(DataType.FLOAT32, Shape.of(1, 3, 2));
        var memory = new TensorDescriptor(DataType.FLOAT32, Shape.of(1, 4, 3));
        var targetMask = new TensorDescriptor(DataType.BOOL, Shape.of(1, 3));
        var memoryMask = new TensorDescriptor(DataType.BOOL, Shape.of(1, 4));
        var model = Model.builder().inputExact(query).precision(PrecisionPolicy.FLOAT32)
                .input("original", memory).input("replacement", memory)
                .input("targetValid", targetMask).input("encoderValid", memoryMask)
                .seed(9).named("decoder")
                .transformerDecoder(1, 3, "original", options -> options.paddingMask(true).rotary(true)
                                .normalization(TransformerNormalization.RMS_NORM).feedForward(FeedForward.Activation.SWIGLU)
                                .dropout(.2).attentionDropout(.15),
                        "targetValid", "encoderValid")
                .build();
        var originalFile = temp.resolve("decoder.synmodel");
        Artifacts.save(originalFile, ModelPreparation.inference(model, model.initialState()));
        var original = reopenV23(originalFile);
        var revision = ModelRevision.open(original);
        var source = revision.authoredSource().orElseThrow();
        var decoder = source.structure().children().stream()
                .filter(use -> use.layer().kind().equals("TransformerDecoder")).findFirst().orElseThrow();
        assertEquals(List.of("input", "memory", "queryValid", "memoryValid"),
                List.of(AuthoredPorts.inputRole(decoder, 0), AuthoredPorts.inputRole(decoder, 1),
                        AuthoredPorts.inputRole(decoder, 2), AuthoredPorts.inputRole(decoder, 3)));
        var replacement = source.inputs().stream()
                .filter(input -> input.name().equals("replacement")).findFirst().orElseThrow();
        var connection = new ModelStructure.Anchor(List.of(), source.graph().inputs().get(replacement.graphInputIndex()));
        var editedFile = temp.resolve("decoder-reconnected.synmodel");
        Artifacts.save(editedFile, revision.withOperand(decoder.useId().orElseThrow(), 1, connection).build(true).artifact());
        var edited = reopenV23(editedFile);

        float nan = Float.NaN;
        var target = HostValue.floats(query.shape(), .2f, -.5f, .7f, .3f, nan, nan);
        var firstMemory = HostValue.floats(memory.shape(), .3f, -.2f, .8f, nan, nan, nan, -.1f, .6f, .4f, nan, nan, nan);
        var otherMemory = HostValue.floats(memory.shape(), 3, -2, 8, nan, nan, nan, -1, 6, 4, nan, nan, nan);
        var targetValid = HostValue.copyOf(targetMask, new byte[]{1, 1, 0});
        var encoderValid = HostValue.copyOf(memoryMask, new byte[]{1, 0, 1, 0});
        var inputs = List.of(target, firstMemory, otherMemory, targetValid, encoderValid);
        var swapped = List.of(target, otherMemory, firstMemory, targetValid, encoderValid);
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend))) {
            var execution = Execution.on(runtime);
            try (var before = execution.load(original).compileInference();
                 var after = execution.load(edited).compileInference()) {
                float[] baseline = before.run(inputs).getFirst().toFloatArray();
                float[] expected = before.run(swapped).getFirst().toFloatArray();
                float[] actual = after.run(inputs).getFirst().toFloatArray();
                assertTrue(Math.abs(baseline[0] - actual[0]) + Math.abs(baseline[1] - actual[1]) > 1e-7);
                for (float value : actual) assertTrue(Float.isFinite(value));
                assertArrayEquals(expected, actual, 1e-6f);
                assertArrayEquals(new float[2], Arrays.copyOfRange(actual, 4, 6), 0);
            }
        }
    }

    private static ModelArtifact reopenV23(Path path) throws IOException {
        try (var header = new DataInputStream(Files.newInputStream(path))) {
            header.readLong();
            assertEquals(23, header.readInt());
        }
        return Artifacts.load(path);
    }

    @Test void everyPrecisionPolicyHasFiniteTrainingGradientsAndZeroNanPadding() {
        try (var runtime = XlaBackend.open()) {
            var execution = Execution.on(runtime);
            for (var policy : PrecisionPolicy.values()) {
                var query = new TensorDescriptor(DataType.FLOAT32, Shape.of(1, 2, 4));
                var memory = new TensorDescriptor(DataType.FLOAT32, Shape.of(1, 3, 3));
                Model model = TransformerDecoder.create("d", query, memory,
                        TransformerDecoder.Options.defaults(2, 5, policy, 7).paddingMask(true)
                                .dropout(.2).attentionDropout(.2));
                var inputs = inputs(model);
                var bindings = initialBindings(model);
                bindings.put(inputs.getFirst(), HostValue.floats(query.shape(), .5f, -.25f, .75f, .1f,
                        Float.NaN, Float.NaN, Float.NaN, Float.NaN));
                bindings.put(inputs.get(1), HostValue.floats(memory.shape(), .2f, -.3f, .6f, .4f, .1f, -.2f,
                        Float.NaN, Float.NaN, Float.NaN));
                bindings.put(inputs.get(2), mask(inputs.get(2), true, false));
                bindings.put(inputs.get(3), mask(inputs.get(3), true, true, false));
                Tensor output = model.forward(inputs, ForwardMode.TRAINING).output().cast(DataType.FLOAT64);
                var gradients = output.mul(output).sum().backward();
                var roots = new ArrayList<Tensor>(); roots.add(output);
                roots.add(gradients.get(inputs.getFirst()).cast(DataType.FLOAT64));
                roots.add(gradients.get(inputs.get(1)).cast(DataType.FLOAT64));
                for (String name : model.parameters())
                    roots.add(gradients.get(model.stateInputs().get(name)).cast(DataType.FLOAT64));
                var values = execution.compute(roots, bindings);
                for (var value : values) assertFinite(value.toDoubleArray());
                assertArrayEquals(new double[4], Arrays.copyOfRange(values.get(0).toDoubleArray(), 4, 8), 0);
                assertArrayEquals(new double[4], Arrays.copyOfRange(values.get(1).toDoubleArray(), 4, 8), 0);
                assertArrayEquals(new double[3], Arrays.copyOfRange(values.get(2).toDoubleArray(), 6, 9), 0);
            }
        }
    }

    @Test void everyNormalizationAndActivationIsCausalAndIgnoresNanPaddingInAllGradients() {
        var input = descriptor(1, 3, 4);
        try (var runtime = XlaBackend.open()) {
            var execution = Execution.on(runtime);
            for (var normalization : TransformerNormalization.values()) {
                for (var activation : FeedForward.Activation.values()) {
                    Model model = TransformerDecoder.create("d", input, options().normalization(normalization)
                            .feedForward(activation).paddingMask(true).rotary(true));
                    var inputs = inputs(model);
                    Tensor output = model.forward(inputs).getFirst();
                    var targets = new ArrayList<Tensor>(); targets.add(inputs.getFirst());
                    for (String name : model.parameters()) targets.add(model.stateInputs().get(name));
                    var bindings = initialBindings(model);
                    bindings.put(inputs.getFirst(), HostValue.doubles(input.shape(),
                            .2, -.3, .7, 1, -.5, .4, .9, -.1, Double.NaN, Double.NaN, Double.NaN, Double.NaN));
                    bindings.put(inputs.get(1), mask(inputs.get(1), true, true, false));
                    double[] actual = execution.compute(output, bindings).toDoubleArray();
                    var gradients = execution.backward(output.mul(output).sum(), targets, bindings).gradients();
                    for (var gradient : gradients) assertFinite(gradient.toDoubleArray());
                    assertFinite(actual);
                    for (int i = 8; i < 12; i++) {
                        assertEquals(0, actual[i]); assertEquals(0, gradients.getFirst().toDoubleArray()[i]);
                    }
                    bindings.put(inputs.getFirst(), HostValue.doubles(input.shape(),
                            .2, -.3, .7, 1, 7, -4, 5, 2, Double.NaN, Double.NaN, Double.NaN, Double.NaN));
                    double[] changed = execution.compute(output, bindings).toDoubleArray();
                    assertArrayEquals(Arrays.copyOf(actual, 4), Arrays.copyOf(changed, 4), 1e-11);
                    bindings.put(inputs.get(1), mask(inputs.get(1), false, false, false));
                    bindings.put(inputs.getFirst(), HostValue.doubles(input.shape(),
                            Double.NaN, Double.NaN, Double.NaN, Double.NaN, Double.NaN, Double.NaN,
                            Double.NaN, Double.NaN, Double.NaN, Double.NaN, Double.NaN, Double.NaN));
                    assertArrayEquals(new double[12], execution.compute(output, bindings).toDoubleArray(), 0);
                    for (var gradient : execution.backward(output.mul(output).sum(), targets, bindings).gradients())
                        assertArrayEquals(new double[gradient.toDoubleArray().length], gradient.toDoubleArray(), 0);
                }
            }
        }
    }

    @Test void crossDecoderMatchesScalarOracleAndEveryInputAndParameterGradientWithIndependentMemory() {
        Model model = TransformerDecoder.create("d", descriptor(1, 3, 2), descriptor(1, 4, 3),
                TransformerDecoder.Options.defaults(1, 3, PrecisionPolicy.FLOAT64, 9).paddingMask(true)
                        .normalization(TransformerNormalization.RMS_NORM).feedForward(FeedForward.Activation.SWIGLU));
        var inputs = inputs(model);
        double[] x = {.2, -.5, .7, .3, Double.NaN, Double.NaN};
        double[] memory = {.3, -.2, .8, Double.NaN, Double.NaN, Double.NaN, -.1, .6, .4, Double.NaN, Double.NaN, Double.NaN};
        boolean[] queryValid = {true, true, false}, memoryValid = {true, false, true, false};
        var targets = new ArrayList<Tensor>(inputs.subList(0, 2));
        var arrays = new ArrayList<double[]>(); arrays.add(x); arrays.add(memory);
        var parameters = new LinkedHashMap<String, double[]>();
        int parameter = 0;
        for (String name : model.parameters()) {
            Tensor tensor = model.stateInputs().get(name);
            double[] lanes = new double[Math.toIntExact(tensor.descriptor().shape().elementCount())];
            for (int i = 0; i < lanes.length; i++) lanes[i] = .25 * Math.sin(++parameter * .7) + (name.contains("Norm/") ? .8 : .1);
            parameters.put(name, lanes); targets.add(tensor); arrays.add(lanes);
        }
        var bindings = new LinkedHashMap<Tensor, HostValue>();
        for (int i = 0; i < targets.size(); i++) bindings.put(targets.get(i), HostValue.doubles(targets.get(i).descriptor().shape(), arrays.get(i)));
        bindings.put(inputs.get(2), mask(inputs.get(2), queryValid));
        bindings.put(inputs.get(3), mask(inputs.get(3), memoryValid));
        Tensor output = model.forward(inputs).getFirst(), loss = output.mul(output).sum();
        try (var runtime = XlaBackend.open()) {
            var execution = Execution.on(runtime);
            double[] actual = execution.compute(output, bindings).toDoubleArray();
            assertArrayEquals(oracle(x, memory, queryValid, memoryValid, parameters), actual, 2e-11);
            var gradients = execution.backward(loss, targets, bindings).gradients();
            for (int target = 0; target < targets.size(); target++) {
                double[] expected = new double[arrays.get(target).length];
                for (int lane = 0; lane < expected.length; lane++) {
                    double old = arrays.get(target)[lane];
                    if (!Double.isFinite(old)) continue;
                    arrays.get(target)[lane] = old + 1e-5;
                    double plus = squared(oracle(x, memory, queryValid, memoryValid, parameters));
                    arrays.get(target)[lane] = old - 1e-5;
                    double minus = squared(oracle(x, memory, queryValid, memoryValid, parameters));
                    arrays.get(target)[lane] = old; expected[lane] = (plus - minus) / 2e-5;
                }
                assertFinite(gradients.get(target).toDoubleArray());
                assertArrayEquals(expected, gradients.get(target).toDoubleArray(), 2e-7, "target=" + target);
            }
            assertArrayEquals(new double[]{0, 0}, Arrays.copyOfRange(gradients.getFirst().toDoubleArray(), 4, 6), 0);
            assertArrayEquals(new double[]{0, 0, 0}, Arrays.copyOfRange(gradients.get(1).toDoubleArray(), 3, 6), 0);
            assertArrayEquals(new double[]{0, 0, 0}, Arrays.copyOfRange(gradients.get(1).toDoubleArray(), 9, 12), 0);
            double[] changedMemory = memory.clone(); changedMemory[6] += 2;
            bindings.put(inputs.get(1), HostValue.doubles(inputs.get(1).descriptor().shape(), changedMemory));
            double[] influenced = execution.compute(output, bindings).toDoubleArray();
            assertTrue(Math.abs(influenced[0] - actual[0]) + Math.abs(influenced[1] - actual[1]) > 1e-7);
            bindings.put(inputs.get(1), HostValue.doubles(inputs.get(1).descriptor().shape(), memory));
            bindings.put(inputs.getFirst(), HostValue.doubles(inputs.getFirst().descriptor().shape(), .2, -.5, 4, -2, Double.NaN, Double.NaN));
            assertArrayEquals(Arrays.copyOf(actual, 2), Arrays.copyOf(execution.compute(output, bindings).toDoubleArray(), 2), 1e-11);
            bindings.put(inputs.getFirst(), HostValue.doubles(inputs.getFirst().descriptor().shape(), x));
            bindings.put(inputs.get(3), mask(inputs.get(3), false, false, false, false));
            double[] empty = execution.compute(output, bindings).toDoubleArray();
            assertArrayEquals(oracle(x, memory, queryValid, new boolean[4], parameters), empty, 2e-11);
            assertTrue(squared(empty) > .01);
            for (int i = 0; i < memory.length; i++) changedMemory[i] = Double.NaN;
            bindings.put(inputs.get(1), HostValue.doubles(inputs.get(1).descriptor().shape(), changedMemory));
            assertArrayEquals(empty, execution.compute(output, bindings).toDoubleArray(), 0);
            for (var gradient : execution.backward(loss, targets, bindings).gradients()) assertFinite(gradient.toDoubleArray());
            assertArrayEquals(new double[12], execution.backward(loss, List.of(inputs.get(1)), bindings).gradients().getFirst().toDoubleArray(), 0);
        }
    }

    @Test void dropoutThreadsEveryBranchStateAndInferenceDoesNotConsumeIt() {
        Model model = TransformerDecoder.create("d", descriptor(1, 3, 4), descriptor(1, 2, 3),
                options().dropout(.4).attentionDropout(.3));
        var inputs = inputs(model);
        var bindings = initialBindings(model);
        bindings.put(inputs.getFirst(), HostValue.doubles(inputs.getFirst().descriptor().shape(), .1, .2, -.4, .7, .8, -.3, .5, .9, -.1, .6, .4, -.8));
        bindings.put(inputs.get(1), HostValue.doubles(inputs.get(1).descriptor().shape(), .4, -.2, .3, .8, .1, -.5));
        var train = model.forward(inputs, ForwardMode.TRAINING);
        var inference = model.forward(inputs, ForwardMode.INFERENCE);
        assertTrue(inference.updates().isEmpty());
        try (var runtime = XlaBackend.open()) {
            var execution = Execution.on(runtime);
            double[] infer = execution.compute(inference.output(), bindings).toDoubleArray();
            double[] first = execution.compute(train.output(), bindings).toDoubleArray();
            var names = new ArrayList<>(train.updates().keySet());
            var next = execution.compute(names.stream().map(train.updates()::get).toList(), bindings);
            assertEquals(6, next.size());
            for (int i = 0; i < names.size(); i++) {
                assertEquals(StateRole.RNG, model.schema().entry(names.get(i)).role());
                assertTrue(next.get(i).toLongArray()[1] > bindings.get(model.stateInputs().get(names.get(i))).toLongArray()[1]);
                bindings.put(model.stateInputs().get(names.get(i)), next.get(i));
            }
            assertArrayEquals(infer, execution.compute(inference.output(), bindings).toDoubleArray(), 0);
            assertFalse(Arrays.equals(first, execution.compute(train.output(), bindings).toDoubleArray()));
        }
    }

    /** Independent scalar RMSNorm, causal/cross softmax, residuals, and SwiGLU MLP. */
    private static double[] oracle(double[] x, double[] memory, boolean[] valid, boolean[] memoryValid,
                                   Map<String, double[]> p) {
        double[] residual = x.clone();
        for (int row = 0; row < 3; row++) if (!valid[row]) Arrays.fill(residual, row * 2, row * 2 + 2, 0);
        double[] self = attention(rms(residual, valid, "d/selfAttentionNorm", p), residual, valid, valid, true, "d/selfAttention", p);
        for (int i = 0; i < residual.length; i++) residual[i] += self[i];
        double[] cross = attention(rms(residual, valid, "d/crossAttentionNorm", p), memory, valid, memoryValid, false, "d/crossAttention", p);
        for (int i = 0; i < residual.length; i++) residual[i] += cross[i];
        double[] normalized = rms(residual, valid, "d/feedForwardNorm", p);
        for (int row = 0; row < 3; row++) if (valid[row]) {
            double[] value = affine(normalized, row, 2, 3, "d/feedForward/value", p);
            double[] gate = affine(normalized, row, 2, 3, "d/feedForward/gate", p);
            for (int i = 0; i < 3; i++) value[i] *= gate[i] / (1 + Math.exp(-gate[i]));
            double[] projected = affine(value, 0, 3, 2, "d/feedForward/output", p);
            for (int i = 0; i < 2; i++) residual[row * 2 + i] += projected[i];
        }
        return residual;
    }

    private static double[] rms(double[] x, boolean[] valid, String name, Map<String, double[]> p) {
        double[] output = new double[x.length];
        for (int row = 0; row < 3; row++) if (valid[row]) {
            double scale = 1 / Math.sqrt((x[row * 2] * x[row * 2] + x[row * 2 + 1] * x[row * 2 + 1]) / 2 + 1e-5);
            for (int i = 0; i < 2; i++) output[row * 2 + i] = x[row * 2 + i] * scale * p.get(name + "/scale")[i];
        }
        return output;
    }

    private static double[] attention(double[] query, double[] memory, boolean[] qValid, boolean[] kValid,
                                      boolean self, String name, Map<String, double[]> p) {
        // Self keys and values use the same normalized tensor as queries.
        if (self) memory = query;
        int keys = self ? 3 : 4, memoryWidth = self ? 2 : 3;
        double[] output = new double[6];
        for (int q = 0; q < 3; q++) if (qValid[q]) {
            double[] projectedQ = affine(query, q, 2, 2, name + "/query", p);
            double[] scores = new double[keys]; Arrays.fill(scores, Double.NEGATIVE_INFINITY);
            double max = Double.NEGATIVE_INFINITY;
            for (int k = 0; k < keys; k++) if (kValid[k] && (!self || k <= q)) {
                double[] projectedK = affine(memory, k, memoryWidth, 2, name + "/key", p);
                scores[k] = (projectedQ[0] * projectedK[0] + projectedQ[1] * projectedK[1]) / Math.sqrt(2);
                max = Math.max(max, scores[k]);
            }
            if (max == Double.NEGATIVE_INFINITY) continue;
            double sum = 0; for (double score : scores) sum += Math.exp(score - max);
            double[] merged = new double[2];
            for (int k = 0; k < keys; k++) if (scores[k] != Double.NEGATIVE_INFINITY) {
                double[] value = affine(memory, k, memoryWidth, 2, name + "/value", p);
                for (int i = 0; i < 2; i++) merged[i] += Math.exp(scores[k] - max) / sum * value[i];
            }
            double[] projected = affine(merged, 0, 2, 2, name + "/output", p);
            System.arraycopy(projected, 0, output, q * 2, 2);
        }
        return output;
    }

    private static double[] affine(double[] x, int row, int in, int out, String name, Map<String, double[]> p) {
        double[] output = p.get(name + "/bias").clone(), weight = p.get(name + "/weight");
        for (int o = 0; o < out; o++) for (int i = 0; i < in; i++) output[o] += x[row * in + i] * weight[o * in + i];
        return output;
    }

    private static double squared(double[] values) { double sum = 0; for (double value : values) sum += value * value; return sum; }
    private static void assertFinite(double[] values) { for (double value : values) assertTrue(Double.isFinite(value)); }
    private static TransformerDecoder.Options options() { return TransformerDecoder.Options.defaults(2, 5, PrecisionPolicy.FLOAT64, 17); }
    private static TensorDescriptor descriptor(long... shape) { return new TensorDescriptor(DataType.FLOAT64, Shape.of(shape)); }
    private static List<Tensor> inputs(Model model) { return model.inputDescriptors().stream().map(Tensor::input).toList(); }
    private static HostValue mask(Tensor tensor, boolean... valid) {
        byte[] bytes = new byte[valid.length]; for (int i = 0; i < bytes.length; i++) bytes[i] = valid[i] ? (byte) 1 : 0;
        return HostValue.copyOf(tensor.descriptor(), bytes);
    }
    private static Map<Tensor, HostValue> initialBindings(Model model) {
        var bindings = new LinkedHashMap<Tensor, HostValue>();
        var snapshot = model.initialState();
        model.stateInputs().forEach((name, tensor) -> bindings.put(tensor,
                HostValue.copyOf(tensor.descriptor(), snapshot.data(name).toArray(ValueLayout.JAVA_BYTE))));
        return bindings;
    }
}
