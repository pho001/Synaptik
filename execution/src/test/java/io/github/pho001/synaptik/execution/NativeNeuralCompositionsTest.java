package io.github.pho001.synaptik.execution;

import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelProgram;
import io.github.pho001.synaptik.graph.capture.CaptureRequest;
import io.github.pho001.synaptik.graph.capture.GraphCapture;
import io.github.pho001.synaptik.graph.capture.StatefulGraph;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.ops.ConvolutionOps;
import io.github.pho001.synaptik.tensor.ops.ConvolutionOps.CausalActivation;
import io.github.pho001.synaptik.tensor.ops.TransformerOps;
import io.github.pho001.synaptik.tensor.ops.TransformerOps.LinearAttentionOptions;
import io.github.pho001.synaptik.tensor.ops.TransformerOps.LinearUpdate;
import io.github.pho001.synaptik.tensor.ops.TransformerOps.PositionIndexing;
import io.github.pho001.synaptik.tensor.ops.TransformerOps.RotaryOptions;
import io.github.pho001.synaptik.tensor.ops.TransformerOps.RotaryPairing;
import io.github.pho001.synaptik.tensor.shape.DynamicDimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.nio.file.Path;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.OptionalDouble;
import java.util.OptionalLong;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertThrows;

class NativeNeuralCompositionsTest {
    @TempDir Path directory;

    @Test void causalChunksMatchTheWholeSequenceWithVariableChannelsAfterArtifactReload() throws Exception {
        var one = new StaticDimension(1);
        var channels = new DynamicDimension("channels");
        var time = new DynamicDimension("chunk");
        var x = f32(Shape.ofDimensions(one, channels, time));
        var w = f32(Shape.ofDimensions(channels, one, new StaticDimension(3)));
        var past = f32(Shape.ofDimensions(one, channels, new StaticDimension(2)));
        var result = ConvolutionOps.causalConv1d(x, w, null, past, CausalActivation.IDENTITY);
        var restored = reload("causal.synmodel", List.of(x, w, past), List.of(result.output(), result.nextState()));
        for (String provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider));
                 var session = Execution.on(runtime).load(restored).polymorphic().compileInference()) {
                var weights = floats(Shape.of(2, 1, 3), 1, 10, 100, 1, 10, 100);
                var initial = floats(Shape.of(1, 2, 2), 1, 2, 3, 4);
                var first = session.run(List.of(floats(Shape.of(1, 2, 1), 5, 6), weights, initial));
                assertArrayEquals(new float[]{521, 643}, first.getFirst().toFloatArray());
                assertArrayEquals(new float[]{2, 5, 4, 6}, first.getLast().toFloatArray());
                var second = session.run(List.of(floats(Shape.of(1, 2, 2), 7, 8, 9, 10), weights, first.getLast()));
                assertArrayEquals(new float[]{752, 875, 964, 1096}, second.getFirst().toFloatArray());
                var whole = session.run(List.of(floats(Shape.of(1, 2, 3), 5, 7, 8, 6, 9, 10), weights, initial));
                assertArrayEquals(new float[]{521, 752, 875, 643, 964, 1096}, whole.getFirst().toFloatArray());
                assertArrayEquals(new float[]{7, 8, 9, 10}, second.getLast().toFloatArray());
                assertArrayEquals(second.getLast().toFloatArray(), whole.getLast().toFloatArray());
                var empty = session.run(List.of(floats(Shape.of(1, 2, 0)), weights, initial));
                assertEquals(Shape.of(1, 2, 0), empty.getFirst().descriptor().shape());
                assertArrayEquals(initial.toFloatArray(), empty.getLast().toFloatArray());
                var single = session.run(List.of(floats(Shape.of(1, 1, 1), 5), floats(Shape.of(1, 1, 3), 1, 10, 100),
                        floats(Shape.of(1, 1, 2), 1, 2)));
                assertArrayEquals(new float[]{521}, single.getFirst().toFloatArray());
            }
        }
    }

    @Test void causalOutputAndStateHaveAnalyticPullbacksAndKernelOneHasNoHistory() {
        var x = f32(Shape.of(1, 1, 2));
        var w = f32(Shape.of(1, 1, 3));
        var bias = f32(Shape.of(1));
        var past = f32(Shape.of(1, 1, 2));
        var result = ConvolutionOps.causalConv1d(x, w, bias, past, CausalActivation.IDENTITY);
        var bindings = Map.of(x, floats(Shape.of(1, 1, 2), 5, 7), w, floats(Shape.of(1, 1, 3), 2, 3, 4),
                bias, floats(Shape.of(1), 1), past, floats(Shape.of(1, 1, 2), 11, 13));
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"))) {
            var execution = Execution.on(runtime);
            var forward = execution.compute(List.of(result.output(), result.nextState()), bindings);
            assertArrayEquals(new float[]{82, 70}, forward.getFirst().toFloatArray());
            assertArrayEquals(new float[]{5, 7}, forward.getLast().toFloatArray());
            var gradients = execution.backward(result.output().sum().add(result.nextState().sum()), List.of(x, w, bias, past), bindings).gradients();
            assertArrayEquals(new float[]{8, 5}, gradients.get(0).toFloatArray());
            assertArrayEquals(new float[]{24, 18, 12}, gradients.get(1).toFloatArray());
            assertArrayEquals(new float[]{2}, gradients.get(2).toFloatArray());
            assertArrayEquals(new float[]{2, 5}, gradients.get(3).toFloatArray());

            var pointwise = f32(Shape.of(1, 1, 1));
            var activated = ConvolutionOps.causalConv1d(x, pointwise, bias, null, CausalActivation.SILU);
            var outputs = execution.compute(List.of(activated.output(), activated.nextState()), Map.of(
                    x, floats(Shape.of(1, 1, 2), -2, 3), pointwise, floats(Shape.of(1, 1, 1), 2), bias, floats(Shape.of(1), 1)));
            assertArrayEquals(new float[]{(float) (-3 / (1 + Math.exp(3))), (float) (7 / (1 + Math.exp(-7)))},
                    outputs.getFirst().toFloatArray(), 1e-6f);
            assertEquals(Shape.of(1, 1, 0), outputs.getLast().descriptor().shape());
        }
    }

    @Test void rotaryPrefixKeepsEachTailAndDifferentiatesTheIndexedCacheRows() {
        var x = f32(Shape.of(1, 1, 12));
        var cosine = f32(Shape.of(2, 3));
        var sine = f32(Shape.of(2, 3));
        var positions = Tensor.input(DataType.INT64, Shape.of(1, 1));
        var options = new RotaryOptions(OptionalLong.of(2), OptionalLong.of(4), RotaryPairing.INTERLEAVED,
                PositionIndexing.WRAP_NEGATIVE);
        var y = TransformerOps.rotaryEmbedding(x, cosine, sine, positions, options);
        var xValue = floats(Shape.of(1, 1, 12), 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12);
        var cosValue = floats(Shape.of(2, 3), 1, 1, 97, 0, 0, 98);
        var sinValue = floats(Shape.of(2, 3), 0, 0, 96, 1, 1, 95);
        var bindings = Map.of(x, xValue, cosine, cosValue, sine, sinValue, positions, HostValue.longs(Shape.of(1, 1), -1));
        var strict = TransformerOps.rotaryEmbedding(x, cosine, sine, positions,
                new RotaryOptions(options.packedHeads(), options.rotaryWidth(), options.pairing(), PositionIndexing.NON_NEGATIVE));
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"))) {
            var execution = Execution.on(runtime);
            assertArrayEquals(new float[]{-2, 1, -4, 3, 5, 6, -8, 7, -10, 9, 11, 12}, execution.compute(y, bindings).toFloatArray());
            var gradients = execution.backward(y.sum(), List.of(x, cosine, sine), bindings).gradients();
            assertArrayEquals(new float[]{1, -1, 1, -1, 1, 1, 1, -1, 1, -1, 1, 1}, gradients.get(0).toFloatArray());
            assertArrayEquals(new float[]{0, 0, 0, 18, 26, 0}, gradients.get(1).toFloatArray());
            assertArrayEquals(new float[]{0, 0, 0, -2, -2, 0}, gradients.get(2).toFloatArray());
            assertThrows(IllegalArgumentException.class, () -> execution.compute(strict, bindings));
            assertThrows(IllegalArgumentException.class, () -> execution.compute(y,
                    Map.of(x, xValue, cosine, cosValue, sine, sinValue, positions, HostValue.longs(Shape.of(1, 1), -3))));
        }
    }

    @Test void swiGluAlphaOnlyChangesTheSigmoidArgumentAndBothInputsDifferentiate() {
        var shape = Shape.of(2);
        var gate = Tensor.input(DataType.FLOAT64, shape);
        var value = Tensor.input(DataType.FLOAT64, shape);
        var y = TransformerOps.swiGlu(gate, value, .5f);
        var bindings = Map.of(gate, HostValue.doubles(shape, 2, -2), value, HostValue.doubles(shape, 3, 4));
        assertThrows(IllegalArgumentException.class, () -> TransformerOps.swiGlu(gate, Tensor.input(DataType.FLOAT64, Shape.of(1)), .5f));
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"))) {
            var execution = Execution.on(runtime);
            double positive = 1 / (1 + Math.exp(-1));
            double negative = 1 - positive;
            assertArrayEquals(new double[]{6 * positive, -8 * negative}, execution.compute(y, bindings).toDoubleArray(), 1e-12);
            var gradients = execution.backward(y.sum(), List.of(gate, value), bindings).gradients();
            assertArrayEquals(new double[]{3 * positive * (1 + negative), 4 * negative * (1 - positive)},
                    gradients.getFirst().toDoubleArray(), 1e-12);
            assertArrayEquals(new double[]{2 * positive, -2 * negative}, gradients.getLast().toDoubleArray(), 1e-12);
        }
    }

    @Test void groupedLinearAttentionUsesOneStatePerKvHeadAndPullsBackThroughTheRecurrence() {
        var q = f32(Shape.of(1, 2, 2));
        var k = f32(Shape.of(1, 2, 1));
        var v = f32(k.descriptor().shape());
        var past = f32(Shape.of(1, 1, 1, 1));
        var decay = f32(k.descriptor().shape());
        var beta = f32(k.descriptor().shape());
        var bindings = Map.of(q, floats(q.descriptor().shape(), 1, 2, 3, 4), k, floats(k.descriptor().shape(), 2, 1),
                v, floats(v.descriptor().shape(), 5, 7), past, floats(past.descriptor().shape(), 3),
                decay, floats(decay.descriptor().shape(), (float) Math.log(.5), (float) Math.log(.5)),
                beta, floats(beta.descriptor().shape(), .5f, .25f));
        assertThrows(IllegalArgumentException.class, () -> new LinearAttentionOptions(3, 2, LinearUpdate.LINEAR, OptionalDouble.empty()));
        var empty = f32(Shape.of(1, 0, 1));
        var emptyResult = TransformerOps.linearAttention(f32(Shape.of(1, 0, 2)), empty, empty, past, null, null,
                new LinearAttentionOptions(2, 1, LinearUpdate.LINEAR, OptionalDouble.empty()));
        assertEquals(Shape.of(1, 0, 2), emptyResult.output().descriptor().shape());
        assertSame(past, emptyResult.nextState());
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"))) {
            var execution = Execution.on(runtime);
            for (var rule : LinearUpdate.values()) {
                boolean gated = rule == LinearUpdate.GATED || rule == LinearUpdate.GATED_DELTA;
                boolean delta = rule == LinearUpdate.DELTA || rule == LinearUpdate.GATED_DELTA;
                var options = new LinearAttentionOptions(2, 1, rule, OptionalDouble.empty());
                var result = TransformerOps.linearAttention(q, k, v, past, gated ? decay : null, delta ? beta : null, options);
                float first = switch (rule) {
                    case LINEAR -> 13;
                    case GATED -> 11.5f;
                    case DELTA -> 2;
                    case GATED_DELTA -> 3.5f;
                };
                float last = switch (rule) {
                    case LINEAR -> 20;
                    case GATED -> 12.75f;
                    case DELTA -> 3.25f;
                    case GATED_DELTA -> 3.0625f;
                };
                var actual = execution.compute(List.of(result.output(), result.nextState()), bindings);
                assertArrayEquals(new float[]{first, 2 * first, 3 * last, 4 * last}, actual.getFirst().toFloatArray(), 1e-6f);
                assertEquals(past.descriptor().shape(), actual.getLast().descriptor().shape());
                assertArrayEquals(new float[]{last}, actual.getLast().toFloatArray(), 1e-6f);
                if (rule == LinearUpdate.GATED_DELTA) {
                    var gradients = execution.backward(result.output().sum().add(result.nextState().sum()),
                            List.of(q, k, v, past, decay, beta), bindings).gradients();
                    assertArrayEquals(new float[]{first, first, last, last}, gradients.get(0).toFloatArray(), 1e-6f);
                    assertArrayEquals(new float[]{-3, 7}, gradients.get(1).toFloatArray(), 1e-6f);
                    assertArrayEquals(new float[]{6, 2}, gradients.get(2).toFloatArray(), 1e-6f);
                    assertArrayEquals(new float[]{-3}, gradients.get(3).toFloatArray(), 1e-6f);
                    assertArrayEquals(new float[]{-9, 10.5f}, gradients.get(4).toFloatArray(), 1e-6f);
                    assertArrayEquals(new float[]{24, 42}, gradients.get(5).toFloatArray(), 1e-6f);
                }
            }
        }
    }

    @Test void nativeTransformerPipelineSurvivesArtifactReloadOnBothCpuProviders() throws Exception {
        var x = f32(Shape.of(1, 2, 2));
        var cosine = f32(Shape.of(1, 2, 1));
        var sine = f32(cosine.descriptor().shape());
        var key = f32(x.descriptor().shape());
        var value = f32(cosine.descriptor().shape());
        var rotary = TransformerOps.rotaryEmbedding(x, cosine, sine, null,
                new RotaryOptions(OptionalLong.of(1), OptionalLong.empty(), RotaryPairing.SPLIT_HALVES, PositionIndexing.NON_NEGATIVE));
        var attention = TransformerOps.linearAttention(rotary, key, value, null, null, null,
                new LinearAttentionOptions(1, 1, LinearUpdate.LINEAR, OptionalDouble.of(1)));
        var gated = TransformerOps.swiGlu(attention.output(), value, .5);
        var restored = reload("transformer.synmodel", List.of(x, cosine, sine, key, value),
                List.of(rotary, attention.output(), gated, attention.nextState()));
        var args = List.of(floats(Shape.of(1, 2, 2), 1, 2, 3, 4), floats(Shape.of(1, 2, 1), 0, 1),
                floats(Shape.of(1, 2, 1), 1, 0), floats(Shape.of(1, 2, 2), 1, 0, 0, 1), floats(Shape.of(1, 2, 1), 5, 7));
        for (String provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider));
                 var session = Execution.on(runtime).load(restored).compileInference()) {
                var actual = session.run(args);
                assertArrayEquals(new float[]{-2, 1, 3, 4}, actual.get(0).toFloatArray());
                assertArrayEquals(new float[]{-10, 43}, actual.get(1).toFloatArray());
                assertArrayEquals(new float[]{(float) (-50 / (1 + Math.exp(5))), (float) (301 / (1 + Math.exp(-21.5)))},
                        actual.get(2).toFloatArray(), 1e-6f);
                assertArrayEquals(new float[]{5, 7}, actual.get(3).toFloatArray());
            }
        }
    }

    private ModelArtifact reload(String name, List<Tensor> inputs, List<Tensor> outputs) throws Exception {
        var capture = GraphCapture.capture(CaptureRequest.forward(outputs).withInputs(inputs));
        var schema = new StateSchema(List.of());
        var program = new ModelProgram(new StatefulGraph(capture, schema, List.of(), outputs.size()), Optional.empty(), Map.of());
        var file = directory.resolve(name);
        Artifacts.save(file, new ModelArtifact(program, StateSnapshot.of(schema, Map.of())));
        return Artifacts.loadCurrent(file);
    }

    private static Tensor f32(Shape shape) {
        return Tensor.input(DataType.FLOAT32, shape);
    }

    private static HostValue floats(Shape shape, float... values) {
        return HostValue.floats(shape, values);
    }
}
