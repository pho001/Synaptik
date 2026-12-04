package io.github.pho001.synaptik.extensions.onnx;

import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelProgram;
import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.ModelProto;
import io.github.pho001.synaptik.graph.capture.CaptureRequest;
import io.github.pho001.synaptik.graph.capture.GraphCapture;
import io.github.pho001.synaptik.graph.capture.StatefulGraph;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.FunctionBody;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorProducer;
import io.github.pho001.synaptik.tensor.autograd.RuntimeAutograd;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.IndexOperation;
import io.github.pho001.synaptik.tensor.operation.SpatialOperation;
import io.github.pho001.synaptik.tensor.ops.ConvolutionOps;
import io.github.pho001.synaptik.tensor.ops.ConvolutionOps.CausalActivation;
import io.github.pho001.synaptik.tensor.ops.QuantizedConvolutionOps;
import io.github.pho001.synaptik.tensor.ops.TransformerOps;
import io.github.pho001.synaptik.tensor.ops.TransformerOps.LinearAttentionOptions;
import io.github.pho001.synaptik.tensor.ops.TransformerOps.LinearUpdate;
import io.github.pho001.synaptik.tensor.ops.TransformerOps.PositionIndexing;
import io.github.pho001.synaptik.tensor.ops.TransformerOps.RotaryOptions;
import io.github.pho001.synaptik.tensor.ops.TransformerOps.RotaryPairing;
import io.github.pho001.synaptik.tensor.shape.DynamicDimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.lang.foreign.MemorySegment;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.OptionalDouble;
import java.util.OptionalLong;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class OnnxNativeNeuralCompositionsTest {
    @TempDir Path directory;

    @Test void exportsNativeRotaryCausalConvolutionAndLinearAttentionPipeline() throws Exception {
        var query = f32(1, 2, 2);
        var cosine = f32(1, 2, 1);
        var sine = f32(1, 2, 1);
        var key = f32(1, 2, 2);
        var input = f32(1, 1, 2);
        var weights = f32(1, 1, 2);
        var causal = ConvolutionOps.causalConv1d(input, weights, null, null, CausalActivation.IDENTITY);
        var values = causal.output().permute(0, 2, 1);
        var rotated = TransformerOps.rotaryEmbedding(query, cosine, sine, null,
                new RotaryOptions(OptionalLong.of(1), OptionalLong.empty(), RotaryPairing.SPLIT_HALVES, PositionIndexing.NON_NEGATIVE));
        var linear = TransformerOps.linearAttention(rotated, key, values, null, null, null,
                new LinearAttentionOptions(1, 1, LinearUpdate.LINEAR, OptionalDouble.of(1)));
        var gated = TransformerOps.swiGlu(linear.output(), values, .5);
        var graph = GraphCapture.capture(CaptureRequest.forward(List.of(gated, linear.nextState(), causal.nextState()))
                .withInputs(List.of(query, cosine, sine, key, input, weights)));
        var schema = new StateSchema(List.of());
        var program = new ModelProgram(new StatefulGraph(graph, schema, List.of(), 3), Optional.empty(), Map.of())
                .withPortNames(List.of("query", "cos", "sin", "key", "stream", "filter"), List.of("gated", "matrix", "history"));
        var artifact = directory.resolve("native-compositions.synmodel");
        Artifacts.save(artifact, new ModelArtifact(program, StateSnapshot.of(schema, Map.of())));
        var nativeModel = Artifacts.loadCurrent(artifact);
        var file = directory.resolve("native-compositions.onnx");
        Onnx.write(file, nativeModel);
        var proto = ModelProto.parseFrom(Files.readAllBytes(file));
        var nodes = proto.getGraph().getNodeList();
        assertTrue(nodes.stream().allMatch(node -> node.getDomain().isEmpty()));
        for (var op : List.of("Conv", "Scan", "Sigmoid")) {
            assertTrue(nodes.stream().anyMatch(node -> node.getOpType().equals(op)), op);
        }

        var restored = Onnx.read(file);
        var inputs = List.of(HostValue.floats(Shape.of(1, 2, 2), 1, 2, 3, 4), HostValue.floats(Shape.of(1, 2, 1), 0, 1),
                HostValue.floats(Shape.of(1, 2, 1), 1, 0), HostValue.floats(Shape.of(1, 2, 2), 1, 0, 0, 1),
                HostValue.floats(Shape.of(1, 1, 2), 1, 2), HostValue.floats(Shape.of(1, 1, 2), 2, 3));
        for (var provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
                for (var model : List.of(nativeModel, restored))
                    try (var session = Execution.on(runtime).load(model).compileInference()) {
                        var actual = session.run(inputs);
                        assertEquals(Shape.of(1, 2, 1), actual.getFirst().descriptor().shape());
                        assertArrayEquals(new float[]{(float) (-18 / (1 + Math.exp(3))), (float) (328 / (1 + Math.exp(-20.5)))},
                                actual.getFirst().toFloatArray(), 1e-5f, provider);
                        assertEquals(Shape.of(1, 1, 2, 1), actual.get(1).descriptor().shape());
                        assertArrayEquals(new float[]{3, 8}, actual.get(1).toFloatArray(), provider);
                        assertEquals(Shape.of(1, 1, 1), actual.getLast().descriptor().shape());
                        assertArrayEquals(new float[]{2}, actual.getLast().toFloatArray(), provider);
                    }
            }
        }
        OnnxConformance.checkNativeExport(file, "native-transformer-compositions");
    }

    @Test void nativeCausalStateChunksAndPullbacksUseActualIndependentExtents() throws Exception {
        var x = symbolic("b", "c", "t");
        var w = symbolic("filters", "per_group", "width");
        var bias = symbolic("bias_channels");
        var past = symbolic("state_batch", "state_channels", "state_width");
        var inputs = List.of(x, w, bias, past);
        var result = ConvolutionOps.causalConv1d(x, w, bias, past, CausalActivation.IDENTITY);
        var loss = result.output().sum().add(result.nextState().sum());
        var gradients = RuntimeAutograd.vjp(FunctionBody.recomputing(inputs, List.of(loss)), 0, inputs,
                Tensor.scalar(ScalarValue.float32(1)), List.of(0, 1, 2, 3));
        var outputs = List.of(result.output(), result.nextState(), gradients.get(0), gradients.get(1), gradients.get(2), gradients.get(3));
        var graph = GraphCapture.capture(CaptureRequest.forward(outputs).withInputs(inputs));
        var empty = new StateSchema(List.of());
        var program = new ModelProgram(new StatefulGraph(graph, empty, List.of(), outputs.size()), Optional.empty(), Map.of())
                .withPortNames(List.of("stream", "weights", "bias", "past"),
                        List.of("output", "next", "d_stream", "d_weights", "d_bias", "d_past"));
        var artifact = directory.resolve("causal-chunks.synmodel");
        Artifacts.save(artifact, new ModelArtifact(program, StateSnapshot.of(empty, Map.of())));
        var nativeModel = Artifacts.loadCurrent(artifact);
        var wire = directory.resolve("causal-chunks.onnx");
        Onnx.write(wire, nativeModel);
        var decoded = Onnx.read(wire);

        var whole = HostValue.floats(Shape.of(1, 2, 3), 17, 19, 23, 29, 31, 37);
        var weights = HostValue.floats(Shape.of(2, 1, 3), 2, -1, 3, -2, 1, 2);
        var offset = HostValue.floats(Shape.of(2), 1, -3);
        var start = HostValue.floats(Shape.of(1, 2, 2), 5, 7, 11, 13);
        for (var backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend))) {
            for (var model : List.of(nativeModel, decoded)) try (var session = Execution.on(runtime).load(model).polymorphic().compileInference()) {
                var all = session.run(List.of(whole, weights, offset, start));
                check(all.get(0), Shape.of(1, 2, 3), 55, 55, 85, 46, 62, 44);
                check(all.get(1), Shape.of(1, 2, 2), 19, 23, 31, 37);
                assertArrayEquals(new float[]{4, 3, 4, 1, 4, 3}, all.get(2).toFloatArray(), 0,
                        () -> backend + (model == nativeModel ? " native" : " ONNX reimport"));
                assertEquals(Shape.of(1, 2, 3), all.get(2).descriptor().shape());
                check(all.get(3), Shape.of(2, 1, 3), 29, 43, 59, 53, 73, 97);
                check(all.get(4), Shape.of(2), 3, 3);
                check(all.get(5), Shape.of(1, 2, 2), 2, 1, -2, -1);
                var first = session.run(List.of(HostValue.floats(Shape.of(1, 2, 1), 17, 29), weights, offset, start));
                check(first.getFirst(), Shape.of(1, 2, 1), 55, 46);
                check(first.get(1), Shape.of(1, 2, 2), 7, 17, 13, 29);
                var rest = session.run(List.of(HostValue.floats(Shape.of(1, 2, 2), 19, 23, 31, 37), weights, offset, first.get(1)));
                check(rest.getFirst(), Shape.of(1, 2, 2), 55, 85, 62, 44);
                assertArrayEquals(all.get(1).toFloatArray(), rest.get(1).toFloatArray(), backend);
                var pointwise = session.run(List.of(whole, HostValue.floats(Shape.of(2, 1, 1), 2, -1), offset,
                        HostValue.floats(Shape.of(1, 2, 0))));
                check(pointwise.getFirst(), Shape.of(1, 2, 3), 35, 39, 47, -32, -34, -40);
                check(pointwise.get(1), Shape.of(1, 2, 0));
                var emptyChunk = HostValue.floats(Shape.of(1, 2, 0));
                var unchanged = session.run(List.of(emptyChunk, weights, offset, start));
                check(unchanged.get(1), Shape.of(1, 2, 2), 5, 7, 11, 13);
                assertThrows(IllegalArgumentException.class, () -> session.run(List.of(emptyChunk,
                        HostValue.floats(Shape.of(1, 2, 3), 2, -1, 3, -2, 1, 2), offset, start)), backend);
            }
        }
        OnnxConformance.checkNativeExport(wire, "native-causal-state-chunks");
    }

    @Test void linearAttentionStreamsIndependentSymbolicHeadWidthsAndGateLayouts() throws Exception {
        var query = symbolic("b", "t", "query_width");
        var key = symbolic("key_batch", "key_time", "key_width");
        var value = symbolic("value_batch", "value_time", "value_width");
        var past = symbolic("state_batch", "state_heads", "state_key", "state_value");
        var decay = symbolic("decay_batch", "decay_time", "decay_width");
        var beta = symbolic("beta_batch", "beta_time", "beta_width");
        var inputs = List.of(query, key, value, past, decay, beta);
        var result = TransformerOps.linearAttention(query, key, value, past, decay, beta,
                new LinearAttentionOptions(4, 2, LinearUpdate.GATED_DELTA, OptionalDouble.empty()));
        var loss = result.output().sum().add(result.nextState().sum());
        var grads = RuntimeAutograd.vjp(FunctionBody.recomputing(inputs, List.of(loss)), 0, inputs,
                Tensor.scalar(ScalarValue.float32(1)), List.of(0, 3));
        var outputs = List.of(result.output(), result.nextState(), grads.getFirst(), grads.getLast());
        var graph = GraphCapture.capture(CaptureRequest.forward(outputs).withInputs(inputs));
        var schema = new StateSchema(List.of());
        var program = new ModelProgram(new StatefulGraph(graph, schema, List.of(), outputs.size()), Optional.empty(), Map.of())
                .withPortNames(List.of("query", "key", "value", "past", "decay", "beta"),
                        List.of("output", "next", "d_query", "d_past"));
        var file = directory.resolve("linear-symbolic.synmodel");
        Artifacts.save(file, new ModelArtifact(program, StateSnapshot.of(schema, Map.of())));
        var nativeModel = Artifacts.loadCurrent(file);
        var wire = directory.resolve("linear-symbolic.onnx");
        Onnx.write(wire, nativeModel);
        var decoded = Onnx.read(wire);

        var qRow = new float[]{1, 0, 0, 1, 1, 0, 0, 1};
        var q = HostValue.floats(Shape.of(1, 2, 8), 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1);
        var k = HostValue.floats(Shape.of(1, 2, 4), 1, 0, 0, 1, 0, 1, 1, 0);
        var v = HostValue.floats(Shape.of(1, 2, 2), 11, 13, 17, 19);
        var initial = HostValue.floats(Shape.of(1, 2, 2, 1), 2, 3, 5, 7);
        var gates = HostValue.floats(Shape.of(1, 2, 2), 0, 0, 0, 0);
        var rates = HostValue.floats(Shape.of(1, 2, 1), 1, 1);
        float scale = (float) (1 / Math.sqrt(2));
        for (var backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend))) {
            for (var model : List.of(nativeModel, decoded)) try (var session = Execution.on(runtime).load(model).polymorphic().compileInference()) {
                var all = session.run(List.of(q, k, v, initial, gates, rates));
                assertEquals(Shape.of(1, 2, 4), all.getFirst().descriptor().shape());
                assertArrayEquals(new float[]{11 * scale, 3 * scale, 5 * scale, 13 * scale,
                        11 * scale, 17 * scale, 19 * scale, 13 * scale}, all.getFirst().toFloatArray(), 1e-5f, backend);
                check(all.get(1), Shape.of(1, 2, 2, 1), 11, 17, 19, 13);
                assertEquals(q.descriptor().shape(), all.get(2).descriptor().shape());
                assertArrayEquals(new float[]{11 * scale, 3 * scale, 11 * scale, 3 * scale, 5 * scale, 13 * scale, 5 * scale, 13 * scale,
                        11 * scale, 17 * scale, 11 * scale, 17 * scale, 19 * scale, 13 * scale, 19 * scale, 13 * scale},
                        all.get(2).toFloatArray(), 1e-5f, backend);
                assertArrayEquals(new float[]{0, scale, scale, 0}, all.getLast().toFloatArray(), 1e-6f, backend);
                var row = HostValue.floats(Shape.of(1, 1, 8), qRow);
                var zero = HostValue.floats(Shape.of(1, 1, 2), 0, 0);
                var one = HostValue.floats(Shape.of(1, 1, 1), 1);
                var first = session.run(List.of(row, HostValue.floats(Shape.of(1, 1, 4), 1, 0, 0, 1),
                        HostValue.floats(Shape.of(1, 1, 2), 11, 13), initial, zero, one));
                var rest = session.run(List.of(row, HostValue.floats(Shape.of(1, 1, 4), 0, 1, 1, 0),
                        HostValue.floats(Shape.of(1, 1, 2), 17, 19), first.get(1), zero, one));
                check(rest.get(1), Shape.of(1, 2, 2, 1), 11, 17, 19, 13);
                assertArrayEquals(Arrays.copyOfRange(all.getFirst().toFloatArray(), 4, 8), rest.getFirst().toFloatArray(), 0, backend);

                var other = session.run(List.of(HostValue.floats(Shape.of(1, 1, 4), 1, 2, 3, 4),
                        HostValue.floats(Shape.of(1, 1, 2), 1, 1), HostValue.floats(Shape.of(1, 1, 4), 2, 3, 5, 7),
                        HostValue.floats(Shape.of(1, 2, 1, 2), 11, 13, 17, 19), zero,
                        HostValue.floats(Shape.of(1, 1, 2), 1, 1)));
                check(other.getFirst(), Shape.of(1, 1, 8), 2, 3, 4, 6, 15, 21, 20, 28);
                assertEquals(Shape.of(1, 1, 4), other.get(2).descriptor().shape());
                assertArrayEquals(new float[]{5, 5, 12, 12}, other.get(2).toFloatArray(), 0,
                        () -> backend + (model == nativeModel ? " native" : " reimported"));
                check(other.getLast(), Shape.of(1, 2, 1, 2), 0, 0, 0, 0);
                var emptyQ = HostValue.floats(Shape.of(1, 0, 8));
                var emptyK = HostValue.floats(Shape.of(1, 0, 4));
                var emptyV = HostValue.floats(Shape.of(1, 0, 2));
                var empty = session.run(List.of(emptyQ, emptyK, emptyV, initial, emptyK, emptyV));
                check(empty.getFirst(), Shape.of(1, 0, 4));
                check(empty.get(1), Shape.of(1, 2, 2, 1), 2, 3, 5, 7);
                check(empty.getLast(), Shape.of(1, 2, 2, 1), 1, 1, 1, 1);
                assertThrows(IllegalArgumentException.class, () -> session.run(List.of(
                        emptyQ, emptyK, emptyV, HostValue.floats(Shape.of(1, 2, 1, 2), 2, 3, 5, 7), emptyK, emptyV)), backend);
                assertThrows(IllegalArgumentException.class, () -> session.run(List.of(
                        emptyQ, emptyK, emptyV, initial, HostValue.floats(Shape.of(1, 0, 3)), emptyV)), backend);
                assertThrows(IllegalArgumentException.class, () -> session.run(List.of(
                        HostValue.floats(Shape.of(1, 0, 9)), emptyK, emptyV, initial, emptyK, emptyV)), backend);
            }
        }
        OnnxConformance.checkNativeExport(wire, "native-symbolic-linear-attention");
    }

    @Test void swiGluChecksActualIndependentExtentsWithoutBroadcasting() throws Exception {
        var gate = Tensor.input(DataType.FLOAT64, Shape.ofDimensions(new DynamicDimension("batch"), new DynamicDimension("lanes")));
        var value = Tensor.input(DataType.FLOAT64, Shape.ofDimensions(new DynamicDimension("value_batch"), new DynamicDimension("value_lanes")));
        var inputs = List.of(gate, value);
        var output = TransformerOps.swiGlu(gate, value, .5);
        var gradients = RuntimeAutograd.vjp(FunctionBody.recomputing(inputs, List.of(output.sum())), 0, inputs,
                Tensor.scalar(ScalarValue.float64(1)), List.of(0, 1));
        var graph = GraphCapture.capture(CaptureRequest.forward(List.of(output, gradients.getFirst(), gradients.getLast())).withInputs(inputs));
        var empty = new StateSchema(List.of());
        var program = new ModelProgram(new StatefulGraph(graph, empty, List.of(), 3), Optional.empty(), Map.of())
                .withPortNames(List.of("gate", "value"), List.of("output", "d_gate", "d_value"));
        var file = directory.resolve("native-symbolic-swiglu.synmodel");
        Artifacts.save(file, new ModelArtifact(program, StateSnapshot.of(empty, Map.of())));
        var nativeModel = Artifacts.loadCurrent(file);
        var wire = directory.resolve("native-symbolic-swiglu.onnx");
        Onnx.write(wire, nativeModel);
        var decoded = Onnx.read(wire);
        var lanes = Shape.of(1, 3);
        var a = HostValue.doubles(lanes, -4, 0, 4);
        var b = HostValue.doubles(lanes, 2, -3, 5);
        var s = 1 / (1 + Math.exp(2));
        var r = 1 - s;
        for (var backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend))) {
            for (var model : List.of(nativeModel, decoded)) try (var session = Execution.on(runtime).load(model).polymorphic().compileInference()) {
                var result = session.run(List.of(a, b));
                assertArrayEquals(new double[]{-8 * s, 0, 20 * r}, result.getFirst().toDoubleArray(), 1e-12, backend);
                assertArrayEquals(new double[]{2 * (s - 2 * s * r), -1.5, 5 * (r + 2 * s * r)},
                        result.get(1).toDoubleArray(), 1e-12, backend);
                assertArrayEquals(new double[]{-4 * s, 0, 4 * r}, result.getLast().toDoubleArray(), 1e-12, backend);
                for (var port : result) assertEquals(lanes, port.descriptor().shape());
                var zero = HostValue.doubles(Shape.of(0, 3));
                for (var port : session.run(List.of(zero, zero))) assertEquals(zero.descriptor(), port.descriptor());
                assertThrows(IllegalArgumentException.class,
                        () -> session.run(List.of(a, HostValue.doubles(Shape.of(3, 1), 2, -3, 5))), backend);
                assertThrows(IllegalArgumentException.class,
                        () -> session.run(List.of(zero, HostValue.doubles(Shape.of(0, 4)))), backend);
            }
        }
        OnnxConformance.checkNativeExport(wire, "native-symbolic-swiglu");
    }

    @Test void rotaryValidatesIndependentCacheAndHeadGeometryBeforeRotatingThePrefix() throws Exception {
        var x = symbolic("batch", "time", "channel_width");
        var cosine = symbolic("cosine_rows", "cosine_features");
        var sine = symbolic("sine_rows", "sine_features");
        var positions = Tensor.input(DataType.INT64,
                Shape.ofDimensions(new DynamicDimension("position_batch"), new DynamicDimension("position_time")));
        var inputs = List.of(x, cosine, sine, positions);
        var options = new RotaryOptions(OptionalLong.of(2), OptionalLong.of(4), RotaryPairing.INTERLEAVED, PositionIndexing.WRAP_NEGATIVE);
        var output = TransformerOps.rotaryEmbedding(x, cosine, sine, positions, options);
        var gradients = RuntimeAutograd.vjp(FunctionBody.recomputing(inputs, List.of(output.sum())), 0, inputs,
                Tensor.scalar(ScalarValue.float32(1)), List.of(0, 1, 2));
        var outputs = List.of(output, gradients.get(0), gradients.get(1), gradients.get(2));
        var graph = GraphCapture.capture(CaptureRequest.forward(outputs).withInputs(inputs));
        var schema = new StateSchema(List.of());
        var program = new ModelProgram(new StatefulGraph(graph, schema, List.of(), outputs.size()), Optional.empty(), Map.of())
                .withPortNames(List.of("x", "cosine", "sine", "positions"), List.of("output", "d_x", "d_cosine", "d_sine"));
        var artifact = directory.resolve("native-symbolic-rotary.synmodel");
        Artifacts.save(artifact, new ModelArtifact(program, StateSnapshot.of(schema, Map.of())));
        var nativeModel = Artifacts.loadCurrent(artifact);
        var wire = directory.resolve("native-symbolic-rotary.onnx");
        Onnx.write(wire, nativeModel);
        var decoded = Onnx.read(wire);

        var raw = HostValue.floats(Shape.of(1, 2, 12), 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12,
                13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24);
        var c = HostValue.floats(Shape.of(2, 3), 1, 1, 9, 0, 0, 8);
        var s = HostValue.floats(Shape.of(2, 3), 0, 0, 7, 1, 1, 6);
        var ids = HostValue.longs(Shape.of(1, 2), -1, 0);
        for (var backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend))) {
            for (var model : List.of(nativeModel, decoded)) try (var session = Execution.on(runtime).load(model).polymorphic().compileInference()) {
                var values = session.run(List.of(raw, c, s, ids));
                check(values.getFirst(), raw.descriptor().shape(), -2, 1, -4, 3, 5, 6, -8, 7, -10, 9, 11, 12,
                        13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24);
                check(values.get(1), raw.descriptor().shape(), 1, -1, 1, -1, 1, 1, 1, -1, 1, -1, 1, 1,
                        1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1);
                check(values.get(2), Shape.of(2, 3), 66, 74, 0, 18, 26, 0);
                check(values.getLast(), Shape.of(2, 3), -2, -2, 0, -2, -2, 0);
                var narrow = session.run(List.of(HostValue.floats(Shape.of(1, 1, 8), 1, 2, 3, 4, 5, 6, 7, 8),
                        HostValue.floats(Shape.of(1, 2), 0, 0), HostValue.floats(Shape.of(1, 2), 1, 1), HostValue.longs(Shape.of(1, 1), 0)));
                check(narrow.getFirst(), Shape.of(1, 1, 8), -2, 1, -4, 3, -6, 5, -8, 7);
                check(narrow.get(2), Shape.of(1, 2), 14, 22);
                var empty = HostValue.floats(Shape.of(1, 0, 12));
                var noIds = HostValue.longs(Shape.of(1, 0));
                var none = session.run(List.of(empty, c, s, noIds));
                check(none.getFirst(), empty.descriptor().shape());
                check(none.get(2), Shape.of(2, 3), 0, 0, 0, 0, 0, 0);
                assertThrows(IllegalArgumentException.class, () -> session.run(List.of(raw, c, s, HostValue.longs(Shape.of(2, 1), -1, 0))), backend);
                assertThrows(IllegalArgumentException.class, () -> session.run(List.of(raw, c, s, HostValue.longs(Shape.of(1, 2), -3, 0))), backend);
                assertThrows(IllegalArgumentException.class, () -> session.run(List.of(empty, c, HostValue.floats(Shape.of(3, 2), 0, 0, 0, 0, 0, 0), noIds)), backend);
                assertThrows(IllegalArgumentException.class, () -> session.run(List.of(HostValue.floats(Shape.of(1, 0, 10)), c, s, noIds)), backend);
            }
        }
        OnnxConformance.checkNativeExport(wire, "native-symbolic-rotary");
    }

    @Test void byteConvolutionsSpecializeTheActualKernelAndContractionWidths() throws Exception {
        var x = Tensor.input(OnnxTensor.UINT8.descriptor(namedShape("batch", "channels", "time")));
        var w = Tensor.input(OnnxTensor.INT8.descriptor(namedShape("filters", "per_group", "window")));
        var xz = narrowScalar(OnnxTensor.UINT8, 10);
        var scales = Tensor.input(DataType.FLOAT32, namedShape("scales"));
        var wz = Tensor.input(OnnxTensor.INT8.descriptor(namedShape("zero_points")));
        var bias = Tensor.input(DataType.INT32, namedShape("biases"));
        var half = Tensor.scalar(ScalarValue.float32(.5f));
        var unit = Tensor.scalar(ScalarValue.float32(1));
        var geometry = new SpatialOperation.Convolution(List.of(new SpatialOperation.ConvolutionAxis(1, 1, 0, 0, 0)),
                SpatialOperation.PoolPadding.EXPLICIT, 1, false);
        var accumulated = QuantizedConvolutionOps.convolutionInteger(x, w, xz, wz, geometry);
        var withBias = new SpatialOperation.Convolution(geometry.axes(), geometry.padding(), geometry.groups(), true);
        var output = QuantizedConvolutionOps.qLinearConvolution(x, half, xz, w, scales, wz, unit, xz, bias, withBias);
        var graph = GraphCapture.capture(CaptureRequest.forward(List.of(accumulated, output)).withInputs(List.of(x, w, scales, wz, bias)));
        var schema = new StateSchema(List.of());
        var program = new ModelProgram(new StatefulGraph(graph, schema, List.of(), 2), Optional.empty(), Map.of())
                .withPortNames(List.of("data", "weights", "filter_scale", "filter_zero", "bias"), List.of("accumulated", "quantized"));
        var file = directory.resolve("symbolic-byte-conv.synmodel");
        Artifacts.save(file, new ModelArtifact(program, StateSnapshot.of(schema, Map.of())));
        var nativeModel = Artifacts.loadCurrent(file);
        var wire = directory.resolve("symbolic-byte-conv.onnx");
        Onnx.write(wire, nativeModel);
        var imported = Onnx.read(wire);
        var data = byteValue(OnnxTensor.UINT8, Shape.of(1, 1, 4), 11, 14, 10, 8);
        var weights = byteValue(OnnxTensor.INT8, Shape.of(1, 1, 2), 1, 4);
        var firstScale = HostValue.floats(Shape.of(1), .5f);
        var firstZero = byteValue(OnnxTensor.INT8, Shape.of(1), -1);
        var firstBias = byteValue(OnnxTensor.INT32, Shape.of(1), 2);
        var widerData = byteValue(OnnxTensor.UINT8, Shape.of(1, 2, 3), 13, 10, 9, 12, 15, 14);
        var widerWeights = byteValue(OnnxTensor.INT8, Shape.of(2, 2, 1), 0, 2, -1, 0);
        var widerScale = HostValue.floats(Shape.of(2), .5f, 1f);
        var widerZero = byteValue(OnnxTensor.INT8, Shape.of(2), -1, -3);
        var widerBias = byteValue(OnnxTensor.INT32, Shape.of(2), 4, -2);
        for (var provider : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
            for (var model : List.of(nativeModel, imported)) try (var session = Execution.on(runtime).load(model).polymorphic().compileInference()) {
                var first = session.run(List.of(data, weights, firstScale, firstZero, firstBias));
                assertEquals(Shape.of(1, 1, 3), first.getFirst().descriptor().shape(), provider);
                assertArrayEquals(new int[]{22, 8, -10}, first.getFirst().toIntArray(), provider);
                assertArrayEquals(new int[]{16, 12, 8}, first.getLast().toIntArray(), provider);
                var second = session.run(List.of(widerData, widerWeights, widerScale, widerZero, widerBias));
                assertEquals(OnnxTensor.UINT8.descriptor(Shape.of(1, 2, 3)), second.getLast().descriptor(), provider);
                assertArrayEquals(new int[]{9, 15, 11, 12, 15, 10}, second.getFirst().toIntArray(), provider);
                assertArrayEquals(new int[]{13, 15, 14, 15, 16, 14}, second.getLast().toIntArray(), provider);
                assertThrows(IllegalArgumentException.class,
                        () -> session.run(List.of(data, widerWeights, widerScale, widerZero, widerBias)), provider);
                var empty = byteValue(OnnxTensor.UINT8, Shape.of(0, 2, 3));
                assertThrows(IllegalArgumentException.class,
                        () -> session.run(List.of(empty, widerWeights, firstScale, widerZero, widerBias)), provider);
            }
        }
        OnnxConformance.checkNativeExport(wire, "native-symbolic-byte-convolution");
    }

    private static Tensor narrowScalar(OnnxTensor type, int value) {
        var encoding = type.descriptor(Shape.scalar()).narrowInteger().orElseThrow();
        return new TensorProducer(new IndexOperation.NarrowIntegerCast(encoding),
                List.of(Tensor.scalar(ScalarValue.int32(value)))).output(0);
    }

    private static HostValue byteValue(OnnxTensor type, Shape shape, int... values) {
        return HostValue.copyOf(type.descriptor(shape), MemorySegment.ofArray(values));
    }

    private static Tensor symbolic(String... names) {
        return Tensor.input(DataType.FLOAT32, namedShape(names));
    }

    private static Shape namedShape(String... names) {
        return Shape.ofDimensions(Arrays.stream(names).map(DynamicDimension::new).toArray(DynamicDimension[]::new));
    }

    private static void check(HostValue output, Shape shape, float... lanes) {
        assertEquals(shape, output.descriptor().shape());
        assertArrayEquals(lanes, output.toFloatArray(), 0);
    }

    private static Tensor f32(long... extents) {
        return Tensor.input(DataType.FLOAT32, Shape.of(extents));
    }
}
