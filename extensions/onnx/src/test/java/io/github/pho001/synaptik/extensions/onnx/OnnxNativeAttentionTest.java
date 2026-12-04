package io.github.pho001.synaptik.extensions.onnx;

import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelProgram;
import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.ModelProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.NodeProto;
import io.github.pho001.synaptik.graph.capture.CaptureRequest;
import io.github.pho001.synaptik.graph.capture.GraphCapture;
import io.github.pho001.synaptik.graph.capture.StatefulGraph;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.FunctionBody;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.autograd.Autograd;
import io.github.pho001.synaptik.tensor.autograd.RuntimeAutograd;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.ops.AttentionOps;
import io.github.pho001.synaptik.tensor.ops.AttentionOps.AppendCache;
import io.github.pho001.synaptik.tensor.ops.AttentionOps.FlexAttentionOptions;
import io.github.pho001.synaptik.tensor.ops.AttentionOps.GroupedAttentionOptions;
import io.github.pho001.synaptik.tensor.ops.AttentionOps.KeyValue;
import io.github.pho001.synaptik.tensor.ops.AttentionOps.MaskPadding;
import io.github.pho001.synaptik.tensor.ops.AttentionOps.NoCache;
import io.github.pho001.synaptik.tensor.ops.AttentionOps.ScoreStage;
import io.github.pho001.synaptik.tensor.ops.AttentionOps.ValidLengths;
import io.github.pho001.synaptik.tensor.shape.DynamicDimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.lang.foreign.MemorySegment;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.Set;
import java.util.stream.Collectors;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class OnnxNativeAttentionTest {
    @TempDir Path directory;

    @Test void appendCacheKeepsUnrepeatedHeadsAndExposesRawScoresBeforeCausalMaskAndSoftcap() throws Exception {
        var q = input(DataType.FLOAT64, 1, 2, 1, 1);
        var k = input(DataType.FLOAT64, 1, 1, 2, 1);
        var v = input(DataType.FLOAT32, 1, 1, 2, 1);
        var pastK = input(DataType.FLOAT64, 1, 1, 1, 1);
        var pastV = input(DataType.FLOAT32, 1, 1, 1, 1);
        double scale = 1 + 0x1p-30;
        var settings = new GroupedAttentionOptions(Optional.of(ScalarValue.float64(scale)), 1, Optional.empty(),
                true, -1, -1, MaskPadding.BROADCAST, Optional.of(ScoreStage.RAW));
        var result = AttentionOps.groupedAttention(q, k, v, null, new AppendCache(Optional.of(new KeyValue(pastK, pastV))), settings);
        var present = result.present().orElseThrow();
        var grad = Autograd.grad(result.output().sum(), pastV);
        var sample = List.of(HostValue.doubles(shape(q), 2, 3), HostValue.doubles(shape(k), 2, 4),
                HostValue.floats(shape(v), 30, 999), HostValue.doubles(shape(pastK), 1), HostValue.floats(shape(pastV), 10));

        double w0 = 1 / (1 + Math.exp(Math.tanh(2 * scale) - Math.tanh(4 * scale)));
        double w1 = 1 / (1 + Math.exp(Math.tanh(3 * scale) - Math.tanh(6 * scale)));
        var actual = List.of(result.output(), present.key(), present.value(), result.scores().orElseThrow(), grad);
        var expected = List.of(HostValue.doubles(Shape.of(1, 2, 1, 1), 10 + 20 * w0, 10 + 20 * w1),
                HostValue.doubles(Shape.of(1, 1, 3, 1), 1, 2, 4), HostValue.floats(Shape.of(1, 1, 3, 1), 10, 30, 999),
                HostValue.doubles(Shape.of(1, 2, 1, 3), 2 * scale, 4 * scale, 8 * scale, 3 * scale, 6 * scale, 12 * scale),
                HostValue.floats(Shape.of(1, 1, 1, 1), (float) (2 - w0 - w1)));
        check(List.of(q, k, v, pastK, pastV), actual, sample, expected, Set.of("Concat", "MatMul", "Tanh", "Softmax", "Where"));
    }

    @Test void validLengthsAndShortBooleanMaskZeroFullyMaskedNonfiniteRows() throws Exception {
        var q = input(DataType.FLOAT32, 1, 2, 2, 1);
        var k = input(DataType.FLOAT32, 1, 1, 3, 1);
        var v = input(DataType.FLOAT32, 1, 1, 3, 1);
        var mask = input(DataType.BOOL, 2, 1);
        var lengths = input(DataType.INT64, 1);
        var settings = new GroupedAttentionOptions(Optional.empty(), 0, Optional.of(DataType.FLOAT64), true,
                0, 0, MaskPadding.PAD_WITH_NEGATIVE_INFINITY, Optional.of(ScoreStage.PROBABILITIES));
        var result = AttentionOps.groupedAttention(q, k, v, mask, new ValidLengths(lengths), settings);
        assertTrue(result.present().isEmpty());
        var samples = List.of(HostValue.floats(shape(q), 0, Float.POSITIVE_INFINITY, 0, Float.POSITIVE_INFINITY),
                HostValue.floats(shape(k), 1, 1, 1), HostValue.floats(shape(v), 11, 13, 99),
                HostValue.copyOf(new TensorDescriptor(DataType.BOOL, shape(mask)), new byte[]{1, 1}),
                HostValue.longs(shape(lengths), 2));
        var expected = List.of(HostValue.floats(shape(q), 11, 0, 11, 0),
                HostValue.floats(Shape.of(1, 2, 2, 3), 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0));
        check(List.of(q, k, v, mask, lengths), List.of(result.output(), result.scores().orElseThrow()), samples, expected,
                Set.of("Pad", "MatMul", "Softmax", "Where"));
    }

    @Test void packedHeadsUseActualMaskAndValidCacheExtents() throws Exception {
        var q = input(DataType.FLOAT32, 1, 2, 2);
        var k = input(DataType.FLOAT32, 1, 3, 1);
        var v = input(DataType.FLOAT32, 1, 3, 1);
        var mask = Tensor.input(DataType.BOOL, Shape.ofDimensions(new StaticDimension(2), new DynamicDimension("columns")));
        var lengths = Tensor.input(DataType.INT64, Shape.ofDimensions(new DynamicDimension("length_count")));
        var settings = new GroupedAttentionOptions(Optional.empty(), 0, Optional.empty(), false,
                -1, -1, MaskPadding.PAD_WITH_NEGATIVE_INFINITY, Optional.of(ScoreStage.PROBABILITIES));
        var attention = AttentionOps.groupedAttention(AttentionOps.splitHeads(q, 2), AttentionOps.splitHeads(k, 1),
                AttentionOps.splitHeads(v, 1), mask, new ValidLengths(lengths), settings);
        var y = AttentionOps.mergeHeads(attention.output());
        var inputs = List.of(q, k, v, mask, lengths);
        var vjp = RuntimeAutograd.vjp(FunctionBody.recomputing(inputs, List.of(y.sum())), 0, inputs,
                Tensor.scalar(ScalarValue.float32(1)), List.of(2)).getFirst();
        var graph = GraphCapture.capture(CaptureRequest.forward(List.of(y, attention.scores().orElseThrow(), vjp)).withInputs(inputs));
        var schema = new StateSchema(List.of());
        var program = new ModelProgram(new StatefulGraph(graph, schema, List.of(), 3), Optional.empty(), Map.of())
                .withPortNames(List.of("query", "key", "value", "mask", "lengths"), List.of("output", "probabilities", "d_value"));
        var file = directory.resolve("packed-attention.synmodel");
        Artifacts.save(file, new ModelArtifact(program, StateSnapshot.of(schema, Map.of())));
        var nativeModel = Artifacts.loadCurrent(file);
        var wire = directory.resolve("packed-attention.onnx");
        Onnx.write(wire, nativeModel);
        var imported = Onnx.read(wire);
        var query = HostValue.floats(Shape.of(1, 2, 2), 0, 0, 0, 0);
        var key = HostValue.floats(Shape.of(1, 3, 1), 0, 0, 0);
        var value = HostValue.floats(Shape.of(1, 3, 1), 2, 8, 32);
        var shortMask = boolMask(2, (byte) 1, (byte) 0, (byte) 1, (byte) 1);
        var count = HostValue.longs(Shape.of(1), 2);
        for (var backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend))) {
            for (var model : List.of(nativeModel, imported)) try (var session = Execution.on(runtime).load(model).polymorphic().compileInference()) {
                var out = session.run(List.of(query, key, value, shortMask, count));
                assertEquals(List.of(Shape.of(1, 2, 2), Shape.of(1, 2, 2, 3), Shape.of(1, 3, 1)),
                        out.stream().map(item -> item.descriptor().shape()).toList(), backend);
                assertArrayEquals(new float[]{2, 2, 5, 5}, out.get(0).toFloatArray(), 1e-6f, backend);
                assertArrayEquals(new float[]{1, 0, 0, .5f, .5f, 0, 1, 0, 0, .5f, .5f, 0},
                        out.get(1).toFloatArray(), 1e-6f, backend);
                assertArrayEquals(new float[]{3, 1, 0}, out.get(2).toFloatArray(), 1e-6f, backend);
                var empty = session.run(List.of(query, key, value, boolMask(0), HostValue.longs(Shape.of(1), 0)));
                assertArrayEquals(new float[4], empty.getFirst().toFloatArray(), 0, backend);
                assertArrayEquals(new float[3], empty.getLast().toFloatArray(), 0, backend);
                for (var invalid : List.of(HostValue.longs(Shape.of(1), -1), HostValue.longs(Shape.of(1), 4),
                        HostValue.longs(Shape.of(2), 1, 2))) {
                    assertThrows(IllegalArgumentException.class,
                            () -> session.run(List.of(query, key, value, shortMask, invalid)), backend);
                }
                assertThrows(IllegalArgumentException.class, () -> session.run(List.of(query, key, value,
                        boolMask(4, new byte[8]), count)), backend);
            }
        }
        OnnxConformance.checkNativeExport(wire, "native-packed-attention-cache");
    }

    private static HostValue boolMask(long width, byte... lanes) {
        return HostValue.copyOf(new TensorDescriptor(DataType.BOOL, Shape.of(2, width)), lanes);
    }

    @Test void appendedAttentionUsesActualIndependentHeadsAndCacheExtents() throws Exception {
        var q = symbolic("qb", "qh", "qt", "qd");
        var k = symbolic("kb", "kh", "kt", "kd");
        var v = symbolic("vb", "vh", "vt", "vd");
        var pk = symbolic("pkb", "pkh", "pkt", "pkd");
        var pv = symbolic("pvb", "pvh", "pvt", "pvd");
        var inputs = List.of(q, k, v, pk, pv);
        var actual = AttentionOps.groupedAttention(q, k, v, null, new AppendCache(Optional.of(new KeyValue(pk, pv))),
                GroupedAttentionOptions.DEFAULT);
        var cache = actual.present().orElseThrow();
        var gradients = RuntimeAutograd.vjp(FunctionBody.recomputing(inputs, List.of(actual.output().sum())), 0, inputs,
                Tensor.scalar(ScalarValue.float32(1)), List.of(2, 4));
        var outputs = List.of(actual.output(), cache.key(), cache.value(), gradients.getFirst(), gradients.getLast());
        var graph = GraphCapture.capture(CaptureRequest.forward(outputs).withInputs(inputs));
        var schema = new StateSchema(List.of());
        var program = new ModelProgram(new StatefulGraph(graph, schema, List.of(), outputs.size()), Optional.empty(), Map.of())
                .withPortNames(List.of("query", "key", "value", "past_key", "past_value"),
                        List.of("output", "present_key", "present_value", "d_value", "d_past_value"));
        var file = directory.resolve("symbolic-append.synmodel");
        Artifacts.save(file, new ModelArtifact(program, StateSnapshot.of(schema, Map.of())));
        var nativeModel = Artifacts.loadCurrent(file);
        var wire = directory.resolve("symbolic-append.onnx");
        Onnx.write(wire, nativeModel);
        var imported = Onnx.read(wire);

        var query = HostValue.floats(Shape.of(1, 2, 2, 2), new float[8]);
        var key = HostValue.floats(Shape.of(1, 1, 1, 2), 5, 6);
        var value = HostValue.floats(Shape.of(1, 1, 1, 1), 5);
        var pastK = HostValue.floats(Shape.of(1, 1, 2, 2), 1, 2, 3, 4);
        var pastV = HostValue.floats(Shape.of(1, 1, 2, 1), 1, 3);
        for (var backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend))) {
            for (var artifact : List.of(nativeModel, imported)) try (var session = Execution.on(runtime).load(artifact).polymorphic().compileInference()) {
                var values = session.run(List.of(query, key, value, pastK, pastV));
                assertEquals(Shape.of(1, 2, 2, 1), values.getFirst().descriptor().shape());
                assertArrayEquals(new float[]{3, 3, 3, 3}, values.getFirst().toFloatArray(), 1e-6f, backend);
                assertEquals(Shape.of(1, 1, 3, 2), values.get(1).descriptor().shape());
                assertArrayEquals(new float[]{1, 2, 3, 4, 5, 6}, values.get(1).toFloatArray());
                assertEquals(Shape.of(1, 1, 3, 1), values.get(2).descriptor().shape());
                assertArrayEquals(new float[]{1, 3, 5}, values.get(2).toFloatArray());
                assertArrayEquals(new float[]{4f / 3}, values.get(3).toFloatArray(), 1e-6f, backend);
                assertArrayEquals(new float[]{4f / 3, 4f / 3}, values.getLast().toFloatArray(), 1e-6f, backend);

                var noQueries = HostValue.floats(Shape.of(1, 2, 0, 2));
                var empty = session.run(List.of(noQueries, key, value, pastK, pastV));
                assertEquals(Shape.of(1, 2, 0, 1), empty.getFirst().descriptor().shape());
                assertArrayEquals(new float[]{0, 0}, empty.getLast().toFloatArray());
                var newCache = session.run(List.of(query, key, value, HostValue.floats(Shape.of(1, 1, 0, 2)),
                        HostValue.floats(Shape.of(1, 1, 0, 1))));
                assertArrayEquals(new float[]{5, 5, 5, 5}, newCache.getFirst().toFloatArray());
                assertArrayEquals(new float[]{4}, newCache.get(3).toFloatArray());
                var multipleHeads = session.run(List.of(HostValue.floats(Shape.of(1, 4, 1, 2), new float[8]),
                        HostValue.floats(Shape.of(1, 2, 1, 2), 1, 2, 3, 4), HostValue.floats(Shape.of(1, 2, 1, 1), 5, 7),
                        HostValue.floats(Shape.of(1, 2, 0, 2)), HostValue.floats(Shape.of(1, 2, 0, 1))));
                assertArrayEquals(new float[]{5, 5, 7, 7}, multipleHeads.getFirst().toFloatArray());
                assertArrayEquals(new float[]{2, 2}, multipleHeads.get(3).toFloatArray());
                assertThrows(IllegalArgumentException.class, () -> session.run(List.of(noQueries, key, value,
                        pastK, HostValue.floats(Shape.of(1, 1, 1, 2), 1, 3))), backend);
                assertThrows(IllegalArgumentException.class, () -> session.run(List.of(query,
                        HostValue.floats(Shape.of(2, 1, 1, 2), 1, 2, 3, 4), value, pastK, pastV)), backend);
                assertThrows(IllegalArgumentException.class, () -> session.run(List.of(HostValue.floats(Shape.of(1, 3, 0, 2)),
                        HostValue.floats(Shape.of(1, 2, 1, 2), 1, 2, 3, 4), HostValue.floats(Shape.of(1, 2, 1, 1), 5, 7),
                        HostValue.floats(Shape.of(1, 2, 0, 2)), HostValue.floats(Shape.of(1, 2, 0, 1)))), backend);
            }
        }
        OnnxConformance.checkNativeExport(wire, "native-symbolic-appended-attention");
    }

    @Test void halfGroupedAttentionAccumulatesBeforeRoundingContractions() throws Exception {
        var q = input(DataType.FLOAT16, 1, 2, 2, 2);
        var k = input(DataType.FLOAT16, 1, 1, 4, 2);
        var v = input(DataType.FLOAT16, 1, 1, 4, 1);
        var pastK = input(DataType.FLOAT16, 1, 1, 4, 2);
        var pastV = input(DataType.FLOAT16, 1, 1, 4, 1);
        var options = new GroupedAttentionOptions(Optional.of(ScalarValue.float32(1)), 0, Optional.empty(),
                false, -1, -1, MaskPadding.BROADCAST, Optional.of(ScoreStage.RAW));
        var result = AttentionOps.groupedAttention(q, k, v, null,
                new AppendCache(Optional.of(new KeyValue(pastK, pastV))), options);

        // The nonzero queries' QK terms (±65536) cancel before rounding. Zero queries
        // independently test P @ V: uniform weights 1/8 leave an exact residual of 6/8.
        var keys = half(shape(k), 256, -256, 256, -256, 256, -256, 256, -256);
        var sample = List.of(half(shape(q), 256, 256, 0, 0, -256, -256, 0, 0),
                keys, half(shape(v), 1, 1, 1, -32768), keys, half(shape(pastV), 32768, 1, 1, 1));
        var expected = List.of(half(Shape.of(1, 2, 2, 1), .75f, .75f, .75f, .75f),
                half(Shape.of(1, 2, 2, 8), new float[32]));
        check(List.of(q, k, v, pastK, pastV), List.of(result.output(), result.scores().orElseThrow()),
                sample, expected, Set.of("Concat", "MatMul", "Softmax"));
    }

    @Test void flexCapturesBothModifiersAtTheirOwnStageAndDifferentiatesCapturedInputs() throws Exception {
        var q = input(DataType.FLOAT32, 1, 2, 1, 1);
        var k = input(DataType.FLOAT32, 1, 1, 2, 1);
        var v = input(DataType.FLOAT32, 1, 1, 2, 1);
        var bias = input(DataType.FLOAT64, 1, 1, 1, 2);
        var multiplier = input(DataType.FLOAT64, 1, 1, 1, 2);
        var settings = new FlexAttentionOptions(Optional.empty(), Optional.of(DataType.FLOAT64), Optional.of(scores -> {
            assertEquals(DataType.FLOAT64, scores.descriptor().dataType());
            return scores.add(bias);
        }), Optional.of(probabilities -> {
            assertEquals(DataType.FLOAT64, probabilities.descriptor().dataType());
            return probabilities.mul(multiplier);
        }));
        var result = AttentionOps.flexAttention(q, k, v, settings);
        var loss = result.sum();
        var grads = List.of(Autograd.grad(loss, bias), Autograd.grad(loss, multiplier), Autograd.grad(loss, v));
        var sample = List.of(HostValue.floats(shape(q), 0, 0), HostValue.floats(shape(k), 0, 0),
                HostValue.floats(shape(v), 2, 8), HostValue.doubles(shape(bias), 0, Math.log(3)),
                HostValue.doubles(shape(multiplier), 2, 1));
        var expected = List.of(HostValue.floats(shape(q), 7, 7), HostValue.doubles(shape(bias), -1.5, 1.5),
                HostValue.doubles(shape(multiplier), 1, 12), HostValue.floats(shape(v), 1, 1.5f));
        var wire = check(List.of(q, k, v, bias, multiplier), List.of(result, grads.get(0), grads.get(1), grads.get(2)),
                sample, expected, Set.of("Add", "Mul", "MatMul", "Softmax"));
        OnnxConformance.checkNativeExport(wire, "native-flex-attention");
    }

    @Test void nativeShapeContractsRejectFractionalGroupsAndChangingModifiers() {
        var q = input(DataType.FLOAT32, 1, 3, 1, 1);
        var kv = input(DataType.FLOAT32, 1, 2, 2, 1);
        assertThrows(IllegalArgumentException.class, () -> AttentionOps.groupedAttention(q, kv, kv, null,
                NoCache.NONE, GroupedAttentionOptions.DEFAULT));
        assertThrows(IllegalArgumentException.class, () -> AttentionOps.flexAttention(q, kv, kv, FlexAttentionOptions.DEFAULT));
        var aligned = input(DataType.FLOAT32, 1, 4, 1, 1);
        var cast = new FlexAttentionOptions(Optional.empty(), Optional.empty(),
                Optional.of(scores -> scores.cast(DataType.FLOAT64)), Optional.empty());
        assertThrows(IllegalArgumentException.class, () -> AttentionOps.flexAttention(aligned, kv, kv, cast));
        var slice = new FlexAttentionOptions(Optional.empty(), Optional.empty(), Optional.empty(),
                Optional.of(probabilities -> probabilities.select(-1, 0).expandDims(-1)));
        assertThrows(IllegalArgumentException.class, () -> AttentionOps.flexAttention(aligned, kv, kv, slice));
    }

    private Path check(List<Tensor> inputs, List<Tensor> outputs, List<HostValue> sample, List<HostValue> expected,
                       Set<String> primitives) throws Exception {
        var graph = GraphCapture.capture(CaptureRequest.forward(outputs).withInputs(inputs));
        var schema = new StateSchema(List.of());
        var program = new ModelProgram(new StatefulGraph(graph, schema, List.of(), outputs.size()), Optional.empty(), Map.of());
        var model = new ModelArtifact(program, StateSnapshot.of(schema, Map.of()));
        var saved = directory.resolve("native.synmodel");
        Artifacts.save(saved, model);
        var restored = Artifacts.loadCurrent(saved);
        var onnx = directory.resolve("native.onnx");
        Onnx.write(onnx, restored);
        var nodes = ModelProto.parseFrom(Files.readAllBytes(onnx)).getGraph().getNodeList();
        assertTrue(nodes.stream().allMatch(node -> node.getDomain().isEmpty()));
        var kinds = nodes.stream().map(NodeProto::getOpType).collect(Collectors.toSet());
        assertTrue(kinds.containsAll(primitives), () -> "Expected " + primitives + " in " + kinds);
        assertTrue(!kinds.contains("Attention") && !kinds.contains("FlexAttention"));
        var imported = Onnx.read(onnx);
        for (var provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
                for (var artifact : List.of(restored, imported)) {
                    try (var session = Execution.on(runtime).load(artifact).compileInference()) {
                        var actual = session.run(sample);
                        assertEquals(expected.stream().map(HostValue::descriptor).toList(),
                                actual.stream().map(HostValue::descriptor).toList(), provider);
                        for (int i = 0; i < expected.size(); i++) {
                            var target = expected.get(i);
                            if (target.descriptor().dataType() == DataType.FLOAT64) {
                                assertArrayEquals(target.toDoubleArray(), actual.get(i).toDoubleArray(), 2e-12, provider);
                            } else if (target.descriptor().dataType() == DataType.FLOAT16) {
                                assertArrayEquals(target.toByteArray(), actual.get(i).toByteArray(), provider);
                            } else {
                                assertArrayEquals(target.toFloatArray(), actual.get(i).toFloatArray(), 1e-6f, provider);
                            }
                        }
                    }
                }
            }
        }
        return onnx;
    }

    private static HostValue half(Shape shape, float... lanes) {
        var bits = new short[lanes.length];
        for (int i = 0; i < lanes.length; i++) bits[i] = Float.floatToFloat16(lanes[i]);
        return HostValue.copyOf(new TensorDescriptor(DataType.FLOAT16, shape), MemorySegment.ofArray(bits));
    }

    private static Tensor input(DataType type, long... shape) { return Tensor.input(type, Shape.of(shape)); }
    private static Tensor symbolic(String... names) {
        return Tensor.input(DataType.FLOAT32, Shape.ofDimensions(Arrays.stream(names).map(DynamicDimension::new)
                .toArray(DynamicDimension[]::new)));
    }
    private static Shape shape(Tensor tensor) { return tensor.descriptor().shape(); }
}
