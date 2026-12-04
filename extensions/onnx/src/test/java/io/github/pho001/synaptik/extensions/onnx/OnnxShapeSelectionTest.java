package io.github.pho001.synaptik.extensions.onnx;

import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelProgram;
import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto.AttributeType;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.GraphProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.ModelProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.NodeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.OperatorSetIdProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.TensorProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.ValueInfoProto;
import io.github.pho001.synaptik.graph.capture.CaptureRequest;
import io.github.pho001.synaptik.graph.capture.StateCapture;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.ops.RuntimeShapeOps;
import io.github.pho001.synaptik.tensor.ops.ShapeSelectionOps;
import io.github.pho001.synaptik.tensor.shape.DynamicDimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.io.IOException;
import java.math.BigInteger;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.OptionalInt;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertDoesNotThrow;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class OnnxShapeSelectionTest {
    @TempDir Path directory;

    @Test void nativeSelectionChainReturnsActualExtentsAfterBothRoundTrips() throws Exception {
        var shape = Shape.ofDimensions(new StaticDimension(2), new DynamicDimension("width"));
        var input = Tensor.input(DataType.FLOAT32, shape);
        var coordinates = ShapeSelectionOps.nonZero(input);
        var firstRow = coordinates.select(0, 0).equalTo(Tensor.scalar(ScalarValue.int64(0)));
        var filtered = ShapeSelectionOps.compress(coordinates, firstRow, OptionalInt.of(-1));
        var schema = new StateSchema(List.of());
        var graph = StateCapture.capture(CaptureRequest.forward(List.of(coordinates, filtered, filtered.sum(0)))
                .withInputs(List.of(input)), schema, Map.of(), Map.of());
        var model = new ModelArtifact(new ModelProgram(graph, Optional.empty(), Map.of()), StateSnapshot.of(schema, Map.of()));
        var artifacts = roundTrips("chain", model);
        var first = HostValue.floats(Shape.of(2, 3), -0.0f, -2, Float.NaN, 0, 5, 0);
        var sameCount = HostValue.floats(Shape.of(2, 3), -7, 0, 1, 0, 0, 4);
        var noneKept = HostValue.floats(Shape.of(2, 3), 0, 0, 0, 1, 0, 2);
        for (var provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
                for (var artifact : artifacts) {
                    try (var inference = Execution.on(runtime).load(artifact).polymorphic().compileInference()) {
                        checkChain(inference.run(List.of(first)), new long[]{0, 0, 1, 1, 2, 1},
                                new long[]{0, 0, 1, 2}, new long[]{1, 2});
                        checkChain(inference.run(List.of(sameCount)), new long[]{0, 0, 1, 0, 2, 2},
                                new long[]{0, 0, 0, 2}, new long[]{0, 2});
                        checkChain(inference.run(List.of(noneKept)), new long[]{1, 1, 0, 2}, new long[0], new long[0]);
                        checkChain(inference.run(List.of(HostValue.floats(Shape.of(2, 3), new float[6]))),
                                new long[0], new long[0], new long[0]);
                        checkChain(inference.run(List.of(HostValue.floats(Shape.of(2, 0)))),
                                new long[0], new long[0], new long[0]);
                        checkChain(inference.run(List.of(first)), new long[]{0, 0, 1, 1, 2, 1},
                                new long[]{0, 0, 1, 2}, new long[]{1, 2});
                    }
                }
            }
        }
    }

    @Test void opsetNineFlattensAndClipsConditionAndPreservesScalarNonZeroShapes() throws Exception {
        var original = GraphProto.newBuilder().setName("shape_selection")
                .addInput(port("x", OnnxTensor.INT32, 2, 3))
                .addInput(port("condition", OnnxTensor.BOOL, -1))
                .addInput(port("scalar", OnnxTensor.FLOAT32))
                .addNode(node("Compress", "selected", "x", "condition"))
                .addNode(node("NonZero", "coordinates", "scalar"))
                .addOutput(port("selected", OnnxTensor.INT32, -1))
                .addOutput(port("coordinates", OnnxTensor.INT64, 0, -1));
        var artifacts = roundTrips("historical", Onnx.read(write("selection-9", 9, original)));
        var data = HostValue.ints(Shape.of(2, 3), 1, 2, 3, 4, 5, 6);
        for (var provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
                for (var artifact : artifacts) {
                    try (var inference = Execution.on(runtime).load(artifact).polymorphic().compileInference()) {
                        var longMask = inference.run(List.of(data, condition(0, 1, 0, 0, 1, 0, 1),
                                HostValue.floats(Shape.scalar(), 17)));
                        checkSelection(longMask, new int[]{2, 5}, 1);
                        var shortMask = inference.run(List.of(data, condition(1, 0, 1), HostValue.floats(Shape.scalar(), -0.0f)));
                        checkSelection(shortMask, new int[]{1, 3}, 0);
                        var emptyMask = inference.run(List.of(data, condition(), HostValue.floats(Shape.scalar(), Float.NaN)));
                        checkSelection(emptyMask, new int[0], 1);
                    }
                }
            }
        }
    }

    @Test void selectionImportFollowsHistoricalAxisAndTypeConstraints() throws IOException {
        var nonzero = GraphProto.newBuilder().setName("nonzero")
                .addInput(port("x", OnnxTensor.BFLOAT16, 3))
                .addOutput(port("y", OnnxTensor.INT64, 1, -1))
                .addNode(node("NonZero", "y", "x"));
        reject("nonzero-8", 8, nonzero, "requires opset 9");
        reject("nonzero-12", 12, nonzero, "BFLOAT16 requires opset 13");
        assertDoesNotThrow(() -> Onnx.read(write("nonzero-13", 13, nonzero)));

        var negativeAxis = AttributeProto.newBuilder().setName("axis").setType(AttributeType.INT).setI(-1);
        var compress = GraphProto.newBuilder().setName("compress")
                .addInput(port("x", OnnxTensor.INT32, 2, 3))
                .addInput(port("condition", OnnxTensor.BOOL, 3))
                .addOutput(port("y", OnnxTensor.INT32, 2, -1))
                .addNode(node("Compress", "y", "x", "condition").addAttribute(negativeAxis));
        reject("compress-8", 8, compress, "requires opset 9");
        reject("compress-9", 9, compress, "Invalid Compress axis");
        assertDoesNotThrow(() -> Onnx.read(write("compress-11", 11, compress)));
        var brain = compress.clone().setInput(0, port("x", OnnxTensor.BFLOAT16, 2, 3))
                .setOutput(0, port("y", OnnxTensor.BFLOAT16, 2, -1));
        reject("compress-27", 27, brain, "BFLOAT16 requires opset 28");
        assertDoesNotThrow(() -> Onnx.read(write("compress-28", 28, brain)));
    }

    @Test void runtimeIntegerRangeMatchesAnExactHostOracleAfterBothRoundTrips() throws Exception {
        var graph = GraphProto.newBuilder().setName("range")
                .addInput(port("start", OnnxTensor.INT64)).addInput(port("limit", OnnxTensor.INT64))
                .addInput(port("step", OnnxTensor.INT64)).addOutput(port("values", OnnxTensor.INT64, -1))
                .addNode(node("Range", "values", "start", "limit", "step"));
        var artifacts = roundTrips("runtime-range", Onnx.read(write("runtime-range-11", 11, graph)));
        var cases = List.of(new long[]{2, 11, 2}, new long[]{8, -2, -3}, new long[]{5, 5, 1},
                new long[]{-1, 2, -1}, new long[]{Long.MAX_VALUE - 4, Long.MAX_VALUE, 2},
                new long[]{Long.MIN_VALUE, Long.MAX_VALUE, Long.MAX_VALUE},
                new long[]{Long.MAX_VALUE, Long.MIN_VALUE, Long.MIN_VALUE});
        for (var provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
                for (var artifact : artifacts) {
                    try (var inference = Execution.on(runtime).load(artifact).polymorphic().compileInference()) {
                        for (var c : cases) {
                            var args = List.of(HostValue.longs(Shape.scalar(), c[0]), HostValue.longs(Shape.scalar(), c[1]),
                                    HostValue.longs(Shape.scalar(), c[2]));
                            var expected = exactRange(c[0], c[1], c[2]);
                            checkLongs(inference.run(args).getFirst(), Shape.of(expected.length), expected);
                        }
                        for (var invalid : List.of(new long[]{0, 7, 0}, new long[]{Long.MIN_VALUE, Long.MAX_VALUE, 1})) {
                            var args = List.of(HostValue.longs(Shape.scalar(), invalid[0]),
                                    HostValue.longs(Shape.scalar(), invalid[1]), HostValue.longs(Shape.scalar(), invalid[2]));
                            assertThrows(IllegalArgumentException.class, () -> inference.run(args), provider);
                        }
                    }
                }
            }
        }
    }

    @Test void nativeIotaRejectsNegativeLengthsAfterBothRoundTrips() throws Exception {
        var length = Tensor.input(DataType.INT64, Shape.scalar());
        var schema = new StateSchema(List.of());
        var capture = StateCapture.capture(CaptureRequest.forward(List.of(RuntimeShapeOps.iota(length)))
                .withInputs(List.of(length)), schema, Map.of(), Map.of());
        var program = new ModelProgram(capture, Optional.empty(), Map.of())
                .withPortNames(List.of("length"), List.of("indices"));
        var models = roundTrips("checked-iota", new ModelArtifact(program, StateSnapshot.of(schema, Map.of())));
        for (var provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
                for (var model : models) {
                    try (var inference = Execution.on(runtime).load(model).polymorphic().compileInference()) {
                        for (int n : new int[]{5, 0, 2}) {
                            var actual = inference.run(List.of(HostValue.longs(Shape.scalar(), n))).getFirst();
                            checkLongs(actual, Shape.of(n), java.util.stream.LongStream.range(0, n).toArray());
                        }
                        for (long invalid : new long[]{-1, Long.MIN_VALUE})
                            assertThrows(IllegalArgumentException.class,
                                    () -> inference.run(List.of(HostValue.longs(Shape.scalar(), invalid))), provider);
                    }
                }
            }
        }
        OnnxConformance.checkNativeExport(directory.resolve("checked-iota.onnx"), "native-checked-iota");
    }

    @Test void runtimeInt32RangeCanUseRangeOnlyInitializers() throws Exception {
        var graph = GraphProto.newBuilder().setName("range32")
                .addInitializer(TensorProto.newBuilder().setName("start").setDataType(OnnxTensor.INT32.number)
                        .addInt32Data(Integer.MAX_VALUE))
                .addInput(port("limit", OnnxTensor.INT32)).addInput(port("step", OnnxTensor.INT32))
                .addOutput(port("values", OnnxTensor.INT32, -1))
                .addNode(node("Range", "values", "start", "limit", "step"));
        var artifacts = roundTrips("range32", Onnx.read(write("range32-11", 11, graph)));
        var args = List.of(HostValue.ints(Shape.scalar(), Integer.MIN_VALUE), HostValue.ints(Shape.scalar(), Integer.MIN_VALUE));
        for (var provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
                for (var artifact : artifacts) {
                    try (var inference = Execution.on(runtime).load(artifact).compileInference()) {
                        var actual = inference.run(args).getFirst();
                        assertEquals(Shape.of(2), actual.descriptor().shape());
                        assertArrayEquals(new int[]{Integer.MAX_VALUE, -1}, actual.toIntArray());
                    }
                }
            }
        }
    }

    private List<ModelArtifact> roundTrips(String name, ModelArtifact model) throws IOException {
        var saved = directory.resolve(name + ".synmodel");
        Artifacts.save(saved, model);
        var decoded = Artifacts.loadCurrent(saved);
        var exported = directory.resolve(name + ".onnx");
        Onnx.write(exported, decoded);
        return List.of(decoded, Onnx.read(exported));
    }

    private void reject(String name, int opset, GraphProto.Builder graph, String fragment) throws IOException {
        var file = write(name, opset, graph);
        var failure = assertThrows(IOException.class, () -> Onnx.read(file));
        assertTrue(failure.getMessage().contains(fragment), failure.getMessage());
    }

    private Path write(String name, int opset, GraphProto.Builder graph) throws IOException {
        var file = directory.resolve(name + ".onnx");
        return Files.write(file, ModelProto.newBuilder().setIrVersion(8).setGraph(graph)
                .addOpsetImport(OperatorSetIdProto.newBuilder().setVersion(opset)).build().toByteArray());
    }

    private static NodeProto.Builder node(String type, String output, String... inputs) {
        return NodeProto.newBuilder().setOpType(type).addAllInput(List.of(inputs)).addOutput(output);
    }

    private static ValueInfoProto.Builder port(String name, OnnxTensor type, long... dimensions) {
        var info = ValueInfoProto.newBuilder().setName(name);
        var shape = info.getTypeBuilder().getTensorTypeBuilder().setElemType(type.number).getShapeBuilder();
        for (long extent : dimensions) {
            var dimension = shape.addDimBuilder();
            if (extent >= 0) dimension.setDimValue(extent);
        }
        return info;
    }

    private static HostValue condition(int... bits) {
        var values = new byte[bits.length];
        for (int i = 0; i < bits.length; i++) values[i] = (byte) bits[i];
        return HostValue.copyOf(new TensorDescriptor(DataType.BOOL, Shape.of(values.length)), values);
    }

    private static void checkChain(List<HostValue> actual, long[] coordinates, long[] filtered, long[] sum) {
        checkLongs(actual.get(0), Shape.of(2, coordinates.length / 2), coordinates);
        checkLongs(actual.get(1), Shape.of(2, filtered.length / 2), filtered);
        checkLongs(actual.get(2), Shape.of(sum.length), sum);
    }

    private static void checkSelection(List<HostValue> actual, int[] selected, int scalarCount) {
        assertEquals(Shape.of(selected.length), actual.get(0).descriptor().shape());
        assertArrayEquals(selected, actual.get(0).toIntArray());
        checkLongs(actual.get(1), Shape.of(0, scalarCount), new long[0]);
    }

    private static void checkLongs(HostValue actual, Shape shape, long[] values) {
        assertEquals(shape, actual.descriptor().shape());
        assertArrayEquals(values, actual.toLongArray());
    }

    private static long[] exactRange(long start, long limit, long step) {
        var end = BigInteger.valueOf(limit);
        var delta = BigInteger.valueOf(step);
        var values = new ArrayList<Long>();
        for (var value = BigInteger.valueOf(start); Integer.signum(value.compareTo(end)) == -delta.signum();
             value = value.add(delta)) values.add(value.longValueExact());
        return values.stream().mapToLong(Long::longValue).toArray();
    }
}
