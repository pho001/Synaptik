package io.github.pho001.synaptik.extensions.onnx;

import com.google.protobuf.ByteString;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.GraphProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.ModelProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.NodeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.OperatorSetIdProto;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.io.IOException;
import java.lang.foreign.MemorySegment;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.stream.LongStream;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import static io.github.pho001.synaptik.extensions.onnx.OnnxExport.integer;
import static io.github.pho001.synaptik.extensions.onnx.OnnxExport.valueInfo;
import static io.github.pho001.synaptik.extensions.onnx.OnnxQuantizedTest.node;
import static io.github.pho001.synaptik.extensions.onnx.OnnxQuantizedTest.run;
import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class OnnxScatterReductionsTest {
    private static final Shape DATA = Shape.of(3, 2);
    private static final Shape TUPLES = Shape.of(3, 1);
    private static final Shape EMPTY_UPDATES = Shape.of(0, 2);
    private static final Shape EMPTY_TUPLES = Shape.of(0, 1);
    private static final List<String> KINDS = List.of("ScatterElements", "ScatterND");

    @Test void narrowReductionsWrapWithoutChangingLogicalTypes(@TempDir Path dir) throws Exception {
        var examples = new ArrayList<Example>();
        for (var format : List.of(OnnxTensor.INT8, OnnxTensor.UINT8, OnnxTensor.INT16, OnnxTensor.UINT16)) {
            var narrow = format.narrowInteger;
            long hi = narrow.maxValue(), lo = narrow.minValue();
            long twiceHi = narrow.signed() ? -2 : hi - 1;
            examples.add(new Example(format,
                    new long[]{hi, lo, hi, 2, 11, 12}, new long[]{hi, 3, 3, hi, 2, hi},
                    new long[]{1, 2, lo + 1, lo + 1, 11, 12}, new long[]{3, lo, twiceHi, twiceHi, 11, 12},
                    new long[]{3, lo, 2, 2, 11, 12}, new long[]{hi, hi, hi, hi, 11, 12}));
        }
        check(dir, examples, false);
    }

    @Test void unsignedReductionsOrderHighBitsAndWrap(@TempDir Path dir) throws Exception {
        var examples = new ArrayList<Example>();
        for (var format : List.of(OnnxTensor.UINT32, OnnxTensor.UINT64)) {
            long hi = format == OnnxTensor.UINT32 ? 0x8000_0000L : Long.MIN_VALUE;
            long max = format == OnnxTensor.UINT32 ? 0xffff_ffffL : -1L;
            examples.add(new Example(format,
                    new long[]{max, hi, max, hi - 1, 19, max - 1}, new long[]{max, 3, 3, max, 2, hi},
                    new long[]{1, hi + 2, 1, max, 19, max - 1}, new long[]{3, hi, max - 1, hi, 19, max - 1},
                    new long[]{3, 3, 2, hi - 1, 19, max - 1}, new long[]{max, max, max, hi, 19, max - 1}));
        }
        check(dir, examples, false);
    }

    @Test void booleanReductionsUseReferenceTruthTablesAndHandleEmptyUpdates(@TempDir Path dir) throws Exception {
        long[] or = {1, 1, 1, 0, 1, 0};
        long[] and = {1, 0, 0, 0, 1, 0};
        var example = new Example(OnnxTensor.BOOL, new long[]{1, 0, 1, 0, 1, 0}, new long[]{1, 1, 1, 1, 0, 0},
                or, and, and, or);
        check(dir, List.of(example), true);
    }

    @Test void rejectsMismatchedLogicalTypesAndPrematureReductions(@TempDir Path dir) throws Exception {
        for (String kind : KINDS) {
            assertRejected(dir, kind, 15, "add", OnnxTensor.UINT64, "requires opset 16");
            assertRejected(dir, kind, 17, "min", OnnxTensor.UINT64, "requires opset 18");
            assertRejected(dir, kind, 18, "add", OnnxTensor.UINT32, "must have the same dtype");
        }
    }

    private static void check(Path dir, List<Example> examples, boolean empty) throws Exception {
        var graph = GraphProto.newBuilder().setName("scatter_reductions");
        var inputs = new ArrayList<HostValue>();
        var expected = new ArrayList<Expected>();
        input(graph, inputs, "elements_duplicates", HostValue.ints(DATA, 0, 0, 0, 0, -2, -2));
        input(graph, inputs, "tuples_duplicates", HostValue.longs(TUPLES, 0, 0, -2));
        input(graph, inputs, "elements_unique", HostValue.ints(DATA, 0, 0, -2, -2, -1, -1));
        input(graph, inputs, "tuples_unique", HostValue.longs(TUPLES, 0, -2, -1));
        if (empty) {
            input(graph, inputs, "elements_empty", HostValue.ints(EMPTY_UPDATES));
            input(graph, inputs, "tuples_empty", HostValue.longs(EMPTY_TUPLES));
        }
        for (var example : examples) {
            var format = example.format();
            var data = "data_" + format;
            var updates = "updates_" + format;
            input(graph, inputs, data, host(format, DATA, example.data()));
            input(graph, inputs, updates, host(format, DATA, example.updates()));
            if (empty) input(graph, inputs, updates + "_empty", host(format, EMPTY_UPDATES));
            for (String kind : KINDS) {
                String indices = kind.equals("ScatterND") ? "tuples" : "elements";
                String suffix = "_" + indices + "_" + format;
                output(graph, expected, kind, "add" + suffix, "add", data, indices + "_duplicates", updates, format, example.add());
                output(graph, expected, kind, "mul" + suffix, "mul", data, indices + "_duplicates", updates, format, example.mul());
                output(graph, expected, kind, "min" + suffix, "min", data, indices + "_duplicates", updates, format, example.min());
                output(graph, expected, kind, "max" + suffix, "max", data, indices + "_duplicates", updates, format, example.max());
                output(graph, expected, kind, "none" + suffix, "none", data, indices + "_unique", updates, format, example.updates());
                if (empty) output(graph, expected, kind, "empty" + suffix, "add", data, indices + "_empty",
                        updates + "_empty", format, example.data());
            }
        }
        run(dir, graph, 10, 18, inputs, actual -> {
            assertEquals(expected.size(), actual.size());
            for (int i = 0; i < expected.size(); i++) {
                var result = actual.get(i);
                var wanted = expected.get(i);
                assertEquals(wanted.value().descriptor(), result.descriptor(), wanted.name());
                assertArrayEquals(wanted.value().toByteArray(), result.toByteArray(), wanted.name());
            }
        });
    }

    private static void input(GraphProto.Builder graph, List<HostValue> inputs, String name, HostValue value) {
        graph.addInput(valueInfo(name, value.descriptor()));
        inputs.add(value);
    }

    private static void output(GraphProto.Builder graph, List<Expected> expected, String kind, String name, String mode,
                               String data, String indices, String updates, OnnxTensor format, long[] values) {
        graph.addNode(scatter(kind, name, mode, data, indices, updates)).addOutput(valueInfo(name, format.descriptor(DATA)));
        expected.add(new Expected(name, host(format, DATA, values)));
    }

    private static void assertRejected(Path dir, String kind, int opset, String mode, OnnxTensor updates, String message)
            throws Exception {
        var source = dir.resolve(kind + "_" + opset + ".onnx");
        var data = OnnxTensor.UINT64.descriptor(DATA);
        var indices = OnnxTensor.INT64.descriptor(kind.equals("ScatterND") ? TUPLES : DATA);
        var graph = GraphProto.newBuilder().setName("bad_scatter")
                .addInput(valueInfo("data", data)).addInput(valueInfo("indices", indices))
                .addInput(valueInfo("updates", updates.descriptor(DATA)))
                .addNode(scatter(kind, "out", mode, "data", "indices", "updates"))
                .addOutput(valueInfo("out", data));
        Files.write(source, ModelProto.newBuilder().setIrVersion(10).setGraph(graph)
                .addOpsetImport(OperatorSetIdProto.newBuilder().setVersion(opset)).build().toByteArray());
        assertTrue(assertThrows(IOException.class, () -> Onnx.read(source)).getMessage().contains(message));
    }

    private static NodeProto.Builder scatter(String kind, String name, String mode, String data, String indices, String updates) {
        var scatter = node(kind, name, data, indices, updates).addAttribute(AttributeProto.newBuilder()
                .setName("reduction").setType(AttributeProto.AttributeType.STRING).setS(ByteString.copyFromUtf8(mode)));
        if (kind.equals("ScatterElements")) scatter.addAttribute(integer("axis", -2));
        return scatter;
    }

    private static HostValue host(OnnxTensor format, Shape shape, long... values) {
        var descriptor = format.descriptor(shape);
        return switch (format.type) {
            case INT32 -> HostValue.copyOf(descriptor, MemorySegment.ofArray(LongStream.of(values).mapToInt(Math::toIntExact).toArray()));
            case INT64 -> HostValue.copyOf(descriptor, MemorySegment.ofArray(values));
            case BOOL -> {
                var bits = new byte[values.length];
                for (int i = 0; i < values.length; i++) bits[i] = (byte) values[i];
                yield HostValue.copyOf(descriptor, bits);
            }
            default -> throw new AssertionError(format);
        };
    }

    private record Example(OnnxTensor format, long[] data, long[] updates, long[] add, long[] mul, long[] min, long[] max) {}
    private record Expected(String name, HostValue value) {}
}
