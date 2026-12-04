package io.github.pho001.synaptik.extensions.onnx;

import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.GraphProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.ModelProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.NodeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.OperatorSetIdProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.TensorProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.ValueInfoProto;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.tensor.FunctionBody;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.ops.RuntimeControlOps;
import io.github.pho001.synaptik.tensor.shape.Shape;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class OnnxDynamicRegionTest {
    @TempDir Path directory;

    @Test void runtimeLoopThreadsChangingCarryAndStacksOnlyExecutedStepsAcrossFormats() throws Exception {
        var x = OnnxTensor.FLOAT32;
        var i64 = OnnxTensor.INT64;
        var bool = OnnxTensor.BOOL;
        var prefix = GraphProto.newBuilder().setName("strided_prefix")
                .addOutput(port("prefix", x, -1))
                .addNode(node("Slice", "prefix", "data", "start", "end", "axes", "steps"));
        var reverse = GraphProto.newBuilder().setName("reverse_sample")
                .addOutput(port("suffix", x, -1))
                .addNode(node("Slice", "suffix", "data", "last", "sentinel", "axes", "reverse_step"));
        var body = GraphProto.newBuilder().setName("append_sample")
                .addInput(port("i", i64)).addInput(port("active", bool)).addInput(port("previous", x, -1))
                .addOutput(port("continue", bool)).addOutput(port("next", x, -1)).addOutput(port("length", i64))
                .addInitializer(scalar("one", 1)).addInitializer(scalar("two", 2)).addInitializer(vector("start", 0))
                .addInitializer(vector("last", -1)).addInitializer(vector("sentinel", Long.MIN_VALUE))
                .addInitializer(vector("reverse_step", -2))
                .addNode(node("Add", "position", "i", "one")).addNode(node("Mul", "bound", "position", "two"))
                .addNode(node("Unsqueeze", "end", "bound", "start"))
                .addNode(node("Less", "forward", "i", "two"))
                .addNode(node("If", "sample", "forward").addAttribute(region("then_branch", prefix))
                        .addAttribute(region("else_branch", reverse)))
                .addNode(node("Concat", "next", "previous", "sample").addAttribute(integer("axis", 0)))
                .addNode(node("Size", "length", "next")).addNode(node("Less", "continue", "length", "stop"));
        var graph = GraphProto.newBuilder().setName("runtime_loop")
                .addInput(port("limit", i64)).addInput(port("enabled", bool)).addInput(port("initial", x, 0))
                .addInput(port("data", x, 8)).addInput(port("axes", i64, 1)).addInput(port("steps", i64, 1))
                .addInput(port("stop", i64))
                .addOutput(port("final", x, -1)).addOutput(port("history", i64, -1)).addOutput(port("ticks", i64, -1))
                .addInitializer(scalar("zero", 0)).addInitializer(scalar("one", 1))
                .addNode(node("Loop", "final", "limit", "enabled", "initial").addOutput("history")
                        .addAttribute(region("body", body)))
                .addNode(node("Size", "iterations", "history"))
                .addNode(node("Range", "ticks", "zero", "iterations", "one"));
        var source = directory.resolve("source.onnx");
        Files.write(source, ModelProto.newBuilder().setIrVersion(8).setGraph(graph)
                .addOpsetImport(OperatorSetIdProto.newBuilder().setVersion(17)).build().toByteArray());
        var nativeFile = directory.resolve("saved.synmodel");
        Artifacts.save(nativeFile, Onnx.read(source));
        var decoded = Artifacts.loadCurrent(nativeFile);
        var interchange = directory.resolve("again.onnx");
        Onnx.write(interchange, decoded);
        for (String backend : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend))) {
                for (var model : List.of(decoded, Onnx.read(interchange))) {
                    try (var session = Execution.on(runtime).load(model).compileInference()) {
                        check(session.run(arguments(9, true, 2, 6)), new float[]{1, 1, 3, 8, 6, 4, 2}, 1, 3, 7);
                        check(session.run(arguments(9, true, 2, 3)), new float[]{1, 1, 3}, 1, 3);
                        check(session.run(arguments(0, true, 0, 9)), new float[0]);
                        check(session.run(arguments(5, false, 0, 9)), new float[0]);
                        assertThrows(IllegalArgumentException.class, () -> session.run(arguments(4, true, 0, 9)));
                        check(session.run(arguments(1, true, 3, 9)), new float[]{1}, 1);
                    }
                }
            }
        }
    }

    @Test void nativePolymorphicFunctionUsesActualBranchDescriptors() {
        var condition = Tensor.input(DataType.BOOL, Shape.scalar());
        var x = Tensor.input(DataType.INT64, Shape.of(3));
        var yes = Tensor.input(x.descriptor());
        var no = Tensor.input(x.descriptor());
        var selected = RuntimeControlOps.conditional(condition, List.of(x),
                FunctionBody.recomputing(List.of(yes), List.of(yes.sliceAxis(0, 0, 2))),
                FunctionBody.recomputing(List.of(no), List.of(no.sliceAxis(0, 0, 0)))).getFirst();
        for (String backend : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                 var fn = Execution.on(runtime).function(selected).inputs(condition, x).compilePolymorphic(2)) {
                var a = HostValue.longs(Shape.of(3), 31, 32, 33);
                assertArrayEquals(new long[]{31, 32}, fn.run(List.of(predicate(true), a)).getFirst().toLongArray());
                var empty = fn.run(List.of(predicate(false), a)).getFirst();
                assertEquals(Shape.of(0), empty.descriptor().shape());
                assertArrayEquals(new long[]{31, 32}, fn.run(List.of(predicate(true), a)).getFirst().toLongArray());
            }
        }
    }

    @Test void runtimeScanReducesValueSizedSelectionsAndPreservesSampleOrder() throws Exception {
        var step = GraphProto.newBuilder().setName("sample")
                .addInput(port("row", OnnxTensor.INT64, 3))
                .addOutput(port("count", OnnxTensor.INT64))
                .addNode(node("NonZero", "indices", "row"))
                .addNode(node("Size", "count", "indices"));
        var graph = GraphProto.newBuilder().setName("dynamic-scan")
                .addInput(port("rows", OnnxTensor.INT64, -1, 3))
                .addOutput(port("counts", OnnxTensor.INT64, -1))
                .addNode(node("Scan", "counts", "rows")
                        .addAttribute(integer("num_scan_inputs", 1)).addAttribute(region("body", step)));
        var model = ModelProto.newBuilder().setIrVersion(10)
                .addOpsetImport(OperatorSetIdProto.newBuilder().setVersion(21)).setGraph(graph);
        var input = directory.resolve("dynamic-scan.onnx");
        Files.write(input, model.build().toByteArray());
        var artifact = Onnx.read(input);
        var exported = directory.resolve("exported-scan.onnx");
        Onnx.write(exported, artifact);
        for (var candidate : List.of(artifact, Onnx.read(exported))) {
            for (String provider : List.of("xla", "iree")) {
                try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider));
                     var session = Execution.on(runtime).load(candidate).compileInference()) {
                    var rows = HostValue.longs(Shape.of(3, 3), 0, 1, 0, 1, 1, 1, 0, 0, 0);
                    assertArrayEquals(new long[]{1, 3, 0}, session.run(List.of(rows)).getFirst().toLongArray());
                    assertEquals(Shape.of(0), session.run(List.of(HostValue.longs(Shape.of(0, 3))))
                            .getFirst().descriptor().shape());
                }
            }
        }
    }

    @Test void onnxScanStillRejectsChangingCarryRankInARuntimeBody() throws Exception {
        var i64 = OnnxTensor.INT64;
        var step = GraphProto.newBuilder().setName("rank_change")
                .addInput(port("state", i64, 2)).addInput(port("row", i64, 3))
                .addInitializer(vector("axis", 0))
                .addNode(node("Unsqueeze", "next", "state", "axis"))
                .addNode(node("NonZero", "indices", "row")).addNode(node("Size", "used", "indices"))
                .addOutput(port("next", i64, 1, 2)).addOutput(port("used", i64));
        var graph = GraphProto.newBuilder().setName("onnx_scan_carry_contract")
                .addInput(port("initial", i64, 2)).addInput(port("rows", i64, -1, 3))
                .addNode(node("Scan", "last", "initial", "rows").addOutput("counts")
                        .addAttribute(integer("num_scan_inputs", 1)).addAttribute(region("body", step)))
                .addOutput(port("last", i64, 1, 2)).addOutput(port("counts", i64, -1));
        var file = directory.resolve("rank-change-scan.onnx");
        Files.write(file, ModelProto.newBuilder().setIrVersion(10)
                .addOpsetImport(OperatorSetIdProto.newBuilder().setVersion(21)).setGraph(graph).build().toByteArray());
        var failure = assertThrows(IOException.class, () -> Onnx.read(file));
        assertTrue(failure.getMessage().contains("ONNX Scan carry 0 must preserve its shape and dtype"), failure::getMessage);
    }

    private static List<HostValue> arguments(long limit, boolean enabled, long step, long stop) {
        return List.of(HostValue.longs(Shape.scalar(), limit), predicate(enabled), HostValue.floats(Shape.of(0)),
                HostValue.floats(Shape.of(8), 1, 2, 3, 4, 5, 6, 7, 8), HostValue.longs(Shape.of(1), 0),
                HostValue.longs(Shape.of(1), step), HostValue.longs(Shape.scalar(), stop));
    }

    private static HostValue predicate(boolean value) {
        return HostValue.copyOf(new TensorDescriptor(DataType.BOOL, Shape.scalar()), new byte[]{(byte) (value ? 1 : 0)});
    }

    private static void check(List<HostValue> actual, float[] carried, long... lengths) {
        assertEquals(Shape.of(carried.length), actual.get(0).descriptor().shape());
        assertArrayEquals(carried, actual.get(0).toFloatArray());
        assertEquals(Shape.of(lengths.length), actual.get(1).descriptor().shape());
        assertArrayEquals(lengths, actual.get(1).toLongArray());
        assertArrayEquals(java.util.stream.LongStream.range(0, lengths.length).toArray(), actual.get(2).toLongArray());
    }

    private static ValueInfoProto.Builder port(String name, OnnxTensor type, long... dims) {
        var info = ValueInfoProto.newBuilder().setName(name);
        var shape = info.getTypeBuilder().getTensorTypeBuilder().setElemType(type.number).getShapeBuilder();
        for (long extent : dims) {
            var dim = shape.addDimBuilder();
            if (extent >= 0) dim.setDimValue(extent);
        }
        return info;
    }

    private static TensorProto.Builder scalar(String name, long value) {
        return TensorProto.newBuilder().setName(name).setDataType(OnnxTensor.INT64.number).addInt64Data(value);
    }

    private static TensorProto.Builder vector(String name, long value) { return scalar(name, value).addDims(1); }

    private static NodeProto.Builder node(String kind, String result, String... inputs) {
        return NodeProto.newBuilder().setOpType(kind).addOutput(result).addAllInput(List.of(inputs));
    }

    private static AttributeProto.Builder region(String name, GraphProto.Builder graph) {
        return AttributeProto.newBuilder().setName(name).setType(AttributeProto.AttributeType.GRAPH).setG(graph);
    }

    private static AttributeProto.Builder integer(String name, long value) {
        return AttributeProto.newBuilder().setName(name).setType(AttributeProto.AttributeType.INT).setI(value);
    }
}
