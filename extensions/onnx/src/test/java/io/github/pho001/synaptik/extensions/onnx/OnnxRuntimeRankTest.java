package io.github.pho001.synaptik.extensions.onnx;

import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelProgram;
import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto;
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
import io.github.pho001.synaptik.tensor.FunctionBody;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.ops.RuntimeControlOps;
import io.github.pho001.synaptik.tensor.ops.RuntimeShapeOps;
import io.github.pho001.synaptik.tensor.shape.DynamicDimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;
import java.util.Optional;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class OnnxRuntimeRankTest {
    @TempDir Path directory;

    @Test void extentDoesNotWrapATooNegativeRuntimeAxisTwice() throws Exception {
        var flat = Tensor.input(DataType.INT64, Shape.of(6));
        var dims = Tensor.input(DataType.INT64, Shape.ofDimensions(new DynamicDimension("rank")));
        var value = RuntimeShapeOps.reshape(flat, dims, false);
        var extent = RuntimeShapeOps.extent(value, -2);
        var state = new StateSchema(List.of());
        var capture = StateCapture.capture(CaptureRequest.forward(List.of(extent)).withInputs(List.of(flat, dims)),
                state, Map.of(), Map.of());
        var artifact = new ModelArtifact(new ModelProgram(capture, Optional.empty(), Map.of())
                .withPortNames(List.of("flat", "dims"), List.of("extent")), StateSnapshot.of(state, Map.of()));
        var saved = directory.resolve("runtime-extent.synmodel");
        Artifacts.save(saved, artifact);
        var cold = Artifacts.loadCurrent(saved);
        var wire = directory.resolve("runtime-extent.onnx");
        Onnx.write(wire, cold);
        var imported = Onnx.read(wire);
        var data = HostValue.longs(Shape.of(6), 1, 2, 3, 4, 5, 6);
        for (var cpu : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(cpu))) {
            for (var candidate : List.of(cold, imported))
                try (var session = Execution.on(runtime).load(candidate).polymorphic().compileInference()) {
                    assertArrayEquals(new long[]{2}, session.run(List.of(data, HostValue.longs(Shape.of(2), 2, 3)))
                            .getFirst().toLongArray(), cpu);
                    assertThrows(IllegalArgumentException.class,
                            () -> session.run(List.of(data, HostValue.longs(Shape.of(1), 6))), cpu);
                    assertArrayEquals(new long[]{3}, session.run(List.of(data, HostValue.longs(Shape.of(3), 1, 3, 2)))
                            .getFirst().toLongArray(), cpu);
                }
        }
        OnnxConformance.checkNativeExport(wire, "native-strict-runtime-extent");
    }

    @Test void differentBranchRanksReachTransposeReshapeAndReductionAcrossFormats() throws Exception {
        var yes = GraphProto.newBuilder().setName("matrix").addOutput(port("matrix_value", OnnxTensor.INT64, 2, 3))
                .addNode(node("Identity", "matrix_value", "matrix"));
        var no = GraphProto.newBuilder().setName("vector").addOutput(port("vector_value", OnnxTensor.INT64, 3))
                .addNode(node("Identity", "vector_value", "vector"));
        var graph = GraphProto.newBuilder().setName("branch_rank")
                .addInput(port("choose_matrix", OnnxTensor.BOOL)).addInput(port("matrix", OnnxTensor.INT64, 2, 3))
                .addInput(port("vector", OnnxTensor.INT64, 3)).addOutput(port("dimensions", OnnxTensor.INT64, -1))
                .addOutput(port("sum", OnnxTensor.INT64)).addOutput(port("fill_size", OnnxTensor.INT64))
                .addNode(node("If", "selected", "choose_matrix").addAttribute(region("then_branch", yes)).addAttribute(region("else_branch", no)))
                .addNode(node("Transpose", "reordered", "selected")).addNode(node("Shape", "dimensions", "reordered"))
                .addNode(node("Reshape", "reshaped", "reordered", "dimensions"))
                .addNode(node("ReduceSum", "sum", "reshaped").addAttribute(integer("keepdims", 0)))
                .addNode(node("ConstantOfShape", "filled", "dimensions")).addNode(node("Size", "fill_size", "filled"));
        for (var artifact : roundTrip(graph)) {
            for (String provider : List.of("xla", "iree")) {
                try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider));
                     var session = Execution.on(runtime).load(artifact).compileInference()) {
                    var matrix = HostValue.longs(Shape.of(2, 3), 1, 2, 3, 4, 5, 6);
                    var vector = HostValue.longs(Shape.of(3), 7, 8, 9);
                    for (boolean choose : new boolean[]{true, false, true}) {
                        var out = session.run(List.of(predicate(choose), matrix, vector));
                        assertArrayEquals(choose ? new long[]{3, 2} : new long[]{3}, out.get(0).toLongArray(), provider);
                        assertEquals(Shape.scalar(), out.get(1).descriptor().shape(), provider);
                        assertArrayEquals(new long[]{choose ? 21 : 24}, out.get(1).toLongArray(), provider);
                        assertArrayEquals(new long[]{choose ? 6 : 3}, out.get(2).toLongArray(), provider);
                    }
                }
            }
        }
    }

    @Test void runtimeReshapeChangesRankWithShapeVectorLengthAndRecoversAfterFailure() throws Exception {
        var graph = GraphProto.newBuilder().setName("vector_rank")
                .addInput(port("data", OnnxTensor.INT64, 6)).addInput(port("target", OnnxTensor.INT64, -1))
                .addOutput(port("shape", OnnxTensor.INT64, -1)).addOutput(port("size", OnnxTensor.INT64))
                .addNode(node("Reshape", "reshaped", "data", "target"))
                .addNode(node("Shape", "shape", "reshaped")).addNode(node("Size", "size", "reshaped"));
        for (var artifact : roundTrip(graph)) {
            for (String provider : List.of("xla", "iree")) {
                try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider));
                     var session = Execution.on(runtime).load(artifact).compileInference()) {
                    var data = HostValue.longs(Shape.of(6), 1, 2, 3, 4, 5, 6);
                    for (var target : List.of(new long[]{6}, new long[]{2, 3}, new long[]{1, 2, 3}, new long[]{5}, new long[]{-1})) {
                        var args = List.of(data, HostValue.longs(Shape.of(target.length), target));
                        if (target[0] == 5) {
                            assertThrows(IllegalArgumentException.class, () -> session.run(args), provider);
                        } else {
                            var result = session.run(args);
                            assertArrayEquals(target[0] < 0 ? new long[]{6} : target, result.getFirst().toLongArray(), provider);
                            assertArrayEquals(new long[]{6}, result.getLast().toLongArray(), provider);
                        }
                    }
                }
            }
        }
    }

    @Test void unrankedNativePortsDistinguishScalarEmptyAndMatrix() throws Exception {
        var graph = GraphProto.newBuilder().setName("open_rank")
                .addInput(port("input", OnnxTensor.INT64, -1, 1)).addOutput(unranked("out", OnnxTensor.INT64))
                .addNode(node("Squeeze", "out", "input"));
        var artifact = save(graph);
        var rejected = assertThrows(IOException.class, () -> Onnx.write(directory.resolve("unranked.onnx"), artifact));
        assertTrue(rejected.getMessage().contains("requires a declared rank"));
        var nativeInput = Tensor.input(DataType.INT64, Shape.unranked());
        for (String provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider));
                 var session = Execution.on(runtime).load(artifact).compileInference();
                 var expression = Execution.on(runtime).function(nativeInput.add(ScalarValue.int64(1)))
                         .inputs(nativeInput).compilePolymorphic(2)) {
                var scalar = session.run(List.of(HostValue.longs(Shape.of(1, 1), 7))).getFirst();
                assertEquals(Shape.scalar(), scalar.descriptor().shape());
                assertArrayEquals(new long[]{7}, scalar.toLongArray());
                var vector = session.run(List.of(HostValue.longs(Shape.of(2, 1), 5, 6))).getFirst();
                assertEquals(Shape.of(2), vector.descriptor().shape());
                assertArrayEquals(new long[]{5, 6}, vector.toLongArray());
                var empty = session.run(List.of(HostValue.longs(Shape.of(0, 1)))).getFirst();
                assertEquals(Shape.of(0), empty.descriptor().shape());
                var increased = expression.run(List.of(HostValue.longs(Shape.of(1, 2), 3, 4))).getFirst();
                assertEquals(Shape.of(1, 2), increased.descriptor().shape());
                assertArrayEquals(new long[]{4, 5}, increased.toLongArray());
                assertArrayEquals(new long[]{8}, expression.run(List.of(scalar)).getFirst().toLongArray());
            }
        }
    }

    @Test void denseHistoriesAcceptDifferentRanksAcrossInvocations() {
        var limit = Tensor.input(DataType.INT64, Shape.scalar());
        var value = Tensor.input(DataType.INT64, Shape.unranked());
        var tick = Tensor.input(limit.descriptor());
        var condition = Tensor.input(DataType.BOOL, Shape.scalar());
        var captured = Tensor.input(value.descriptor());
        var body = FunctionBody.recomputing(List.of(tick, condition, captured), List.of(condition, captured));
        var history = RuntimeControlOps.loop(limit, Tensor.scalar(ScalarValue.bool(true)), List.of(), List.of(value),
                body, true, false).getFirst();
        for (String provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider));
                 var fn = Execution.on(runtime).function(history).inputs(limit, value).compilePolymorphic(3)) {
                var scalar = HostValue.longs(Shape.scalar(), 7);
                var matrix = HostValue.longs(Shape.of(1, 2), 4, 5);
                var two = HostValue.longs(Shape.scalar(), 2);
                var stackedScalars = fn.run(List.of(two, scalar)).getFirst();
                assertEquals(Shape.of(2), stackedScalars.descriptor().shape(), provider);
                assertArrayEquals(new long[]{7, 7}, stackedScalars.toLongArray(), provider);
                var stackedMatrices = fn.run(List.of(two, matrix)).getFirst();
                assertEquals(Shape.of(2, 1, 2), stackedMatrices.descriptor().shape(), provider);
                assertArrayEquals(new long[]{4, 5, 4, 5}, stackedMatrices.toLongArray(), provider);
                assertEquals(Shape.of(0, 1, 2), fn.run(List.of(HostValue.longs(Shape.scalar(), 0), matrix))
                        .getFirst().descriptor().shape(), provider);
            }
        }
    }

    @Test void countOnlyLoopKeepsBodyConditionAsDataWithoutStopping() throws Exception {
        var grow = GraphProto.newBuilder().setName("grow").addOutput(unranked("expanded", OnnxTensor.INT64))
                .addNode(node("Unsqueeze", "expanded", "carry", "axis"));
        var keep = GraphProto.newBuilder().setName("keep").addOutput(unranked("unchanged", OnnxTensor.INT64))
                .addNode(node("Identity", "unchanged", "carry"));
        var step = GraphProto.newBuilder().setName("rank_step")
                .addInput(port("i", OnnxTensor.INT64)).addInput(port("active", OnnxTensor.BOOL))
                .addInput(unranked("carry", OnnxTensor.INT64)).addOutput(port("next_active", OnnxTensor.BOOL))
                .addOutput(unranked("next", OnnxTensor.INT64))
                .addInitializer(TensorProto.newBuilder().setName("axis").setDataType(OnnxTensor.INT64.number).addDims(1).addInt64Data(0))
                .addNode(node("Not", "next_active", "active"))
                .addNode(node("If", "next", "active").addAttribute(region("then_branch", grow)).addAttribute(region("else_branch", keep)));
        var graph = GraphProto.newBuilder().setName("loop_rank").addInput(port("limit", OnnxTensor.INT64))
                .addInput(port("initial", OnnxTensor.INT64, 2)).addOutput(port("shape", OnnxTensor.INT64, -1))
                .addNode(node("Loop", "final", "limit", "", "initial").addAttribute(region("body", step)))
                .addNode(node("Shape", "shape", "final"));
        for (var artifact : roundTrip(graph)) {
            for (String provider : List.of("xla", "iree")) {
                try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider));
                     var session = Execution.on(runtime).load(artifact).compileInference()) {
                    for (int count : new int[]{0, 3, 1}) {
                        int added = (count + 1) / 2;
                        var expected = new long[added + 1];
                        java.util.Arrays.fill(expected, 1);
                        expected[added] = 2;
                        var dimensions = session.run(List.of(HostValue.longs(Shape.scalar(), count),
                                HostValue.longs(Shape.of(2), 5, 17))).getFirst();
                        assertArrayEquals(expected, dimensions.toLongArray(), provider);
                    }
                }
            }
        }
    }

    private List<ModelArtifact> roundTrip(GraphProto.Builder graph) throws Exception {
        var artifact = save(graph);
        var exported = directory.resolve("exported.onnx");
        Onnx.write(exported, artifact);
        return List.of(artifact, Onnx.read(exported));
    }

    private ModelArtifact save(GraphProto.Builder graph) throws Exception {
        var source = directory.resolve("source.onnx");
        Files.write(source, ModelProto.newBuilder().setIrVersion(10).setGraph(graph)
                .addOpsetImport(OperatorSetIdProto.newBuilder().setVersion(21)).build().toByteArray());
        var saved = directory.resolve("native.synmodel");
        Artifacts.save(saved, Onnx.read(source));
        return Artifacts.loadCurrent(saved);
    }

    private static HostValue predicate(boolean value) {
        return HostValue.copyOf(new TensorDescriptor(DataType.BOOL, Shape.scalar()), new byte[]{(byte) (value ? 1 : 0)});
    }

    private static ValueInfoProto.Builder unranked(String name, OnnxTensor type) {
        var info = ValueInfoProto.newBuilder().setName(name);
        info.getTypeBuilder().getTensorTypeBuilder().setElemType(type.number);
        return info;
    }

    private static ValueInfoProto.Builder port(String name, OnnxTensor type, long... dims) {
        var info = unranked(name, type);
        var shape = info.getTypeBuilder().getTensorTypeBuilder().getShapeBuilder();
        for (long extent : dims) {
            var dim = shape.addDimBuilder();
            if (extent >= 0) dim.setDimValue(extent);
        }
        return info;
    }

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
