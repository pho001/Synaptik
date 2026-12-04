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
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.ValueInfoProto;
import io.github.pho001.synaptik.graph.capture.CaptureRequest;
import io.github.pho001.synaptik.graph.capture.StateCapture;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.operation.ScatterReduction;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

import static org.junit.jupiter.api.Assertions.*;

class OnnxIndexingTest {
    @TempDir Path directory;

    @Test void nativeNdWithInt32IndicesKeepsDuplicateReductionsAndGatheredRows() throws Exception {
        var data = Tensor.input(DataType.INT32, Shape.of(2, 3));
        var indices = Tensor.input(DataType.INT32, Shape.of(3, 1));
        var updates = Tensor.input(DataType.INT32, Shape.of(3, 3));
        var scattered = data.scatterNd(indices, updates, ScatterReduction.MIN);
        var result = scattered.gatherNd(indices);
        var schema = new StateSchema(List.of());
        var graph = StateCapture.capture(CaptureRequest.forward(List.of(scattered, result))
                .withInputs(List.of(data, indices, updates)), schema, Map.of(), Map.of());
        var nativeModel = new ModelArtifact(new ModelProgram(graph, Optional.empty(), Map.of()), StateSnapshot.of(schema, Map.of()));
        var artifact = directory.resolve("native-indexing.synmodel");
        Artifacts.save(artifact, nativeModel);
        var loaded = Artifacts.loadCurrent(artifact);
        var exported = directory.resolve("native-indexing.onnx");
        Onnx.write(exported, loaded);
        assertEquals(18, ModelProto.parseFrom(Files.readAllBytes(exported)).getOpsetImport(0).getVersion());
        var values = List.of(HostValue.ints(Shape.of(2, 3), 8, 10, 12, 4, 6, 8),
                HostValue.ints(Shape.of(3, 1), 1, 0, 1), HostValue.ints(Shape.of(3, 3), 2, 7, 3, 9, 1, 4, 3, 2, 9));
        for (var model : List.of(loaded, Onnx.read(exported))) {
            for (String provider : List.of("xla", "iree")) {
                try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider));
                     var session = Execution.on(runtime).load(model).compileInference()) {
                    var actual = session.run(values);
                    assertArrayEquals(new int[]{8, 1, 4, 2, 2, 3}, actual.getFirst().toIntArray(), provider);
                    assertArrayEquals(new int[]{2, 2, 3, 8, 1, 4, 2, 2, 3}, actual.getLast().toIntArray(), provider);
                }
            }
        }
    }

    @Test void negativeGatherElementsIsNotWrappedTwiceAfterExport() throws Exception {
        var graph = GraphProto.newBuilder().setName("checked_indices")
                .addInput(port("data", 2, 3)).addInput(port("indices", 1, 2)).addOutput(port("out", 1, 2))
                .addNode(NodeProto.newBuilder().setOpType("GatherElements").addInput("data").addInput("indices")
                        .addOutput("out").addAttribute(AttributeProto.newBuilder().setName("axis")
                                .setType(AttributeProto.AttributeType.INT).setI(-1)));
        var source = directory.resolve("checked-indices.onnx");
        Files.write(source, ModelProto.newBuilder().setIrVersion(8).setGraph(graph)
                .addOpsetImport(OperatorSetIdProto.newBuilder().setVersion(13)).build().toByteArray());
        var imported = Onnx.read(source);
        var exported = directory.resolve("checked-indices-converted.onnx");
        Onnx.write(exported, imported);
        var data = HostValue.ints(Shape.of(2, 3), 10, 20, 30, 40, 50, 60);
        for (var model : List.of(imported, Onnx.read(exported))) {
            for (String provider : List.of("xla", "iree")) {
                try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider));
                     var session = Execution.on(runtime).load(model).compileInference()) {
                    var valid = session.run(List.of(data, HostValue.ints(Shape.of(1, 2), -1, -3))).getFirst();
                    assertArrayEquals(new int[]{30, 10}, valid.toIntArray(), provider);
                    assertThrows(IllegalArgumentException.class,
                            () -> session.run(List.of(data, HostValue.ints(Shape.of(1, 2), -4, 0))), provider);
                }
            }
        }
    }

    @ParameterizedTest
    @ValueSource(strings = {"xla", "iree"})
    void roundTripsSliceScatterAddAlongAnInteriorAxisWithRepeatedIndices(String provider) throws Exception {
        var data = Tensor.input(DataType.FLOAT32, Shape.of(2, 3, 2));
        var indices = Tensor.input(DataType.INT32, Shape.of(2, 2));
        var updates = Tensor.input(DataType.FLOAT32, Shape.of(2, 2, 2, 2));
        var result = data.scatterAdd(indices, updates, -2);
        var schema = new StateSchema(List.of());
        var graph = StateCapture.capture(CaptureRequest.forward(List.of(result)).withInputs(List.of(data, indices, updates)),
                schema, Map.of(), Map.of());
        var nativeModel = new ModelArtifact(new ModelProgram(graph, Optional.empty(), Map.of()), StateSnapshot.of(schema, Map.of()));
        var exported = directory.resolve("axis-scatter-add.onnx");
        Onnx.write(exported, nativeModel);
        var base = HostValue.floats(Shape.of(2, 3, 2), 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1);
        var contribution = HostValue.floats(Shape.of(2, 2, 2, 2), 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16);
        var valid = HostValue.ints(Shape.of(2, 2), 2, 0, 2, 1);
        var negative = HostValue.ints(Shape.of(2, 2), -1, 0, 2, 1);
        var tooLarge = HostValue.ints(Shape.of(2, 2), 2, 3, 2, 1);
        var expected = new float[]{4, 5, 8, 9, 7, 9, 12, 13, 16, 17, 23, 25};
        for (var model : List.of(nativeModel, Onnx.read(exported))) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider));
                 var session = Execution.on(runtime).load(model).compileInference()) {
                assertArrayEquals(expected, session.run(List.of(base, valid, contribution)).getFirst().toFloatArray(), 0f, provider);
                for (var invalid : List.of(negative, tooLarge)) {
                    assertThrows(IllegalArgumentException.class,
                            () -> session.run(List.of(base, invalid, contribution)), provider);
                }
                assertArrayEquals(expected, session.run(List.of(base, valid, contribution)).getFirst().toFloatArray(), 0f, provider);
            }
        }
    }

    @Test void nativeSliceScatterRoundsHalfUpdatesOnceAndKeepsUntouchedBits() throws Exception {
        var shape = Shape.of(2, 2);
        var indexShape = Shape.of(2);
        for (var type : List.of(DataType.FLOAT16, DataType.BFLOAT16)) {
            var data = Tensor.input(type, shape);
            var updates = Tensor.input(type, shape);
            var positions = Tensor.input(DataType.INT32, indexShape);
            var result = data.scatterAdd(positions, updates, -1);
            var schema = new StateSchema(List.of());
            var graph = StateCapture.capture(CaptureRequest.forward(List.of(result)).withInputs(List.of(data, positions, updates)),
                    schema, Map.of(), Map.of());
            var program = new ModelProgram(graph, Optional.empty(), Map.of())
                    .withPortNames(List.of("data", "indices", "updates"), List.of("result"));
            var source = directory.resolve(type + ".synmodel");
            Artifacts.save(source, new ModelArtifact(program, StateSnapshot.of(schema, Map.of())));
            var nativeModel = Artifacts.loadCurrent(source);
            var exported = directory.resolve(type + ".onnx");
            Onnx.write(exported, nativeModel);
            var imported = Onnx.read(exported);
            float halfUlp = Math.scalb(1f, type == DataType.FLOAT16 ? -11 : -8);
            var base = HostValue.fromNestedArray(type, new float[][]{{1, -0f}, {2, -0f}});
            var delta = HostValue.fromNestedArray(type, new float[][]{{halfUlp, halfUlp}, {2 * halfUlp, 2 * halfUlp}});
            var expected = HostValue.fromNestedArray(type, new float[][]{{1 + 2 * halfUlp, -0f}, {2 + 4 * halfUlp, -0f}});
            var repeated = HostValue.ints(indexShape, 0, 0);
            var invalid = HostValue.ints(indexShape, -1, 0);
            for (var provider : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
                for (var model : List.of(nativeModel, imported))
                    try (var session = Execution.on(runtime).load(model).polymorphic().compileInference()) {
                        assertArrayEquals(expected.toByteArray(), session.run(List.of(base, repeated, delta)).getFirst().toByteArray(),
                                type + " on " + provider);
                        assertThrows(IllegalArgumentException.class, () -> session.run(List.of(base, invalid, delta)), provider);
                    }
            }
            if (type == DataType.FLOAT16) OnnxConformance.checkNativeExport(exported, "native-axis-scatter-add-f16");
        }
    }

    private static ValueInfoProto.Builder port(String name, long... dimensions) {
        var value = ValueInfoProto.newBuilder().setName(name);
        var shape = value.getTypeBuilder().getTensorTypeBuilder().setElemType(OnnxTensor.INT32.number).getShapeBuilder();
        for (long dimension : dimensions) shape.addDimBuilder().setDimValue(dimension);
        return value;
    }
}
