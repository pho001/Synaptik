package io.github.pho001.synaptik.extensions.onnx;

import com.google.protobuf.ByteString;
import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelProgram;
import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto.AttributeType;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.GraphProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.ModelProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.OperatorSetIdProto;
import io.github.pho001.synaptik.graph.capture.CaptureRequest;
import io.github.pho001.synaptik.graph.capture.StateCapture;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.TensorProducer;
import io.github.pho001.synaptik.tensor.autograd.Autograd;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.EncodedDataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.IndexOperation;
import io.github.pho001.synaptik.tensor.operation.Operation;
import io.github.pho001.synaptik.tensor.ops.RuntimeShapeOps;
import io.github.pho001.synaptik.tensor.shape.DimensionExpressions;
import io.github.pho001.synaptik.tensor.shape.DynamicDimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import java.lang.foreign.MemorySegment;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import static io.github.pho001.synaptik.extensions.onnx.OnnxExport.integer;
import static io.github.pho001.synaptik.extensions.onnx.OnnxExport.valueInfo;
import static io.github.pho001.synaptik.extensions.onnx.OnnxQuantizedTest.node;
import static io.github.pho001.synaptik.extensions.onnx.OnnxQuantizedTest.tensor;
import static org.junit.jupiter.api.Assertions.*;

class OnnxShapeIndexTest {
    @TempDir Path directory;

    @Test void nativeReverseWithNonLeadingBatchAxisAndRuntimeFillSurviveRoundTrip() throws Exception {
        var dataShape = Shape.of(3, 1, 2);
        var data = Tensor.input(DataType.INT32, dataShape);
        var lengths = Tensor.input(DataType.INT64, Shape.of(2));
        var pads = Tensor.input(DataType.INT64, Shape.of(2));
        var axes = Tensor.input(DataType.INT64, Shape.of(1));
        var fill = Tensor.input(DataType.INT32, Shape.scalar());
        var reversed = new TensorProducer(new IndexOperation.ReverseSequence(-1, 0), List.of(data, lengths)).output(0);
        var shape = Shape.ofDimensions(dataShape.dimension(0), DimensionExpressions.unknown(0, Optional.empty()),
                dataShape.dimension(2));
        var padded = new TensorProducer(new Operation.PadFromSizes(shape, IndexOperation.PadMode.CONSTANT, true),
                List.of(reversed, fill, pads, axes)).output(0);
        var inputs = List.of(data, lengths, pads, axes, fill);
        var schema = new StateSchema(List.of());
        var graph = StateCapture.capture(CaptureRequest.forward(List.of(padded)).withInputs(inputs), schema, Map.of(), Map.of());
        var model = new ModelArtifact(new ModelProgram(graph, Optional.empty(), Map.of()), StateSnapshot.of(schema, Map.of()));
        var nativePath = directory.resolve("shape-index.synmodel");
        var exportPath = directory.resolve("shape-index.onnx");
        Artifacts.save(nativePath, model);
        var loaded = Artifacts.loadCurrent(nativePath);
        Onnx.write(exportPath, loaded);
        for (var artifact : List.of(loaded, Onnx.read(exportPath))) {
            for (String backend : List.of("xla", "iree")) {
                try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                     var session = Execution.on(runtime).load(artifact).compileInference()) {
                    var hostData = HostValue.ints(dataShape, 1, 2, 3, 4, 5, 6);
                    var sizes = HostValue.longs(Shape.of(2), 2, 1);
                    var axis = HostValue.longs(Shape.of(1), -2);
                    var valid = HostValue.longs(Shape.of(2), -1, 2);
                    var invalid = HostValue.longs(Shape.of(2), -2, 3);
                    var first = session.run(List.of(hostData, sizes, valid, axis, HostValue.ints(Shape.scalar(), 9))).getFirst();
                    assertEquals(Shape.of(3, 2, 2), first.descriptor().shape());
                    assertArrayEquals(new int[]{9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9}, first.toIntArray(), backend);
                    assertThrows(IllegalArgumentException.class,
                            () -> session.run(List.of(hostData, sizes, invalid, axis, HostValue.ints(Shape.scalar(), 9))));
                    var identity = HostValue.longs(Shape.of(2), 0, 0);
                    var last = session.run(List.of(hostData, sizes, identity, axis, HostValue.ints(Shape.scalar(), 7))).getFirst();
                    assertArrayEquals(new int[]{3, 2, 1, 4, 5, 6}, last.toIntArray(), backend);
                }
            }
        }
    }

    @Test void runtimePaddingPullbacksSeparateCroppedLanesFromRepeatedEdgesAndFill() throws Exception {
        var shape = Shape.of(2, 3);
        var data = Tensor.input(DataType.FLOAT32, shape);
        var fill = Tensor.input(DataType.FLOAT32, Shape.scalar());
        var pads = Tensor.input(DataType.INT64, Shape.of(2));
        var axis = Tensor.input(DataType.INT64, Shape.of(1));
        var paddedShape = Shape.ofDimensions(new DynamicDimension("rows"), new DynamicDimension("cols"));
        var seed = Tensor.input(DataType.FLOAT32, paddedShape);
        var constant = new TensorProducer(new Operation.PadFromSizes(paddedShape, IndexOperation.PadMode.CONSTANT, true),
                List.of(data, fill, pads, axis)).output(0);
        var edge = new TensorProducer(new Operation.PadFromSizes(paddedShape, IndexOperation.PadMode.EDGE, true),
                List.of(data, pads, axis)).output(0);
        var derivative = Autograd.vjp(constant, seed);
        var outputs = List.of(derivative.get(data), derivative.get(fill), Autograd.vjp(edge, seed).get(data));
        var schema = new StateSchema(List.of());
        var graph = StateCapture.capture(CaptureRequest.forward(outputs).withInputs(List.of(data, fill, pads, axis, seed)),
                schema, Map.of(), Map.of());
        var program = new ModelProgram(graph, Optional.empty(), Map.of())
                .withPortNames(List.of("data", "fill", "pads", "axis", "seed"), List.of("d_constant", "d_fill", "d_edge"));
        var artifact = directory.resolve("pad-adjoints.synmodel");
        var wire = directory.resolve("pad-adjoints.onnx");
        Artifacts.save(artifact, new ModelArtifact(program, StateSnapshot.of(schema, Map.of())));
        var cold = Artifacts.loadCurrent(artifact);
        Onnx.write(wire, cold);
        var imported = Onnx.read(wire);
        var x = HostValue.floats(shape, 1, 2, 3, 4, 5, 6);
        var f = HostValue.floats(Shape.scalar(), 9);
        var alongColumns = List.of(x, f, HostValue.longs(Shape.of(2), -1, 2), HostValue.longs(Shape.of(1), -1),
                HostValue.floats(Shape.of(2, 4), 1, 2, 3, 4, 5, 6, 7, 8));
        var alongRows = List.of(x, f, HostValue.longs(Shape.of(2), 1, -1), HostValue.longs(Shape.of(1), 0),
                HostValue.floats(Shape.of(2, 3), -1, 2, 7, -2, 4, 8));
        for (var backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend))) {
            for (var model : List.of(cold, imported)) try (var session = Execution.on(runtime).load(model).polymorphic().compileInference()) {
                var columns = session.run(alongColumns);
                assertArrayEquals(new float[]{0, 1, 2, 0, 5, 6}, columns.get(0).toFloatArray(), 0, backend);
                assertArrayEquals(new float[]{22}, columns.get(1).toFloatArray(), 0, backend);
                assertArrayEquals(new float[]{0, 1, 9, 0, 5, 21}, columns.get(2).toFloatArray(), 0, backend);
                var rows = session.run(alongRows);
                assertArrayEquals(new float[]{-2, 4, 8, 0, 0, 0}, rows.get(0).toFloatArray(), 0, backend);
                assertArrayEquals(new float[]{8}, rows.get(1).toFloatArray(), 0, backend);
                assertArrayEquals(new float[]{-3, 6, 15, 0, 0, 0}, rows.get(2).toFloatArray(), 0, backend);
            }
        }
        OnnxConformance.checkNativeExport(wire, "native-runtime-pad-adjoints");
    }

    @Test void runtimeSliceAndTilePullbackAccumulatesRepeatedAddressesAndChecksEmptyShapes() throws Exception {
        var shape = Shape.of(2, 4);
        var vector = Shape.of(1);
        var data = Tensor.input(DataType.FLOAT32, shape);
        var starts = Tensor.input(DataType.INT64, vector);
        var ends = Tensor.input(DataType.INT64, vector);
        var axes = Tensor.input(DataType.INT64, vector);
        var steps = Tensor.input(DataType.INT64, vector);
        var repeats = Tensor.input(DataType.INT64, Shape.of(2));
        var seed = Tensor.input(DataType.FLOAT32,
                Shape.ofDimensions(new DynamicDimension("seed_rows"), new DynamicDimension("seed_columns")));
        var tiled = RuntimeShapeOps.tile(RuntimeShapeOps.slice(data, starts, ends, axes, steps), repeats);
        var exact = RuntimeShapeOps.requireMatchingExtents(RuntimeShapeOps.shape(seed), RuntimeShapeOps.shape(tiled));
        var checkedSeed = RuntimeShapeOps.reshape(seed, exact, true, tiled.descriptor().shape());
        var pullback = Autograd.vjp(tiled, checkedSeed).get(data);
        var schema = new StateSchema(List.of());
        var inputs = List.of(data, starts, ends, axes, steps, repeats, seed);
        var graph = StateCapture.capture(CaptureRequest.forward(List.of(tiled, pullback)).withInputs(inputs), schema, Map.of(), Map.of());
        var program = new ModelProgram(graph, Optional.empty(), Map.of()).withPortNames(
                List.of("data", "starts", "ends", "axes", "steps", "repeats", "seed"), List.of("selected", "dx"));
        var path = directory.resolve("runtime-slice-tile.synmodel");
        var wire = directory.resolve("runtime-slice-tile.onnx");
        Artifacts.save(path, new ModelArtifact(program, StateSnapshot.of(schema, Map.of())));
        var nativeArtifact = Artifacts.loadCurrent(path);
        Onnx.write(wire, nativeArtifact);
        var imported = Onnx.read(wire);
        var x = HostValue.floats(shape, 1, 2, 3, 4, 5, 6, 7, 8);
        var weights = HostValue.floats(shape, 1, 2, 3, 4, 5, 6, 7, 8);
        for (var backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend))) {
            for (var model : List.of(nativeArtifact, imported)) try (var session = Execution.on(runtime).load(model).polymorphic().compileInference()) {
                var columns = session.run(List.of(x, index(-1), index(Long.MIN_VALUE), index(-1), index(-2),
                        HostValue.longs(Shape.of(2), 1, 2), weights));
                assertArrayEquals(new float[]{4, 2, 4, 2, 8, 6, 8, 6}, columns.getFirst().toFloatArray(), 0, backend);
                assertArrayEquals(new float[]{0, 6, 0, 4, 0, 14, 0, 12}, columns.getLast().toFloatArray(), 0, backend);
                var rows = session.run(List.of(x, index(0), index(1), index(0), index(1),
                        HostValue.longs(Shape.of(2), 2, 1), weights));
                assertArrayEquals(new float[]{1, 2, 3, 4, 1, 2, 3, 4}, rows.getFirst().toFloatArray(), 0, backend);
                assertArrayEquals(new float[]{6, 8, 10, 12, 0, 0, 0, 0}, rows.getLast().toFloatArray(), 0, backend);
                var emptySeed = HostValue.floats(Shape.of(4, 0));
                var empty = session.run(List.of(x, index(3), index(1), index(1), index(1),
                        HostValue.longs(Shape.of(2), 2, 1), emptySeed));
                assertEquals(Shape.of(4, 0), empty.getFirst().descriptor().shape(), backend);
                assertArrayEquals(new float[8], empty.getLast().toFloatArray(), 0, backend);
                assertThrows(IllegalArgumentException.class, () -> session.run(List.of(x, index(0), index(1), index(0), index(1),
                        HostValue.longs(Shape.of(2), 2, 1), HostValue.floats(Shape.of(4, 2), 1, 2, 3, 4, 5, 6, 7, 8))), backend);
                assertThrows(IllegalArgumentException.class, () -> session.run(List.of(x, index(3), index(1), index(1), index(0),
                        HostValue.longs(Shape.of(2), 2, 1), emptySeed)), backend);
            }
        }
        OnnxConformance.checkNativeExport(wire, "native-runtime-slice-tile-adjoints");
    }

    @Test void gradientRebindsRepeatedNegativeScatterAddressesAtTheReplacementPoint() throws Exception {
        var training = "ai.onnx.preview.training";
        var data = OnnxTensor.FLOAT32.descriptor(Shape.of(4));
        var addresses = OnnxTensor.INT64.descriptor(Shape.of(3));
        var updates = OnnxTensor.FLOAT32.descriptor(addresses.shape());
        var graph = GraphProto.newBuilder().setName("scatter_at_replacement")
                .addInput(valueInfo("x", data))
                .addInput(valueInfo("point", addresses))
                .addInput(valueInfo("updates", updates))
                .addInitializer(tensor("indices", OnnxTensor.INT64, addresses.shape()).addInt64Data(0).addInt64Data(0).addInt64Data(2))
                .addNode(node("ScatterElements", "scatter", "x", "indices", "updates").addAttribute(integer("axis", -1))
                        .addAttribute(AttributeProto.newBuilder().setName("reduction").setType(AttributeType.STRING)
                                .setS(ByteString.copyFromUtf8("mul"))))
                .addNode(node("ReduceSum", "loss", "scatter").addAttribute(integer("keepdims", 0)))
                .addNode(node("Gradient", "dx", "x", "point", "updates").setDomain(training)
                        .addAttribute(AttributeProto.newBuilder().setName("y").setType(AttributeType.STRING)
                                .setS(ByteString.copyFromUtf8("loss")))
                        .addAttribute(AttributeProto.newBuilder().setName("xs").setType(AttributeType.STRINGS)
                                .addStrings(ByteString.copyFromUtf8("x")))
                        .addAttribute(AttributeProto.newBuilder().setName("zs").setType(AttributeType.STRINGS)
                                .addStrings(ByteString.copyFromUtf8("indices")).addStrings(ByteString.copyFromUtf8("updates"))))
                .addOutput(valueInfo("dx", data));
        var wire = directory.resolve("scatter-at-replacement.onnx");
        Files.write(wire, ModelProto.newBuilder().setIrVersion(9).setGraph(graph)
                .addOpsetImport(OperatorSetIdProto.newBuilder().setVersion(19))
                .addOpsetImport(OperatorSetIdProto.newBuilder().setDomain(training).setVersion(1)).build().toByteArray());
        var archive = directory.resolve("scatter-at-replacement.synmodel");
        Artifacts.save(archive, Onnx.read(wire));
        var model = Artifacts.loadCurrent(archive);
        var x = HostValue.floats(data.shape(), 4, 7, 9, 11);
        var values = HostValue.floats(updates.shape(), 2, 3, 5);
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"));
             var session = Execution.on(runtime).load(model).polymorphic().compileInference()) {
            var rebound = session.run(List.of(x, HostValue.longs(addresses.shape(), -1, 3, 1), values));
            assertArrayEquals(new float[]{1, 5, 1, 6}, rebound.getFirst().toFloatArray(), 0);
            var original = session.run(List.of(x, HostValue.longs(addresses.shape(), 0, 0, 2), values));
            assertArrayEquals(new float[]{6, 1, 5, 1}, original.getFirst().toFloatArray(), 0);
        }
    }

    @Test void gradientUsesTheReplacementDepthOfOneHot() throws Exception {
        var training = "ai.onnx.preview.training";
        var scalar = Shape.scalar();
        var floats = OnnxTensor.FLOAT32.descriptor(scalar);
        var graph = GraphProto.newBuilder().setName("one_hot_at_replacement")
                .addInput(valueInfo("x", floats))
                .addInput(valueInfo("point", OnnxTensor.INT64.descriptor(scalar)))
                .addInitializer(tensor("indices", OnnxTensor.INT64, Shape.of(2)).addInt64Data(0).addInt64Data(2))
                .addInitializer(tensor("depth", OnnxTensor.INT64, scalar).addInt64Data(2))
                .addInitializer(tensor("values", OnnxTensor.FLOAT32, Shape.of(2)).addFloatData(0).addFloatData(1))
                .addNode(node("OneHot", "lanes", "indices", "depth", "values"))
                .addNode(node("Mul", "scaled", "lanes", "x"))
                .addNode(node("ReduceSum", "loss", "scaled").addAttribute(integer("keepdims", 0)))
                .addNode(node("Gradient", "dx", "x", "point").setDomain(training)
                        .addAttribute(AttributeProto.newBuilder().setName("y").setType(AttributeType.STRING)
                                .setS(ByteString.copyFromUtf8("loss")))
                        .addAttribute(AttributeProto.newBuilder().setName("xs").setType(AttributeType.STRINGS)
                                .addStrings(ByteString.copyFromUtf8("x")))
                        .addAttribute(AttributeProto.newBuilder().setName("zs").setType(AttributeType.STRINGS)
                                .addStrings(ByteString.copyFromUtf8("depth"))))
                .addOutput(valueInfo("dx", floats));
        var wire = directory.resolve("one-hot-at-replacement.onnx");
        Files.write(wire, ModelProto.newBuilder().setIrVersion(9).setGraph(graph)
                .addOpsetImport(OperatorSetIdProto.newBuilder().setVersion(19))
                .addOpsetImport(OperatorSetIdProto.newBuilder().setDomain(training).setVersion(1)).build().toByteArray());
        var model = Onnx.read(wire);
        for (String provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider));
                 var session = Execution.on(runtime).load(model).polymorphic().compileInference()) {
                var x = HostValue.floats(scalar, 3);
                assertArrayEquals(new float[]{2}, session.run(List.of(x, HostValue.longs(scalar, 4))).getFirst().toFloatArray(), 0);
                assertArrayEquals(new float[]{1}, session.run(List.of(x, HostValue.longs(scalar, 2))).getFirst().toFloatArray(), 0);
            }
        }
    }

    @Test void gradientGathersTheRangeAtTheReplacementLimit() throws Exception {
        var training = "ai.onnx.preview.training";
        var data = OnnxTensor.FLOAT32.descriptor(Shape.of(4));
        var scalar = Shape.scalar();
        var graph = GraphProto.newBuilder().setName("range_at_replacement")
                .addInput(valueInfo("x", data))
                .addInput(valueInfo("point", OnnxTensor.INT64.descriptor(scalar)))
                .addInitializer(tensor("zero", OnnxTensor.INT64, scalar).addInt64Data(0))
                .addInitializer(tensor("limit", OnnxTensor.INT64, scalar).addInt64Data(2))
                .addInitializer(tensor("one", OnnxTensor.INT64, scalar).addInt64Data(1))
                .addNode(node("Range", "indices", "zero", "limit", "one"))
                .addNode(node("Gather", "selected", "x", "indices"))
                .addNode(node("ReduceSum", "loss", "selected").addAttribute(integer("keepdims", 0)))
                .addNode(node("Gradient", "dx", "x", "point").setDomain(training)
                        .addAttribute(AttributeProto.newBuilder().setName("y").setType(AttributeType.STRING)
                                .setS(ByteString.copyFromUtf8("loss")))
                        .addAttribute(AttributeProto.newBuilder().setName("xs").setType(AttributeType.STRINGS)
                                .addStrings(ByteString.copyFromUtf8("x")))
                        .addAttribute(AttributeProto.newBuilder().setName("zs").setType(AttributeType.STRINGS)
                                .addStrings(ByteString.copyFromUtf8("limit"))))
                .addOutput(valueInfo("dx", data));
        var wire = directory.resolve("range-at-replacement.onnx");
        Files.write(wire, ModelProto.newBuilder().setIrVersion(9).setGraph(graph)
                .addOpsetImport(OperatorSetIdProto.newBuilder().setVersion(19))
                .addOpsetImport(OperatorSetIdProto.newBuilder().setDomain(training).setVersion(1)).build().toByteArray());
        var model = Onnx.read(wire);
        for (String provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider));
                 var session = Execution.on(runtime).load(model).polymorphic().compileInference()) {
                var x = HostValue.floats(data.shape(), 3, 5, 7, 11);
                assertArrayEquals(new float[]{1, 1, 1, 0}, session.run(List.of(x, HostValue.longs(scalar, 3))).getFirst().toFloatArray(), 0);
                assertArrayEquals(new float[]{0, 0, 0, 0}, session.run(List.of(x, HostValue.longs(scalar, 0))).getFirst().toFloatArray(), 0);
            }
        }
    }

    @Test void gradientUsesBothTopKOutputsWithTheReplacementCount() throws Exception {
        var training = "ai.onnx.preview.training";
        var data = OnnxTensor.FLOAT32.descriptor(Shape.of(4));
        var count = OnnxTensor.INT64.descriptor(Shape.of(1));
        var graph = GraphProto.newBuilder().setName("top_k_at_replacement")
                .addInput(valueInfo("x", data))
                .addInput(valueInfo("point", count))
                .addInitializer(tensor("k", OnnxTensor.INT64, count.shape()).addInt64Data(1))
                .addNode(node("TopK", "values", "x", "k").addOutput("indices"))
                .addNode(node("Cast", "weights", "indices").addAttribute(integer("to", OnnxTensor.FLOAT32.number)))
                .addNode(node("Mul", "weighted", "values", "weights"))
                .addNode(node("ReduceSum", "loss", "weighted").addAttribute(integer("keepdims", 0)))
                .addNode(node("Gradient", "dx", "x", "point").setDomain(training)
                        .addAttribute(AttributeProto.newBuilder().setName("y").setType(AttributeType.STRING)
                                .setS(ByteString.copyFromUtf8("loss")))
                        .addAttribute(AttributeProto.newBuilder().setName("xs").setType(AttributeType.STRINGS)
                                .addStrings(ByteString.copyFromUtf8("x")))
                        .addAttribute(AttributeProto.newBuilder().setName("zs").setType(AttributeType.STRINGS)
                                .addStrings(ByteString.copyFromUtf8("k"))))
                .addOutput(valueInfo("dx", data));
        var wire = directory.resolve("top-k-at-replacement.onnx");
        Files.write(wire, ModelProto.newBuilder().setIrVersion(9).setGraph(graph)
                .addOpsetImport(OperatorSetIdProto.newBuilder().setVersion(19))
                .addOpsetImport(OperatorSetIdProto.newBuilder().setDomain(training).setVersion(1)).build().toByteArray());
        var model = Onnx.read(wire);
        for (String provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider));
                 var session = Execution.on(runtime).load(model).polymorphic().compileInference()) {
                var input = HostValue.floats(data.shape(), 3, 5, 7, 11);
                assertArrayEquals(new float[]{0, 1, 2, 3}, session.run(List.of(input, index(3))).getFirst().toFloatArray(), 0);
                assertArrayEquals(new float[]{0, 0, 0, 3}, session.run(List.of(input, index(1))).getFirst().toFloatArray(), 0);
            }
        }
    }

    @Test void gradientFillsTheActualReplacementShapeWithTheEncodedLiteral() throws Exception {
        var training = "ai.onnx.preview.training";
        var f32 = OnnxTensor.FLOAT32.descriptor(Shape.scalar());
        var vector = OnnxTensor.INT64.descriptor(Shape.of(1));
        var graph = GraphProto.newBuilder().setName("fill_at_replacement")
                .addInput(valueInfo("x", f32)).addInput(valueInfo("point", vector))
                .addInitializer(tensor("sizes", OnnxTensor.INT64, vector.shape()).addInt64Data(2))
                .addNode(node("ConstantOfShape", "fill", "sizes").addAttribute(AttributeProto.newBuilder()
                        .setName("value").setType(AttributeType.TENSOR)
                        .setT(tensor("", OnnxTensor.FLOAT8E5M2, Shape.of(1)).addInt32Data(0xc0))))
                .addNode(node("Cast", "factor", "fill").addAttribute(integer("to", OnnxTensor.FLOAT32.number)))
                .addNode(node("Mul", "scaled", "x", "factor"))
                .addNode(node("ReduceSum", "loss", "scaled").addAttribute(integer("keepdims", 0)))
                .addNode(node("Gradient", "dx", "x", "point").setDomain(training)
                        .addAttribute(AttributeProto.newBuilder().setName("y").setType(AttributeType.STRING)
                                .setS(ByteString.copyFromUtf8("loss")))
                        .addAttribute(AttributeProto.newBuilder().setName("xs").setType(AttributeType.STRINGS)
                                .addStrings(ByteString.copyFromUtf8("x")))
                        .addAttribute(AttributeProto.newBuilder().setName("zs").setType(AttributeType.STRINGS)
                                .addStrings(ByteString.copyFromUtf8("sizes"))))
                .addOutput(valueInfo("dx", f32));
        var wire = directory.resolve("fill-at-replacement.onnx");
        Files.write(wire, ModelProto.newBuilder().setIrVersion(9).setGraph(graph)
                .addOpsetImport(OperatorSetIdProto.newBuilder().setVersion(21))
                .addOpsetImport(OperatorSetIdProto.newBuilder().setDomain(training).setVersion(1)).build().toByteArray());
        var model = Onnx.read(wire);
        for (String provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider));
                 var session = Execution.on(runtime).load(model).polymorphic().compileInference()) {
                var input = HostValue.floats(Shape.scalar(), 3);
                assertArrayEquals(new float[]{-8}, session.run(List.of(input, index(4))).getFirst().toFloatArray(), 0);
                assertArrayEquals(new float[]{0}, session.run(List.of(input, index(0))).getFirst().toFloatArray(), 0);
            }
        }
    }

    private static HostValue index(long value) { return HostValue.longs(Shape.of(1), value); }

    @Test void reverseSequenceChecksEmptyGeometryAndMovesFloat8PayloadsExactly() throws Exception {
        var format = EncodedDataType.FLOAT8E5M2;
        var data = Tensor.input(new TensorDescriptor(format, Shape.ofDimensions(new DynamicDimension("time"),
                new StaticDimension(1), new DynamicDimension("batch"))));
        var lengths = Tensor.input(DataType.INT64, Shape.ofDimensions(new DynamicDimension("count")));
        var reverse = new TensorProducer(new IndexOperation.ReverseSequence(-1, 0), List.of(data, lengths)).output(0);
        var schema = new StateSchema(List.of());
        var capture = StateCapture.capture(CaptureRequest.forward(List.of(reverse)).withInputs(List.of(data, lengths)),
                schema, Map.of(), Map.of());
        var model = new ModelArtifact(new ModelProgram(capture, Optional.empty(), Map.of())
                .withPortNames(List.of("frames", "lengths"), List.of("result")), StateSnapshot.of(schema, Map.of()));
        var saved = directory.resolve("checked-reverse.synmodel");
        Artifacts.save(saved, model);
        var cold = Artifacts.loadCurrent(saved);
        var wire = directory.resolve("checked-reverse.onnx");
        Onnx.write(wire, cold);
        var imported = Onnx.read(wire);
        var frame = HostValue.copyOf(new TensorDescriptor(format, Shape.of(3, 1, 2)),
                MemorySegment.ofArray(new int[]{0x80, 0x7d, 0x3c, 0xfc, 0x7e, 0}));
        var empty = HostValue.copyOf(new TensorDescriptor(format, Shape.of(0, 1, 2)), MemorySegment.ofArray(new int[0]));
        for (var backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend))) {
            for (var candidate : List.of(cold, imported))
                try (var session = Execution.on(runtime).load(candidate).polymorphic().compileInference()) {
                    var actual = session.run(List.of(frame, HostValue.longs(Shape.of(2), 3, 2))).getFirst();
                    assertEquals(frame.descriptor(), actual.descriptor(), backend);
                    assertArrayEquals(new int[]{0x7e, 0xfc, 0x3c, 0x7d, 0x80, 0}, actual.toIntArray(), backend);
                    assertThrows(IllegalArgumentException.class,
                            () -> session.run(List.of(frame, HostValue.longs(Shape.of(2), -1, 2))), backend);
                    assertThrows(IllegalArgumentException.class,
                            () -> session.run(List.of(empty, HostValue.longs(Shape.of(2), 1, 0))), backend);
                    assertThrows(IllegalArgumentException.class,
                            () -> session.run(List.of(empty, HostValue.longs(Shape.of(1), 0))), backend);
                    assertEquals(empty.descriptor(), session.run(List.of(empty, HostValue.longs(Shape.of(2), 0, 0)))
                            .getFirst().descriptor(), backend);
                }
        }
        OnnxConformance.checkNativeExport(wire, "native-checked-reverse");
    }

    @Test void preservesStaticAndRuntimeLogicalPadFillAndPayloadBits() throws Exception {
        var n = new DynamicDimension("n");
        var dynamic = Shape.ofDimensions(DimensionExpressions.unknown(0, Optional.empty()));
        var pads = Tensor.input(DataType.INT64, Shape.of(2));
        var inputs = new ArrayList<>(List.of(pads));
        var outputs = new ArrayList<Tensor>();
        var names = new ArrayList<>(List.of("pads"));
        var publications = new ArrayList<String>();
        var formats = List.of(EncodedDataType.FLOAT8E5M2, EncodedDataType.FLOAT6E2M3);
        int[][] bits = {{0x80, 0x7d, 0x7e}, {0x20, 0x1f, 0x3e}};
        int[] fills = {0x7f, 0x20};
        for (int i = 0; i < formats.size(); i++) {
            var data = Tensor.input(new TensorDescriptor(formats.get(i), Shape.ofDimensions(n)));
            var fill = Tensor.input(new TensorDescriptor(formats.get(i), Shape.scalar()));
            inputs.addAll(List.of(data, fill));
            names.addAll(List.of("data" + i, "fill" + i));
            publications.addAll(List.of("fixed" + i, "boundary" + i, "runtime" + i));
            outputs.add(data.pad(new long[]{1}, new long[]{2}, ScalarValue.int32(fills[i])));
            outputs.add(new TensorProducer(new IndexOperation.BoundaryPad(List.of(1L), List.of(2L),
                    IndexOperation.PadMode.CONSTANT), List.of(data, fill)).output(0));
            outputs.add(new TensorProducer(new Operation.PadFromSizes(dynamic, IndexOperation.PadMode.CONSTANT, false),
                    List.of(data, fill, pads)).output(0));
        }
        var schema = new StateSchema(List.of());
        var capture = StateCapture.capture(CaptureRequest.forward(outputs).withInputs(inputs), schema, Map.of(), Map.of());
        var model = new ModelArtifact(new ModelProgram(capture, Optional.empty(), Map.of())
                .withPortNames(names, publications), StateSnapshot.of(schema, Map.of()));
        var saved = directory.resolve("typed-pad.synmodel");
        Artifacts.save(saved, model);
        var cold = Artifacts.loadCurrent(saved);
        var wire = directory.resolve("typed-pad.onnx");
        Onnx.write(wire, cold);
        var imported = Onnx.read(wire);
        for (var backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend))) {
            for (var candidate : List.of(cold, imported))
                try (var session = Execution.on(runtime).load(candidate).polymorphic().compileInference()) {
                    for (int size : new int[]{3, 0}) {
                        var feed = new ArrayList<>(List.of(HostValue.longs(Shape.of(2), 2, size == 0 ? 0 : -1)));
                        for (int i = 0; i < formats.size(); i++) {
                            feed.add(HostValue.copyOf(new TensorDescriptor(formats.get(i), Shape.of(size)),
                                    MemorySegment.ofArray(size == 0 ? new int[0] : bits[i])));
                            feed.add(HostValue.copyOf(new TensorDescriptor(formats.get(i), Shape.scalar()),
                                    MemorySegment.ofArray(new int[]{fills[i]})));
                        }
                        var result = session.run(feed);
                        for (int i = 0; i < formats.size(); i++) {
                            int a = fills[i];
                            var fixed = size == 0 ? new int[]{a, a, a} : new int[]{a, bits[i][0], bits[i][1], bits[i][2], a, a};
                            var runtimePad = size == 0 ? new int[]{a, a} : new int[]{a, a, bits[i][0], bits[i][1]};
                            for (int j = 0; j < 3; j++) {
                                var value = result.get(3 * i + j);
                                var expected = j == 2 ? runtimePad : fixed;
                                assertEquals(new TensorDescriptor(formats.get(i), Shape.of(expected.length)), value.descriptor(), backend);
                                assertArrayEquals(expected, value.toIntArray(), backend);
                            }
                        }
                    }
                }
        }
        OnnxConformance.checkNativeExport(wire, "native-encoded-padding");
    }
}
