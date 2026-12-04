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
import io.github.pho001.synaptik.graph.capture.CaptureRequest;
import io.github.pho001.synaptik.graph.capture.StateCapture;
import io.github.pho001.synaptik.image.Image;
import io.github.pho001.synaptik.image.Image.ChannelPacking;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.EncodedDataType;
import io.github.pho001.synaptik.tensor.dtype.NarrowInteger;
import io.github.pho001.synaptik.tensor.ops.LinearOps;
import io.github.pho001.synaptik.tensor.shape.DynamicDimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

class OnnxImageShapeTest {
    @TempDir Path directory;

    @Test void nativeCenterCropPadKeepsOddOffsetsAndRuntimeSizesAcrossFormats() throws Exception {
        var dataShape = Shape.of(1, 5, 2);
        var data = Tensor.input(DataType.INT64, dataShape);
        var sizes = Tensor.input(DataType.INT32, Shape.ofDimensions(new DynamicDimension("count")));
        var y = Image.centerCropPad(data, sizes, -1, 1);
        var fixed = Image.centerCropPad(data, new long[]{3, 2}, -1, 1);
        var schema = new StateSchema(List.of());
        var capture = StateCapture.capture(CaptureRequest.forward(List.of(y, fixed)).withInputs(List.of(data, sizes)),
                schema, Map.of(), Map.of());
        var program = new ModelProgram(capture, Optional.empty(), Map.of()).withPortNames(
                List.of("image", "sizes"), List.of("resized", "fixed"));
        var artifact = new ModelArtifact(program, StateSnapshot.of(schema, Map.of()));
        var nativePath = directory.resolve("center.synmodel");
        Artifacts.save(nativePath, artifact);
        var nativeModel = Artifacts.loadCurrent(nativePath);
        var onnxPath = directory.resolve("center.onnx");
        Onnx.write(onnxPath, nativeModel);
        var imported = Onnx.read(onnxPath);
        var originalPath = directory.resolve("wire-center.onnx");
        writeCenter(originalPath, data, sizes, y, List.of(-1L, 1L));
        var original = Onnx.read(originalPath);
        var identityPath = directory.resolve("wire-empty-axes.onnx");
        writeCenter(identityPath, data, sizes, data, List.of());
        var identity = Onnx.read(identityPath);
        var reexportedIdentity = directory.resolve("empty-axes.onnx");
        Onnx.write(reexportedIdentity, identity);
        var x = HostValue.longs(dataShape, 1, 2, 3, 4, 5, 6, 7, 8, 9, Long.MAX_VALUE);
        long[] expected = {3, 4, 0, 5, 6, 0};
        for (String provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
                for (var model : List.of(nativeModel, imported, original)) {
                    try (var session = Execution.on(runtime).load(model).compileInference()) {
                        for (var output : session.run(List.of(x, HostValue.ints(Shape.of(2), 3, 2)))) {
                            assertEquals(Shape.of(1, 2, 3), output.descriptor().shape(), provider);
                            assertArrayEquals(expected, output.toLongArray(), provider);
                        }
                        var empty = session.run(List.of(x, HostValue.ints(Shape.of(2), 0, 1))).getFirst();
                        assertEquals(Shape.of(1, 1, 0), empty.descriptor().shape(), provider);
                        assertThrows(IllegalArgumentException.class,
                                () -> session.run(List.of(x, HostValue.ints(Shape.of(2), 1, -1))), provider);
                        assertThrows(IllegalArgumentException.class,
                                () -> session.run(List.of(x, HostValue.ints(Shape.of(1), 0))), provider);
                        assertThrows(IllegalArgumentException.class,
                                () -> session.run(List.of(x, HostValue.ints(Shape.of(3), 0, 2, 1))), provider);
                        var second = session.run(List.of(x, HostValue.ints(Shape.of(2), 2, 5))).getFirst();
                        assertArrayEquals(x.toLongArray(), second.toLongArray(), provider);
                    }
                }
                for (var model : List.of(identity, Onnx.read(reexportedIdentity))) {
                    try (var session = Execution.on(runtime).load(model).compileInference()) {
                        assertArrayEquals(x.toLongArray(),
                                session.run(List.of(x, HostValue.ints(Shape.of(0)))).getFirst().toLongArray(), provider);
                        assertThrows(IllegalArgumentException.class,
                                () -> session.run(List.of(x, HostValue.ints(Shape.of(1), 5))), provider);
                    }
                }
            }
        }
        OnnxConformance.checkNativeExport(onnxPath, "native-center-crop-pad");
    }

    @Test void nativePackingKeepsBothChannelOrdersAndChecksEmptyBatches() throws Exception {
        var input = Tensor.input(DataType.FLOAT32, Shape.ofDimensions(new DynamicDimension("batch"), new StaticDimension(2),
                new DynamicDimension("height"), new DynamicDimension("width")));
        var blocks = Image.spaceToDepth(input, 2, ChannelPacking.BLOCK_FIRST);
        var channels = Image.spaceToDepth(input, 2, ChannelPacking.CHANNEL_FIRST);
        var restored = Image.depthToSpace(blocks, 2, ChannelPacking.BLOCK_FIRST);
        var exported = directory.resolve("packing.onnx");
        var variants = roundTripDense(List.of(input), List.of(blocks, channels, restored),
                List.of("image"), List.of("blocks", "channels", "restored"), exported);
        for (String backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend))) {
            for (var model : variants) try (var session = Execution.on(runtime).load(model).polymorphic().compileInference()) {
                var pixels = HostValue.floats(Shape.of(1, 2, 2, 2), 0, 1, 2, 3, 4, 5, 6, 7);
                var packed = session.run(List.of(pixels));
                assertEquals(Shape.of(1, 8, 1, 1), packed.getFirst().descriptor().shape());
                assertArrayEquals(new float[]{0, 4, 1, 5, 2, 6, 3, 7}, packed.getFirst().toFloatArray(), 0);
                assertArrayEquals(pixels.toFloatArray(), packed.get(1).toFloatArray(), 0);
                assertArrayEquals(pixels.toFloatArray(), packed.getLast().toFloatArray(), 0);
                var empty = session.run(List.of(HostValue.floats(Shape.of(0, 2, 4, 2))));
                assertEquals(Shape.of(0, 8, 2, 1), empty.getFirst().descriptor().shape());
                assertEquals(Shape.of(0, 2, 4, 2), empty.getLast().descriptor().shape());
                assertThrows(IllegalArgumentException.class,
                        () -> session.run(List.of(HostValue.floats(Shape.of(0, 2, 3, 2)))));
            }
        }
        OnnxConformance.checkNativeExport(exported, "native-symbolic-spatial-packing");
    }

    @Test void eyeLikePreservesUnsignedAndNarrowOutputFormatsWithSymbolicRowsAndColumns() throws Exception {
        var shape = Shape.ofDimensions(new DynamicDimension("rows"), new DynamicDimension("columns"));
        var input = Tensor.input(new TensorDescriptor(EncodedDataType.UINT32, shape));
        var wide = new TensorDescriptor(EncodedDataType.UINT64, shape);
        var narrow = new TensorDescriptor(NarrowInteger.UINT8, shape);
        var outputs = List.of(LinearOps.eyeLike(input, 0), LinearOps.eyeLike(input, -1, wide), LinearOps.eyeLike(input, 1, narrow));
        var names = List.of("main32", "below64", "above8");
        var exported = directory.resolve("eyes.onnx");
        var variants = new ArrayList<>(roundTripDense(List.of(input), outputs, List.of("matrix"), names, exported));
        var graph = GraphProto.newBuilder().setName("typed-eyes").addInput(OnnxExport.valueInfo("matrix", input.descriptor()))
                .addNode(NodeProto.newBuilder().setOpType("EyeLike").addInput("matrix").addOutput(names.getFirst()))
                .addNode(NodeProto.newBuilder().setOpType("EyeLike").addInput("matrix").addOutput(names.get(1))
                        .addAttribute(OnnxExport.integer("dtype", OnnxTensor.UINT64.number)).addAttribute(OnnxExport.integer("k", -1)))
                .addNode(NodeProto.newBuilder().setOpType("EyeLike").addInput("matrix").addOutput(names.getLast())
                        .addAttribute(OnnxExport.integer("dtype", OnnxTensor.UINT8.number)).addAttribute(OnnxExport.integer("k", 1)));
        for (int i = 0; i < names.size(); i++) graph.addOutput(OnnxExport.valueInfo(names.get(i), outputs.get(i).descriptor()));
        var original = directory.resolve("wire-eyes.onnx");
        Files.write(original, ModelProto.newBuilder().setIrVersion(9).setGraph(graph)
                .addOpsetImport(OperatorSetIdProto.newBuilder().setVersion(22)).build().toByteArray());
        variants.add(Onnx.read(original));
        for (String backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend))) {
            for (var model : variants) try (var session = Execution.on(runtime).load(model).polymorphic().compileInference()) {
                for (var actualShape : List.of(Shape.of(2, 3), Shape.of(3, 2), Shape.of(0, 3))) {
                    int rows = Math.toIntExact(actualShape.dimension(0).staticSize().orElseThrow());
                    int cols = Math.toIntExact(actualShape.dimension(1).staticSize().orElseThrow());
                    var data = ByteBuffer.allocate(Long.BYTES * rows * cols).order(ByteOrder.nativeOrder());
                    while (data.hasRemaining()) data.putLong(0xffff_ffffL);
                    var actual = session.run(List.of(HostValue.copyOf(input.descriptor().withShape(actualShape), data.array())));
                    assertEquals(input.descriptor().withShape(actualShape), actual.getFirst().descriptor());
                    assertEquals(wide.withShape(actualShape), actual.get(1).descriptor());
                    assertEquals(narrow.withShape(actualShape), actual.getLast().descriptor());
                    var main = new long[rows * cols];
                    var below = new long[rows * cols];
                    var above = new int[rows * cols];
                    for (int row = 0; row < rows; row++) {
                        if (row < cols) main[row * cols + row] = 1;
                        if (row > 0 && row - 1 < cols) below[row * cols + row - 1] = 1;
                        if (row + 1 < cols) above[row * cols + row + 1] = 1;
                    }
                    assertArrayEquals(main, actual.getFirst().toLongArray());
                    assertArrayEquals(below, actual.get(1).toLongArray());
                    assertArrayEquals(above, actual.getLast().toIntArray());
                }
            }
        }
        OnnxConformance.checkNativeExport(exported, "native-encoded-eye");
    }

    private List<ModelArtifact> roundTripDense(List<Tensor> inputs, List<Tensor> outputs, List<String> inputNames,
                                               List<String> outputNames, Path exported) throws Exception {
        var schema = new StateSchema(List.of());
        var graph = StateCapture.capture(CaptureRequest.forward(outputs).withInputs(inputs), schema, Map.of(), Map.of());
        var program = new ModelProgram(graph, Optional.empty(), Map.of()).withPortNames(inputNames, outputNames);
        var saved = directory.resolve("geometry.synmodel");
        Artifacts.save(saved, new ModelArtifact(program, StateSnapshot.of(schema, Map.of())));
        var loaded = Artifacts.loadCurrent(saved);
        Onnx.write(exported, loaded);
        return List.of(loaded, Onnx.read(exported));
    }

    private static void writeCenter(Path path, Tensor input, Tensor sizes, Tensor result, List<Long> axes) throws Exception {
        var crop = NodeProto.newBuilder().setOpType("CenterCropPad").addInput("image").addInput("sizes").addOutput("resized")
                .addAttribute(AttributeProto.newBuilder().setName("axes").setType(AttributeProto.AttributeType.INTS).addAllInts(axes));
        var graph = GraphProto.newBuilder().setName("center_crop_pad").addNode(crop)
                .addInput(OnnxExport.valueInfo("image", input.descriptor()))
                .addInput(OnnxExport.valueInfo("sizes", sizes.descriptor()))
                .addOutput(OnnxExport.valueInfo("resized", result.descriptor()));
        Files.write(path, ModelProto.newBuilder().setIrVersion(9).setGraph(graph)
                .addOpsetImport(OperatorSetIdProto.newBuilder().setVersion(18)).build().toByteArray());
    }
}
