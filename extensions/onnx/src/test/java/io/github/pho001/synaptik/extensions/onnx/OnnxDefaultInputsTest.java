package io.github.pho001.synaptik.extensions.onnx;

import com.google.protobuf.ByteString;
import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ValueType;
import io.github.pho001.synaptik.execution.ComplexTensorValue;
import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.execution.SparseTensorValue;
import io.github.pho001.synaptik.execution.StringTensorValue;
import io.github.pho001.synaptik.execution.Value;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.DeviceConfigurationProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.GraphProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.ModelProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.OperatorSetIdProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.SparseTensorProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.TensorProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.TensorShapeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.ValueInfoProto;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.tensor.shape.Shape;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.IdentityHashMap;
import java.util.List;
import java.util.Map;

import static io.github.pho001.synaptik.extensions.onnx.OnnxExport.valueInfo;
import static io.github.pho001.synaptik.extensions.onnx.OnnxQuantizedTest.node;
import static io.github.pho001.synaptik.extensions.onnx.OnnxQuantizedTest.tensor;
import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

class OnnxDefaultInputsTest {
    @TempDir Path directory;

    @Test void interleavedDefaultsSurviveArtifactsAndDoNotFoldShapeValuesOrPersistOverrides() throws Exception {
        var dataShape = Shape.of(6);
        var controlShape = Shape.of(2);
        var scalar = Shape.scalar();
        var format = OnnxTensor.FLOAT32;
        var initialShape = tensor("shape", OnnxTensor.INT64, controlShape).addInt64Data(2).addInt64Data(3);
        var initialUnused = tensor("unused", format, scalar).addFloatData(42);
        var sparseBias = SparseTensorProto.newBuilder().addDims(6)
                .setValues(tensor("bias", format, Shape.of(1)).addFloatData(10))
                .setIndices(tensor("", OnnxTensor.INT64, Shape.of(1)).addInt64Data(2));
        var output = ValueInfoProto.newBuilder().setName("y");
        output.getTypeBuilder().getTensorTypeBuilder().setElemType(format.number).getShapeBuilder()
                .addDim(TensorShapeProto.Dimension.getDefaultInstance()).addDim(TensorShapeProto.Dimension.getDefaultInstance());
        var graph = GraphProto.newBuilder().setName("overridable_inputs")
                .addInput(valueInfo("unused", format.descriptor(scalar)))
                .addInput(valueInfo("x", format.descriptor(dataShape)))
                .addInput(valueInfo("shape", OnnxTensor.INT64.descriptor(controlShape)))
                .addInput(valueInfo("bias", format.descriptor(dataShape)))
                .addInitializer(initialShape).addInitializer(initialUnused).addSparseInitializer(sparseBias)
                .addNode(node("Add", "biased", "x", "bias")).addNode(node("Reshape", "y", "biased", "shape"))
                .addOutput(output);
        var source = directory.resolve("original.onnx");
        Files.write(source, ModelProto.newBuilder().setIrVersion(8).setGraph(graph)
                .addOpsetImport(OperatorSetIdProto.newBuilder().setVersion(17)).build().toByteArray());
        var artifact = directory.resolve("defaults.synmodel");
        Artifacts.save(artifact, Onnx.read(source));
        var restored = Artifacts.loadCurrent(artifact);
        var exported = directory.resolve("exported.onnx");
        Onnx.write(exported, restored);
        var exportedGraph = ModelProto.parseFrom(Files.readAllBytes(exported)).getGraph();
        assertEquals(List.of("unused", "x", "shape", "bias"), exportedGraph.getInputList().stream().map(ValueInfoProto::getName).toList());
        var inputs = List.of(HostValue.floats(dataShape, 1, 2, 3, 4, 5, 6));
        var overrides = Map.of("shape", HostValue.longs(controlShape, 3, 2),
                "bias", HostValue.floats(dataShape, 6, 5, 4, 3, 2, 1), "unused", HostValue.floats(scalar, 3));
        for (var provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
                for (var model : List.of(restored, Onnx.read(exported))) {
                    try (var session = Execution.on(runtime).load(model).polymorphic().compileInference()) {
                        verify(session.run(inputs).getFirst(), Shape.of(2, 3), 1, 2, 13, 4, 5, 6);
                        verify(session.run(inputs, overrides).getFirst(), Shape.of(3, 2), 7, 7, 7, 7, 7, 7);
                        verify(session.run(inputs).getFirst(), Shape.of(2, 3), 1, 2, 13, 4, 5, 6);
                    }
                }
            }
        }
    }

    @Test void structuredDefaultsPreserveLogicalTypesSparseStorageAndPublicOrder() throws Exception {
        var shape = Shape.of(2);
        var floats = OnnxTensor.FLOAT32.descriptor(shape);
        var text = new ValueType.Text(shape);
        var complex = new ValueType.Complex(ValueType.ComplexPrecision.COMPLEX64, Shape.scalar());
        var sparse = SparseTensorProto.newBuilder().addDims(2)
                .setValues(tensor("bias", OnnxTensor.FLOAT32, Shape.of(1)).addFloatData(10))
                .setIndices(tensor("", OnnxTensor.INT64, Shape.of(1)).addInt64Data(1));
        var sparseTextType = new ValueType.SparseSpecial(text);
        var sparseText = SparseTensorProto.newBuilder().addDims(2)
                .setValues(TensorProto.newBuilder().setName("sparse_words").setDataType(OnnxValueTypes.STRING).addDims(1)
                        .addStringData(ByteString.copyFromUtf8("sparse")))
                .setIndices(tensor("", OnnxTensor.INT64, Shape.of(1)).addInt64Data(1));
        var wordsPort = OnnxValueTypes.port("words", text).toBuilder();
        wordsPort.getTypeBuilder().getTensorTypeBuilder().getShapeBuilder().getDimBuilder(0)
                .clearDimValue().setDimParam("word_count");
        var graph = GraphProto.newBuilder().setName("structured_defaults")
                .addInput(wordsPort)
                .addInput(valueInfo("x", floats))
                .addInput(valueInfo("shift", floats))
                .addInput(OnnxValueTypes.port("complex", complex))
                .addInput(valueInfo("bias", floats))
                .addInput(OnnxValueTypes.port("sparse_words", sparseTextType))
                .addInitializer(TensorProto.newBuilder().setName("words").setDataType(OnnxValueTypes.STRING).addDims(2)
                        .addStringData(ByteString.copyFromUtf8("hello")).addStringData(ByteString.copyFromUtf8("")))
                .addInitializer(tensor("shift", OnnxTensor.FLOAT32, shape).addFloatData(2).addFloatData(3))
                .addInitializer(TensorProto.newBuilder().setName("complex").setDataType(OnnxValueTypes.dtype(complex))
                        .addFloatData(4).addFloatData(5))
                .addSparseInitializer(sparse)
                .addSparseInitializer(sparseText)
                .addNode(node("Add", "shifted", "x", "shift"))
                .addNode(node("Add", "y", "shifted", "bias"))
                .addOutput(valueInfo("y", floats))
                .addOutput(OnnxValueTypes.port("words", text))
                .addOutput(OnnxValueTypes.port("complex", complex))
                .addOutput(OnnxValueTypes.port("sparse_words", sparseTextType));
        var config = DeviceConfigurationProto.newBuilder().setName("topology").setNumDevices(2).build();
        var source = directory.resolve("structured.onnx");
        Files.write(source, ModelProto.newBuilder().setIrVersion(11).setGraph(graph).addConfiguration(config)
                .addOpsetImport(OperatorSetIdProto.newBuilder().setVersion(18)).build().toByteArray());
        var artifact = directory.resolve("structured.synmodel");
        Artifacts.save(artifact, Onnx.read(source));
        var restored = Artifacts.loadCurrent(artifact);
        assertEquals(List.of("x"), restored.program().inputNames());
        assertEquals(List.of(new ValueType.Tensor(floats)), restored.program().inputTypes());
        assertEquals(List.of(new ValueType.Tensor(floats), text, complex, sparseTextType), restored.program().outputTypes());
        var overrides = restored.program().overrideInputTypes();
        assertEquals(List.of("words", "shift", "complex", "bias", "sparse_words"), List.copyOf(overrides.keySet()));
        assertEquals(Map.of("words", text, "shift", new ValueType.Tensor(floats), "complex", complex,
                "bias", new ValueType.Tensor(floats), "sparse_words", sparseTextType), overrides);
        var output = directory.resolve("structured-export.onnx");
        Onnx.write(output, restored, Onnx.WeightStorage.EXTERNAL);
        var exported = ModelProto.parseFrom(Files.readAllBytes(output));
        assertEquals(List.of(config), exported.getConfigurationList());
        assertEquals(List.of("words", "x", "shift", "complex", "bias", "sparse_words"),
                exported.getGraph().getInputList().stream().map(ValueInfoProto::getName).toList());
        assertEquals("bias", exported.getGraph().getSparseInitializer(0).getValues().getName());
        assertEquals("sparse_words", exported.getGraph().getSparseInitializer(1).getValues().getName());
        assertEquals("word_count", exported.getGraph().getInput(0).getType().getTensorType().getShape().getDim(0).getDimParam());
        var x = List.of(HostValue.floats(shape, 1, 2));
        var words = StringTensorValue.of(shape, List.of("override", ""));
        var sparseWords = SparseTensorValue.of(sparseTextType, HostValue.longs(Shape.of(1), 0),
                StringTensorValue.of(Shape.of(1), List.of("replacement")));
        var replacement = ComplexTensorValue.of(complex.precision(), complex.shape(), HostValue.floats(shape, 6, 7));
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"))) {
            for (var model : List.of(restored, Onnx.read(output))) {
                try (var session = Execution.on(runtime).load(model).compileInference()) {
                    var baseline = session.runValues(x);
                    verify((HostValue) baseline.get(0), shape, 3, 15);
                    assertEquals(List.of("hello", ""), ((StringTensorValue) baseline.get(1)).strings());
                    assertArrayEquals(new float[]{4, 5}, ((ComplexTensorValue) baseline.get(2)).interleaved().toFloatArray());
                    assertEquals(List.of("", "sparse"), ((StringTensorValue) ((SparseTensorValue) baseline.get(3)).toDenseValue()).strings());
                    var overridden = session.runValues(x, Map.of("words", words, "complex", replacement,
                            "shift", HostValue.floats(shape, 10, 20), "bias", HostValue.floats(shape, 4, 8), "sparse_words", sparseWords));
                    verify((HostValue) overridden.get(0), shape, 15, 30);
                    assertEquals(words.strings(), ((StringTensorValue) overridden.get(1)).strings());
                    assertArrayEquals(new float[]{6, 7}, ((ComplexTensorValue) overridden.get(2)).interleaved().toFloatArray());
                    assertEquals(sparseWords, overridden.get(3));
                    assertThrows(IllegalArgumentException.class, () -> session.runValues(x, Map.of("x", x.getFirst())));
                    assertThrows(IllegalArgumentException.class, () -> session.runValues(x, Map.of("words", x.getFirst())));
                    assertThrows(IllegalArgumentException.class,
                            () -> session.runValues(x, Map.of("shift", HostValue.floats(Shape.of(1, 2), 1, 2))));
                    var duplicateNames = new IdentityHashMap<String, Value>();
                    duplicateNames.put(new String("words"), words);
                    duplicateNames.put(new String("words"), words);
                    assertThrows(IllegalArgumentException.class, () -> session.runValues(x, duplicateNames));
                    verify((HostValue) session.runValues(x).getFirst(), shape, 3, 15);
                }
            }
        }
    }

    private static void verify(HostValue value, Shape shape, float... values) {
        assertEquals(shape, value.descriptor().shape());
        assertArrayEquals(values, value.toFloatArray());
    }
}
