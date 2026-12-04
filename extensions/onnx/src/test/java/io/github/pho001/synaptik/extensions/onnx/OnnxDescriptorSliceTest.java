package io.github.pho001.synaptik.extensions.onnx;

import com.google.protobuf.ByteString;
import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.GraphProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.ModelProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.NodeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.OperatorSetIdProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.TensorProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.ValueInfoProto;
import io.github.pho001.synaptik.graph.specialization.GraphSpecializer;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

class OnnxDescriptorSliceTest {
    @TempDir Path directory;

    @Test void clipsSignedStepsAndChainsShapeGatherBoundsWithoutReadingDataForSpecialization() throws Exception {
        var graph = GraphProto.newBuilder().setName("descriptor_slice")
                .addInput(symbolicMatrix("x", "N", 2))
                .addOutput(symbolicMatrix("forward", "kept", 1))
                .addOutput(symbolicMatrix("backward", "reversed", 2))
                .addOutput(symbolicMatrix("computed", "kept", 1))
                .addOutput(port("computed_shape", 2))
                .addInitializer(vector("starts", -1, -4)).addInitializer(vector("ends", Long.MAX_VALUE, 7))
                .addInitializer(vector("axes", -1, -2)).addInitializer(vector("steps", 1, 2))
                .addInitializer(vector("seven", 7)).addInitializer(vector("negative_six", -6))
                .addInitializer(vector("negative_two", -2)).addInitializer(vector("negative_one", -1))
                .addInitializer(vector("min", Long.MIN_VALUE)).addInitializer(vector("zero", 0))
                .addInitializer(vector("one", 1))
                .addNode(node("Slice", "forward", "x", "starts", "ends", "axes", "steps"))
                .addNode(node("Slice", "backward", "x", "seven", "negative_six", "", "negative_two"))
                .addNode(node("Shape", "forward_shape", "forward"))
                .addNode(node("Gather", "extent", "forward_shape", "zero"))
                .addNode(node("Sub", "last", "extent", "one"))
                .addNode(node("Slice", "computed", "forward", "last", "min", "", "negative_one"))
                .addNode(node("Shape", "computed_shape", "computed"));
        record Sample(int rows, long[] forward, long[] backward, long[] computed) {}
        var samples = List.of(
                new Sample(0, new long[0], new long[0], new long[0]),
                new Sample(1, new long[]{11}, new long[]{10, 11}, new long[]{11}),
                new Sample(4, new long[]{11, 31}, new long[]{40, 41, 20, 21}, new long[]{31, 11}),
                new Sample(7, new long[]{41, 61}, new long[]{70, 71, 50, 51, 30, 31}, new long[]{61, 41}));
        var cases = samples.stream().map(sample -> {
            var data = new long[sample.rows() * 2];
            for (int i = 0; i < sample.rows(); i++) {
                data[2 * i] = (i + 1L) * 10;
                data[2 * i + 1] = data[2 * i] + 1;
            }
            return new ExecutionCase(HostValue.longs(Shape.of(sample.rows(), 2), data), List.of(
                    HostValue.longs(Shape.of(sample.forward().length, 1), sample.forward()),
                    HostValue.longs(Shape.of(sample.backward().length / 2, 2), sample.backward()),
                    HostValue.longs(Shape.of(sample.computed().length, 1), sample.computed()),
                    HostValue.longs(Shape.of(2), sample.computed().length, 1)));
        }).toList();
        check(graph, 17, cases);
    }

    @Test void exportsLegacyAttributeBoundsOnASymbolicAxisAsModernSlice() throws Exception {
        var x = port("x", 1);
        x.getTypeBuilder().getTensorTypeBuilder().getShapeBuilder().getDimBuilder(0).clearDimValue();
        var tail = port("tail", 1);
        tail.getTypeBuilder().getTensorTypeBuilder().getShapeBuilder().getDimBuilder(0).clearDimValue();
        var graph = GraphProto.newBuilder().setName("legacy_descriptor_slice").addInput(x).addOutput(tail)
                .addNode(node("Slice", "tail", "x")
                        .addAttribute(integers("starts", -2)).addAttribute(integers("ends", Long.MAX_VALUE)));
        check(graph, 9, List.of(
                new ExecutionCase(HostValue.longs(Shape.of(0)), List.of(HostValue.longs(Shape.of(0)))),
                new ExecutionCase(HostValue.longs(Shape.of(1), 7), List.of(HostValue.longs(Shape.of(1), 7))),
                new ExecutionCase(HostValue.longs(Shape.of(4), 1, 2, 3, 4), List.of(HostValue.longs(Shape.of(2), 3, 4)))));
    }

    @Test void gradientUsesReplacementBoundsAndStepsInsteadOfTheFoldedSlice() throws Exception {
        String training = "ai.onnx.preview.training";
        var x = port("x", 6);
        x.getTypeBuilder().getTensorTypeBuilder().setElemType(OnnxTensor.FLOAT32.number);
        var dx = port("dx", 6);
        dx.getTypeBuilder().getTensorTypeBuilder().setElemType(OnnxTensor.FLOAT32.number);
        var graph = GraphProto.newBuilder().setName("slice_at_replacement")
                .addInput(x)
                .addInput(port("begin", 1)).addInput(port("end", 1)).addInput(port("stride", 1))
                .addInitializer(vector("starts", 1)).addInitializer(vector("ends", 5))
                .addInitializer(vector("steps", 1))
                .addNode(node("Slice", "window", "x", "starts", "ends", "", "steps"))
                .addNode(node("Mul", "squared", "window", "window"))
                .addNode(node("ReduceSum", "loss", "squared").addAttribute(AttributeProto.newBuilder()
                        .setName("keepdims").setType(AttributeProto.AttributeType.INT).setI(0)))
                .addNode(node("Gradient", "dx", "x", "begin", "end", "stride").setDomain(training)
                        .addAttribute(AttributeProto.newBuilder().setName("y").setType(AttributeProto.AttributeType.STRING)
                                .setS(ByteString.copyFromUtf8("loss")))
                        .addAttribute(AttributeProto.newBuilder().setName("xs").setType(AttributeProto.AttributeType.STRINGS)
                                .addStrings(ByteString.copyFromUtf8("x")))
                        .addAttribute(AttributeProto.newBuilder().setName("zs").setType(AttributeProto.AttributeType.STRINGS)
                                .addStrings(ByteString.copyFromUtf8("starts")).addStrings(ByteString.copyFromUtf8("ends"))
                                .addStrings(ByteString.copyFromUtf8("steps"))))
                .addOutput(dx);
        var source = directory.resolve("slice-gradient.onnx");
        Files.write(source, ModelProto.newBuilder().setIrVersion(9).setGraph(graph)
                .addOpsetImport(OperatorSetIdProto.newBuilder().setVersion(19))
                .addOpsetImport(OperatorSetIdProto.newBuilder().setDomain(training).setVersion(1)).build().toByteArray());
        var model = Onnx.read(source);
        var data = HostValue.floats(Shape.of(6), 1, 2, 3, 4, 5, 6);
        var vector = Shape.of(1);
        for (String provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider));
                 var session = Execution.on(runtime).load(model).polymorphic().compileInference()) {
                var original = session.run(List.of(data, HostValue.longs(vector, 1), HostValue.longs(vector, 5),
                        HostValue.longs(vector, 1))).getFirst();
                var replaced = session.run(List.of(data, HostValue.longs(vector, 5), HostValue.longs(vector, 0),
                        HostValue.longs(vector, -2))).getFirst();
                assertEquals(data.descriptor(), replaced.descriptor(), provider);
                assertArrayEquals(new float[]{0, 4, 6, 8, 10, 0}, original.toFloatArray(), 0f, provider);
                assertArrayEquals(new float[]{0, 4, 0, 8, 0, 12}, replaced.toFloatArray(), 0f, provider);
            }
        }
    }

    private record ExecutionCase(HostValue input, List<HostValue> outputs) {}

    private void check(GraphProto.Builder graph, int version, List<ExecutionCase> cases) throws Exception {
        var models = roundTrip(graph, version);
        for (String provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
                for (var model : models) {
                    assertTrue(GraphSpecializer.shapeValueInputs(model.program().inference().graph()).isEmpty());
                    try (var session = Execution.on(runtime).load(model).polymorphic().compileInference()) {
                        for (var sample : cases) {
                            var actual = session.run(List.of(sample.input()));
                            assertEquals(sample.outputs().size(), actual.size(), provider);
                            for (int i = 0; i < actual.size(); i++) {
                                var expected = sample.outputs().get(i);
                                assertEquals(expected.descriptor(), actual.get(i).descriptor(), provider);
                                assertArrayEquals(expected.toLongArray(), actual.get(i).toLongArray(), provider);
                            }
                        }
                    }
                }
            }
        }
    }

    private List<ModelArtifact> roundTrip(GraphProto.Builder graph, int version) throws Exception {
        var onnx = directory.resolve("source.onnx");
        Files.write(onnx, ModelProto.newBuilder().setIrVersion(8).setGraph(graph)
                .addOpsetImport(OperatorSetIdProto.newBuilder().setVersion(version)).build().toByteArray());
        var saved = directory.resolve("native.synmodel");
        Artifacts.save(saved, Onnx.read(onnx));
        var nativeModel = Artifacts.loadCurrent(saved);
        var exported = directory.resolve("export.onnx");
        Onnx.write(exported, nativeModel);
        var reimported = Onnx.read(exported);
        assertEquals(nativeModel.program().portNames(), reimported.program().portNames());
        return List.of(nativeModel, reimported);
    }

    private static ValueInfoProto.Builder symbolicMatrix(String name, String rows, long width) {
        var info = port(name, 0, width);
        info.getTypeBuilder().getTensorTypeBuilder().getShapeBuilder().getDimBuilder(0).setDimParam(rows);
        return info;
    }

    private static ValueInfoProto.Builder port(String name, long... dimensions) {
        var info = ValueInfoProto.newBuilder().setName(name);
        var shape = info.getTypeBuilder().getTensorTypeBuilder().setElemType(OnnxTensor.INT64.number).getShapeBuilder();
        for (long dimension : dimensions) shape.addDimBuilder().setDimValue(dimension);
        return info;
    }

    private static NodeProto.Builder node(String kind, String output, String... inputs) {
        return NodeProto.newBuilder().setOpType(kind).addOutput(output).addAllInput(List.of(inputs));
    }

    private static TensorProto.Builder vector(String name, long... values) {
        var vector = TensorProto.newBuilder().setName(name).setDataType(OnnxTensor.INT64.number).addDims(values.length);
        for (long value : values) vector.addInt64Data(value);
        return vector;
    }

    private static AttributeProto.Builder integers(String name, long value) {
        return AttributeProto.newBuilder().setName(name).setType(AttributeProto.AttributeType.INTS).addInts(value);
    }
}
