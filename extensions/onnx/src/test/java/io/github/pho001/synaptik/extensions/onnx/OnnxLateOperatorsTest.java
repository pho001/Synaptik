package io.github.pho001.synaptik.extensions.onnx;

import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.GraphProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.ModelProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.NodeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.OperatorSetIdProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.ValueInfoProto;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.tensor.shape.DynamicDimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;

class OnnxLateOperatorsTest {
    @TempDir Path directory;

    @Test void weightedClassificationMeanIgnoresOutOfRangeLabelsAndUnrelatedNan() throws Exception {
        long ignore = Long.MIN_VALUE + 7;
        var graph = GraphProto.newBuilder().setName("classify")
                .addInput(number("scores", Shape.of(2, 2))).addInput(OnnxValueTypes.port("labels",
                        OnnxValueTypes.readTensor(OnnxTensor.INT64.number, Shape.of(2))))
                .addInput(number("weight", Shape.of(2))).addOutput(number("loss", Shape.scalar()))
                .addOutput(number("log_prob", Shape.of(2, 2)))
                .addNode(NodeProto.newBuilder().setOpType("SoftmaxCrossEntropyLoss").addAllInput(List.of("scores", "labels", "weight"))
                        .addAllOutput(List.of("loss", "log_prob")).addAttribute(AttributeProto.newBuilder().setName("ignore_index")
                                .setType(AttributeProto.AttributeType.INT).setI(ignore)));
        float ln3 = (float) Math.log(3), ln4 = (float) Math.log(4);
        var inputs = List.of(HostValue.floats(Shape.of(2, 2), 0, ln3, Float.NaN, 0), HostValue.longs(Shape.of(2), 0, ignore),
                HostValue.floats(Shape.of(2), 2, 3));
        for (var artifact : roundTrip(graph)) {
            for (String provider : List.of("xla", "iree")) {
                try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider));
                     var session = Execution.on(runtime).load(artifact).compileInference()) {
                    var result = session.run(inputs);
                    assertEquals(ln4, result.getFirst().toFloatArray()[0], 1e-6f, provider);
                    var prob = result.getLast().toFloatArray();
                    assertEquals(-ln4, prob[0], 1e-6f, provider);
                    assertEquals(ln3 - ln4, prob[1], 1e-6f, provider);
                }
            }
        }
    }

    @Test void symbolicChannelsConvolveIncrementalWindowsAndReturnExactCarry() throws Exception {
        var one = new StaticDimension(1);
        var channels = new DynamicDimension("channels");
        var length = new DynamicDimension("length");
        var chunk = Shape.ofDimensions(one, channels, length);
        var carry = Shape.ofDimensions(one, channels, new StaticDimension(2));
        var graph = GraphProto.newBuilder().setName("incremental")
                .addInput(number("input", chunk)).addInput(number("kernel", Shape.ofDimensions(channels, one, new StaticDimension(3))))
                .addInput(number("past", carry)).addOutput(number("output", chunk)).addOutput(number("state", carry))
                .addNode(NodeProto.newBuilder().setOpType("CausalConvWithState").addAllInput(List.of("input", "kernel", "", "past"))
                        .addAllOutput(List.of("output", "state")));
        var kernel = HostValue.floats(Shape.of(2, 1, 3), 1, 10, 100, 1, 10, 100);
        var initial = HostValue.floats(Shape.of(1, 2, 2), 1, 2, 3, 4);
        for (var artifact : roundTrip(graph)) {
            for (String provider : List.of("xla", "iree")) {
                try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider));
                     var session = Execution.on(runtime).load(artifact).polymorphic().compileInference()) {
                    var first = session.run(List.of(HostValue.floats(Shape.of(1, 2, 1), 5, 6), kernel, initial));
                    assertArrayEquals(new float[]{521, 643}, first.getFirst().toFloatArray(), provider);
                    assertArrayEquals(new float[]{2, 5, 4, 6}, first.getLast().toFloatArray(), provider);
                    var second = session.run(List.of(HostValue.floats(Shape.of(1, 2, 2), 7, 8, 9, 10), kernel, first.getLast()));
                    assertArrayEquals(new float[]{752, 875, 964, 1096}, second.getFirst().toFloatArray(), provider);
                    assertArrayEquals(new float[]{7, 8, 9, 10}, second.getLast().toFloatArray(), provider);
                }
            }
        }
    }

    private List<ModelArtifact> roundTrip(GraphProto.Builder graph) throws Exception {
        var source = directory.resolve("source.onnx");
        Files.write(source, ModelProto.newBuilder().setGraph(graph).setIrVersion(13)
                .addOpsetImport(OperatorSetIdProto.newBuilder().setVersion(27)).build().toByteArray());
        var model = directory.resolve("native.synmodel");
        Artifacts.save(model, Onnx.read(source));
        var restored = Artifacts.loadCurrent(model);
        var exported = directory.resolve("exported.onnx");
        Onnx.write(exported, restored);
        return List.of(restored, Onnx.read(exported));
    }

    private static ValueInfoProto number(String name, Shape shape) {
        return OnnxValueTypes.port(name, OnnxValueTypes.readTensor(OnnxTensor.FLOAT32.number, shape));
    }
}
