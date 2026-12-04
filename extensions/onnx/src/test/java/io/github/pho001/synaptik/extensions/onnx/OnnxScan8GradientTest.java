package io.github.pho001.synaptik.extensions.onnx;

import com.google.protobuf.ByteString;
import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto.AttributeType;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.GraphProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.ModelProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.NodeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.OperatorSetIdProto;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import static io.github.pho001.synaptik.extensions.onnx.OnnxExport.integer;
import static io.github.pho001.synaptik.extensions.onnx.OnnxExport.valueInfo;
import static io.github.pho001.synaptik.extensions.onnx.OnnxQuantizedTest.node;
import static io.github.pho001.synaptik.extensions.onnx.OnnxQuantizedTest.tensor;
import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;

class OnnxScan8GradientTest {
    private static final String TRAINING = "ai.onnx.preview.training";
    private static final OnnxTensor FLOAT = OnnxTensor.FLOAT32;
    private static final OnnxTensor LONG = OnnxTensor.INT64;
    private static final Shape SCALAR = Shape.scalar();
    private static final Shape BATCH = Shape.of(3);
    private static final Shape ROWS = Shape.of(3, 3);

    @TempDir Path directory;

    @Test void differentiatesMixedDirectionsOnlyOverValidPrefixes() throws Exception {
        var source = directory.resolve("scan-8.onnx");
        Files.write(source, ModelProto.newBuilder().setIrVersion(4).setGraph(graph())
                .addOpsetImport(OperatorSetIdProto.newBuilder().setVersion(8))
                .addOpsetImport(OperatorSetIdProto.newBuilder().setDomain(TRAINING).setVersion(1)).build().toByteArray());
        var saved = directory.resolve("gradient.synmodel");
        Artifacts.save(saved, Onnx.read(source));
        var artifact = Artifacts.loadCurrent(saved);
        var exported = directory.resolve("gradient.onnx");
        Onnx.write(exported, artifact);
        var variants = List.of(artifact, Onnx.read(exported));

        // Padded indices are invalid even though the corresponding samples are zero.
        var inputs = List.of(HostValue.longs(BATCH, 0, 2, 3), HostValue.floats(BATCH, 7, 1, 2),
                HostValue.floats(ROWS, 0, 0, 0, 6, 3, 0, 8, 4, 2),
                HostValue.longs(ROWS, 99, 99, 99, 0, 1, 99, 1, 0, 1));
        // c[t] = 2*c[t-1] + sample[L-1-t]/denominator[t]. The loss sums final and history,
        // so the last active carry has adjoint 2, and each earlier one has adjoint 1 + 2*g.
        // Divide by the step denominator and reverse each valid prefix to get sample gradients.
        float[] expectedInitial = {1, 10, 22};
        float[] expectedSamples = {0, 0, 0, 1, 5, 0, 1, 5, 5.5f};
        for (var backend : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend))) {
                for (int i = 0; i < variants.size(); i++) {
                    var context = backend + (i == 0 ? " artifact" : " ONNX reimport");
                    try (var session = Execution.on(runtime).load(variants.get(i)).polymorphic().compileInference()) {
                        var outputs = session.run(inputs);
                        assertEquals(3, outputs.size(), context);
                        assertArrayEquals(new float[]{121}, outputs.get(0).toFloatArray(), 0f, context);
                        assertEquals(BATCH, outputs.get(1).descriptor().shape(), context);
                        assertArrayEquals(expectedInitial, outputs.get(1).toFloatArray(), 0f, context);
                        assertEquals(ROWS, outputs.get(2).descriptor().shape(), context);
                        assertArrayEquals(expectedSamples, outputs.get(2).toFloatArray(), 0f, context);
                    }
                }
            }
        }
    }

    @Test void replacingThePublishedCarryDoesNotReplaceTheMaskedRecurrenceState() throws Exception {
        var graph = graph().addInput(valueInfo("replacement", FLOAT.descriptor(BATCH)));
        var gradient = NodeProto.newBuilder().setDomain(TRAINING).setOpType("Gradient")
                .addAllInput(List.of("initial", "replacement", "samples", "lengths", "ids"))
                .addAllOutput(List.of("d_initial", "d_final"))
                .addAttribute(AttributeProto.newBuilder().setName("y").setType(AttributeType.STRING)
                        .setS(ByteString.copyFromUtf8("loss")))
                .addAttribute(strings("xs", "initial", "final")).addAttribute(strings("zs", "samples", "lengths", "ids"));
        graph.setNode(graph.getNodeCount() - 1, gradient).setOutput(2, valueInfo("d_final", FLOAT.descriptor(BATCH)));
        var file = directory.resolve("scan-8-cut.onnx");
        Files.write(file, ModelProto.newBuilder().setIrVersion(4).setGraph(graph)
                .addOpsetImport(OperatorSetIdProto.newBuilder().setVersion(8))
                .addOpsetImport(OperatorSetIdProto.newBuilder().setDomain(TRAINING).setVersion(1)).build().toByteArray());
        var model = Onnx.read(file);
        var values = List.of(HostValue.longs(BATCH, 0, 2, 3), HostValue.floats(BATCH, 7, 1, 2),
                HostValue.floats(ROWS, 0, 0, 0, 6, 3, 0, 8, 4, 2),
                HostValue.longs(ROWS, 99, 99, 99, 0, 1, 99, 1, 0, 1), HostValue.floats(BATCH, 3, 5, 7));
        for (var backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                var session = Execution.on(runtime).load(model).polymorphic().compileInference()) {
            var outputs = session.run(values);
            assertArrayEquals(new float[]{121}, outputs.getFirst().toFloatArray(), 0f, backend);
            assertArrayEquals(new float[]{0, 6, 14}, outputs.get(1).toFloatArray(), 0f, backend);
            assertArrayEquals(new float[]{1, 1, 1}, outputs.getLast().toFloatArray(), 0f, backend);
        }
    }

    private static GraphProto.Builder graph() {
        var body = GraphProto.newBuilder().setName("step")
                .addInput(valueInfo("state", FLOAT.descriptor(SCALAR)))
                .addInput(valueInfo("sample", FLOAT.descriptor(SCALAR)))
                .addInput(valueInfo("id", LONG.descriptor(SCALAR)))
                .addNode(node("Gather", "selected", "divisors", "id"))
                .addNode(node("Cast", "denominator", "selected").addAttribute(integer("to", FLOAT.number)))
                .addNode(node("Div", "scaled", "sample", "denominator"))
                .addNode(node("Add", "doubled", "state", "state"))
                .addNode(node("Add", "next", "doubled", "scaled"))
                .addNode(node("Identity", "emit", "next"))
                .addOutput(valueInfo("next", FLOAT.descriptor(SCALAR)))
                .addOutput(valueInfo("emit", FLOAT.descriptor(SCALAR)));
        return GraphProto.newBuilder().setName("legacy_scan_gradient")
                .addInput(valueInfo("lengths", LONG.descriptor(BATCH)))
                .addInput(valueInfo("initial", FLOAT.descriptor(BATCH)))
                .addInput(valueInfo("samples", FLOAT.descriptor(ROWS)))
                .addInput(valueInfo("ids", LONG.descriptor(ROWS)))
                .addInitializer(tensor("divisors", LONG, Shape.of(2)).addInt64Data(1).addInt64Data(2))
                .addNode(node("Scan", "final", "lengths", "initial", "samples", "ids").addOutput("history")
                        .addAttribute(integer("num_scan_inputs", 2))
                        .addAttribute(AttributeProto.newBuilder().setName("directions").setType(AttributeType.INTS)
                                .addInts(1).addInts(0))
                        .addAttribute(AttributeProto.newBuilder().setName("body").setType(AttributeType.GRAPH).setG(body)))
                .addNode(node("ReduceSum", "final_sum", "final").addAttribute(integer("keepdims", 0)))
                .addNode(node("ReduceSum", "history_sum", "history").addAttribute(integer("keepdims", 0)))
                .addNode(node("Add", "loss", "final_sum", "history_sum"))
                .addNode(NodeProto.newBuilder().setDomain(TRAINING).setOpType("Gradient")
                        .addAllInput(List.of("initial", "samples", "lengths", "ids"))
                        .addAllOutput(List.of("d_initial", "d_samples"))
                        .addAttribute(AttributeProto.newBuilder().setName("y").setType(AttributeType.STRING)
                                .setS(ByteString.copyFromUtf8("loss")))
                        .addAttribute(strings("xs", "initial", "samples")).addAttribute(strings("zs", "lengths", "ids")))
                .addOutput(valueInfo("loss", FLOAT.descriptor(SCALAR)))
                .addOutput(valueInfo("d_initial", FLOAT.descriptor(BATCH)))
                .addOutput(valueInfo("d_samples", FLOAT.descriptor(ROWS)));
    }

    private static AttributeProto.Builder strings(String name, String... values) {
        var attribute = AttributeProto.newBuilder().setName(name).setType(AttributeType.STRINGS);
        for (var value : values) attribute.addStrings(ByteString.copyFromUtf8(value));
        return attribute;
    }
}
