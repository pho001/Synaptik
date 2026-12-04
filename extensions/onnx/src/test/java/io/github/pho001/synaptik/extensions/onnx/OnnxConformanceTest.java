package io.github.pho001.synaptik.extensions.onnx;

import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.GraphProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.ModelProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.NodeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.TensorProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.TypeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.ValueInfoProto;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.List;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import static org.junit.jupiter.api.Assertions.*;

class OnnxConformanceTest {
    @TempDir Path directory;

    @Test void rejectsMissingArgumentsBeforeOpeningRuntime() {
        assertThrows(IllegalArgumentException.class, () -> OnnxConformance.main(new String[0]));
    }

    @Test void changesOracleIdentityWhenAnEvaluatorHelperChanges() throws Exception {
        var script = Files.writeString(directory.resolve("reference.py"), "from typed_reference import LabelEncoder\n");
        var helper = Files.writeString(directory.resolve("typed_reference.py"), "LabelEncoder = 'fixed-width Unicode'\n");
        var before = OnnxConformance.oracleEvidence(script);
        Files.writeString(helper, "LabelEncoder = 'object storage'\n");
        var after = OnnxConformance.oracleEvidence(script);
        assertEquals(before.scriptHash(), after.scriptHash());
        assertNotEquals(before.identity(), after.identity());
    }

    @Test void rejectsNumberingGapsRatherThanTruncatingInputs() throws Exception {
        write("input_1.pb", tensor("x"));
        assertTrue(assertThrows(IOException.class, () -> load(dense("x"))).getMessage().contains("arity/numbering"));
    }

    @Test void rejectsWrongDatasetPortName() throws Exception {
        write("input_0.pb", tensor("other"));
        assertTrue(assertThrows(IOException.class, () -> load(dense("x"))).getMessage().contains("port name"));
    }

    @Test void rejectsMalformedTensorPayload() throws Exception {
        write("input_0.pb", tensor("x").toBuilder().clearFloatData().build());
        assertTrue(assertThrows(IllegalArgumentException.class, () -> load(dense("x"))).getMessage().contains("payload"));
    }

    @Test void rejectsASequenceWithoutItsElementTypeRatherThanDecodingItAsATensor() throws Exception {
        Files.write(directory.resolve("input_0.pb"), new byte[0]);
        var type = TypeProto.newBuilder().setSequenceType(TypeProto.Sequence.newBuilder()
                .setElemType(dense("x").getType()));
        var info = ValueInfoProto.newBuilder().setName("x").setType(type).build();
        assertTrue(assertThrows(IOException.class, () -> load(info)).getMessage().contains("sequence protobuf element type"));
    }

    @Test void identifiesExternalTensorLimitation() throws Exception {
        write("input_0.pb", tensor("x").toBuilder().setDataLocation(TensorProto.DataLocation.EXTERNAL).build());
        var failure = assertThrows(OnnxConformance.UnsupportedFixture.class, () -> load(dense("x")));
        assertTrue(failure.getMessage().contains("external tensor"));
    }

    @Test void checksDropoutScalingMaskAndRateRatherThanTheRandomSequence() {
        var shape = Shape.of(60);
        var mask = new TensorDescriptor(DataType.BOOL, shape);
        var data = new float[60];
        var output = new float[60];
        var keep = new byte[60];
        for (int i = 0; i < data.length; i++) {
            data[i] = i + 1;
            if (i % 4 == 0) {
                keep[i] = 1;
                output[i] = data[i] * 4;
            }
        }
        var x = HostValue.floats(shape, data);
        var y = HostValue.floats(shape, output);
        OnnxConformance.compareTrainingDropout(x, 0.75f, List.of(y));
        OnnxConformance.compareTrainingDropout(x, 0.75f, List.of(y, HostValue.copyOf(mask, keep)));

        keep[0] = 0;
        assertTrue(assertThrows(IllegalStateException.class, () ->
                OnnxConformance.compareTrainingDropout(x, 0.75f, List.of(y, HostValue.copyOf(mask, keep))))
                .getMessage().contains("Expected zero"));
        output[0] = data[0];
        assertTrue(assertThrows(IllegalStateException.class, () ->
                OnnxConformance.compareTrainingDropout(x, 0.75f, List.of(HostValue.floats(shape, output))))
                .getMessage().contains("scaling"));
        assertTrue(assertThrows(IllegalStateException.class, () ->
                OnnxConformance.compareTrainingDropout(x, 0.75f, List.of(HostValue.floats(shape, new float[60]))))
                .getMessage().contains("rate"));
    }

    @Test void checksBernoulliEndpointsSupportAndConditionalFrequencies() {
        var evidence = new OnnxRandomEvidence(OnnxRandomEvidence.Kind.BERNOULLI,
                NodeProto.newBuilder().setOpType("Bernoulli").build());
        var shape = Shape.of(2050);
        var probabilities = new float[2050];
        var samples = new float[2050];
        probabilities[1] = samples[1] = 1;
        for (int i = 2; i < samples.length; i++) {
            boolean first = i < 1026;
            probabilities[i] = first ? 0.25f : 0.75f;
            samples[i] = ((i % 4 == 0) == first) ? 1 : 0;
        }
        var feed = List.of(HostValue.floats(shape, probabilities));
        evidence.compare(feed, HostValue.floats(shape, samples));
        samples[0] = 1;
        assertRandomFailure("endpoint", evidence, feed, HostValue.floats(shape, samples));
        samples[0] = 0;
        samples[2] = 2;
        assertRandomFailure("outside {0,1}", evidence, feed, HostValue.floats(shape, samples));
        samples[2] = 0;
        for (int i = 2; i < samples.length; i++) samples[i] = 1 - samples[i];
        // The aggregate count still agrees; the two probability cohorts do not.
        assertRandomFailure("frequency", evidence, feed, HostValue.floats(shape, samples));
    }

    @Test void checksMultinomialClassSupportAndFrequenciesPerRow() {
        var evidence = new OnnxRandomEvidence(OnnxRandomEvidence.Kind.MULTINOMIAL,
                NodeProto.newBuilder().setOpType("Multinomial").addAttribute(integer("sample_size", 1024)).build());
        var shape = Shape.of(1, 1024);
        var feed = List.of(HostValue.floats(Shape.of(1, 3), 1000, 1000, Float.NEGATIVE_INFINITY));
        var samples = new int[1024];
        for (int i = 0; i < samples.length; i++) samples[i] = i % 2;
        evidence.compare(feed, HostValue.ints(shape, samples));
        samples[0] = 3;
        assertRandomFailure("outside class range", evidence, feed, HostValue.ints(shape, samples));
        samples[0] = 2;
        assertRandomFailure("zero-probability class", evidence, feed, HostValue.ints(shape, samples));
        Arrays.fill(samples, 0);
        assertRandomFailure("frequency", evidence, feed, HostValue.ints(shape, samples));
        assertRandomFailure("shape", evidence, feed, HostValue.ints(Shape.of(2, 512), samples));
    }

    @Test void checksUniformBoundsAndShapeAndRejectsBiasedContinuousSamples() {
        var evidence = new OnnxRandomEvidence(OnnxRandomEvidence.Kind.UNIFORM_LIKE,
                NodeProto.newBuilder().setOpType("RandomUniformLike")
                        .addAttribute(integer("dtype", TensorProto.DataType.FLOAT.getNumber()))
                        .addAttribute(real("low", -2)).addAttribute(real("high", 6)).build());
        var shape = Shape.of(1024);
        var feed = List.of(HostValue.ints(shape, new int[1024]));
        var samples = new float[1024];
        for (int i = 0; i < samples.length; i++) samples[i] = -2 + 8 * (i + 0.5f) / samples.length;
        evidence.compare(feed, HostValue.floats(shape, samples));
        samples[0] = 6.01f;
        assertRandomFailure("outside bounds", evidence, feed, HostValue.floats(shape, samples));
        Arrays.fill(samples, 2);
        assertRandomFailure("distribution", evidence, feed, HostValue.floats(shape, samples));
        assertRandomFailure("dtype", evidence, feed, HostValue.doubles(shape, new double[1024]));
    }

    @Test void checksNormalQuantilesAndDegenerateNormalExactly() {
        var shape = Shape.of(1024);
        var samples = new float[1024];
        var evidence = new OnnxRandomEvidence(OnnxRandomEvidence.Kind.NORMAL_LIKE,
                NodeProto.newBuilder().setOpType("RandomNormalLike")
                        .addAttribute(real("mean", 5)).addAttribute(real("scale", 2)).build());
        Arrays.fill(samples, 5);
        var feed = List.of(HostValue.floats(shape, samples));
        assertRandomFailure("distribution", evidence, feed, HostValue.floats(shape, samples));
        // A normal has an unbounded support, but this sample is impossible on ordinary test sizes.
        samples[0] = 25.1f;
        assertRandomFailure("ten standard deviations", evidence, feed, HostValue.floats(shape, samples));
        var scalar = Shape.of();
        var degenerate = new OnnxRandomEvidence(OnnxRandomEvidence.Kind.NORMAL_LIKE,
                NodeProto.newBuilder().setOpType("RandomNormalLike")
                        .addAttribute(real("mean", -1)).addAttribute(real("scale", 0)).build());
        var scalarInput = List.of(HostValue.floats(scalar, 99));
        degenerate.compare(scalarInput, HostValue.floats(scalar, -1));
        assertRandomFailure("point mass", degenerate, scalarInput, HostValue.floats(scalar, Math.nextUp(-1.0f)));
    }

    @Test void onlyRecognizesExplicitBernoulliExpansionAndRespectsItsComparisonDirection() {
        var graph = GraphProto.newBuilder().addInput(dense("x")).addOutput(dense("y"))
                .addNode(node("RandomUniformLike", List.of("x"), "u"))
                .addNode(node("Greater", List.of("u", "x"), "b"))
                .addNode(node("Cast", List.of("b"), "y").addAttribute(integer("to", 1)));
        var path = directory.resolve("node/test_bernoulli_expanded/model.onnx");
        var model = ModelProto.newBuilder().setGraph(graph).build();
        var evidence = OnnxRandomEvidence.classify(path, model, graph.getInputList());
        assertNotNull(evidence);
        var shape = Shape.of(2);
        var feed = List.of(HostValue.floats(shape, 0, 1));
        evidence.compare(feed, HostValue.floats(shape, 1, 0));
        assertRandomFailure("endpoint", evidence, feed, HostValue.floats(shape, 0, 1));
        assertNull(OnnxRandomEvidence.classify(directory.resolve("other/model.onnx"), model, graph.getInputList()));
        graph.setNode(1, node("Greater", List.of("x", "u"), "b"));
        assertNull(OnnxRandomEvidence.classify(path, model.toBuilder().setGraph(graph).build(), graph.getInputList()));
    }

    @Test void distinguishesRoundedUniformUpperEndpointFromFloat64UpperLimit() {
        var scalar = Shape.of();
        var node = NodeProto.newBuilder().setOpType("RandomUniformLike").build();
        var evidence = new OnnxRandomEvidence(OnnxRandomEvidence.Kind.UNIFORM_LIKE, node);
        var doubles = List.of(HostValue.doubles(scalar, 0));
        evidence.compare(doubles, HostValue.doubles(scalar, Math.nextDown(1.0)));
        assertRandomFailure("outside bounds", evidence, doubles, HostValue.doubles(scalar, 1));
        evidence.compare(List.of(HostValue.floats(scalar, 0)), HostValue.floats(scalar, 1));
    }

    private static void assertRandomFailure(String detail, OnnxRandomEvidence evidence, List<HostValue> feed, HostValue sample) {
        assertTrue(assertThrows(IllegalStateException.class, () -> evidence.compare(feed, sample)).getMessage().contains(detail));
    }

    private static NodeProto.Builder node(String op, List<String> inputs, String output) {
        return NodeProto.newBuilder().setOpType(op).addAllInput(inputs).addOutput(output);
    }

    private static AttributeProto integer(String name, long value) {
        return AttributeProto.newBuilder().setName(name).setType(AttributeProto.AttributeType.INT).setI(value).build();
    }

    private static AttributeProto real(String name, float value) {
        return AttributeProto.newBuilder().setName(name).setType(AttributeProto.AttributeType.FLOAT).setF(value).build();
    }

    private void write(String name, TensorProto tensor) throws Exception {
        Files.write(directory.resolve(name), tensor.toByteArray());
    }

    private static TensorProto tensor(String name) {
        return TensorProto.newBuilder().setName(name).setDataType(TensorProto.DataType.FLOAT.getNumber())
                .addDims(1).addFloatData(1).build();
    }

    private static ValueInfoProto dense(String name) {
        return ValueInfoProto.newBuilder().setName(name).setType(TypeProto.newBuilder()
                .setTensorType(TypeProto.Tensor.newBuilder().setElemType(TensorProto.DataType.FLOAT.getNumber())))
                .build();
    }

    private void load(ValueInfoProto info) throws IOException {
        OnnxConformance.fixtureValues(directory, "input_", List.of(info));
    }
}
