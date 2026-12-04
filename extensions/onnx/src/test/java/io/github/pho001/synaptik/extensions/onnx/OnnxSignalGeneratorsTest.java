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
import io.github.pho001.synaptik.graph.specialization.GraphSpecializer;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.signal.Signal;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.BFloat16Bits;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.EncodedDataType;
import io.github.pho001.synaptik.tensor.dtype.Float16Bits;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.lang.foreign.ValueLayout;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

class OnnxSignalGeneratorsTest {
    @TempDir Path directory;

    @Test void runtimeWindowsMatchReferenceAndFloatingExpansionsIncludingZeroAndSingleton() throws Exception {
        var cases = List.of(
                new WindowCase("BlackmanWindow", true, OnnxTensor.FLOAT64, 0, .13, .63, 1, .63, .13),
                new WindowCase("BlackmanWindow", false, OnnxTensor.FLOAT32, 0, .20077014, .8492299, .8492299, .20077014, 0),
                new WindowCase("HammingWindow", true, OnnxTensor.BFLOAT16, .0869141, .314453, .769531, 1, .773438, .318359),
                new WindowCase("HammingWindow", false, OnnxTensor.FLOAT64, 2 * (25.0 / 46) - 1,
                        .4024052851766545, .9128121061276934, .9128121061276934, .4024052851766545, 2 * (25.0 / 46) - 1),
                new WindowCase("HannWindow", true, OnnxTensor.FLOAT32, 0, .25, .75, 1, .74999994, .2499999),
                new WindowCase("HannWindow", false, OnnxTensor.FLOAT16, 0, .3452, .9043, .9048, .3462, .0000009537),
                new WindowCase("HannWindow", true, OnnxTensor.INT32, 0, 0, 0, 1, 0, 0),
                new WindowCase("HammingWindow", false, OnnxTensor.INT32, 0, 0, 0, 0, 0, 0),
                new WindowCase("BlackmanWindow", true, OnnxTensor.INT64, 0, 0, 0, 1, 0, 0));
        var graph = GraphProto.newBuilder().setName("windows").addInput(port("size", OnnxTensor.INT32));
        for (int i = 0; i < cases.size(); i++) {
            var sample = cases.get(i);
            var output = "window" + i;
            graph.addNode(NodeProto.newBuilder().setOpType(sample.kind()).addInput("size").addOutput(output)
                    .addAttribute(integer("periodic", sample.periodic() ? 1 : 0))
                    .addAttribute(integer("output_datatype", sample.type().number)));
            graph.addOutput(port(output, sample.type(), "N" + i));
        }
        var model = importGraph("windows", graph);
        for (var provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider));
                 var session = Execution.on(runtime).load(model).polymorphic().compileInference()) {
                for (int size : new int[]{0, 1, 6}) {
                    var actual = session.run(List.of(HostValue.ints(Shape.scalar(), size)));
                    for (int i = 0; i < cases.size(); i++) {
                        var sample = cases.get(i);
                        var window = actual.get(i);
                        assertEquals(Shape.of(size), window.descriptor().shape(), provider);
                        assertEquals(sample.type().type, window.descriptor().dataType(), provider);
                        var values = lanes(window);
                        var location = provider + " " + sample.kind() + " " + sample.type() + " " + size;
                        if (size == 1) {
                            double expected = sample.type().type.isIntegral() ? 0 : !sample.periodic() ? Double.NaN
                                    : sample.kind().equals("HammingWindow") ? 2 * (25.0 / 46) - 1 : 0;
                            assertEquals(expected, values[0], sample.tolerance(), location);
                        } else if (size == 6) {
                            assertArrayEquals(sample.reference(), values, sample.tolerance(), location);
                            // The schema expansion computes the cosine series in float32 even for wider outputs.
                            // Integer Blackman is a known discontinuity: its expanded peak rounds below one.
                            if (sample.type().type.isFloating())
                                assertArrayEquals(sample.expansion(size), values, Math.max(3e-7, sample.tolerance()), location);
                        }
                    }
                }
            }
        }
    }

    @Test void literalAndDescriptorWindowSizesNeedNoValueDependentSpecialization() throws Exception {
        var graph = GraphProto.newBuilder().setName("descriptor_window")
                .addInput(port("input", OnnxTensor.FLOAT32, "N"))
                .addInitializer(TensorProto.newBuilder().setName("zero").setDataType(OnnxTensor.INT64.number).addInt64Data(0))
                .addInitializer(TensorProto.newBuilder().setName("four").setDataType(OnnxTensor.INT32.number).addInt32Data(4))
                .addNode(NodeProto.newBuilder().setOpType("Shape").addInput("input").addOutput("shape"))
                .addNode(NodeProto.newBuilder().setOpType("Gather").addInput("shape").addInput("zero").addOutput("size"))
                .addNode(NodeProto.newBuilder().setOpType("HannWindow").addInput("size").addOutput("symbolic"))
                .addNode(NodeProto.newBuilder().setOpType("BlackmanWindow").addInput("four").addOutput("fixed"))
                .addOutput(port("symbolic", OnnxTensor.FLOAT32, "N"))
                .addOutput(port("fixed", OnnxTensor.FLOAT32, 4));
        var model = importGraph("descriptor_window", graph);
        assertTrue(GraphSpecializer.shapeValueInputs(model.program().inference().graph()).isEmpty());
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"));
             var session = Execution.on(runtime).load(model).polymorphic().compileInference()) {
            var actual = session.run(List.of(HostValue.floats(Shape.of(4), 7, 11, 13, 17)));
            assertArrayEquals(new float[]{0, .5f, 1, .5f}, actual.getFirst().toFloatArray(), 1e-7f);
            assertArrayEquals(new float[]{0, .34f, 1, .34f}, actual.getLast().toFloatArray(), 1e-7f);
        }
    }

    @Test void nativeMelMatricesKeepQuantizedEdgesAndRuntimeShapesAcrossFormats() throws Exception {
        var count = Tensor.input(DataType.INT64, Shape.scalar());
        var dft = Tensor.input(DataType.INT64, Shape.scalar());
        var rate = Tensor.input(DataType.INT64, Shape.scalar());
        var lower = Tensor.input(DataType.FLOAT32, Shape.scalar());
        var upper = Tensor.input(DataType.FLOAT32, Shape.scalar());
        var inputs = List.of(count, dft, rate, lower, upper);
        var mel = Signal.melWeightMatrix(count, dft, rate, lower, upper, DataType.FLOAT64);
        var unsigned = Signal.melWeightMatrix(count, dft, rate, lower, upper, EncodedDataType.UINT64);
        var schema = new StateSchema(List.of());
        var captured = StateCapture.capture(CaptureRequest.forward(List.of(mel, unsigned)).withInputs(inputs), schema, Map.of(), Map.of());
        var nativePath = directory.resolve("mel.synmodel");
        var program = new ModelProgram(captured, Optional.empty(), Map.of())
                .withPortNames(List.of("count", "dft", "rate", "low", "high"), List.of("mel", "unsigned"));
        Artifacts.save(nativePath, new ModelArtifact(program, StateSnapshot.of(schema, Map.of())));
        var stored = Artifacts.loadCurrent(nativePath);
        var interchange = directory.resolve("mel-expanded.onnx");
        Onnx.write(interchange, stored);

        var source = GraphProto.newBuilder().setName("mel").addInput(port("count", OnnxTensor.INT64))
                .addInput(port("dft", OnnxTensor.INT64)).addInput(port("rate", OnnxTensor.INT64))
                .addInput(port("low", OnnxTensor.FLOAT32)).addInput(port("high", OnnxTensor.FLOAT32))
                .addNode(NodeProto.newBuilder().setOpType("MelWeightMatrix").addInput("count").addInput("dft")
                        .addInput("rate").addInput("low").addInput("high").addOutput("mel")
                        .addAttribute(integer("output_datatype", OnnxTensor.FLOAT64.number)))
                .addNode(NodeProto.newBuilder().setOpType("MelWeightMatrix").addInput("count").addInput("dft")
                        .addInput("rate").addInput("low").addInput("high").addOutput("unsigned")
                        .addAttribute(integer("output_datatype", OnnxTensor.UINT64.number)))
                .addOutput(port("mel", OnnxTensor.FLOAT64, "D", "M"))
                .addOutput(port("unsigned", OnnxTensor.UINT64, "D", "M"));
        var models = List.of(importGraph("mel", source), stored, Onnx.read(interchange));
        var examples = List.of(
                // The pinned backend fixture includes both left and right edges equal to their center.
                new MelCase(16, 0, 4096, 0, 0, 0, 1, 1, 2, 3, 4, 5, 6),
                // The FP32 input dtype rounds the first edge just below bin 2, even though the
                // ideal real-valued first edge equals 2. Odd DFT lengths still have floor(N/2)+1 rows.
                new MelCase(63, 256, 4096, 1, 4, 8, 14, 21),
                new MelCase(0, 0, 0, 0, 0));
        for (var provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
                for (var model : models) {
                    try (var session = Execution.on(runtime).load(model).polymorphic().compileInference()) {
                        for (var example : examples) {
                            var actual = session.run(example.inputs());
                            var weights = example.weights();
                            assertEquals(example.shape(), actual.getFirst().descriptor().shape(), provider);
                            assertArrayEquals(weights, actual.getFirst().toDoubleArray(), 1e-14, provider);
                            assertEquals(example.shape(), actual.getLast().descriptor().shape(), provider);
                            assertEquals(EncodedDataType.UINT64, actual.getLast().descriptor().encodedDataType().orElseThrow(), provider);
                            assertArrayEquals(Arrays.stream(weights).mapToLong(value -> (long) value).toArray(),
                                    actual.getLast().toLongArray(), provider);
                        }
                    }
                }
            }
        }
        OnnxConformance.checkNativeExport(interchange, "native-mel-generator");
    }

    private ModelArtifact importGraph(String name, GraphProto.Builder graph) throws Exception {
        var path = directory.resolve(name + ".onnx");
        var model = ModelProto.newBuilder().setIrVersion(9).setGraph(graph)
                .addOpsetImport(OperatorSetIdProto.newBuilder().setVersion(17));
        Files.write(path, model.build().toByteArray());
        return Onnx.read(path);
    }

    private static AttributeProto.Builder integer(String name, long value) {
        return AttributeProto.newBuilder().setName(name).setType(AttributeProto.AttributeType.INT).setI(value);
    }

    private static ValueInfoProto.Builder port(String name, OnnxTensor type, Object... dimensions) {
        var value = ValueInfoProto.newBuilder().setName(name);
        var shape = value.getTypeBuilder().getTensorTypeBuilder().setElemType(type.number).getShapeBuilder();
        for (var dimension : dimensions) {
            var axis = shape.addDimBuilder();
            if (dimension instanceof String symbol) axis.setDimParam(symbol);
            else axis.setDimValue(((Number) dimension).longValue());
        }
        return value;
    }

    private static double[] lanes(HostValue value) {
        if (value.descriptor().dataType() == DataType.FLOAT64) return value.toDoubleArray();
        var lanes = new double[Math.toIntExact(value.descriptor().shape().elementCount())];
        var bytes = value.data();
        for (int i = 0; i < lanes.length; i++) {
            lanes[i] = switch (value.descriptor().dataType()) {
                case FLOAT32 -> bytes.getAtIndex(ValueLayout.JAVA_FLOAT_UNALIGNED, i);
                case FLOAT16 -> Float16Bits.toFloat(bytes.getAtIndex(ValueLayout.JAVA_SHORT_UNALIGNED, i));
                case BFLOAT16 -> BFloat16Bits.toFloat(bytes.getAtIndex(ValueLayout.JAVA_SHORT_UNALIGNED, i));
                case INT32 -> bytes.getAtIndex(ValueLayout.JAVA_INT_UNALIGNED, i);
                case INT64 -> bytes.getAtIndex(ValueLayout.JAVA_LONG_UNALIGNED, i);
                default -> throw new AssertionError(value.descriptor());
            };
        }
        return lanes;
    }

    private record WindowCase(String kind, boolean periodic, OnnxTensor type, double... reference) {
        double tolerance() {
            return switch (type) {
                case FLOAT64 -> 1e-12;
                case FLOAT32 -> 2e-7;
                case FLOAT16 -> 1.5e-3;
                case BFLOAT16 -> 7e-3;
                default -> 0;
            };
        }

        double[] expansion(int size) {
            var result = new double[size];
            float increment = (float) (2 * Math.PI) / (periodic ? size : size - 1);
            for (int i = 0; i < size; i++) {
                float angle = i * increment;
                float cosine = (float) Math.cos(angle);
                result[i] = switch (kind) {
                    case "BlackmanWindow" -> .42f - .5f * cosine + .08f * (float) Math.cos(2 * angle);
                    case "HammingWindow" -> (float) (25.0 / 46) - (float) (1 - 25.0 / 46) * cosine;
                    default -> .5f - .5f * cosine;
                };
            }
            return result;
        }
    }

    private record MelCase(int dft, float low, float high, int... edges) {
        List<HostValue> inputs() {
            return List.of(HostValue.longs(Shape.scalar(), edges.length - 2), HostValue.longs(Shape.scalar(), dft),
                    HostValue.longs(Shape.scalar(), 8192), HostValue.floats(Shape.scalar(), low), HostValue.floats(Shape.scalar(), high));
        }

        Shape shape() { return Shape.of(dft / 2 + 1, edges.length - 2); }

        double[] weights() {
            int pairs = edges.length - 2;
            int rows = dft / 2 + 1;
            var weights = new double[rows * pairs];
            for (int i = 0; i < pairs; i++) {
                int left = edges[i], center = edges[i + 1], right = edges[i + 2];
                for (int row = left; row < center; row++) weights[row * pairs + i] = (double) (row - left) / (center - left);
                weights[center * pairs + i] = 1;
                for (int row = center + 1; row < right; row++) weights[row * pairs + i] = (double) (right - row) / (right - center);
            }
            return weights;
        }
    }
}
