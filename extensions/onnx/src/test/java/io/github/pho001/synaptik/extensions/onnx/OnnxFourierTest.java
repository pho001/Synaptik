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
import io.github.pho001.synaptik.signal.Fourier;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.autograd.Autograd;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Shape;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.List;
import java.util.Map;
import java.util.Optional;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

class OnnxFourierTest {
    @TempDir Path directory;

    @Test void legacyDefaultAxisHandlesSymbolicLengthsAndRadixTwoPaddingOrCropping() throws Exception {
        var input = port("x", OnnxTensor.FLOAT32, 2, -1, 3, 1);
        input.getTypeBuilder().getTensorTypeBuilder().getShapeBuilder().getDimBuilder(1).setDimParam("source");
        var graph = GraphProto.newBuilder().setName("legacy_fourier").addInput(input)
                .addInitializer(integer("length", 8))
                .addNode(dft("resized", false, false, "x", "length"))
                .addNode(dft("unchanged", false, false, "x"))
                .addOutput(port("resized", OnnxTensor.FLOAT32, 2, 8, 3, 2))
                .addOutput(port("unchanged", OnnxTensor.FLOAT32, 2, -1, 3, 2));
        var models = roundTrip(graph, 17);
        for (var model : models)
            assertTrue(GraphSpecializer.shapeValueInputs(model.program().inference().graph()).isEmpty());
        var shortInput = sample(2, 3, 3, 1);
        var longInput = sample(2, 9, 3, 1);
        check(models, List.of(
                new Sample(List.of(shortInput), List.of(reference(shortInput, 1, 8, false, false), reference(shortInput, 1, 3, false, false))),
                new Sample(List.of(longInput), List.of(reference(longInput, 1, 8, false, false), reference(longInput, 1, 9, false, false)))));
    }

    @Test void runtimeAxisAndInt32LengthSpecializeAcrossMixedSymbolicAxesAndPacking() throws Exception {
        var input = port("x", OnnxTensor.FLOAT32, -1, 3, -1, -1);
        var dims = input.getTypeBuilder().getTensorTypeBuilder().getShapeBuilder();
        dims.getDimBuilder(0).setDimParam("outer");
        dims.getDimBuilder(2).setDimParam("inner");
        dims.getDimBuilder(3).setDimParam("components");
        var graph = GraphProto.newBuilder().setName("runtime_fourier").addInput(input)
                .addInput(port("length", OnnxTensor.INT32)).addInput(port("axis", OnnxTensor.INT64))
                .addNode(dft("explicit", true, false, "x", "length", "axis"))
                .addNode(dft("implicit", true, false, "x", "", "axis"))
                .addOutput(port("explicit", OnnxTensor.FLOAT32, -1, -1, -1, 2))
                .addOutput(port("implicit", OnnxTensor.FLOAT32, -1, -1, -1, 2));
        var ramp = new float[2 * 3 * 4 * 2];
        for (int i = 0; i < ramp.length; i++) ramp[i] = i * 1000f;
        var first = HostValue.floats(Shape.of(2, 3, 4, 2), ramp);
        var second = sample(3, 3, 2, 1);
        check(roundTrip(graph, 20), List.of(
                new Sample(List.of(first, HostValue.ints(Shape.scalar(), 5), HostValue.longs(Shape.scalar(), -2)),
                        List.of(reference(first, 2, 5, true, false), reference(first, 2, 4, true, false))),
                new Sample(List.of(second, HostValue.ints(Shape.scalar(), 2), HostValue.longs(Shape.scalar(), 0)),
                        List.of(reference(second, 0, 2, true, false), reference(second, 0, 3, true, false)))));
    }

    @Test void oneSidedOddAndEvenTransformsHonorPaddingAndSelfConjugateBins() throws Exception {
        var graph = GraphProto.newBuilder().setName("real_fourier")
                .addInput(port("complex", OnnxTensor.FLOAT32, 1, 3, 2))
                .addInput(port("real", OnnxTensor.FLOAT32, 1, 7, 1))
                .addInitializer(integer("odd", 7)).addInitializer(integer("even", 8))
                .addNode(dft("default", true, true, "complex"))
                .addNode(dft("padded_odd", true, true, "complex", "odd"))
                .addNode(dft("padded_even", true, true, "complex", "even"))
                .addNode(dft("spectrum", false, true, "real"))
                .addNode(dft("restored", true, true, "spectrum", "odd"))
                .addOutput(port("default", OnnxTensor.FLOAT32, 1, 4, 1))
                .addOutput(port("padded_odd", OnnxTensor.FLOAT32, 1, 7, 1))
                .addOutput(port("padded_even", OnnxTensor.FLOAT32, 1, 8, 1))
                .addOutput(port("spectrum", OnnxTensor.FLOAT32, 1, 4, 2))
                .addOutput(port("restored", OnnxTensor.FLOAT32, 1, 7, 1));
        var complex = HostValue.floats(Shape.of(1, 3, 2), 2, Float.NaN, 3, -4, -1, 7);
        var real = sample(1, 7, 1);
        check(roundTrip(graph, 20), List.of(new Sample(List.of(complex, real), List.of(
                reference(complex, 1, 4, true, true), reference(complex, 1, 7, true, true),
                reference(complex, 1, 8, true, true), reference(real, 1, 7, false, true), real))));
    }

    @Test void longPrimeLengthUsesChirpConvolutionAndTheRadixTwoPathHasAnAdjoint() throws Exception {
        var graph = GraphProto.newBuilder().setName("prime_fourier")
                .addInput(port("x", OnnxTensor.FLOAT32, 1, 37, 2))
                .addNode(dft("y", false, false, "x")).addOutput(port("y", OnnxTensor.FLOAT32, 1, 37, 2));
        var prime = sample(1, 37, 2);
        check(roundTrip(graph, 20), List.of(new Sample(List.of(prime), List.of(reference(prime, 1, 37, false, false)))));

        var input = Tensor.input(DataType.FLOAT32, Shape.of(2, 8, 1));
        var spectrum = Fourier.transform(input, 1, Fourier.Mode.FORWARD);
        var loss = spectrum.select(-1, 0).sum().add(spectrum.select(-1, 1).select(1, 1).sum());
        var gradient = Autograd.grad(loss, input);
        var schema = new StateSchema(List.of());
        var captured = StateCapture.capture(CaptureRequest.forward(List.of(gradient)).withInputs(List.of(input)),
                schema, Map.of(), Map.of());
        var artifact = new ModelArtifact(new ModelProgram(captured, Optional.empty(), Map.of()), StateSnapshot.of(schema, Map.of()));
        var forward = StateCapture.capture(CaptureRequest.forward(List.of(spectrum)).withInputs(List.of(input)),
                schema, Map.of(), Map.of());
        var nativeModel = new ModelArtifact(new ModelProgram(forward, Optional.empty(), Map.of()),
                StateSnapshot.of(schema, Map.of()));
        var exported = directory.resolve("native-fourier.onnx");
        Onnx.write(exported, nativeModel);
        var exportedGraph = ModelProto.parseFrom(Files.readAllBytes(exported)).getGraph();
        assertTrue(exportedGraph.getNodeList().stream().allMatch(node -> node.getDomain().isEmpty()));
        var real = sample(2, 8, 1);
        check(List.of(nativeModel, Onnx.read(exported)),
                List.of(new Sample(List.of(real), List.of(reference(real, 1, 8, false, false)))));
        var path = directory.resolve("adjoint.synmodel");
        Artifacts.save(path, artifact);
        float[] expected = {8, -(float) Math.sqrt(0.5), -1, -(float) Math.sqrt(0.5), 0,
                (float) Math.sqrt(0.5), 1, (float) Math.sqrt(0.5)};
        float[] batched = Arrays.copyOf(expected, 16);
        System.arraycopy(expected, 0, batched, 8, expected.length);
        check(List.of(Artifacts.loadCurrent(path)), List.of(new Sample(List.of(sample(2, 8, 1)),
                List.of(HostValue.floats(Shape.of(2, 8, 1), batched)))));
    }

    private record Sample(List<HostValue> inputs, List<HostValue> outputs) {}

    private static void check(List<ModelArtifact> models, List<Sample> samples) {
        for (String provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
                for (var model : models) {
                    try (var session = Execution.on(runtime).load(model).polymorphic().compileInference()) {
                        for (var sample : samples) {
                            var actual = session.run(sample.inputs());
                            assertEquals(sample.outputs().size(), actual.size(), provider);
                            for (int i = 0; i < actual.size(); i++) {
                                var expected = sample.outputs().get(i);
                                var context = provider + " output " + i;
                                assertEquals(expected.descriptor(), actual.get(i).descriptor(), context);
                                var wanted = expected.toFloatArray();
                                var observed = actual.get(i).toFloatArray();
                                for (int j = 0; j < wanted.length; j++)
                                    assertEquals(wanted[j], observed[j], 1e-7f + 1e-6f * Math.abs(wanted[j]), context + " element " + j);
                            }
                        }
                    }
                }
            }
        }
    }

    private List<ModelArtifact> roundTrip(GraphProto.Builder graph, int opset) throws Exception {
        var onnx = directory.resolve("source.onnx");
        Files.write(onnx, ModelProto.newBuilder().setIrVersion(8).setGraph(graph)
                .addOpsetImport(OperatorSetIdProto.newBuilder().setVersion(opset)).build().toByteArray());
        var path = directory.resolve("fourier.synmodel");
        Artifacts.save(path, Onnx.read(onnx));
        var saved = Artifacts.loadCurrent(path);
        var exported = directory.resolve("export.onnx");
        Onnx.write(exported, saved);
        return List.of(saved, Onnx.read(exported));
    }

    private static NodeProto.Builder dft(String result, boolean inverse, boolean onesided, String... inputs) {
        var node = NodeProto.newBuilder().setOpType("DFT").addAllInput(List.of(inputs)).addOutput(result);
        if (inverse) node.addAttribute(flag("inverse"));
        if (onesided) node.addAttribute(flag("onesided"));
        return node;
    }

    private static AttributeProto.Builder flag(String name) {
        return AttributeProto.newBuilder().setName(name).setType(AttributeProto.AttributeType.INT).setI(1);
    }

    private static ValueInfoProto.Builder port(String name, OnnxTensor type, long... dimensions) {
        var info = ValueInfoProto.newBuilder().setName(name);
        var shape = info.getTypeBuilder().getTensorTypeBuilder().setElemType(type.number).getShapeBuilder();
        for (long dimension : dimensions) {
            var dim = shape.addDimBuilder();
            if (dimension >= 0) dim.setDimValue(dimension);
        }
        return info;
    }

    private static TensorProto.Builder integer(String name, long value) {
        return TensorProto.newBuilder().setName(name).setDataType(OnnxTensor.INT64.number).addInt64Data(value);
    }

    private static HostValue sample(long... sizes) {
        var shape = Shape.of(sizes);
        var data = new float[Math.toIntExact(shape.elementCount())];
        for (int i = 0; i < data.length; i++) data[i] = (i * 7 % 19 - 8) * 0.125f;
        return HostValue.floats(shape, data);
    }

    private static HostValue reference(HostValue input, int axis, int n, boolean inverse, boolean onesided) {
        var shape = input.descriptor().shape();
        var dims = shape.dimensions().stream().mapToLong(dim -> dim.staticSize().orElseThrow()).toArray();
        boolean irfft = inverse && onesided;
        int frequencies = !inverse && onesided ? n / 2 + 1 : n;
        int source = Math.toIntExact(dims[axis]);
        int width = Math.toIntExact(dims[dims.length - 1]);
        int outputWidth = irfft ? 1 : 2;
        int outer = 1, inner = 1;
        for (int i = 0; i < axis; i++) outer *= Math.toIntExact(dims[i]);
        for (int i = axis + 1; i < dims.length - 1; i++) inner *= Math.toIntExact(dims[i]);
        var signal = input.toFloatArray();
        var result = new float[outer * frequencies * inner * outputWidth];
        for (int before = 0; before < outer; before++) {
            for (int after = 0; after < inner; after++) {
                for (int k = 0; k < frequencies; k++) {
                    double real = 0, imaginary = 0;
                    for (int j = 0; j < n; j++) {
                        int bin = irfft ? Math.min(j, n - j) : j;
                        if (bin >= source) continue;
                        int offset = ((before * source + bin) * inner + after) * width;
                        double r = signal[offset];
                        double im = width == 1 || irfft && (j == 0 || 2 * j == n) ? 0 : signal[offset + 1];
                        if (irfft && j > n - j) im = -im;
                        double phase = (inverse ? Math.TAU : -Math.TAU) * j * k / n;
                        real += r * Math.cos(phase) - im * Math.sin(phase);
                        imaginary += r * Math.sin(phase) + im * Math.cos(phase);
                    }
                    int offset = ((before * frequencies + k) * inner + after) * outputWidth;
                    result[offset] = (float) (inverse ? real / n : real);
                    if (!irfft) result[offset + 1] = (float) (inverse ? imaginary / n : imaginary);
                }
            }
        }
        dims[axis] = frequencies;
        dims[dims.length - 1] = outputWidth;
        return HostValue.floats(Shape.of(dims), result);
    }
}
