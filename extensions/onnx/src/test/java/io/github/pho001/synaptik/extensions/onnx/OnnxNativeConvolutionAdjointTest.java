package io.github.pho001.synaptik.extensions.onnx;

import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelProgram;
import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.ModelProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.NodeProto;
import io.github.pho001.synaptik.graph.capture.CaptureRequest;
import io.github.pho001.synaptik.graph.capture.StateCapture;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.autograd.Autograd;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.Conv2dAttrs;
import io.github.pho001.synaptik.tensor.operation.Conv3dAttrs;
import io.github.pho001.synaptik.tensor.ops.ConvolutionOps;
import io.github.pho001.synaptik.tensor.ops.RuntimeShapeOps;
import io.github.pho001.synaptik.tensor.shape.Dimension;
import io.github.pho001.synaptik.tensor.shape.DynamicDimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;
import java.util.Optional;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class OnnxNativeConvolutionAdjointTest {
    private static final Conv2dAttrs IMAGE = new Conv2dAttrs(2, 3, 1, 0, 2, 1, 2);
    private static final Conv3dAttrs VOLUME = new Conv3dAttrs(2, 1, 3, 1, 0, 2, 1, 2, 2, 2);
    private static final Geometry IMAGE_LATTICE = new Geometry(new int[]{2, 3}, new int[]{1, 0}, new int[]{2, 1});
    private static final Geometry VOLUME_LATTICE = new Geometry(new int[]{2, 1, 3}, new int[]{1, 0, 2}, new int[]{1, 2, 2});

    @TempDir Path directory;

    @Test void groupedAdjointsKeepTheSavedSpatialShapeAndGroupLayout() throws Exception {
        var batch = new DynamicDimension("n");
        var image = Tensor.input(DataType.FLOAT32, dynamicShape(batch, 4, "h2", "w2"));
        var imageWeight = Tensor.input(DataType.FLOAT32, Shape.of(6, 2, 2, 2));
        var imageSeed = Tensor.input(DataType.FLOAT32, dynamicShape(batch, 6, "p2", "q2"));
        var volume = Tensor.input(DataType.FLOAT16, dynamicShape(batch, 4, "d3", "h3", "w3"));
        var volumeWeight = Tensor.input(DataType.FLOAT16, Shape.of(6, 2, 2, 2, 2));
        var volumeSeed = Tensor.input(DataType.FLOAT16, dynamicShape(batch, 6, "p3", "q3", "r3"));
        var y2 = ConvolutionOps.conv2d(image, imageWeight, IMAGE);
        var y3 = ConvolutionOps.conv3d(volume, volumeWeight, VOLUME);
        var imageVjp = Autograd.vjp(y2, spatialSeed(imageSeed, y2));
        var volumeVjp = Autograd.vjp(y3, spatialSeed(volumeSeed, y3));
        var inputs = List.of(image, imageWeight, imageSeed, volume, volumeWeight, volumeSeed);
        var outputs = List.of(imageVjp.get(image), imageVjp.get(imageWeight), volumeVjp.get(volume), volumeVjp.get(volumeWeight));
        var schema = new StateSchema(List.of());
        var capture = StateCapture.capture(CaptureRequest.forward(outputs).withInputs(inputs), schema, Map.of(), Map.of());
        var program = new ModelProgram(capture, Optional.empty(), Map.of()).withPortNames(
                List.of("image", "image_weight", "image_dy", "volume", "volume_weight", "volume_dy"),
                List.of("image_dx", "image_dw", "volume_dx", "volume_dw"));
        var file = directory.resolve("adjoints.synmodel");
        Artifacts.save(file, new ModelArtifact(program, StateSnapshot.of(schema, Map.of())));
        var nativeModel = Artifacts.loadCurrent(file);
        var wire = directory.resolve("adjoints.onnx");
        Onnx.write(wire, nativeModel);
        var nodes = ModelProto.parseFrom(Files.readAllBytes(wire)).getGraph().getNodeList();
        assertTrue(nodes.stream().allMatch(node -> node.getDomain().isEmpty()));
        assertEquals(4, nodes.stream().map(NodeProto::getOpType).filter("MatMul"::equals).count());
        assertTrue(nodes.stream().noneMatch(node -> node.getOpType().equals("Conv")));

        var samples = List.of(
                sample(1, new int[]{4, 5}, new int[]{3, 4, 5}),
                sample(2, new int[]{5, 7}, new int[]{4, 5, 7}),
                sample(0, new int[]{6, 4}, new int[]{5, 4, 6}));
        var empty = samples.getLast();
        var invalid = List.of(empty.image().input(), empty.image().weight(), HostValue.floats(Shape.of(0, 6, 3, 2)),
                empty.volume().input(), empty.volume().weight(), empty.volume().seed());
        var roundTrip = Onnx.read(wire);
        for (var provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
                for (var model : List.of(nativeModel, roundTrip)) {
                    try (var session = Execution.on(runtime).load(model).polymorphic().compileInference()) {
                        for (var sample : samples) {
                            var actual = session.run(sample.inputs());
                            var expected = sample.outputs();
                            assertEquals(expected.size(), actual.size());
                            for (int i = 0; i < expected.size(); i++) {
                                var detail = provider + (model == nativeModel ? " native" : " ONNX") + " output " + i;
                                assertEquals(expected.get(i).descriptor(), actual.get(i).descriptor(), detail);
                                assertArrayEquals(expected.get(i).data().toArray(ValueLayout.JAVA_BYTE),
                                        actual.get(i).data().toArray(ValueLayout.JAVA_BYTE), detail);
                            }
                        }
                        assertThrows(IllegalArgumentException.class, () -> session.run(invalid), provider);
                    }
                }
            }
        }
        OnnxConformance.checkNativeExport(wire, "native-convolution-adjoints");
    }

    private static Tensor spatialSeed(Tensor seed, Tensor forward) {
        // Only the forward descriptor is needed; do not evaluate a primal convolution to check the seed shape.
        var shape = forward.descriptor().shape();
        var witness = Tensor.full(shape, ScalarValue.float32(0));
        var sizes = RuntimeShapeOps.requireMatchingExtents(RuntimeShapeOps.shape(seed), RuntimeShapeOps.shape(witness));
        return RuntimeShapeOps.reshape(seed, sizes, true, shape);
    }

    private static Shape dynamicShape(Dimension batch, int channels, String... spatial) {
        var dimensions = new Dimension[spatial.length + 2];
        dimensions[0] = batch;
        dimensions[1] = new StaticDimension(channels);
        for (int i = 0; i < spatial.length; i++) dimensions[i + 2] = new DynamicDimension(spatial[i]);
        return Shape.ofDimensions(dimensions);
    }

    private static Sample sample(int batch, int[] image, int[] volume) {
        return new Sample(reference(DataType.FLOAT32, batch, image, IMAGE_LATTICE),
                reference(DataType.FLOAT16, batch, volume, VOLUME_LATTICE));
    }

    private static Gradient reference(DataType type, int batch, int[] spatial, Geometry geometry) {
        int rank = spatial.length;
        var positions = new int[rank];
        var filter = new int[rank];
        int pixels = 1, windows = 1;
        for (int axis = 0; axis < rank; axis++) {
            filter[axis] = 2;
            positions[axis] = (spatial[axis] + 2 * geometry.padding()[axis] - geometry.dilation()[axis] - 1)
                    / geometry.strides()[axis] + 1;
            pixels *= spatial[axis];
            windows *= positions[axis];
        }
        int taps = 1 << rank;
        var x = new float[batch * 4 * pixels];
        var w = new float[6 * 2 * taps];
        var dy = new float[batch * 6 * windows];
        for (int i = 0; i < x.length; i++) x[i] = ((3 * i + 1) % 17 - 8) / 8f;
        for (int i = 0; i < w.length; i++) w[i] = ((5 * i + 2) % 13 - 6) / 4f;
        for (int i = 0; i < dy.length; i++) dy[i] = ((7 * i + 3) % 11 - 5) / 8f;
        var dx = new float[x.length];
        var dw = new float[w.length];
        for (int n = 0; n < batch; n++) for (int oc = 0; oc < 6; oc++) for (int ci = 0; ci < 2; ci++) {
            int channel = oc / 3 * 2 + ci;
            for (int pos = 0; pos < windows; pos++) for (int tap = 0; tap < taps; tap++) {
                int pixel = source(pos, tap, spatial, positions, geometry);
                if (pixel < 0) continue;
                int xi = (n * 4 + channel) * pixels + pixel;
                int wi = (oc * 2 + ci) * taps + tap;
                var seed = dy[(n * 6 + oc) * windows + pos];
                dx[xi] += seed * w[wi];
                dw[wi] += seed * x[xi];
            }
        }
        var imageShape = shape(batch, 4, spatial);
        var weightShape = shape(6, 2, filter);
        var seedShape = shape(batch, 6, positions);
        return new Gradient(host(type, imageShape, x), host(type, weightShape, w), host(type, seedShape, dy),
                host(type, imageShape, dx), host(type, weightShape, dw));
    }

    private static int source(int pos, int tap, int[] spatial, int[] positions, Geometry geometry) {
        int result = 0, pitch = 1;
        for (int axis = spatial.length - 1; axis >= 0; axis--) {
            int x = (pos % positions[axis]) * geometry.strides()[axis] - geometry.padding()[axis]
                    + (tap & 1) * geometry.dilation()[axis];
            if (x < 0 || x >= spatial[axis]) return -1;
            result += x * pitch;
            pitch *= spatial[axis];
            pos /= positions[axis];
            tap >>= 1;
        }
        return result;
    }

    private static Shape shape(int batch, int channels, int[] spatial) {
        var sizes = new long[spatial.length + 2];
        sizes[0] = batch;
        sizes[1] = channels;
        for (int axis = 0; axis < spatial.length; axis++) sizes[axis + 2] = spatial[axis];
        return Shape.of(sizes);
    }

    private static HostValue host(DataType type, Shape shape, float[] values) {
        if (type == DataType.FLOAT32) return HostValue.floats(shape, values);
        var half = new short[values.length];
        for (int i = 0; i < values.length; i++) half[i] = Float.floatToFloat16(values[i]);
        return HostValue.copyOf(new TensorDescriptor(type, shape), MemorySegment.ofArray(half));
    }

    private record Geometry(int[] strides, int[] padding, int[] dilation) {}
    private record Gradient(HostValue input, HostValue weight, HostValue seed, HostValue dx, HostValue dw) {}
    private record Sample(Gradient image, Gradient volume) {
        List<HostValue> inputs() { return List.of(image.input(), image.weight(), image.seed(), volume.input(), volume.weight(), volume.seed()); }
        List<HostValue> outputs() { return List.of(image.dx(), image.dw(), volume.dx(), volume.dw()); }
    }
}
