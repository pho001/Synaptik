package io.github.pho001.synaptik.image;

import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelProgram;
import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.graph.capture.CaptureRequest;
import io.github.pho001.synaptik.graph.capture.StateCapture;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.ops.ResizeOps.Nearest;
import io.github.pho001.synaptik.tensor.shape.DimensionExpressions;
import io.github.pho001.synaptik.tensor.shape.Shape;

import java.io.IOException;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;
import java.util.Optional;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import static io.github.pho001.synaptik.image.ResizeOptions.Aspect;
import static io.github.pho001.synaptik.image.ResizeOptions.Coordinates;
import static io.github.pho001.synaptik.image.ResizeOptions.Interpolation;
import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertThrows;

class ResizeTest {
    @TempDir Path directory;

    @Test void nearestPreservesLongBitsAtExactTiesAndUsesTheNominalScale() throws IOException {
        var inputShape = Shape.of(3);
        var image = Tensor.input(DataType.INT64, inputShape);
        var lo = Resize.resize(image, Resize.sizes(6), options(Interpolation.NEAREST, Coordinates.ASYMMETRIC,
                Nearest.ROUND_PREFER_FLOOR, Aspect.STRETCH, false, false));
        var hi = Resize.resize(image, Resize.sizes(6), options(Interpolation.NEAREST, Coordinates.ASYMMETRIC,
                Nearest.ROUND_PREFER_CEIL, Aspect.STRETCH, false, false));
        var nominal = Resize.resize(image, Resize.scales(0.6f), ResizeOptions.defaults());
        var centered = Resize.resize(image, Resize.scales(0.6f), options(Interpolation.NEAREST, Coordinates.HALF_PIXEL_SYMMETRIC,
                Nearest.ROUND_PREFER_FLOOR, Aspect.STRETCH, false, false));
        var model = save(List.of(image), List.of(lo, hi, nominal, centered));
        long a = (1L << 56) + 1, b = Long.MIN_VALUE + 1, c = Long.MAX_VALUE;
        for (var provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider));
                 var session = Execution.on(runtime).load(model).compileInference()) {
                var samples = session.run(List.of(HostValue.longs(inputShape, a, b, c)));
                assertArrayEquals(new long[]{a, a, b, b, c, c}, samples.get(0).toLongArray(), provider);
                assertArrayEquals(new long[]{a, b, b, c, c, c}, samples.get(1).toLongArray(), provider);
                assertArrayEquals(new long[]{a}, samples.get(2).toLongArray(), provider);
                assertArrayEquals(new long[]{b}, samples.get(3).toLongArray(), provider);
            }
        }
    }

    @Test void linearAndCubicAntialiasUseTwoRuntimeSizesInOneSession() throws IOException {
        var image = Tensor.input(DataType.FLOAT64, Shape.of(4));
        var sizes = Tensor.input(DataType.INT64, Shape.ofDimensions(DimensionExpressions.unknown(1, Optional.empty())));
        var target = Resize.sizes(sizes);
        var linear = Resize.resize(image, target, options(Interpolation.LINEAR, Coordinates.HALF_PIXEL,
                Nearest.ROUND_PREFER_FLOOR, Aspect.STRETCH, true, true));
        var cubic = Resize.resize(image, target, options(Interpolation.CUBIC, Coordinates.HALF_PIXEL,
                Nearest.ROUND_PREFER_FLOOR, Aspect.STRETCH, true, true));
        var model = save(List.of(image, sizes), List.of(linear, cubic));
        var signal = HostValue.doubles(Shape.of(4), 0, 4, 0, 4);
        for (var provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider));
                 var session = Execution.on(runtime).load(model).polymorphic().compileInference()) {
                assertThrows(IllegalArgumentException.class, () -> session.run(List.of(signal, size(-1))));
                assertThrows(IllegalArgumentException.class, () -> session.run(List.of(signal, HostValue.longs(Shape.of(2), 2, 4))));
                var half = session.run(List.of(signal, size(2)));
                assertEquals(Shape.of(2), half.get(0).descriptor().shape());
                assertEquals(Shape.of(2), half.get(1).descriptor().shape());
                // Linear in-bounds weights are [3/4, 3/4, 1/4]. Cubic adds the negative lobe at 5/4.
                assertArrayEquals(new double[]{12.0 / 7, 16.0 / 7}, half.get(0).toDoubleArray(), 1e-12, provider);
                assertArrayEquals(new double[]{396.0 / 245, 584.0 / 245}, half.get(1).toDoubleArray(), 1e-12, provider);
                var same = session.run(List.of(signal, size(4)));
                assertEquals(Shape.of(4), same.get(0).descriptor().shape());
                assertEquals(Shape.of(4), same.get(1).descriptor().shape());
                assertArrayEquals(signal.toDoubleArray(), same.get(0).toDoubleArray(), 1e-12, provider);
                assertArrayEquals(signal.toDoubleArray(), same.get(1).toDoubleArray(), 1e-12, provider);
            }
        }
    }

    @Test void integerFilteringRoundsAndSaturatesNegativeAndPositiveOvershoot() throws IOException {
        var line = Tensor.input(DataType.INT32, Shape.of(3));
        var edges = Tensor.input(DataType.INT32, Shape.of(2, 4));
        var rounded = Resize.resize(line, Resize.sizes(6), options(Interpolation.LINEAR, Coordinates.HALF_PIXEL,
                Nearest.FLOOR, Aspect.STRETCH, false, false));
        var clipped = Resize.resize(edges, Resize.sizes(1), Optional.empty(), options(Interpolation.CUBIC,
                Coordinates.HALF_PIXEL, Nearest.FLOOR, Aspect.STRETCH, false, false), -1);
        var model = save(List.of(line, edges), List.of(rounded, clipped));
        int min = Integer.MIN_VALUE, max = Integer.MAX_VALUE;
        var args = List.of(HostValue.ints(Shape.of(3), 10, 20, 31),
                HostValue.ints(Shape.of(2, 4), min, max, max, min, max, min, min, max));
        for (var provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider));
                 var session = Execution.on(runtime).load(model).compileInference()) {
                var samples = session.run(args);
                assertArrayEquals(new int[]{10, 12, 18, 23, 28, 31}, samples.get(0).toIntArray(), provider);
                assertArrayEquals(new int[]{max, min}, samples.get(1).toIntArray(), provider);
            }
        }
    }

    @Test void nativeCropUsesItsRuntimeRegionAndKeepsNumericExtrapolationSeparateFromPadding() throws IOException {
        var image = Tensor.input(DataType.FLOAT64, Shape.of(4));
        var roi = Tensor.input(DataType.FLOAT64, Shape.of(2));
        var crop = Resize.resize(image, Resize.sizes(3), Optional.of(roi),
                new ResizeOptions(Interpolation.LINEAR, Coordinates.TF_CROP, Nearest.FLOOR,
                        Aspect.STRETCH, false, false, -0.75, 99));
        var padded = Image.centerCropPad(image, new long[]{5});
        var model = save(List.of(image, roi), List.of(crop, padded));
        var signal = HostValue.doubles(Shape.of(4), 0, 4, 0, 4);
        for (var provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider));
                 var session = Execution.on(runtime).load(model).compileInference()) {
                var outputs = session.run(List.of(signal, HostValue.doubles(Shape.of(2), -0.5, 1.5)));
                assertArrayEquals(new double[]{99, 2, 99}, outputs.getFirst().toDoubleArray(), 1e-12, provider);
                assertArrayEquals(new double[]{0, 4, 0, 4, 0}, outputs.getLast().toDoubleArray(), 1e-12, provider);
            }
        }
    }

    @Test void aspectPoliciesIgnoreAnEmptyToEmptyAxisButRejectExpandingIt() {
        var shape = Shape.of(0, 2, 4);
        var image = Tensor.input(DataType.FLOAT32, shape);
        var axes = new int[]{0, 1, 2};
        for (var aspect : List.of(Aspect.NOT_LARGER, Aspect.NOT_SMALLER)) {
            var options = options(Interpolation.NEAREST, Coordinates.HALF_PIXEL, Nearest.FLOOR, aspect, false, false);
            var expected = aspect == Aspect.NOT_LARGER ? Shape.of(0, 4, 8) : Shape.of(0, 6, 12);
            var sizes = new long[]{0, 4, 12};
            assertEquals(expected, ResizeGeometry.forSizes(shape, axes, sizes, new double[0], options).output());
            assertEquals(expected, Resize.resize(image, Resize.sizes(sizes), options).descriptor().shape());
            assertThrows(IllegalArgumentException.class, () -> Resize.resize(image, Resize.sizes(1, 4, 12), options));
            assertThrows(IllegalArgumentException.class,
                    () -> ResizeGeometry.forSizes(shape, axes, new long[]{1, 4, 12}, new double[0], options));
            assertThrows(IllegalArgumentException.class, () -> Resize.resize(image, Resize.scales(1, 1, 1), options));
            var empty = Tensor.input(DataType.FLOAT32, Shape.of(0, 0));
            assertSame(empty, Resize.resize(empty, Resize.sizes(0, 0), options));
        }
        assertThrows(IllegalArgumentException.class, () -> options(Interpolation.NEAREST, Coordinates.HALF_PIXEL,
                Nearest.FLOOR, Aspect.STRETCH, true, false));
    }

    private ModelArtifact save(List<Tensor> inputs, List<Tensor> outputs) throws IOException {
        var schema = new StateSchema(List.of());
        var graph = StateCapture.capture(CaptureRequest.forward(outputs).withInputs(inputs), schema, Map.of(), Map.of());
        var program = new ModelProgram(graph, Optional.empty(), Map.of());
        var file = directory.resolve("resize.synmodel");
        Artifacts.save(file, new ModelArtifact(program, StateSnapshot.of(schema, Map.of())));
        return Artifacts.loadCurrent(file);
    }

    private static HostValue size(long size) { return HostValue.longs(Shape.of(1), size); }

    private static ResizeOptions options(Interpolation interpolation, Coordinates coordinates, Nearest nearest, Aspect aspect,
                                         boolean antialias, boolean excludeOutside) {
        return new ResizeOptions(interpolation, coordinates, nearest, aspect, antialias, excludeOutside, -0.75, 0);
    }
}
