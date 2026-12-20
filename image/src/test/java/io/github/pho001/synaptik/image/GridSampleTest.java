package io.github.pho001.synaptik.image;

import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.autograd.Autograd;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.ops.GridSampleOps.Mode;
import io.github.pho001.synaptik.tensor.ops.GridSampleOps.Padding;
import io.github.pho001.synaptik.tensor.ops.RuntimeShapeOps;
import io.github.pho001.synaptik.tensor.shape.DynamicDimension;
import io.github.pho001.synaptik.tensor.shape.Shape;

import org.junit.jupiter.api.Test;

import java.util.List;
import java.util.Set;

import static org.junit.jupiter.api.Assertions.assertDoesNotThrow;
import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;

class GridSampleTest {
    @Test void eitherRankedOperandCanWitnessTheSamplingRank() {
        var dataShape = Shape.of(1, 1, 3);
        var gridShape = Shape.of(1, 2, 1);
        var data = Tensor.input(DataType.FLOAT32, dataShape);
        var grid = Tensor.input(DataType.FLOAT32, gridShape);
        var dataSizes = Tensor.input(DataType.INT64, Shape.ofDimensions(new DynamicDimension("dataRank")));
        var gridSizes = Tensor.input(DataType.INT64, Shape.ofDimensions(new DynamicDimension("gridRank")));
        var unrankedData = RuntimeShapeOps.reshape(data, dataSizes, true);
        var unrankedGrid = RuntimeShapeOps.reshape(grid, gridSizes, true);
        assertFalse(unrankedData.descriptor().shape().isRanked());
        assertFalse(unrankedGrid.descriptor().shape().isRanked());
        var fromGrid = Image.gridSample(unrankedData, grid, Mode.LINEAR, Padding.ZEROS, true);
        var fromData = Image.gridSample(data, unrankedGrid, Mode.LINEAR, Padding.ZEROS, true);
        var signal = HostValue.floats(dataShape, 2, 4, 8);
        var points = HostValue.floats(gridShape, -0.5f, 0.5f);
        var dataExtents = sizes(1, 1, 3);
        var gridExtents = sizes(1, 2, 1);
        for (var provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider));
                 var session = Execution.on(runtime).function(fromGrid, fromData)
                         .inputs(data, grid, dataSizes, gridSizes).compilePolymorphic()) {
                for (var result : session.run(List.of(signal, points, dataExtents, gridExtents))) {
                    assertEquals(Shape.of(1, 1, 2), result.descriptor().shape(), provider);
                    assertArrayEquals(new float[]{3, 6}, result.toFloatArray(), provider);
                }
                assertThrows(IllegalArgumentException.class,
                        () -> session.run(List.of(signal, points, sizes(1, 3), gridExtents)), provider);
                assertThrows(IllegalArgumentException.class,
                        () -> session.run(List.of(signal, points, dataExtents, sizes(1, 2))), provider);
                assertThrows(IllegalArgumentException.class,
                        () -> session.run(List.of(signal, points, dataExtents, sizes(1, 1, 2))), provider);
                assertThrows(IllegalArgumentException.class,
                        () -> session.run(List.of(signal, points, sizes(3, 1, 1), gridExtents)), provider);
            }
        }
    }

    @Test void bothOperandRanksSpecializeInOneFunction() {
        var data = Tensor.input(DataType.FLOAT64, Shape.unranked());
        var grid = Tensor.input(DataType.FLOAT32, Shape.unranked());
        var nearest = Image.gridSample(data, grid, Mode.NEAREST, Padding.BORDER, true);
        var linear = Image.gridSample(data, grid, Mode.LINEAR, Padding.ZEROS, true);
        var cubic = Image.gridSample(data, grid, Mode.CUBIC, Padding.REFLECTION, true);
        assertFalse(linear.descriptor().shape().isRanked());

        var line = HostValue.doubles(Shape.of(1, 1, 3), 2, 4, 8);
        var lineGrid = HostValue.floats(Shape.of(1, 2, 1), -0.5f, 0.5f);
        var plane = HostValue.doubles(Shape.of(1, 1, 2, 3), 2, 4, 8, 12, 14, 18);
        var planeGrid = HostValue.floats(Shape.of(1, 1, 2, 2), -0.5f, 1, 0.5f, -1);
        var emptyGrid = HostValue.floats(Shape.of(1, 0, 1));
        var batched = HostValue.doubles(Shape.of(2, 1, 3), 2, 4, 8, 12, 14, 18);
        var batchedGrid = HostValue.floats(Shape.of(2, 2, 1), -0.5f, 0.5f, 0.5f, -0.5f);
        for (var provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider));
                 var session = Execution.on(runtime).function(nearest, linear, cubic).inputs(data, grid).compilePolymorphic()) {
                var lineResults = session.run(List.of(line, lineGrid));
                assertSamples(lineResults, Shape.of(1, 1, 2), provider,
                        new double[]{2, 8}, new double[]{3, 6}, new double[]{2.4375, 6.5625});
                assertSamples(session.run(List.of(plane, planeGrid)), Shape.of(1, 1, 1, 2), provider,
                        new double[]{12, 8}, new double[]{13, 6}, new double[]{12.4375, 6.5625});
                assertSamples(session.run(List.of(line, emptyGrid)), Shape.of(1, 1, 0), provider,
                        new double[0], new double[0], new double[0]);
                assertSamples(session.run(List.of(batched, batchedGrid)), Shape.of(2, 1, 2), provider,
                        new double[]{2, 8, 18, 12}, new double[]{3, 6, 16, 13},
                        new double[]{2.4375, 6.5625, 16.5625, 12.4375});

                assertThrows(IllegalArgumentException.class, () -> session.run(List.of(line, planeGrid)), provider);
                assertThrows(IllegalArgumentException.class, () -> session.run(List.of(
                        HostValue.doubles(Shape.of(0, 3)), HostValue.floats(Shape.of(0, 1)))), provider);
                assertThrows(IllegalArgumentException.class, () -> session.run(List.of(
                        HostValue.doubles(Shape.of(0, 1, 3)), emptyGrid)), provider);
                assertThrows(IllegalArgumentException.class, () -> session.run(List.of(
                        line, HostValue.floats(Shape.of(1, 0, 0)))), provider);
                assertThrows(IllegalArgumentException.class, () -> session.run(List.of(
                        HostValue.doubles(Shape.of(1, 1, 0)), emptyGrid)), provider);
                assertSamples(session.run(List.of(line, lineGrid)), Shape.of(1, 1, 2), provider,
                        new double[]{2, 8}, new double[]{3, 6}, new double[]{2.4375, 6.5625});
            }
        }
    }

    @Test void runtimeRankZerosPaddingHandlesEmptyInputAndKeepsIntegerSamplesExact() {
        var data = Tensor.input(DataType.INT64, Shape.unranked());
        var grid = Tensor.input(DataType.FLOAT32, Shape.unranked());
        var sampled = Image.gridSample(data, grid, Mode.NEAREST, Padding.ZEROS, true);
        var points = HostValue.floats(Shape.of(1, 2, 1), -1, 1);
        for (var provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider));
                 var session = Execution.on(runtime).function(sampled).inputs(data, grid).compilePolymorphic()) {
                var empty = session.run(List.of(HostValue.longs(Shape.of(1, 1, 0)), points)).getFirst();
                assertEquals(Shape.of(1, 1, 2), empty.descriptor().shape(), provider);
                assertArrayEquals(new long[]{0, 0}, empty.toLongArray(), provider);
                var values = session.run(List.of(
                        HostValue.longs(Shape.of(1, 1, 2), Long.MIN_VALUE + 1, Long.MAX_VALUE - 1), points)).getFirst();
                assertEquals(DataType.INT64, values.descriptor().dataType(), provider);
                assertArrayEquals(new long[]{Long.MIN_VALUE + 1, Long.MAX_VALUE - 1}, values.toLongArray(), provider);
            }
        }
    }

    @Test void reflectedCubicMirrorsBoundaryTapsWhenCornersAreUnaligned() {
        var data = Tensor.input(DataType.FLOAT64, Shape.unranked());
        var grid = Tensor.input(DataType.FLOAT32, Shape.unranked());
        var sampled = Image.gridSample(data, grid, Mode.CUBIC, Padding.REFLECTION, false);
        var line = HostValue.doubles(Shape.of(1, 1, 3), 2, 4, 8);
        var points = HostValue.floats(Shape.of(1, 3, 1), -1, 1, 3);
        for (var provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider));
                 var session = Execution.on(runtime).function(sampled).inputs(data, grid).compilePolymorphic()) {
                assertSamples(session.run(List.of(line, points)), Shape.of(1, 1, 3), provider,
                        new double[]{1.625, 8.75, 1.625});
            }
        }
    }

    @Test void pullbackUsesTheActualImageAndCoordinateRanks() {
        var image = Tensor.input(DataType.FLOAT32, Shape.unranked());
        var grid = Tensor.input(DataType.FLOAT32, Shape.unranked());
        var seed = Tensor.input(DataType.FLOAT32, Shape.unranked());
        var sampled = Image.gridSample(image, grid, Mode.LINEAR, Padding.ZEROS, true);
        var vjp = Autograd.vjp(sampled, seed);
        var pixels = HostValue.floats(Shape.of(1, 1, 3), 1, 3, 7);
        var positions = HostValue.floats(Shape.of(1, 2, 1), -0.75f, 0.25f);
        var weights = HostValue.floats(Shape.of(1, 1, 2), 2, -1);
        for (var provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider));
                 var session = Execution.on(runtime).function(vjp.get(image), vjp.get(grid))
                         .inputs(image, grid, seed).compilePolymorphic()) {
                var line = session.run(List.of(pixels, positions, weights));
                assertGradient(pixels.descriptor().shape(), new float[]{1.5f, -0.25f, -0.25f}, line.getFirst(), provider);
                assertGradient(positions.descriptor().shape(), new float[]{4, -4}, line.getLast(), provider);

                var plane = session.run(List.of(HostValue.floats(Shape.of(1, 1, 2, 2), 1, 3, 5, 7),
                        HostValue.floats(Shape.of(1, 1, 2, 2), -0.5f, -0.5f, 0.5f, 0.5f),
                        HostValue.floats(Shape.of(1, 1, 1, 2), 2, -1)));
                assertGradient(Shape.of(1, 1, 2, 2), new float[]{1.0625f, 0.1875f, 0.1875f, -0.4375f}, plane.getFirst(), provider);
                assertGradient(Shape.of(1, 1, 2, 2), new float[]{2, 4, -1, -2}, plane.getLast(), provider);

                var again = session.run(List.of(pixels, positions, weights));
                assertGradient(pixels.descriptor().shape(), line.getFirst().toFloatArray(), again.getFirst(), provider);
                assertGradient(positions.descriptor().shape(), line.getLast().toFloatArray(), again.getLast(), provider);
                var noPixels = session.run(List.of(HostValue.floats(Shape.of(1, 1, 0)), positions, weights));
                assertGradient(Shape.of(1, 1, 0), new float[0], noPixels.getFirst(), provider);
                assertGradient(positions.descriptor().shape(), new float[]{0, 0}, noPixels.getLast(), provider);

                var empty = session.run(List.of(pixels, HostValue.floats(Shape.of(1, 0, 1)),
                        HostValue.floats(Shape.of(1, 1, 0))));
                assertGradient(pixels.descriptor().shape(), new float[]{0, 0, 0}, empty.getFirst(), provider);
                assertGradient(Shape.of(1, 0, 1), new float[0], empty.getLast(), provider);
                assertThrows(IllegalArgumentException.class, () -> session.run(List.of(pixels, positions,
                        HostValue.floats(Shape.of(1, 2, 1), 2, -1))), provider);
            }
        }
    }

    @Test void runtimeRankJacobianKeepsSeedAxesAndEmptyResults() {
        var image = Tensor.input(DataType.FLOAT32, Shape.unranked());
        var grid = Tensor.input(DataType.FLOAT32, Shape.unranked());
        var sampled = Image.gridSample(image, grid, Mode.LINEAR, Padding.ZEROS, true);
        var jacobian = Autograd.jacobian(sampled, List.of(image, grid), Set.of());
        var pixels = HostValue.floats(Shape.of(1, 1, 3), 1, 3, 7);
        for (var provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider));
                 var session = Execution.on(runtime).function(jacobian.getFirst(), jacobian.getLast())
                         .inputs(image, grid).compilePolymorphic()) {
                var result = session.run(List.of(pixels, HostValue.floats(Shape.of(1, 2, 1), -0.75f, 0.25f)));
                assertGradient(Shape.of(1, 1, 2, 1, 1, 3), new float[]{0.75f, 0.25f, 0, 0, 0.75f, 0.25f},
                        result.getFirst(), provider);
                assertGradient(Shape.of(1, 1, 2, 1, 2, 1), new float[]{2, 0, 0, 4}, result.getLast(), provider);
                var empty = session.run(List.of(pixels, HostValue.floats(Shape.of(1, 0, 1))));
                assertGradient(Shape.of(1, 1, 0, 1, 1, 3), new float[0], empty.getFirst(), provider);
                assertGradient(Shape.of(1, 1, 0, 1, 0, 1), new float[0], empty.getLast(), provider);
            }
        }
    }

    @Test void nearestAndReflectedCubicRetainTheirCoordinateDerivative() {
        var image = Tensor.input(DataType.FLOAT32, Shape.unranked());
        var grid = Tensor.input(DataType.FLOAT32, Shape.unranked());
        var pixels = HostValue.floats(Shape.of(1, 1, 3), 2, 4, 8);
        var position = HostValue.floats(Shape.of(1, 1, 1), 1.5f);
        var seed = Tensor.input(DataType.FLOAT32, Shape.unranked());
        var weight = HostValue.floats(Shape.of(1, 1, 1), 1);
        for (var mode : List.of(Mode.NEAREST, Mode.CUBIC)) {
            var sample = Image.gridSample(image, grid, mode, Padding.REFLECTION, true);
            var pullback = Autograd.vjp(sample, seed);
            for (var provider : List.of("xla", "iree")) {
                try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider));
                     var session = Execution.on(runtime).function(pullback.get(image), pullback.get(grid))
                             .inputs(image, grid, seed).compilePolymorphic()) {
                    var result = assertDoesNotThrow(() -> session.run(List.of(pixels, position, weight)), provider + " " + mode);
                    assertGradient(pixels.descriptor().shape(), mode == Mode.NEAREST ? new float[]{0, 0, 1}
                            : new float[]{-0.09375f, 0.5f, 0.59375f}, result.getFirst(), provider);
                    assertGradient(position.descriptor().shape(), new float[]{mode == Mode.NEAREST ? 0 : -4.875f},
                            result.getLast(), provider);
                }
            }
        }
    }

    private static void assertGradient(Shape shape, float[] expected, HostValue gradient, String provider) {
        assertEquals(shape, gradient.descriptor().shape(), provider);
        assertEquals(DataType.FLOAT32, gradient.descriptor().dataType(), provider);
        assertArrayEquals(expected, gradient.toFloatArray(), provider);
    }

    private static void assertSamples(List<HostValue> results, Shape shape, String provider, double[]... expected) {
        assertEquals(expected.length, results.size(), provider);
        for (int i = 0; i < expected.length; i++) {
            var result = results.get(i);
            assertEquals(shape, result.descriptor().shape(), provider);
            assertEquals(DataType.FLOAT64, result.descriptor().dataType(), provider);
            assertArrayEquals(expected[i], result.toDoubleArray(), provider);
        }
    }

    private static HostValue sizes(long... extents) {
        return HostValue.longs(Shape.of(extents.length), extents);
    }
}
